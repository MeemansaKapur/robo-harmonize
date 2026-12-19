"""LeRobot adapters.

Two source layouts exist on the Hub and both are pinned in this project:
  * v3.0  — many episodes per `data/chunk-*/file-*.parquet`, episode metadata in
            `meta/episodes/*.parquet`, one mp4 per camera per file (episodes are time
            windows inside it).
  * v2.x  — one parquet and one mp4 per camera per episode, metadata in jsonl.
The layout is read from `meta/info.json -> codebase_version`, never assumed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from rh.adapters.base import (
    AdaptedDataset,
    AdapterError,
    build_frames,
    episode_row,
    stats_claims,
)
from rh.config import DatasetConfig, LockedSource
from rh.registry import Embodiment

ADAPTER_VERSIONS = {"lerobot_v3": "3.0.1", "lerobot_v2": "2.0.1"}
_SUPPORTED = {"lerobot_v3": ("v3.0",), "lerobot_v2": ("v2.0", "v2.1")}


def _read_parquets(root: Path, paths: list[str]) -> pa.Table:
    tables = [pq.read_table(root / p) for p in paths]
    return pa.concat_tables(tables, promote_options="default")


def _context(ds: DatasetConfig, info: dict[str, Any], stats: dict[str, Any], claimed: dict[int, int],
             selected: list[int], video_keys: list[str]) -> dict[str, Any]:
    return {
        "dataset_id": ds.dataset_id,
        "repo_id": ds.repo_id,
        "revision": ds.revision,
        "codebase_version": info.get("codebase_version"),
        "robot_type": info.get("robot_type"),
        "fps_claimed": info.get("fps"),
        "total_episodes_claimed": info.get("total_episodes"),
        "total_frames_claimed": info.get("total_frames"),
        "is_subset": len(selected) < int(info.get("total_episodes", len(selected))),
        "n_episodes_selected": len(selected),
        "claimed_lengths": {str(k): int(v) for k, v in sorted(claimed.items())},
        "stats_claimed": stats_claims(stats),
        "language": ds.language,
        "has_success_field": "next.success" in info.get("features", {}),
        "video_keys": video_keys,
        "is_sim": ds.is_sim,
    }


def adapt(ds: DatasetConfig, root: Path, lock: LockedSource, emb: Embodiment) -> AdaptedDataset:
    info = json.loads((root / "meta/info.json").read_text())
    version = str(info.get("codebase_version"))
    if version not in _SUPPORTED[ds.adapter]:
        raise AdapterError(f"{ds.dataset_id}: adapter {ds.adapter} does not read codebase_version {version}")
    stats = json.loads((root / "meta/stats.json").read_text()) if (root / "meta/stats.json").exists() else {}
    video_keys = sorted(k for k, v in info["features"].items() if v.get("dtype") == "video")
    locked_paths = {f.path for f in lock.files}
    missing = set(lock.missing_files)
    fps = float(info["fps"])

    if ds.adapter == "lerobot_v3":
        ep_meta = pd.concat(
            [pd.read_parquet(root / p) for p in sorted(locked_paths) if p.startswith("meta/episodes/")],
            ignore_index=True,
        ).sort_values("episode_index")
        selected = lock.selected_episodes or ep_meta["episode_index"].astype(int).tolist()
        ep_meta = ep_meta[ep_meta["episode_index"].isin(selected)]
        data_paths = sorted(p for p in locked_paths if p.startswith("data/"))
        table = _read_parquets(root, data_paths)
        tasks = {int(r.episode_index): list(r.tasks) for r in ep_meta.itertuples()}
        claimed = {int(r.episode_index): int(r.length) for r in ep_meta.itertuples()}
        vrows = []
        for r in ep_meta.to_dict("records"):
            for k in video_keys:
                path = info["video_path"].format(
                    video_key=k, chunk_index=int(r[f"videos/{k}/chunk_index"]), file_index=int(r[f"videos/{k}/file_index"]))
                vrows.append({
                    "episode_uid": f"{ds.dataset_id}:{int(r['episode_index'])}", "camera_key": k, "source_path": path,
                    "from_timestamp_s": float(r[f"videos/{k}/from_timestamp"]),
                    "to_timestamp_s": float(r[f"videos/{k}/to_timestamp"]),
                    # tri-state: None = not checked (video_probe: none), never "absent" by assumption
                    "present": (path in locked_paths) if ds.video_probe == "all" else None,
                    "probed": path in locked_paths and ds.video_probe == "all",
                })
    else:
        eps = [json.loads(x) for x in (root / "meta/episodes.jsonl").read_text().splitlines() if x]
        meta = {int(e["episode_index"]): e for e in eps}
        selected = lock.selected_episodes or sorted(meta)
        cs = int(info["chunks_size"])
        data_paths = [info["data_path"].format(episode_chunk=e // cs, episode_index=e) for e in selected]
        table = _read_parquets(root, [p for p in data_paths if p in locked_paths])
        tasks = {e: list(meta[e].get("tasks", [])) for e in selected}
        claimed = {e: int(meta[e]["length"]) for e in selected}
        vrows = []
        for e in selected:
            for k in video_keys:
                path = info["video_path"].format(episode_chunk=e // cs, video_key=k, episode_index=e)
                vrows.append({
                    "episode_uid": f"{ds.dataset_id}:{e}", "camera_key": k, "source_path": path,
                    "from_timestamp_s": 0.0, "to_timestamp_s": claimed[e] / fps,
                    "present": (path in locked_paths and path not in missing) if ds.video_probe == "all" else None,
                    "probed": path in locked_paths and ds.video_probe == "all",
                })

    table = table.filter(pc.is_in(table.column("episode_index"), pa.array(selected, type=table.schema.field("episode_index").type)))
    ep_col = table.column("episode_index").to_numpy()
    df = table.select([c for c in table.column_names if c in (
        "observation.state", "action", "frame_index", "timestamp", "next.success", "next.reward")]).to_pandas()
    df["episode_index"] = ep_col

    frames_parts, ep_rows, src_parts = [], [], []
    row_pos = np.arange(len(df))
    for e in selected:
        mask = ep_col == e
        g = df[mask]
        uid = f"{ds.dataset_id}:{e}"
        if len(g) == 0:
            # Declared in metadata, no rows in data: keep an empty episode so V-META-01 reports it.
            fr = build_frames(uid, pd.Series([], dtype=object), pd.Series([], dtype=object),
                              np.zeros(0, np.int64), np.zeros(0), emb)
        else:
            fr = build_frames(uid, g["observation.state"], g["action"], g["frame_index"].to_numpy(),
                              g["timestamp"].to_numpy(), emb)
        success = None
        if ds.success_source == "next.success_any" and "next.success" in g:
            success = bool(g["next.success"].any()) if len(g) else None
        final_reward = float(g["next.reward"].iloc[-1]) if "next.reward" in g and len(g) else None
        frames_parts.append(fr)
        ep_rows.append(episode_row(ds, emb, ds.adapter, ADAPTER_VERSIONS[ds.adapter], e, fr,
                                   tasks.get(e, []), success, final_reward))
        src = table.take(pa.array(row_pos[mask]))
        src_parts.append(src.append_column("episode_uid", pa.array([uid] * len(src), pa.string())))

    frames = pd.concat(frames_parts, ignore_index=True)
    source_frames = pa.concat_tables(src_parts, promote_options="default")
    return AdaptedDataset(
        dataset_id=ds.dataset_id,
        embodiment_id=emb.id,
        episodes=pd.DataFrame(ep_rows),
        frames=frames,
        source_frames=source_frames,
        video_index=pd.DataFrame(vrows),
        context=_context(ds, info, stats, claimed, selected, video_keys),
    )
