"""Pinned download + hash lock.

Every source is fetched at a commit SHA, never `main`. Each file's sha256 is recorded in
`sources.lock.yaml` and cross-checked against the Hub's LFS sha256 when it has one. The
build refuses to run if a file on disk no longer matches the lock.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from rh.config import BuildConfig, DatasetConfig, LockedFile, LockedSource, Sample
from rh.hashing import sha256_file

META_V3 = ["meta/info.json", "meta/stats.json", "meta/tasks.parquet"]
META_V2 = ["meta/info.json", "meta/stats.json", "meta/tasks.jsonl", "meta/episodes.jsonl"]


class LockMismatch(RuntimeError):
    pass


def source_root(cfg: BuildConfig, ds: DatasetConfig) -> Path:
    if ds.local_root:
        return Path(ds.local_root)
    return Path(cfg.data_dir) / "raw" / ds.repo_id.replace("/", "__") / ds.revision


def select_episodes(all_indices: list[int], selection: str | Sample) -> list[int]:
    """Deterministic, seeded episode selection."""
    idx = sorted(all_indices)
    if selection == "all":
        return idx
    assert isinstance(selection, Sample)
    if selection.sample >= len(idx):
        return idx
    rng = np.random.default_rng(selection.seed)
    return sorted(int(i) for i in rng.choice(idx, size=selection.sample, replace=False))


def _video_keys(info: dict) -> list[str]:
    return sorted(k for k, v in info["features"].items() if v.get("dtype") == "video")


def planned_files(root: Path, ds: DatasetConfig) -> tuple[list[str], list[int] | None]:
    """Files needed for the configured episode selection (meta must already be present)."""
    info = json.loads((root / "meta/info.json").read_text())
    vkeys = _video_keys(info) if ds.video_probe == "all" else []
    if ds.adapter == "lerobot_v3":
        ep_files = sorted(str(p.relative_to(root)) for p in (root / "meta/episodes").rglob("*.parquet"))
        eps = pd.concat([pd.read_parquet(root / f) for f in ep_files], ignore_index=True)
        chosen = select_episodes(eps["episode_index"].tolist(), ds.episodes)
        sel = eps[eps["episode_index"].isin(chosen)]
        files = set(META_V3) | set(ep_files)
        for c, f in sel[["data/chunk_index", "data/file_index"]].drop_duplicates().itertuples(index=False):
            files.add(info["data_path"].format(chunk_index=int(c), file_index=int(f)))
        for k in vkeys:
            cols = [f"videos/{k}/chunk_index", f"videos/{k}/file_index"]
            for c, f in sel[cols].drop_duplicates().itertuples(index=False):
                files.add(info["video_path"].format(video_key=k, chunk_index=int(c), file_index=int(f)))
        selected = None if ds.episodes == "all" else chosen
        return sorted(files), selected
    # lerobot v2.x: one parquet (and one mp4 per camera) per episode
    eps = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line]
    chosen = select_episodes([e["episode_index"] for e in eps], ds.episodes)
    files = set(META_V2)
    cs = int(info["chunks_size"])
    for e in chosen:
        files.add(info["data_path"].format(episode_chunk=e // cs, episode_index=e))
        for k in vkeys:
            files.add(info["video_path"].format(episode_chunk=e // cs, video_key=k, episode_index=e))
    return sorted(files), (None if ds.episodes == "all" else chosen)


def fetch_dataset(cfg: BuildConfig, ds: DatasetConfig, workers: int = 8) -> LockedSource:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError

    root = source_root(cfg, ds)
    root.mkdir(parents=True, exist_ok=True)
    meta_patterns = ["meta/*.json", "meta/*.jsonl", "meta/*.parquet", "meta/episodes/**"]
    snapshot_download(ds.repo_id, repo_type="dataset", revision=ds.revision,
                      local_dir=root, allow_patterns=meta_patterns)
    files, selected = planned_files(root, ds)

    def get(path: str) -> str | None:
        if (root / path).exists():
            return path
        try:
            hf_hub_download(ds.repo_id, path, repo_type="dataset", revision=ds.revision, local_dir=root)
            return path
        except EntryNotFoundError:
            return None

    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(get, files))
    present = [f for f, g in zip(files, got, strict=True) if g is not None]
    missing = [f for f, g in zip(files, got, strict=True) if g is None]

    # cross-check bytes on disk against the Hub's recorded LFS sha256
    hub_sha: dict[str, str] = {}
    api = HfApi()
    for i in range(0, len(present), 500):
        for info in api.get_paths_info(ds.repo_id, present[i : i + 500], revision=ds.revision, repo_type="dataset"):
            lfs = getattr(info, "lfs", None)
            if lfs is not None and getattr(lfs, "sha256", None):
                hub_sha[info.path] = lfs.sha256
    locked = []
    for f in present:
        h = sha256_file(root / f)
        if f in hub_sha and hub_sha[f] != h:
            raise LockMismatch(f"{ds.repo_id}@{ds.revision}:{f} sha256 {h} != Hub LFS {hub_sha[f]}")
        locked.append(LockedFile(path=f, sha256=h, size=(root / f).stat().st_size))
    return LockedSource(repo_id=ds.repo_id, revision=ds.revision, selected_episodes=selected,
                        files=locked, missing_files=missing)


def lock_local(cfg: BuildConfig, ds: DatasetConfig) -> LockedSource:
    """Lock entry for a dataset that already lives on disk (test fixtures)."""
    root = source_root(cfg, ds)
    files, selected = planned_files(root, ds)
    present = [f for f in files if (root / f).exists()]
    missing = [f for f in files if not (root / f).exists()]
    return LockedSource(
        repo_id=ds.repo_id, revision=ds.revision, selected_episodes=selected,
        files=[LockedFile(path=f, sha256=sha256_file(root / f), size=(root / f).stat().st_size) for f in present],
        missing_files=missing,
    )


def verify_source(cfg: BuildConfig, ds: DatasetConfig, locked: LockedSource) -> None:
    """Refuse to build when any locked file is missing or its bytes changed."""
    if locked.repo_id != ds.repo_id or locked.revision != ds.revision:
        raise LockMismatch(f"{ds.dataset_id}: config pins {ds.repo_id}@{ds.revision}, "
                           f"lock has {locked.repo_id}@{locked.revision}; run `rh fetch --update-lock`")
    root = source_root(cfg, ds)
    for f in locked.files:
        p = root / f.path
        if not p.exists():
            raise LockMismatch(f"{ds.dataset_id}: locked file missing on disk: {f.path} (run `rh fetch`)")
        if p.stat().st_size != f.size or sha256_file(p) != f.sha256:
            raise LockMismatch(f"{ds.dataset_id}: {f.path} does not match sources.lock.yaml")
