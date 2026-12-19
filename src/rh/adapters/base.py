"""Adapter contract and the registry-driven conversion shared by all adapters.

Adapters are pure functions: (source files, registry entry, dataset config) -> canonical
tables. They CONVERT exactly what the registry says the source uses, and never JUDGE:
if the registry is wrong, a validator catches it. An adapter that "fixes" data would
hide the defect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from rh.config import DatasetConfig
from rh.quat import to_quat_xyzw
from rh.registry import Embodiment, Group

_UNIT_FACTORS = {
    ("deg", "rad"): np.pi / 180.0,
    ("rad", "deg"): 180.0 / np.pi,
    ("mm", "m"): 1e-3,
    ("m", "mm"): 1e3,
}


class AdapterError(RuntimeError):
    pass


def unit_factor(source: str, target: str) -> float:
    if source == target:
        return 1.0
    try:
        return _UNIT_FACTORS[(source, target)]
    except KeyError as e:
        raise AdapterError(f"no conversion from {source} to {target}") from e


def convert_block(raw: np.ndarray, groups: list[Group]) -> np.ndarray:
    """Convert a (N, source_dims) array to canonical (N, kept_dims) using registry groups."""
    out, i = [], 0
    for g in groups:
        block = raw[:, i : i + g.dims].astype(np.float64)
        i += g.dims
        if g.kind == "padding":
            continue
        block = block * unit_factor(g.source_unit, g.unit)
        if g.kind == "gripper":
            lo, hi = g.source_range or (0.0, 1.0)
            block = (block - lo) / (hi - lo)
            if g.source_convention == "1=closed":
                block = 1.0 - block
        out.append(block)
    return np.concatenate(out, axis=1) if out else np.zeros((len(raw), 0))


@dataclass
class AdaptedDataset:
    """Canonical tables for one source dataset plus the source's own claims (context)."""

    dataset_id: str
    embodiment_id: str
    episodes: pd.DataFrame
    frames: pd.DataFrame
    source_frames: pa.Table
    video_index: pd.DataFrame
    context: dict[str, Any] = field(default_factory=dict)


def _stack(values: pd.Series) -> np.ndarray | None:
    try:
        arr = np.stack([np.asarray(v, dtype=np.float64) for v in values])
    except ValueError:
        return None  # ragged: leave for V-SCHEMA-01
    return arr if arr.ndim == 2 else None


def build_frames(
    uid: str,
    raw_state: pd.Series,
    raw_action: pd.Series,
    frame_index: np.ndarray,
    timestamps: np.ndarray,
    emb: Embodiment,
) -> pd.DataFrame:
    """Canonical frames for one episode (rows in source order)."""
    n = len(frame_index)
    s_raw, a_raw = _stack(raw_state), _stack(raw_action)
    converted = (
        s_raw is not None and a_raw is not None
        and s_raw.shape[1] == emb.source_state_dims and a_raw.shape[1] == emb.source_action_dims
    )
    ts = np.asarray(timestamps, dtype=np.float64)
    t_ns = np.round((ts - ts[0]) * 1e9).astype(np.int64) if n else np.zeros(0, np.int64)
    df = pd.DataFrame({
        "episode_uid": uid,
        "frame_index": np.asarray(frame_index, dtype=np.int32),
        "t_ns": t_ns,
        "t_source_s": ts,
    })
    if not converted:
        # Width disagrees with the registry: keep raw vectors, V-SCHEMA-01 will reject.
        df["state"] = [np.asarray(v, dtype=np.float32) for v in raw_state]
        df["action"] = [np.asarray(v, dtype=np.float32) for v in raw_action]
        df["ee_pos_m"] = None
        df["ee_quat_xyzw"] = None
        df["gripper"] = None
    else:
        assert s_raw is not None and a_raw is not None
        state = convert_block(s_raw, emb.state)
        action = convert_block(a_raw, emb.action.groups)
        df["state"] = list(state.astype(np.float32))
        df["action"] = list(action.astype(np.float32))
        pos = [sl for g, sl in emb.state_slices() if g.kind == "position" and g.unit == "m"]
        ori = [(g, sl) for g, sl in emb.state_slices() if g.kind == "orientation"]
        grip = [sl for g, sl in emb.state_slices() if g.kind == "gripper"]
        df["ee_pos_m"] = list(state[:, pos[0]].astype(np.float32)) if pos else None
        if ori:
            g, sl = ori[0]
            assert g.rotation_repr is not None
            df["ee_quat_xyzw"] = list(to_quat_xyzw(state[:, sl], g.rotation_repr).astype(np.float32))
        else:
            df["ee_quat_xyzw"] = None
        df["gripper"] = list(np.concatenate([state[:, sl] for sl in grip], axis=1).astype(np.float32)) if grip else None
    df["is_first"] = np.arange(n) == 0
    df["is_last"] = np.arange(n) == n - 1
    return df


def episode_row(
    ds: DatasetConfig, emb: Embodiment, adapter_id: str, adapter_version: str,
    ep_index: int, frames: pd.DataFrame, tasks: list[str], success: bool | None,
    final_reward: float | None,
) -> dict[str, Any]:
    clean = [t for t in tasks if isinstance(t, str) and t.strip()]
    task = " || ".join(clean) if clean else None
    return {
        "episode_uid": f"{ds.dataset_id}:{ep_index}",
        "dataset_id": ds.dataset_id,
        "source_repo": ds.repo_id,
        "source_revision": ds.revision,
        "source_episode_index": int(ep_index),
        "embodiment_id": emb.id,
        "embodiment_version": emb.version,
        "n_frames": len(frames),
        "duration_s": float(frames["t_ns"].iloc[-1] / 1e9) if len(frames) else 0.0,
        "task_text": task,
        "task_text_source": "dataset" if task else "missing",
        "success": success,
        "success_source": ds.success_source,
        "final_reward": final_reward,
        "is_sim": ds.is_sim,
        "adapter_id": adapter_id,
        "adapter_version": adapter_version,
    }


def stats_claims(stats: dict[str, Any]) -> dict[str, Any]:
    """Keep the stats.json entries validators compare against (source units)."""
    out = {}
    for key in ("observation.state", "action"):
        if key in stats:
            out[key] = {k: stats[key][k] for k in ("mean", "std", "min", "max") if k in stats[key]}
    return out
