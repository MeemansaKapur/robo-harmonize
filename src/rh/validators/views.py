"""Build EpisodeView / DatasetView objects from canonical tables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from rh.registry import Embodiment
from rh.validators.base import DatasetView, EpisodeView
from rh.validators.dist import compute_refs


def _stack(col: pd.Series, width: int | None) -> np.ndarray | None:
    vals = [None if v is None else np.asarray(v, dtype=np.float64) for v in col]
    if any(v is None for v in vals):
        return None
    try:
        arr = np.stack(vals)  # type: ignore[arg-type]
    except ValueError:
        return None
    if arr.ndim != 2 or (width is not None and arr.shape[1] != width):
        return None
    return arr


def episode_views(episodes: pd.DataFrame, frames: pd.DataFrame, video_index: pd.DataFrame,
                  ctx: dict[str, Any], emb: Embodiment) -> list[EpisodeView]:
    by_uid = {uid: g for uid, g in frames.groupby("episode_uid", sort=False)}
    vids = {uid: g.to_dict("records") for uid, g in video_index.groupby("episode_uid", sort=False)} if len(video_index) else {}
    views = []
    for ep in episodes.to_dict("records"):
        uid = ep["episode_uid"]
        g = by_uid.get(uid, frames.iloc[0:0])
        state = _stack(g["state"], None)
        action = _stack(g["action"], None)
        views.append(EpisodeView(
            uid=uid, dataset_id=ep["dataset_id"], emb=emb, episode=ep,
            frame_index=g["frame_index"].to_numpy(np.int64), t_ns=g["t_ns"].to_numpy(np.int64),
            state=state, action=action,
            ee_pos=_stack(g["ee_pos_m"], 3) if len(g) else None,
            ee_quat=_stack(g["ee_quat_xyzw"], 4) if len(g) else None,
            gripper=_stack(g["gripper"], None) if len(g) else None,
            videos=vids.get(uid, []), ctx=ctx,
        ))
    ctx["ref"] = compute_refs(views)
    return views


def dataset_view(views: list[EpisodeView], ctx: dict[str, Any], emb: Embodiment,
                 source_frames: pa.Table | None) -> DatasetView:
    ss = sa = None
    if source_frames is not None and "observation.state" in source_frames.column_names:
        try:
            ss = np.stack(source_frames.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float64)
            sa = np.stack(source_frames.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
        except ValueError:
            ss = sa = None
    return DatasetView(dataset_id=ctx["dataset_id"], emb=emb, ctx=ctx, episodes=views, source_state=ss, source_action=sa)
