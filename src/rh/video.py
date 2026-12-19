"""Video probe: count frames per episode window without decoding or re-encoding.

Demuxing packets gives presentation timestamps for every frame at a fraction of the
cost of decoding. Re-encoding is a non-goal: our job is to certify the video, not to
rewrite it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd


def probe_file(path: Path) -> dict[str, Any]:
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        tb = float(st.time_base)
        pts = [p.pts for p in c.demux(st) if p.pts is not None and p.size > 0]
        rate = st.average_rate or st.guessed_rate
        return {
            "codec": st.codec_context.name,
            "width": st.codec_context.width,
            "height": st.codec_context.height,
            "fps_container": float(rate) if rate else None,
            "pts_s": np.sort(np.asarray(pts, dtype=np.float64) * tb),
        }


def probe_index(root: Path, video_index: pd.DataFrame) -> pd.DataFrame:
    """Fill codec/size/fps and n_frames_container for every row of a video index."""
    vi = video_index.copy()
    for col in ("codec",):
        vi[col] = None
    for col in ("width", "height", "fps_container", "n_frames_container", "first_pts_offset_s"):
        vi[col] = np.nan
    if vi.empty:
        return vi
    for path, rows in vi[vi["probed"]].groupby("source_path", sort=True):
        info = probe_file(root / path)
        pts = info["pts_s"]
        fps = info["fps_container"] or 0.0
        half = 0.5 / fps if fps else 1e-6
        for i, r in rows.iterrows():
            lo, hi = r.from_timestamp_s - half, r.to_timestamp_s - half
            inside = pts[(pts >= lo) & (pts < hi)]
            vi.loc[i, ["codec"]] = info["codec"]
            vi.loc[i, ["width", "height", "fps_container"]] = [info["width"], info["height"], fps]
            vi.loc[i, "n_frames_container"] = float(len(inside))
            vi.loc[i, "first_pts_offset_s"] = float(inside[0] - r.from_timestamp_s) if len(inside) else np.nan
    return vi
