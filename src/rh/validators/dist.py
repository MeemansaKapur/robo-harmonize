"""Distribution / composition rules (D)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rh.validators.base import DatasetView, EpisodeView, Result, rule

RESAMPLE_POINTS = 32


def resample(state: np.ndarray, points: int = RESAMPLE_POINTS) -> np.ndarray:
    """Linear resample of a (N, D) trajectory onto `points` evenly spaced phases."""
    n = len(state)
    src = np.linspace(0.0, 1.0, n)
    dst = np.linspace(0.0, 1.0, points)
    return np.stack([np.interp(dst, src, state[:, c]) for c in range(state.shape[1])], axis=1)


def compute_refs(views: list[EpisodeView]) -> dict[str, Any]:
    """Dataset-level references used by episode-scope distribution rules."""
    ok = [v for v in views if v.state is not None and v.n >= 2 and np.isfinite(v.state).all()]
    lengths = [v.n for v in views]
    ref: dict[str, Any] = {"median_length": float(np.median(lengths)) if lengths else 0.0,
                           "traj_uids": [], "traj": None, "tasks": []}
    if ok:
        allf = np.concatenate([v.state for v in ok])
        scale = np.maximum(allf.std(0), 1e-9)
        ref["traj_uids"] = [v.uid for v in ok]
        ref["traj"] = np.stack([resample(v.state) / scale for v in ok])
        ref["scale"] = scale
        ref["tasks"] = [v.episode.get("task_text") for v in ok]
    return ref


@rule("V-DIST-01", "dist", "WARN", "episode",
      "Episode length is not an outlier: within [low, high] x the dataset median "
      "(truncated or runaway episodes).")
def length_outlier(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    med = ep.ctx.get("ref", {}).get("median_length")
    if not med:
        return None
    lo, hi = float(cfg.get("low", 0.2)), float(cfg.get("high", 5.0))
    ratio = ep.n / med
    ok = lo <= ratio <= hi
    return Result(ok, {"n_frames": ep.n, "median": med, "ratio": ratio}, {"low": lo, "high": hi},
                  "" if ok else f"length {ep.n} is {ratio:.2f}x the median")


@rule("V-DIST-02", "dist", "INFO", "dataset", "Per-channel state/action statistics (for the report).")
def channel_stats(ds: DatasetView, cfg: dict[str, Any]) -> list[Result]:
    eps = [e for e in ds.episodes if e.state is not None and e.action is not None]
    if not eps:
        return []
    out = {}
    for name, arr, labels in (("state", np.concatenate([e.state for e in eps]), ds.emb.state_labels()),  # type: ignore[misc]
                              ("action", np.concatenate([e.action for e in eps]), ds.emb.action_labels())):  # type: ignore[misc]
        if arr.shape[1] != len(labels):
            continue
        out[name] = {lab: {"mean": float(np.nanmean(arr[:, i])), "std": float(np.nanstd(arr[:, i])),
                           "p01": float(np.nanpercentile(arr[:, i], 1)), "p99": float(np.nanpercentile(arr[:, i], 99)),
                           "min": float(np.nanmin(arr[:, i])), "max": float(np.nanmax(arr[:, i]))}
                     for i, lab in enumerate(labels)}
    return [Result(True, out, {}, "")]


@rule("V-DIST-03", "dist", "WARN", "episode",
      "No near-duplicate episode: RMS distance between this episode's resampled, per-channel "
      "standardised state trajectory and any other episode with the same task text is above "
      "threshold. Duplicates inflate datasets and leak across train/test splits.")
def near_duplicate(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    ref = ep.ctx.get("ref", {})
    traj = ref.get("traj")
    if traj is None or ep.state is None or ep.n < 2 or not np.isfinite(ep.state).all():
        return None
    if ep.state.shape[1] != traj.shape[2]:
        return None
    mine = resample(ep.state) / ref["scale"]
    task = ep.episode.get("task_text")
    mask = np.array([u != ep.uid and (task is None or t is None or t == task)
                     for u, t in zip(ref["traj_uids"], ref["tasks"], strict=True)])
    if not mask.any():
        return None
    d = np.sqrt(((traj[mask] - mine) ** 2).mean(axis=(1, 2)))
    j = int(np.argmin(d))
    nearest = np.asarray(ref["traj_uids"])[mask][j]
    thr = float(cfg.get("max_rms_std", 0.02))
    ok = float(d[j]) > thr
    return Result(ok, {"nearest": str(nearest), "rms_std": float(d[j])}, {"max_rms_std": thr},
                  "" if ok else f"near-duplicate of {nearest} (rms {d[j]:.4f} std)")
