"""Time rules (T)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rh.validators.base import DatasetView, EpisodeView, Result, rule, runs_of_true


@rule("V-TIME-01", "time", "ERROR", "episode", "Timestamps strictly increasing within an episode.")
def monotonic(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.n < 2:
        return None
    bad = np.flatnonzero(np.diff(ep.t_ns) <= 0) + 1
    return Result(len(bad) == 0, {"n_nonincreasing": len(bad)}, {"max": 0},
                  "" if len(bad) == 0 else f"{len(bad)} non-increasing timestamps", bad.tolist())


@rule("V-TIME-02", "time", "ERROR", "episode", "No gap larger than gap_factor x median dt (dropped frames).")
def gaps(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    dt = ep.dt_s
    if len(dt) < 2:
        return None
    med = float(np.median(dt))
    if med <= 0:
        return None
    factor = float(cfg.get("gap_factor", 1.5))
    bad = np.flatnonzero(dt > factor * med) + 1
    return Result(len(bad) == 0, {"max_dt_over_median": float(dt.max() / med), "n_gaps": len(bad),
                                  "median_dt_s": med}, {"gap_factor": factor},
                  "" if len(bad) == 0 else f"{len(bad)} gaps, worst {dt.max() / med:.2f}x median dt", bad.tolist())


@rule("V-TIME-03", "time", "WARN", "episode", "Measured rate within registry expected_rate_hz +/- tolerance.")
def rate(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    dt = ep.dt_s
    if len(dt) < 2 or np.median(dt) <= 0:
        return None
    hz = 1.0 / float(np.median(dt))
    exp, tol = ep.emb.control.expected_rate_hz, ep.emb.control.rate_tolerance_pct
    err = abs(hz - exp) / exp * 100
    return Result(err <= tol, {"measured_hz": hz, "rate_error_pct": err}, {"expected_hz": exp, "tolerance_pct": tol},
                  "" if err <= tol else f"{hz:.3f} Hz vs expected {exp}")


@rule("V-TIME-04", "time", "WARN", "episode", "dt jitter (coefficient of variation) below threshold.")
def jitter(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    dt = ep.dt_s
    if len(dt) < 3 or dt.mean() <= 0:
        return None
    cv = float(dt.std() / dt.mean())
    mx = float(cfg.get("max_cv", 0.1))
    return Result(cv <= mx, {"dt_cv": cv}, {"max_cv": mx}, "" if cv <= mx else f"dt CV {cv:.3f}")


@rule("V-TIME-05", "time", "ERROR", "episode",
      "Each required camera exists, its frame count in the episode window equals the parquet "
      "rows (+/- tolerance) and the window length matches the episode duration.")
def video_alignment(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if not ep.videos:
        return None
    tol = int(cfg.get("frame_tolerance", 1))
    required = {c.key for c in ep.emb.cameras if c.required}
    fps = ep.ctx.get("fps_claimed") or ep.emb.control.expected_rate_hz
    problems, measured = [], {}
    probed_any = False
    for v in ep.videos:
        key = v["camera_key"]
        if not v.get("present", True):
            if key in required:
                problems.append(f"{key}: file missing")
            measured[key] = {"present": False}
            continue
        if not v.get("probed") or v.get("n_frames_container") is None or np.isnan(v["n_frames_container"]):
            continue
        probed_any = True
        n_vid = int(v["n_frames_container"])
        window = float(v["to_timestamp_s"]) - float(v["from_timestamp_s"])
        win_frames = window * fps
        measured[key] = {"n_video": n_vid, "n_rows": ep.n, "window_frames": round(win_frames, 3)}
        if abs(n_vid - ep.n) > tol:
            problems.append(f"{key}: {n_vid} video frames vs {ep.n} rows")
        if abs(win_frames - ep.n) > tol + 0.5:
            problems.append(f"{key}: window {window:.3f}s = {win_frames:.1f} frames vs {ep.n} rows")
    if not probed_any and not problems:
        return None
    return Result(not problems, measured, {"frame_tolerance": tol, "required": sorted(required)}, "; ".join(problems))


@rule("V-TIME-06", "time", "WARN", "episode",
      "No run of consecutive frames with identical state AND action (logging stall). "
      "Image identity is not checked (videos are not decoded).")
def duplicated_frames(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.state is None or ep.action is None or ep.n < 2:
        return None
    same = (np.diff(ep.state, axis=0) == 0).all(1) & (np.diff(ep.action, axis=0) == 0).all(1)
    run = runs_of_true(same) + 1 if same.any() else 1
    mx = int(cfg.get("max_identical_run", 3))
    return Result(run < mx, {"longest_identical_run": run, "n_identical_pairs": int(same.sum())},
                  {"max_identical_run": mx}, "" if run < mx else f"{run} identical consecutive frames",
                  (np.flatnonzero(same) + 1).tolist())


@rule("V-TIME-07", "time", "INFO", "dataset",
      "Timestamps look synthesised (dt == 1/fps to float precision in every episode): "
      "the source does not preserve real capture times, so jitter checks are vacuous.")
def synthetic_timestamps(ds: DatasetView, cfg: dict[str, Any]) -> list[Result]:
    fps = ds.ctx.get("fps_claimed")
    if not fps or not ds.episodes:
        return []
    rel = float(cfg.get("rel_tol", 1e-5))
    n_syn = 0
    for e in ds.episodes:
        dt = e.dt_s
        if len(dt) and np.all(np.abs(dt * fps - 1.0) < rel):
            n_syn += 1
    frac = n_syn / len(ds.episodes)
    return [Result(frac < 0.5, {"fraction_synthetic": frac, "n_episodes": len(ds.episodes)}, {"rel_tol": rel},
                   f"{frac:.0%} of episodes have perfectly regular dt (= 1/fps)" if frac >= 0.5 else "")]
