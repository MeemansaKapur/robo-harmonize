"""Metadata vs. content rules (M): what the dataset card/metadata claims vs. what the data is."""

from __future__ import annotations

from typing import Any

import numpy as np

from rh.validators.base import DatasetView, EpisodeView, Result, rule


@rule("V-META-01", "meta", "ERROR", "episode",
      "Episode length claimed in metadata equals the rows present in the data.")
def claimed_length(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    claimed = ep.ctx.get("claimed_lengths", {}).get(str(ep.episode["source_episode_index"]))
    if claimed is None:
        return None
    ok = int(claimed) == ep.n
    return Result(ok, {"claimed": int(claimed), "counted": ep.n}, {"equal": True},
                  "" if ok else f"metadata says {claimed} frames, data has {ep.n}")


@rule("V-META-02", "meta", "WARN", "episode",
      "fps claimed in info.json matches the measured median frame rate.")
def claimed_fps(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    fps = ep.ctx.get("fps_claimed")
    dt = ep.dt_s
    if not fps or len(dt) < 2 or np.median(dt) <= 0:
        return None
    measured = 1.0 / float(np.median(dt))
    tol = float(cfg.get("tolerance_pct", 5.0))
    err = abs(measured - fps) / fps * 100
    return Result(err <= tol, {"claimed_fps": fps, "measured_fps": measured, "error_pct": err},
                  {"tolerance_pct": tol}, "" if err <= tol else f"claims {fps} fps, measured {measured:.3f}")


@rule("V-META-03", "meta", "WARN", "dataset",
      "info.json robot_type is present and maps to the registry embodiment.")
def robot_type(ds: DatasetView, cfg: dict[str, Any]) -> list[Result]:
    rt = ds.ctx.get("robot_type")
    known = ds.emb.source_robot_types
    missing = rt in (None, "", "unknown")
    ok = not missing and (not known or rt in known)
    msg = "" if ok else ("robot_type missing/'unknown'" if missing else f"robot_type {rt!r} not in {known}")
    return [Result(ok, {"robot_type": rt, "registry": ds.emb.id}, {"expected_any_of": known}, msg)]


@rule("V-META-04", "meta", "WARN", "episode",
      "Task text present. ERROR when the dataset is declared language-conditioned.")
def task_text(ep: EpisodeView, cfg: dict[str, Any]) -> Result:
    text = ep.episode.get("task_text")
    ok = isinstance(text, str) and bool(text.strip())
    required = ep.ctx.get("language") == "required"
    return Result(ok, {"task_text_present": ok, "language": ep.ctx.get("language")}, {"required": required},
                  "" if ok else "task text missing", severity="ERROR" if (required and not ok) else None)


@rule("V-META-05", "meta", "WARN", "episode", "Success label present (null = unknown, never assumed true).")
def success_present(ep: EpisodeView, cfg: dict[str, Any]) -> Result:
    s = ep.episode.get("success")
    ok = s is not None and not (isinstance(s, float) and np.isnan(s))
    return Result(ok, {"success": s, "source": ep.episode.get("success_source")}, {"non_null": True},
                  "" if ok else "no success label")


def _stack_stats(arr: np.ndarray) -> dict[str, np.ndarray]:
    return {"mean": arr.mean(0), "std": arr.std(0), "min": arr.min(0), "max": arr.max(0)}


@rule("V-META-06", "meta", "WARN", "dataset",
      "stats.json (mean/std/min/max) agrees with statistics recomputed from the data. "
      "On a subset only containment is checked: data must lie inside the claimed [min, max].")
def stats_drift(ds: DatasetView, cfg: dict[str, Any]) -> list[Result]:
    claims = ds.ctx.get("stats_claimed", {})
    tol = float(cfg.get("max_drift_std", 0.05))
    out = []
    for key, arr in (("observation.state", ds.source_state), ("action", ds.source_action)):
        if key not in claims or arr is None or len(arr) == 0:
            continue
        got = _stack_stats(arr.astype(np.float64))
        scale = np.maximum(got["std"], 1e-6)
        claimed = {k: np.asarray(v, dtype=np.float64).reshape(-1) for k, v in claims[key].items()}
        if ds.ctx.get("is_subset"):
            lo = claimed["min"] - tol * scale
            hi = claimed["max"] + tol * scale
            viol = np.flatnonzero((got["min"] < lo) | (got["max"] > hi))
            out.append(Result(len(viol) == 0, {"field": key, "mode": "subset_containment",
                                               "channels_outside": viol.tolist()},
                              {"max_drift_std": tol}, f"{key}: data outside claimed range" if len(viol) else ""))
            continue
        drift = {k: np.abs(claimed[k] - got[k]) / scale for k in ("mean", "std", "min", "max") if k in claimed}
        worst = max(float(v.max()) for v in drift.values())
        out.append(Result(worst <= tol, {"field": key, "mode": "full",
                                         "max_drift_std": worst,
                                         "per_stat": {k: float(v.max()) for k, v in drift.items()}},
                          {"max_drift_std": tol},
                          f"{key}: stats.json off by {worst:.3f} std" if worst > tol else ""))
    return out


@rule("V-META-07", "meta", "WARN", "episode",
      "Outcome signal exists but is unlabeled: no success flag, yet the final reward says the "
      "episode did not succeed (probable unmarked failure).")
def unmarked_failure(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    r = ep.episode.get("final_reward")
    if r is None or (isinstance(r, float) and np.isnan(r)) or ep.episode.get("success") is not None:
        return None
    ok = float(r) > float(cfg.get("failure_reward_at_most", 0.0))
    return Result(ok, {"final_reward": float(r), "success": None}, {"reward_gt": cfg.get("failure_reward_at_most", 0.0)},
                  "" if ok else "final reward 0 but no failure flag: probable unmarked failure")


@rule("V-META-08", "meta", "ERROR", "dataset",
      "info.json total_episodes / total_frames equal what is present (full datasets only).")
def totals(ds: DatasetView, cfg: dict[str, Any]) -> list[Result]:
    n_ep, n_fr = len(ds.episodes), sum(e.n for e in ds.episodes)
    claim_ep, claim_fr = ds.ctx.get("total_episodes_claimed"), ds.ctx.get("total_frames_claimed")
    if ds.ctx.get("is_subset"):
        return [Result(True, {"mode": "subset", "episodes": n_ep, "frames": n_fr},
                       {"claimed_episodes": claim_ep, "claimed_frames": claim_fr}, "subset: totals not comparable",
                       severity="INFO")]
    ok = claim_ep == n_ep and claim_fr == n_fr
    return [Result(ok, {"episodes": n_ep, "frames": n_fr}, {"claimed_episodes": claim_ep, "claimed_frames": claim_fr},
                   "" if ok else "info.json totals disagree with data")]


@rule("V-META-09", "meta", "WARN", "dataset",
      "A success flag that exists must carry information: not constant across the dataset.")
def degenerate_success(ds: DatasetView, cfg: dict[str, Any]) -> list[Result]:
    vals = [e.episode.get("success") for e in ds.episodes if e.episode.get("success") is not None]
    if not vals:
        return []
    n_true = int(sum(bool(v) for v in vals))
    ok = 0 < n_true < len(vals) or len(vals) < int(cfg.get("min_episodes", 20))
    return [Result(ok, {"n_labeled": len(vals), "n_true": n_true}, {"not_constant": True},
                   "" if ok else f"success flag is {bool(vals[0])} for all {len(vals)} episodes")]
