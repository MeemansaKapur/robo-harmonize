"""Units / physical plausibility rules (U). Limits come from the registry (datasheets)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rh.quat import angular_steps
from rh.registry import Group
from rh.validators.base import EpisodeView, Result, rule


def _vel_limit(g: Group, c: int) -> float | None:
    if not g.velocity_limit:
        return None
    return float(g.velocity_limit[c] if len(g.velocity_limit) > 1 else g.velocity_limit[0])


def _limit_violations(x: np.ndarray, groups: list[tuple[Group, slice]], labels: list[str],
                      margin_frac: float) -> tuple[np.ndarray, list[dict[str, Any]]]:
    bad = np.zeros(len(x), dtype=bool)
    worst: list[dict[str, Any]] = []
    for g, sl in groups:
        block = x[:, sl]
        if g.limits_lower is not None and g.limits_upper is not None:
            lo, hi = np.asarray(g.limits_lower), np.asarray(g.limits_upper)
            m = margin_frac * (hi - lo)
            over = (block < lo - m) | (block > hi + m)
            bad |= over.any(1)
            for c in np.flatnonzero(over.any(0)):
                col = block[:, c]
                v = float(col.max() if col.max() > hi[c] + m[c] else col.min())
                worst.append({"channel": labels[sl.start + c], "value": v,
                              "limits": [float(lo[c]), float(hi[c])], "n_frames": int(over[:, c].sum())})
        if g.kind == "position" and g.reach_m is not None and g.dims == 3:
            r = np.linalg.norm(block - np.asarray(g.reach_center or [0.0, 0.0, 0.0]), axis=1)
            over_r = r > g.reach_m * (1 + margin_frac)
            bad |= over_r
            if over_r.any():
                worst.append({"channel": f"|{g.name}|", "value": float(r.max()), "limits": [0.0, g.reach_m],
                              "n_frames": int(over_r.sum())})
    return bad, worst


@rule("V-UNIT-01", "units", "ERROR", "episode",
      "State and action stay inside datasheet joint limits / workspace reach (+ margin).")
def limits(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.state is None or ep.action is None:
        return None
    margin = float(cfg.get("margin_frac", 0.02))
    has = any(g.limits_lower is not None or g.reach_m is not None
              for g, _ in ep.emb.state_slices() + ep.emb.action_slices())
    if not has:
        return None
    bs, ws = _limit_violations(ep.state, ep.emb.state_slices(), ep.emb.state_labels(), margin)
    ba, wa = _limit_violations(ep.action, ep.emb.action_slices(), ep.emb.action_labels(), margin)
    bad = bs | ba
    n = int(bad.sum())
    return Result(n == 0, {"n_frames_violating": n, "fraction": n / max(ep.n, 1), "violations": ws + wa},
                  {"margin_frac": margin}, "" if n == 0 else f"{n} frames outside limits", np.flatnonzero(bad).tolist())


@rule("V-UNIT-02", "units", "WARN", "episode",
      "Degrees-vs-radians detector for angle channels. Signal A: max|theta| > 2*pi*1.1. "
      "Signal B: p95 implied speed (if radians) > k x datasheet velocity limit. "
      "Both signals -> ERROR, one -> WARN.")
def deg_vs_rad(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.state is None or ep.n < 3:
        return None
    k = float(cfg.get("speed_ratio", 3.0))
    range_lim = float(cfg.get("range_factor", 1.1)) * 2 * np.pi
    dt = np.median(ep.dt_s)
    if dt <= 0:
        return None
    labels = ep.emb.state_labels()
    applicable, flagged = False, []
    for g, sl in ep.emb.state_slices():
        if g.kind not in ("revolute", "orientation") or g.unit != "rad":
            continue
        applicable = True
        for c in range(g.dims):
            x = ep.state[:, sl.start + c]
            if not np.all(np.isfinite(x)):
                continue
            a = bool(np.abs(x).max() > range_lim)
            vl = _vel_limit(g, c)
            speed = np.abs(np.diff(x)) / dt
            if g.kind == "orientation":
                speed = speed[speed < np.pi / dt]  # ignore +-pi wrap jumps of Euler channels
            p95 = float(np.percentile(speed, 95)) if len(speed) else 0.0
            b = vl is not None and p95 > k * vl
            if a or b:
                flagged.append({"channel": labels[sl.start + c], "max_abs": float(np.abs(x).max()),
                                "p95_speed": p95, "vel_limit": vl, "range_signal": a, "speed_signal": b})
    if not applicable:
        return None
    both = any(f["range_signal"] and f["speed_signal"] for f in flagged)
    return Result(not flagged, {"flagged": flagged}, {"range_limit": range_lim, "speed_ratio": k},
                  "" if not flagged else f"angle channels look like degrees: {[f['channel'] for f in flagged]}",
                  severity="ERROR" if both else None)


@rule("V-UNIT-03", "units", "ERROR", "episode",
      "Finite-difference speed never exceeds k x the datasheet velocity limit (teleport / glitch). "
      "Orientation speed uses quaternion geodesic steps, so Euler wrap-around cannot trigger it.")
def velocity_glitch(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.state is None or ep.n < 2:
        return None
    k = float(cfg.get("k", 3.0))
    dt = ep.dt_s
    if np.any(dt <= 0):
        dt = np.where(dt <= 0, np.nan, dt)
    labels = ep.emb.state_labels()
    applicable, hits, bad = False, [], np.zeros(ep.n - 1, dtype=bool)
    for g, sl in ep.emb.state_slices():
        if not g.velocity_limit:
            continue
        applicable = True
        if g.kind == "position":
            v = np.linalg.norm(np.diff(ep.state[:, sl], axis=0), axis=1) / dt
            chans = [(f"|{g.name}|", v, _vel_limit(g, 0))]
        elif g.kind == "orientation":
            if ep.ee_quat is None:
                continue
            chans = [(f"|{g.name}|", angular_steps(ep.ee_quat) / dt, _vel_limit(g, 0))]
        else:
            chans = [(labels[sl.start + c], np.abs(np.diff(ep.state[:, sl.start + c])) / dt, _vel_limit(g, c))
                     for c in range(g.dims)]
        for name, v, vl in chans:
            assert vl is not None
            over = np.nan_to_num(v, nan=0.0) > k * vl
            if over.any():
                bad |= over
                hits.append({"channel": name, "max_speed": float(np.nanmax(v)), "limit": vl, "n": int(over.sum())})
    if not applicable:
        return None
    return Result(not hits, {"violations": hits}, {"k": k}, "" if not hits else f"speed glitch in {[h['channel'] for h in hits]}",
                  (np.flatnonzero(bad) + 1).tolist())


@rule("V-UNIT-04", "units", "WARN", "episode",
      "Canonical gripper values within [0, 1] (+tol) and the episode starts in the state the "
      "registry expects (gripper-flip detector).")
def gripper(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.state is None or ep.action is None:
        return None
    tol = float(cfg.get("range_tol", 0.05))
    out, applicable = [], False
    for where, x, slices in (("state", ep.state, ep.emb.state_slices()), ("action", ep.action, ep.emb.action_slices())):
        for g, sl in slices:
            if g.kind != "gripper":
                continue
            applicable = True
            v = x[:, sl]
            lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
            if lo < -tol or hi > 1 + tol:
                out.append({"group": f"{where}.{g.name}", "issue": "out_of_range", "min": lo, "max": hi})
            if where == "state" and g.expected_initial and ep.n >= 3:
                init = float(np.median(v[:3]))
                is_open = init > 0.5
                if is_open != (g.expected_initial == "open"):
                    out.append({"group": f"state.{g.name}", "issue": "initial_state", "initial": init,
                                "expected": g.expected_initial})
    if not applicable:
        return None
    return Result(not out, {"issues": out}, {"range": [0 - tol, 1 + tol]},
                  "" if not out else "; ".join(f"{o['group']}: {o['issue']}" for o in out))
