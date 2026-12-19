"""Rotation rules (R)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rh.quat import angular_steps, euler_seq, geodesic, make_continuous
from rh.validators.base import EpisodeView, Result, rule


@rule("V-ROT-01", "rotations", "ERROR", "episode", "Quaternion norm deviates from 1 by at most tol.")
def quat_norm(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.ee_quat is None:
        return None
    tol = float(cfg.get("tol", 1e-3))
    dev = np.abs(np.linalg.norm(ep.ee_quat, axis=1) - 1.0)
    bad = np.flatnonzero(~(dev <= tol))
    return Result(len(bad) == 0, {"max_norm_dev": float(np.nanmax(dev)) if len(dev) else 0.0}, {"tol": tol},
                  "" if len(bad) == 0 else f"{len(bad)} non-unit quaternions", bad.tolist())


def _euler_group(ep: EpisodeView) -> tuple[slice, str] | None:
    for g, sl in ep.emb.state_slices():
        if g.kind == "orientation" and g.rotation_repr and g.rotation_repr.startswith("euler"):
            return sl, g.rotation_repr
    return None


@rule("V-ROT-02", "rotations", "WARN", "episode",
      "Quaternion component order (xyzw vs wxyz). When an independent Euler orientation exists, "
      "the stored quaternion must match it under the declared order; if the swapped order fits "
      "better, flag. Heuristic -> WARN only.")
def quat_order(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    from scipy.spatial.transform import Rotation

    eg = _euler_group(ep)
    if ep.ee_quat is None or ep.state is None or eg is None:
        return None
    sl, repr_ = eg
    e = ep.state[:, sl]
    ok_rows = np.isfinite(e).all(1) & np.isfinite(ep.ee_quat).all(1)
    if ok_rows.sum() < 3:
        return None
    ref = Rotation.from_euler(euler_seq(repr_), e[ok_rows]).as_quat()
    q = ep.ee_quat[ok_rows]
    err_decl = float(np.median(geodesic(q, ref)))
    err_alt = float(np.median(geodesic(q[:, [1, 2, 3, 0]], ref)))  # stored was actually wxyz
    tol = float(cfg.get("tol_rad", 0.05))
    swapped = err_decl > tol and err_alt < err_decl
    ok = err_decl <= tol
    msg = "" if ok else ("quaternion looks wxyz, registry says xyzw" if swapped else "quaternion disagrees with Euler")
    return Result(ok, {"median_err_declared_rad": err_decl, "median_err_swapped_rad": err_alt}, {"tol_rad": tol}, msg)


@rule("V-ROT-03", "rotations", "WARN", "episode",
      "No orientation discontinuity: geodesic step between consecutive quaternions (after sign "
      "continuity) stays below max_step_rad. Sign flips q -> -q must NOT trigger this.")
def quat_discontinuity(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.ee_quat is None or ep.n < 2:
        return None
    steps = angular_steps(make_continuous(ep.ee_quat))
    mx = float(cfg.get("max_step_rad", 0.5))
    bad = np.flatnonzero(steps > mx) + 1
    return Result(len(bad) == 0, {"max_step_rad": float(np.nanmax(steps)) if len(steps) else 0.0,
                                  "n_jumps": len(bad)}, {"max_step_rad": mx},
                  "" if len(bad) == 0 else f"{len(bad)} orientation jumps", bad.tolist())


@rule("V-ROT-04", "rotations", "WARN", "episode",
      "Raw Euler channels wrap across +-pi (state) or delta-Euler actions exceed pi in magnitude "
      "(action computed as a raw Euler difference across the wrap). Consumers that difference "
      "raw Euler values get 2*pi spikes.")
def euler_wrap(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.state is None or ep.action is None:
        return None
    labels_s, labels_a = ep.emb.state_labels(), ep.emb.action_labels()
    found, applicable, frames = [], False, set()
    for g, sl in ep.emb.state_slices():
        if g.kind == "orientation" and g.rotation_repr and g.rotation_repr.startswith("euler"):
            applicable = True
            d = np.abs(np.diff(ep.state[:, sl], axis=0))
            for c in range(g.dims):
                idx = np.flatnonzero(d[:, c] > np.pi)
                if len(idx):
                    found.append({"channel": f"state.{labels_s[sl.start + c]}", "n_wraps": len(idx)})
                    frames.update((idx + 1).tolist())
    if ep.emb.action.is_delta:
        for g, sl in ep.emb.action_slices():
            if g.kind == "orientation":
                applicable = True
                a = np.abs(ep.action[:, sl])
                for c in range(g.dims):
                    idx = np.flatnonzero(a[:, c] > np.pi)
                    if len(idx):
                        found.append({"channel": f"action.{labels_a[sl.start + c]}", "n_frames": len(idx),
                                      "max_abs_rad": float(a[:, c].max())})
                        frames.update(idx.tolist())
    if not applicable:
        return None
    return Result(not found, {"wraps": found}, {"max_abs_step_rad": float(np.pi)},
                  "" if not found else f"Euler wrap-around in {[f['channel'] for f in found]}", sorted(frames))
