"""Frame / action-semantics rules (F): the strongest checks, because they use robotics
(what an action MEANS for the next state) rather than statistics of one channel.

The registry declares, per (action channel, state channel) pair, whether the action is an
absolute target for the state or a delta of it, and the lookahead k. The rules test that
declaration against the trajectory.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rh.quat import wrap_to_pi
from rh.registry import Group, Pair
from rh.validators.base import EpisodeView, Result, rule, safe_corr

MIN_FRAMES = 10


def _series(ep: EpisodeView, p: Pair, k: int) -> tuple[np.ndarray, np.ndarray]:
    """x_t = action[t], y_t = what the action should predict, aligned with lookahead k.

    absolute: y_t = s[t+k]                delta: y_t = s[t+k] - s[t+k-1]
    """
    assert ep.state is not None and ep.action is not None
    a, s, n = ep.action[:, p.action], ep.state[:, p.state], ep.n
    if p.kind == "absolute":
        return a[: max(n - k, 0)], s[k:]
    d = np.diff(s)
    if p.kind == "delta_wrapped":
        d = wrap_to_pi(d)
    start = max(0, 1 - k)  # need t + k - 1 >= 0
    t = np.arange(start, n - k)
    return a[t], d[t + k - 1]


def _state_group(ep: EpisodeView, idx: int) -> Group:
    for g, sl in ep.emb.state_slices():
        if sl.start <= idx < sl.stop:
            return g
    raise IndexError(idx)


def _gripper_pair(ep: EpisodeView, p: Pair) -> bool:
    return _state_group(ep, p.state).kind == "gripper"


def _moves(ep: EpisodeView, p: Pair, min_motion: dict[str, float]) -> bool:
    """A pair is evaluable only if its state channel moves a physically meaningful amount
    during the episode (e.g. 0.1 rad, 2 cm, 10 px). Correlations on a near-static channel
    are dominated by tracking noise and say nothing about sign or axis."""
    assert ep.state is not None
    g = _state_group(ep, p.state)
    s = ep.state[:, p.state]
    thr = float(min_motion.get(g.unit, 0.0))
    return bool(np.ptp(s) >= thr) if np.isfinite(s).all() else False


def _pair_corrs(ep: EpisodeView, k: int, min_std: float, min_motion: dict[str, float]) -> dict[int, float | None]:
    out: dict[int, float | None] = {}
    for i, p in enumerate(ep.emb.action.action_state_relation.pairs):
        x, y = _series(ep, p, k)
        ok = len(x) >= MIN_FRAMES and _moves(ep, p, min_motion)
        out[i] = safe_corr(x, y, min_std) if ok else None
    return out


def _usable(ep: EpisodeView) -> bool:
    return (ep.state is not None and ep.action is not None and ep.n >= MIN_FRAMES + 2
            and np.isfinite(ep.state).all() and np.isfinite(ep.action).all())


@rule("V-FRAME-01", "frames", "ERROR", "episode",
      "Action-state consistency at the declared lookahead: every evaluable (action, state) pair "
      "must correlate positively (negative => sign flip) and no action channel may explain "
      "another pair's state better than its own (=> axis permutation). Weak but positive "
      "correlation is WARN. A pair is evaluable when its state channel moves at least "
      "min_motion (by unit). Absolute (non-gripper) pairs must also TRACK: mean |a_t - s_t+k| "
      "/ range(s) <= max_nmae, since an absolute target equals the future state up to tracking "
      "error (catches swapped axes that happen to co-move). Gripper pairs get the sign test "
      "only: contact saturation makes their linear correlation weak by design.", version=2)
def action_state_consistency(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if not _usable(ep):
        return None
    rel = ep.emb.action.action_state_relation
    k = rel.lookahead_steps
    min_std = float(cfg.get("min_std", 1e-6))
    err_below = float(cfg.get("min_corr_error", 0.0))
    warn_below = float(cfg.get("min_corr_warn", 0.5))
    margin = float(cfg.get("permutation_margin", 0.2))
    max_nmae = float(cfg.get("max_nmae", 0.25))
    perm_min = float(cfg.get("permutation_min_corr", 0.5))
    a_labels, s_labels = ep.emb.action_labels(), ep.emb.state_labels()
    min_motion = dict(cfg.get("min_motion", {}))
    corrs = _pair_corrs(ep, k, min_std, min_motion)
    per_pair, low, neg, perm, track = {}, [], [], [], []
    series = {i: _series(ep, p, k) for i, p in enumerate(rel.pairs)}
    for i, p in enumerate(rel.pairs):
        c = corrs[i]
        name = f"{a_labels[p.action]}->{s_labels[p.state]}"
        per_pair[name] = c
        if c is None:
            continue
        if c < err_below:
            neg.append(name)
        elif c < warn_below and not _gripper_pair(ep, p):
            low.append(name)
        if _gripper_pair(ep, p):
            continue
        x = series[i][0]
        if p.kind == "absolute":
            y = series[i][1]
            nmae = float(np.mean(np.abs(x - y)) / max(np.ptp(ep.state[:, p.state]), 1e-12))
            if nmae > max_nmae:
                track.append({"pair": name, "nmae": nmae})
        for j, q in enumerate(rel.pairs):
            if j == i or q.kind != p.kind or _gripper_pair(ep, q) or corrs[j] is None:
                continue
            y = series[j][1]
            n = min(len(x), len(y))
            cq = safe_corr(x[:n], y[:n], min_std)
            if cq is not None and cq > perm_min and cq > c + margin:
                perm.append({"action": a_labels[p.action], "own": s_labels[p.state], "better": s_labels[q.state],
                             "own_corr": c, "better_corr": cq})
    evaluable = [c for c in corrs.values() if c is not None]
    nongrip = [corrs[i] for i, p in enumerate(rel.pairs) if corrs[i] is not None and not _gripper_pair(ep, p)]
    r2 = float(np.mean([max(c, 0.0) ** 2 for c in nongrip])) if nongrip else None
    measured = {"k": k, "per_pair_corr": per_pair, "n_evaluable": len(evaluable), "r2": r2,
                "negative": neg, "weak": low, "permutations": perm, "not_tracking": track}
    thr = {"min_corr_error": err_below, "min_corr_warn": warn_below, "permutation_margin": margin,
           "max_nmae": max_nmae}
    if not evaluable:
        return Result(True, measured, thr, "no pair moved enough to evaluate")
    if neg or perm or track:
        msg = (f"sign flip in {neg}" if neg else f"axis permutation {perm[0]}" if perm
               else f"absolute targets do not track state: {track[0]}")
        return Result(False, measured, thr, msg)
    if low:
        return Result(False, measured, thr, f"weak action-state relation for {low}", severity="WARN")
    return Result(True, measured, thr)


@rule("V-FRAME-03", "frames", "WARN", "episode",
      "Best lookahead k* in [0, k_max] (min normalised residual for absolute targets, max "
      "correlation for deltas) is within tolerance of the declared lookahead. A mismatch means "
      "latency or an off-by-one alignment between action and observation.")
def lookahead(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if not _usable(ep):
        return None
    rel = ep.emb.action.action_state_relation
    kmax = int(cfg.get("k_max", 10))
    min_std = float(cfg.get("min_std", 1e-6))
    min_motion = dict(cfg.get("min_motion", {}))
    pairs = [p for p in rel.pairs if not _gripper_pair(ep, p) and _moves(ep, p, min_motion)]
    if not pairs or ep.n < kmax + MIN_FRAMES:
        return None
    absolute = rel.kind == "absolute_target"
    curve = []
    for k in range(kmax + 1):
        vals = []
        for p in pairs:
            x, y = _series(ep, p, k)
            if len(x) < MIN_FRAMES or np.std(y) <= min_std or np.std(x) <= min_std:
                continue
            if absolute:
                vals.append(float(np.mean(np.abs(x - y)) / np.std(y)))
            else:
                c = safe_corr(x, y, min_std)
                if c is not None:
                    vals.append(c)
        curve.append(float(np.mean(vals)) if vals else np.nan)
    arr = np.asarray(curve)
    if np.all(np.isnan(arr)):
        return None
    k_best = int(np.nanargmin(arr) if absolute else np.nanargmax(arr))
    tol = rel.lookahead_tolerance
    ok = abs(k_best - rel.lookahead_steps) <= tol
    return Result(ok, {"k_best": k_best, "k_declared": rel.lookahead_steps,
                       "objective": "normalized_mae" if absolute else "corr",
                       "curve": [None if np.isnan(v) else round(v, 4) for v in curve]},
                  {"tolerance": tol, "k_max": kmax},
                  "" if ok else f"best lookahead {k_best} vs declared {rel.lookahead_steps}")


@rule("V-FRAME-04", "frames", "ERROR", "episode",
      "Reference frame of EE delta/velocity actions: compare the translational action against "
      "the measured EE displacement expressed in the base frame and in the EE frame. Flag when "
      "the frame the registry does NOT declare fits better: higher correlation by min_margin "
      "AND at least `ratio` x less unexplained variance (1 - r^2). ERROR when the declared "
      "frame does not fit at all, WARN otherwise. Inconclusive when the EE stays close to the "
      "base orientation (the two frames then coincide).", version=2)
def reference_frame(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    fr = ep.emb.frames
    if (fr.action_reference is None or not fr.action_position_channels or not fr.state_position_channels
            or ep.ee_quat is None or not _usable(ep)):
        return None
    assert ep.state is not None and ep.action is not None
    k = ep.emb.action.action_state_relation.lookahead_steps
    min_std = float(cfg.get("min_std", 1e-6))
    margin = float(cfg.get("min_margin", 0.02))
    ratio = float(cfg.get("ratio", 2.0))
    p = ep.state[:, fr.state_position_channels]
    d = np.diff(p, axis=0)  # d[i] = p[i+1] - p[i]
    t = np.arange(max(0, 1 - k), ep.n - k)
    dp_base = d[t + k - 1]
    q = ep.ee_quat[t + k - 1]
    if not np.isfinite(q).all():
        return None
    dp_ee = Rotation.from_quat(q).inv().apply(dp_base)
    a = ep.action[t][:, fr.action_position_channels]

    def fit(y: np.ndarray) -> float | None:
        cs = [safe_corr(a[:, i], y[:, i], min_std) for i in range(a.shape[1])]
        cs = [c for c in cs if c is not None]
        return float(np.mean(cs)) if cs else None

    cb, ce = fit(dp_base), fit(dp_ee)
    if cb is None or ce is None:
        return None
    declared, other = (cb, ce) if fr.action_reference == "base" else (ce, cb)
    other_name = "ee" if fr.action_reference == "base" else "base"
    measured = {"corr_base": cb, "corr_ee": ce, "declared": fr.action_reference}
    thr = {"min_margin": margin, "ratio": ratio}

    def unexplained(c: float) -> float:
        return 1.0 - max(c, 0.0) ** 2

    if other > declared + margin and unexplained(declared) > ratio * unexplained(other) + 1e-6:
        sev = "ERROR" if declared < float(cfg.get("declared_fails_below", 0.3)) else "WARN"
        return Result(False, measured, thr, f"actions fit the {other_name} frame better than declared "
                      f"{fr.action_reference} ({other:.2f} vs {declared:.2f})", severity=sev)  # type: ignore[arg-type]
    return Result(True, measured, thr)
