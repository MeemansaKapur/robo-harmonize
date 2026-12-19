"""Seeded corruptions applied to clean canonical episodes.

Kept separate from the validators (import-linter forbids rh.validators from importing this
package) so the harness cannot quietly encode what a rule looks for. Each corruption names
the rule(s) that SHOULD catch it; the evaluation measures whether they do, and which other
rules fire (the confusion matrix).

A corruption simulates a defect in the SOURCE: where the adapter derives canonical columns
from corrupted values (e.g. ee_quat from Euler state), they are re-derived here the same way.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rh.quat import to_quat_xyzw
from rh.validators.base import EpisodeView

Apply = Callable[[EpisodeView, Any, np.random.Generator], EpisodeView | None]


@dataclass(frozen=True)
class Corruption:
    id: str
    expected: frozenset[str]
    severities: tuple[Any, ...]
    default: Any
    apply: Apply
    note: str = ""
    negative_control: bool = False


def _copy(ep: EpisodeView) -> EpisodeView:
    c = copy.copy(ep)
    for f in ("frame_index", "t_ns", "state", "action", "ee_pos", "ee_quat", "gripper"):
        v = getattr(ep, f)
        setattr(c, f, None if v is None else np.array(v, copy=True))
    c.episode = dict(ep.episode)
    c.videos = [dict(v) for v in ep.videos]
    return c


def _rederive(ep: EpisodeView) -> None:
    """Recompute ee_quat / gripper from state, as the adapter would."""
    assert ep.state is not None
    for g, sl in ep.emb.state_slices():
        if g.kind == "orientation" and g.rotation_repr:
            ep.ee_quat = to_quat_xyzw(ep.state[:, sl], g.rotation_repr)
            break
    grips = [sl for g, sl in ep.emb.state_slices() if g.kind == "gripper"]
    if grips:
        ep.gripper = np.concatenate([ep.state[:, sl] for sl in grips], axis=1)


def _channels(ep: EpisodeView, kinds: tuple[str, ...]) -> list[int]:
    return [sl.start + i for g, sl in ep.emb.state_slices() if g.kind in kinds for i in range(g.dims)]


def _moving_pairs(ep: EpisodeView, min_motion: dict[str, float]) -> list[int]:
    """Indices of non-gripper action/state pairs whose state channel moves enough to evaluate."""
    assert ep.state is not None
    out = []
    units = {sl.start + i: (g.kind, g.unit) for g, sl in ep.emb.state_slices() for i in range(g.dims)}
    for i, p in enumerate(ep.emb.action.action_state_relation.pairs):
        kind, unit = units[p.state]
        if kind != "gripper" and np.ptp(ep.state[:, p.state]) >= min_motion.get(unit, 0.0):
            out.append(i)
    return out


MIN_MOTION = {"rad": 0.1, "m": 0.02, "px": 10.0, "normalized": 0.1}


def _keep_rows(ep: EpisodeView, keep: np.ndarray, renumber: bool = True) -> EpisodeView:
    c = _copy(ep)
    for f in ("frame_index", "t_ns", "state", "action", "ee_pos", "ee_quat", "gripper"):
        v = getattr(c, f)
        if v is not None:
            setattr(c, f, v[keep])
    if renumber:
        c.frame_index = np.arange(len(c.frame_index))
    if len(c.t_ns):
        c.t_ns = c.t_ns - c.t_ns[0]
    return c


# -- negative controls --------------------------------------------------------------------
def identity(ep: EpisodeView, sev: Any, rng: np.random.Generator) -> EpisodeView:
    return _copy(ep)


def benign_noise(ep: EpisodeView, sev: float, rng: np.random.Generator) -> EpisodeView | None:
    """Gaussian noise at `sev` x the typical per-step change of each channel."""
    c = _copy(ep)
    assert c.state is not None and c.action is not None
    for arr in (c.state, c.action):
        step = np.std(np.diff(arr, axis=0), axis=0)
        arr += rng.normal(0.0, 1.0, arr.shape) * sev * step
    _rederive(c)
    return c


def quat_sign_flip(ep: EpisodeView, rate: float, rng: np.random.Generator) -> EpisodeView | None:
    if ep.ee_quat is None:
        return None
    c = _copy(ep)
    assert c.ee_quat is not None
    m = rng.random(len(c.ee_quat)) < rate
    c.ee_quat[m] *= -1.0
    return c


# -- units ---------------------------------------------------------------------------------
def rad_to_deg(ep: EpisodeView, n: str, rng: np.random.Generator) -> EpisodeView | None:
    chans = _channels(ep, ("revolute", "orientation"))
    if not chans:
        return None
    c = _copy(ep)
    assert c.state is not None
    pick = chans if n == "all" else [int(rng.choice(chans))]
    c.state[:, pick] *= 180.0 / np.pi
    _rederive(c)
    return c


def teleport(ep: EpisodeView, mult: float, rng: np.random.Generator) -> EpisodeView | None:
    """One-frame spike sized as `mult` x the V-UNIT-03 trigger (k=3 x velocity limit x dt)."""
    groups = [(g, sl) for g, sl in ep.emb.state_slices() if g.velocity_limit and g.kind in ("revolute", "position")]
    if not groups or ep.n < 5:
        return None
    g, sl = groups[int(rng.integers(len(groups)))]
    c = _copy(ep)
    assert c.state is not None and g.velocity_limit is not None
    dt = float(np.median(np.diff(c.t_ns))) / 1e9
    t = int(rng.integers(2, ep.n - 2))
    ch = sl.start + int(rng.integers(g.dims))
    c.state[t, ch] += mult * 3.0 * float(g.velocity_limit[0]) * dt
    _rederive(c)
    return c


def gripper_inverted(ep: EpisodeView, sev: Any, rng: np.random.Generator) -> EpisodeView | None:
    chans = _channels(ep, ("gripper",))
    if not chans:
        return None
    c = _copy(ep)
    assert c.state is not None
    c.state[:, chans] = 1.0 - c.state[:, chans]
    _rederive(c)
    return c


# -- rotations -----------------------------------------------------------------------------
def quat_order_swap(ep: EpisodeView, sev: Any, rng: np.random.Generator) -> EpisodeView | None:
    if ep.ee_quat is None:
        return None
    c = _copy(ep)
    assert c.ee_quat is not None
    c.ee_quat = c.ee_quat[:, [3, 0, 1, 2]]  # stored as wxyz, read as xyzw
    return c


def quat_glitch(ep: EpisodeView, n: int, rng: np.random.Generator) -> EpisodeView | None:
    if ep.ee_quat is None or ep.n < 5:
        return None
    c = _copy(ep)
    assert c.ee_quat is not None
    for t in rng.choice(np.arange(1, ep.n - 1), size=min(n, ep.n - 2), replace=False):
        c.ee_quat[t] = Rotation.random(random_state=int(rng.integers(1 << 31))).as_quat()
    return c


def quat_denorm(ep: EpisodeView, eps: float, rng: np.random.Generator) -> EpisodeView | None:
    if ep.ee_quat is None:
        return None
    c = _copy(ep)
    assert c.ee_quat is not None
    t0 = int(rng.integers(0, max(ep.n - 5, 1)))
    c.ee_quat[t0 : t0 + 5] *= 1.0 + eps
    return c


# -- time ----------------------------------------------------------------------------------
def timestamp_swap(ep: EpisodeView, n: int, rng: np.random.Generator) -> EpisodeView | None:
    if ep.n < 4:
        return None
    c = _copy(ep)
    for t in rng.choice(np.arange(1, ep.n - 1), size=min(n, ep.n - 2), replace=False):
        c.t_ns[[t, t + 1]] = c.t_ns[[t + 1, t]]
    return c


def drop_frames(ep: EpisodeView, burst: int, rng: np.random.Generator) -> EpisodeView | None:
    if ep.n < burst + 6:
        return None
    t = int(rng.integers(2, ep.n - burst - 2))
    keep = np.ones(ep.n, dtype=bool)
    keep[t : t + burst] = False
    c = _keep_rows(ep, keep)  # logger renumbers frames; the timestamps keep the hole
    return c


def wrong_fps(ep: EpisodeView, factor: float, rng: np.random.Generator) -> EpisodeView | None:
    c = _copy(ep)
    c.t_ns = np.round(c.t_ns.astype(np.float64) * factor).astype(np.int64)
    return c


def logging_stall(ep: EpisodeView, run: int, rng: np.random.Generator) -> EpisodeView | None:
    if ep.n < run + 4:
        return None
    c = _copy(ep)
    assert c.state is not None and c.action is not None
    t = int(rng.integers(1, ep.n - run - 1))
    c.state[t + 1 : t + run] = c.state[t]
    c.action[t + 1 : t + run] = c.action[t]
    _rederive(c)
    return c


# -- frames / action semantics --------------------------------------------------------------
def action_sign_flip(ep: EpisodeView, sev: Any, rng: np.random.Generator) -> EpisodeView | None:
    pairs = _moving_pairs(ep, MIN_MOTION)
    if not pairs:
        return None
    p = ep.emb.action.action_state_relation.pairs[int(rng.choice(pairs))]
    c = _copy(ep)
    assert c.action is not None
    c.action[:, p.action] *= -1.0
    return c


def action_axis_swap(ep: EpisodeView, sev: Any, rng: np.random.Generator) -> EpisodeView | None:
    rel = ep.emb.action.action_state_relation.pairs
    pairs = _moving_pairs(ep, MIN_MOTION)
    same = [(i, j) for i in pairs for j in pairs if i < j and rel[i].kind == rel[j].kind]
    if not same:
        return None
    i, j = same[int(rng.integers(len(same)))]
    c = _copy(ep)
    assert c.action is not None
    a, b = rel[i].action, rel[j].action
    c.action[:, [a, b]] = c.action[:, [b, a]]
    return c


def ee_frame_rotation(ep: EpisodeView, sev: Any, rng: np.random.Generator) -> EpisodeView | None:
    fr = ep.emb.frames
    if fr.action_reference != "base" or not fr.action_position_channels or ep.ee_quat is None:
        return None
    c = _copy(ep)
    assert c.action is not None and c.ee_quat is not None
    pos = fr.action_position_channels
    c.action[:, pos] = Rotation.from_quat(c.ee_quat).inv().apply(c.action[:, pos])
    return c


def action_shift(ep: EpisodeView, k: int, rng: np.random.Generator) -> EpisodeView | None:
    if ep.n < k + 20:
        return None
    c = _copy(ep)
    assert c.action is not None
    c.action = np.concatenate([c.action[k:], np.repeat(c.action[-1:], k, axis=0)])
    return c


# -- schema / distribution ------------------------------------------------------------------
def nan_burst(ep: EpisodeView, length: int, rng: np.random.Generator) -> EpisodeView | None:
    c = _copy(ep)
    assert c.state is not None
    t = int(rng.integers(0, max(ep.n - length, 1)))
    c.state[t : t + length, int(rng.integers(c.state.shape[1]))] = np.nan
    return c


def freeze_channel(ep: EpisodeView, frac: float, rng: np.random.Generator) -> EpisodeView | None:
    assert ep.state is not None
    exempt = set(_channels(ep, ("gripper",)))
    chans = [i for i in range(ep.state.shape[1]) if i not in exempt and np.ptp(ep.state[:, i]) > 0]
    if not chans:
        return None
    c = _copy(ep)
    assert c.state is not None
    ch = int(rng.choice(chans))
    L = max(2, int(round(frac * ep.n)))
    t = int(rng.integers(0, max(ep.n - L, 1)))
    c.state[t : t + L, ch] = c.state[t, ch]
    _rederive(c)
    return c


def truncate(ep: EpisodeView, frac: float, rng: np.random.Generator) -> EpisodeView | None:
    n = max(2, int(round(frac * ep.n)))
    keep = np.zeros(ep.n, dtype=bool)
    keep[:n] = True
    return _keep_rows(ep, keep)


CORRUPTIONS: list[Corruption] = [
    Corruption("identity", frozenset(), (None,), None, identity, "unchanged copy", True),
    Corruption("benign_noise", frozenset(), (0.01, 0.05), 0.01, benign_noise,
               "Gaussian noise at 1% / 5% of the typical per-step change", True),
    Corruption("quat_sign_flip", frozenset(), (0.2, 0.5), 0.2, quat_sign_flip,
               "q -> -q on random frames: the same rotation, must not fire", True),
    Corruption("rad_to_deg", frozenset({"V-UNIT-02"}), ("one", "all"), "all", rad_to_deg,
               "angle channels stored in degrees while the registry says radians"),
    Corruption("teleport", frozenset({"V-UNIT-03"}), (0.5, 1.5, 3.0), 1.5, teleport,
               "one-frame spike; severity = multiple of the rule's own trigger (calibration check)"),
    Corruption("gripper_inverted", frozenset({"V-UNIT-04", "V-FRAME-01"}), (None,), None, gripper_inverted,
               "state gripper convention flipped (1=open <-> 1=closed)"),
    Corruption("quat_order_swap", frozenset({"V-ROT-02"}), (None,), None, quat_order_swap, "xyzw stored as wxyz"),
    Corruption("quat_glitch", frozenset({"V-ROT-03"}), (1, 3), 1, quat_glitch, "random rotation on n frames"),
    Corruption("quat_denorm", frozenset({"V-ROT-01"}), (1e-4, 2e-3, 1e-2), 2e-3, quat_denorm,
               "5 quaternions scaled by (1 + eps)"),
    Corruption("timestamp_swap", frozenset({"V-TIME-01"}), (1, 3), 1, timestamp_swap, "adjacent timestamps swapped"),
    Corruption("drop_frames", frozenset({"V-TIME-02"}), (1, 2, 5), 1, drop_frames,
               "burst of dropped frames, frame_index renumbered by the logger"),
    Corruption("wrong_fps", frozenset({"V-TIME-03", "V-META-02"}), (0.97, 1.1, 1.5, 2.0), 1.5, wrong_fps,
               "timestamps scaled (data resampled / mislabelled rate)"),
    Corruption("logging_stall", frozenset({"V-TIME-06"}), (2, 3, 6), 6, logging_stall,
               "state+action repeated for `run` frames"),
    Corruption("action_sign_flip", frozenset({"V-FRAME-01"}), (None,), None, action_sign_flip,
               "one moving action axis negated"),
    Corruption("action_axis_swap", frozenset({"V-FRAME-01"}), (None,), None, action_axis_swap,
               "two moving action axes of the same kind swapped"),
    Corruption("ee_frame_rotation", frozenset({"V-FRAME-04"}), (None,), None, ee_frame_rotation,
               "translational EE action rotated from base frame into EE frame"),
    Corruption("action_shift", frozenset({"V-FRAME-03"}), (1, 2, 3, 5), 3, action_shift,
               "actions advanced by k frames (a'_t = a_{t+k})"),
    Corruption("nan_burst", frozenset({"V-SCHEMA-02"}), (1, 5), 1, nan_burst, "NaN in one state channel"),
    Corruption("freeze_channel", frozenset({"V-SCHEMA-04"}), (0.1, 0.25, 0.5), 0.5, freeze_channel,
               "one moving state channel held constant for a fraction of the episode"),
    Corruption("truncate", frozenset({"V-DIST-01"}), (0.5, 0.3, 0.15, 0.1), 0.1, truncate,
               "keep only the first fraction of the episode"),
]
BY_ID = {c.id: c for c in CORRUPTIONS}
