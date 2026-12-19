"""Every rule: passes on a synthetic, physically consistent episode and fails on its defect."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from inject.corruptions import BY_ID
from rh.adapters.base import build_frames, episode_row
from rh.config import DatasetConfig
from rh.registry import load_registry
from rh.validators import RuleConfig
from rh.validators.base import DatasetView, EpisodeView, run_dataset_rules, run_episode_rules
from rh.validators.views import episode_views

from .conftest import ROOT

REG = load_registry(ROOT / "registry" / "embodiments")
RULES = RuleConfig(ROOT / "rules")


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    return np.concatenate([x[k:], np.repeat(x[-1:], k, axis=0)])


def synthetic(emb_id: str, n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """(source_state, source_action, fps) consistent with the registry's declared relation."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    if emb_id == "pusht_planar":
        s = np.stack([250 + 120 * np.cos(2 * np.pi * t), 250 + 120 * np.sin(2 * np.pi * t)], 1)
        return s, _shift(s, 2), 10.0
    if emb_id == "aloha_vx300s_bimanual":
        phase = rng.uniform(0, 2 * np.pi, 14)
        amp = np.array([0.3, 0.4, 0.35, 0.5, 0.45, 0.6, 0.0] * 2)
        s = amp * np.sin(2 * np.pi * t[:, None] + phase) + np.array([0.1, -0.5, 0.8, -0.6, -0.4, 0.7, 0.5] * 2)
        s[:, [6, 13]] = 0.5 + 0.45 * np.sin(2 * np.pi * t[:, None] - np.pi / 2)  # grippers start closed
        return s, _shift(s, 3), 50.0
    if emb_id == "widowx_bridge":
        pos = np.stack([0.3 + 0.08 * np.sin(2 * np.pi * t), 0.05 * np.cos(2 * np.pi * t), 0.1 + 0.05 * np.sin(3 * t)], 1)
        eul = np.stack([0.6 + 0.3 * np.sin(2 * np.pi * t), 0.2 * np.cos(2 * np.pi * t), 0.4 * np.sin(3 * t)], 1)
        grip = np.where(t < 0.5, 1.0, 0.1)[:, None]
        s = np.concatenate([pos, eul, np.zeros((n, 1)), grip], 1)
        d = np.diff(s, axis=0, append=s[-1:])
        a = np.concatenate([d[:, :6], _shift(grip, 1)], 1)
        return s, a, 5.0
    if emb_id == "franka_droid":
        pos = np.stack([0.5 + 0.1 * np.sin(2 * np.pi * t), 0.1 * np.cos(2 * np.pi * t), 0.3 + 0.1 * np.sin(3 * t)], 1)
        eul = np.stack([np.pi - 0.2 + 0.1 * np.sin(2 * np.pi * t), 0.1 * np.sin(3 * t), 0.3 * np.sin(2 * t)], 1)
        grip_closed = np.where(t < 0.5, 0.0, 0.9)[:, None]  # source convention 1 = closed
        s = np.concatenate([pos, eul, grip_closed], 1)
        vel = np.diff(s[:, :6], axis=0, append=s[-1:, :6]) * 5.0
        a = np.concatenate([_shift(vel, 2) / 0.1, 1.0 - _shift(grip_closed, 3)], 1)  # action gripper 1 = open
        return s, a.clip(-1, 1), 15.0
    raise KeyError(emb_id)


def make_view(emb_id: str, *, task: str | None = "do the thing", success: bool | None = True,
              final_reward: float | None = None, language: str = "optional", n: int = 120) -> EpisodeView:
    emb = REG[emb_id]
    s, a, fps = synthetic(emb_id, n)
    frames = build_frames("x:0", pd.Series(list(s)), pd.Series(list(a)), np.arange(n), np.arange(n) / fps, emb)
    ds = DatasetConfig(dataset_id="x", repo_id="a/b", revision="0" * 40, adapter="lerobot_v3",
                       embodiment=emb_id, is_sim=True)
    eps = pd.DataFrame([episode_row(ds, emb, "test", "0", 0, frames, [task] if task else [], success, final_reward)])
    ctx = {"dataset_id": "x", "claimed_lengths": {"0": n}, "fps_claimed": fps, "language": language,
           "robot_type": "x", "stats_claimed": {}, "is_subset": False}
    return episode_views(eps, frames, pd.DataFrame(), ctx, emb)[0]


def failed(view: EpisodeView, only: set[str] | None = None) -> set[str]:
    return {v.rule_id for v in run_episode_rules(view, RULES, only) if not v.passed and v.severity != "INFO"}


EMBODIMENTS = ["pusht_planar", "aloha_vx300s_bimanual", "widowx_bridge", "franka_droid"]


@pytest.mark.parametrize("emb_id", EMBODIMENTS)
def test_clean_synthetic_episode_passes_every_rule(emb_id):
    v = make_view(emb_id)
    v.ctx["ref"]["median_length"] = v.n
    assert failed(v) == set()


CASES = [(c.id, e) for c in BY_ID.values() if c.expected for e in EMBODIMENTS]


@pytest.mark.parametrize("corr_id,emb_id", CASES)
def test_corruption_triggers_expected_rule(corr_id, emb_id):
    c = BY_ID[corr_id]
    v = make_view(emb_id)
    v.ctx["ref"]["median_length"] = v.n
    cv = c.apply(v, c.default, np.random.default_rng(1))
    if cv is None:
        pytest.skip(f"{corr_id} does not apply to {emb_id}")
    if corr_id == "ee_frame_rotation" and emb_id == "widowx_bridge":
        pytest.skip("synthetic WidowX tilt is small: frames not separable (documented limit)")
    assert c.expected & failed(cv), f"{corr_id} on {emb_id}: fired {failed(cv)}"


@pytest.mark.parametrize("emb_id", EMBODIMENTS)
def test_negative_controls_fire_nothing(emb_id):
    v = make_view(emb_id)
    v.ctx["ref"]["median_length"] = v.n
    for cid in ("identity", "benign_noise", "quat_sign_flip"):
        c = BY_ID[cid]
        cv = c.apply(v, c.default, np.random.default_rng(2))
        if cv is not None:
            assert failed(cv) == set(), cid


def test_meta_rules():
    v = make_view("franka_droid", task=None, success=None, final_reward=0.0, language="required")
    res = {x.rule_id: x for x in run_episode_rules(v, RULES)}
    assert not res["V-META-04"].passed and res["V-META-04"].severity == "ERROR"
    assert not res["V-META-05"].passed
    assert not res["V-META-07"].passed
    v2 = make_view("pusht_planar", task=None)
    assert {x.rule_id: x for x in run_episode_rules(v2, RULES)}["V-META-04"].severity == "WARN"
    v3 = make_view("pusht_planar")
    v3.ctx = dict(v3.ctx, claimed_lengths={"0": 999})
    assert "V-META-01" in failed(v3, {"V-META-01"})


def test_unit_limits_and_video_alignment():
    v = make_view("aloha_vx300s_bimanual")
    bad = copy.copy(v)
    bad.state = v.state.copy()
    bad.state[10, 1] = 3.0  # shoulder limit is 1.257 rad
    assert "V-UNIT-01" in failed(bad, {"V-UNIT-01"})
    vid = copy.copy(v)
    vid.videos = [{"camera_key": "observation.images.top", "present": True, "probed": True,
                   "n_frames_container": float(v.n - 5), "from_timestamp_s": 0.0, "to_timestamp_s": v.n / 50}]
    assert "V-TIME-05" in failed(vid, {"V-TIME-05"})
    vid.videos[0]["n_frames_container"] = float(v.n)
    assert failed(vid, {"V-TIME-05"}) == set()


def test_dataset_rules():
    views = [make_view("pusht_planar", success=False) for _ in range(25)]
    ctx = dict(views[0].ctx, robot_type="unknown", total_episodes_claimed=25, total_frames_claimed=25 * 120,
               stats_claimed={"observation.state": {"mean": [250.0, 250.0], "std": [40.0, 40.0],
                                                   "min": [130.0, 130.0], "max": [370.0, 370.0]}})
    src = np.concatenate([v.state for v in views])
    ds = DatasetView("x", REG["pusht_planar"], ctx, views, src, None)
    res = {(v.rule_id, v.passed) for v in run_dataset_rules(ds, RULES)}
    assert ("V-META-03", False) in res  # robot_type unknown
    assert ("V-META-09", False) in res  # success constant false
    assert ("V-META-08", True) in res
    assert ("V-META-06", False) in res  # claimed stats do not match the circle
