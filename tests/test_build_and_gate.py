"""Adapter golden files, offline integration build, reproducibility and release-gate tamper tests."""

from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

from rh.config import load_build_config, load_lock
from rh.fetch import source_root
from rh.gate import run_gate
from rh.hashing import sha256_json
from rh.pipeline import build
from rh.registry import load_registry

from .conftest import ROOT, write_config

GOLDEN = ROOT / "tests" / "fixtures" / "golden" / "adapters.json"


def _clean(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else x


def _digest(adapted) -> dict:
    fr = adapted.frames
    out = {"episodes": [], "frames_sha256": sha256_json(
        [[round(float(x), 5) for x in np.concatenate([s, a])] for s, a in zip(fr.state, fr.action, strict=True)])}
    for ep in adapted.episodes.to_dict("records"):
        g = fr[fr.episode_uid == ep["episode_uid"]]
        out["episodes"].append({
            "uid": ep["episode_uid"], "n_frames": int(ep["n_frames"]), "task": _clean(ep["task_text"]),
            "success": _clean(ep["success"]), "final_reward": _clean(ep["final_reward"]),
            "state0": [round(float(x), 5) for x in g.state.iloc[0]],
            "action0": [round(float(x), 5) for x in g.action.iloc[0]],
            "quat0": None if g.ee_quat_xyzw.iloc[0] is None else [round(float(x), 5) for x in g.ee_quat_xyzw.iloc[0]],
        })
    return out


def test_adapters_match_golden(fixture_config):
    from rh.adapters import lerobot

    cfg = load_build_config(fixture_config)
    reg = load_registry(cfg.registry_dir)
    lock = load_lock(cfg.lock_file)
    got = {d.dataset_id: _digest(lerobot.adapt(d, source_root(cfg, d), lock[d.dataset_id], reg[d.embodiment]))
           for d in cfg.datasets}
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True))
    assert got == json.loads(GOLDEN.read_text())


def test_droid_gripper_conventions_are_mapped(fixture_config):
    """DROID state gripper is 1=closed, action gripper 1=open: canonical both 1=open."""
    exp = json.loads(GOLDEN.read_text())["droid_100"]["episodes"][0]
    assert exp["state0"][6] == 1.0  # gripper open at start (source 0.0, 1=closed)
    assert exp["action0"][6] == 1.0  # command open (source 1.0, 1=open)


def _build(tmp: Path) -> tuple[Path, str]:
    cfg_path = write_config(tmp)
    sid = build(cfg_path, root=ROOT)
    return tmp / "snapshots" / sid, sid


def test_build_is_reproducible_and_quarantines(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    snap_a, sid_a = _build(tmp_path / "a")
    snap_b, sid_b = _build(tmp_path / "b")
    assert sid_a == sid_b
    ma = json.loads((snap_a / "manifest.json").read_text())
    mb = json.loads((snap_b / "manifest.json").read_text())
    assert ma["content_sha256"] == mb["content_sha256"]
    assert {o["path"]: o["sha256"] for o in ma["outputs"]} == {o["path"]: o["sha256"] for o in mb["outputs"]}
    assert ma["counts"]["droid_100"] == {"ingested": 2, "admitted": 1, "quarantined": 1}  # episode 5 has no task
    reasons = pq.read_table(snap_a / "quarantine" / "reasons.parquet").to_pylist()
    assert reasons[0]["episode_uid"] == "droid_100:5" and "V-META-04" in reasons[0]["rule_ids"]
    assert not os.access(snap_a / "metrics.json", os.W_OK)  # read-only after build


def _unlock(snap: Path) -> None:
    for p in snap.rglob("*"):
        if p.is_file():
            p.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_gate_releases_clean_snapshot_and_rejects_tampering(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    snap, sid = _build(tmp_path / "w")
    policy = tmp_path / "w" / "policy.yaml"
    rel = tmp_path / "releases"
    assert run_gate(snap, "t1", policy, rel)
    assert json.loads((rel / "t1.json").read_text())["snapshot_id"] == sid

    # one tampered byte -> rejected
    t1 = tmp_path / "tampered"
    shutil.copytree(snap, t1)
    _unlock(t1)
    f = next((t1 / "canonical" / "frames").rglob("*.parquet"))
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 0xFF
    f.write_bytes(bytes(b))
    assert not run_gate(t1, "t2", policy, rel)

    # one dropped row, manifest hash "fixed up" by an attacker -> still rejected (content hash + recount)
    t2 = tmp_path / "dropped"
    shutil.copytree(snap, t2)
    _unlock(t2)
    f = next((t2 / "canonical" / "frames").rglob("*.parquet"))
    tab = pq.read_table(f)
    pq.write_table(tab.slice(0, tab.num_rows - 1), f)
    man = json.loads((t2 / "manifest.json").read_text())
    from rh.hashing import sha256_file
    for o in man["outputs"]:
        if o["path"] == f.relative_to(t2).as_posix():
            o["sha256"] = sha256_file(f)
    (t2 / "manifest.json").write_text(json.dumps(man))
    assert not run_gate(t2, "t3", policy, rel)


def test_gate_policy_change_is_recorded(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    snap, sid = _build(tmp_path / "w")
    rel = tmp_path / "releases"
    lenient = tmp_path / "w" / "policy.yaml"
    assert run_gate(snap, "t1", lenient, rel)
    strict = tmp_path / "strict.yaml"
    strict.write_text(yaml.safe_dump({"version": 2, "defaults": {"admit_rate": {"min": 0.9}}, "overrides": {}}))
    assert not run_gate(snap, "t2", strict, rel)  # droid fixture admits 1/2
    lowered = tmp_path / "lowered.yaml"
    lowered.write_text(yaml.safe_dump({"version": 3, "defaults": {"admit_rate": {"min": 0.9}},
                                       "overrides": {"droid_100": {"admit_rate": {"min": 0.5}}}}))
    assert run_gate(snap, "t2", lowered, rel)
    log = (rel / "CHANGELOG.md").read_text()
    assert "release policy changed" in log and "droid_100" in log
    assert len(list((rel / "gate_reports").glob("t2-*.json"))) == 2  # rejection kept next to the release
