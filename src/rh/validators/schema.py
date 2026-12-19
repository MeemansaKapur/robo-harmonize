"""Schema / integrity rules (S)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rh.validators.base import EpisodeView, Result, rule, runs_of_true


@rule("V-SCHEMA-01", "schema", "ERROR", "episode",
      "Episode has frames, and state/action vector widths equal the registry dims.")
def vector_dims(ep: EpisodeView, cfg: dict[str, Any]) -> Result:
    exp = {"state": ep.emb.state_dims, "action": ep.emb.action_dims}
    got = {
        "state": None if ep.state is None else int(ep.state.shape[1]),
        "action": None if ep.action is None else int(ep.action.shape[1]),
        "n_frames": ep.n,
    }
    ok = ep.n > 0 and got["state"] == exp["state"] and got["action"] == exp["action"]
    return Result(ok, got, exp, "" if ok else f"dims {got} != registry {exp}")


@rule("V-SCHEMA-02", "schema", "ERROR", "episode", "No NaN/Inf in state, action or quaternion.")
def finite(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.state is None or ep.action is None:
        return None
    bad = ~np.isfinite(ep.state).all(1) | ~np.isfinite(ep.action).all(1)
    if ep.ee_quat is not None:
        bad |= ~np.isfinite(ep.ee_quat).all(1)
    idx = np.flatnonzero(bad)
    return Result(len(idx) == 0, {"n_nonfinite_frames": len(idx)}, {"max": 0},
                  f"{len(idx)} frames with NaN/Inf", idx.tolist())


@rule("V-SCHEMA-03", "schema", "ERROR", "episode", "frame_index is contiguous from 0, no duplicates.")
def contiguous(ep: EpisodeView, cfg: dict[str, Any]) -> Result:
    fi = ep.frame_index.astype(np.int64)
    bad = np.flatnonzero(fi != np.arange(ep.n))
    dup = ep.n - len(np.unique(fi))
    return Result(len(bad) == 0, {"n_out_of_place": len(bad), "n_duplicates": dup,
                                  "first": int(fi[0]) if ep.n else None},
                  {"expected": "0..n-1"}, "" if len(bad) == 0 else "frame_index not contiguous", bad.tolist())


def _exempt_channels(ep: EpisodeView) -> set[int]:
    out: set[int] = set()
    for g, sl in ep.emb.state_slices():
        idx = list(range(sl.start, sl.stop))
        if g.kind == "gripper":
            out.update(idx)  # grippers legitimately hold a value for a whole episode
        out.update(idx[c] for c in g.static_channels)
    return out


@rule("V-SCHEMA-04", "schema", "WARN", "episode",
      "No state channel is frozen: exactly constant for a run of at least max(min_run_s seconds, "
      "min_run_fraction of the episode) (dead sensor, stuck joint, logging freeze). Grippers and "
      "declared-static channels exempt.", version=2)
def frozen_channel(ep: EpisodeView, cfg: dict[str, Any]) -> Result | None:
    if ep.state is None or ep.n < 3:
        return None
    min_run = int(np.ceil(float(cfg.get("min_run_s", 1.0)) * ep.emb.control.expected_rate_hz))
    frac = float(cfg.get("min_run_fraction", 0.25))
    need = max(min_run, int(np.ceil(frac * ep.n)), 3)
    labels = ep.emb.state_labels()
    exempt = _exempt_channels(ep)
    hits, worst = [], 0
    same = np.diff(ep.state, axis=0) == 0
    for c in range(ep.state.shape[1]):
        if c in exempt:
            continue
        run = runs_of_true(same[:, c]) + 1
        worst = max(worst, run)
        if run >= need:
            hits.append({"channel": labels[c], "run_frames": run})
    return Result(not hits, {"frozen": hits, "longest_run": worst}, {"min_run_frames": need},
                  f"frozen channels: {[h['channel'] for h in hits]}" if hits else "")
