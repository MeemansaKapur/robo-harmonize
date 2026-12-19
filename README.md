# robo-harmonize

[![ci](https://github.com/MeemansaKapur/robo-harmonize/actions/workflows/ci.yml/badge.svg)](https://github.com/MeemansaKapur/robo-harmonize/actions/workflows/ci.yml)

Public robot-learning datasets are messy in ways that silently break training: joint
angles in degrees in one dataset and radians in another, quaternions stored `wxyz` here
and `xyzw` there, end-effector deltas in the base frame vs. the tool frame, gripper
conventions that flip between state and action, failed episodes with no failure flag.

`robo-harmonize` ingests four public LeRobot datasets at pinned commits into **one
canonical, lossless schema**, describes every robot in a versioned **embodiment registry**,
runs **34 validators** that catch these defects, **quarantines** bad episodes with a
recorded reason, and publishes **immutable, content-addressed snapshots** that must pass an
**independent release gate**. The validators are **measured** by injecting known
corruptions into clean data.

## Results at a glance

Release **v1** = snapshot `800ea9c58e0a4852`: 456 episodes ingested from 4 datasets,
**370 admitted** (63,940 frames), 86 quarantined with reasons.

The success criteria below were committed before any pipeline code (see git history).

| # | criterion (set before building) | target | result |
|---|---|---|---|
| C1 | same inputs -> same snapshot id and manifest hash | identical | **met**: rebuilt from scratch twice, same id, all 52 output files byte-identical; a test builds in two directories and compares |
| C2 | recall per corruption at default severity, held-out test split | >= 0.95 | **18 of 19 met**; `ee_frame_rotation` 0.926 (identifiability limit on WidowX, [explained](docs/VALIDATOR_EVAL.md)) |
| C3 | false positives on negative controls (identity, sub-noise, q -> -q) | <= 2% | **met: 0.0%** on test (0/612), 0.14% on dev (1/726) |
| C4 | gate rejects one tampered byte and one dropped row | both rejected | **met** (`tests/test_build_and_gate.py`, including a dropped row with the manifest hash "fixed up") |
| C5 | every real defect listed with episode IDs, rule, measured value, revision | complete | **met**: [docs/FINDINGS.md](docs/FINDINGS.md), generated from the verdicts |
| C6 | rediscover the public `droid_100` defects (HF discussion #2) | agreement | **met**: 25/25 listed blank labels flagged; 19 probable unmarked failures vs 19 reported |

## What it found

Full list with episode IDs: [docs/FINDINGS.md](docs/FINDINGS.md). The most consequential:

- **The documented action/state alignment is wrong for 3 of 4 datasets.** Best lookahead is
  2 steps for PushT (206/206 episodes), 2-3 for ALOHA, 3 for DROID (83/100), not the
  conventional 1. The release gate rejected the first candidate on this; the registry now
  records the measured values (v1 -> v2, evidence in `provenance`).
- **DROID-100**: 54/100 episodes have no task text (25 of them recoverable upstream, matching
  the public report exactly) and 19 are probable unmarked failures (final reward 0, no flag).
  State and action use **opposite gripper conventions** in the same dataset.
- **Bridge**: 32/100 sampled episodes have no task text; the dataset's own `stats.json` shows
  delta-yaw actions of +-6.28 rad (Euler wrap-around baked into the actions).
- **ALOHA**: normalised gripper commands reach 1.20 on a [0, 1] scale in 47/50 episodes.
- **PushT**: `next.success` is False for all 206 demos; the best one reaches a coverage of
  0.949, just under the env's 0.95 threshold, so the flag is not a usable label.
- **None of the four ports preserves real capture times**: every dt equals 1/fps exactly.

## Quickstart

```bash
uv sync                                              # Python 3.12, locked deps
uv run rh fetch --config configs/release_v0.yaml     # pinned download; verifies sha256 against sources.lock.yaml and the Hub
uv run rh build --config configs/release_v0.yaml     # -> prints the snapshot id (800ea9c58e0a4852), ~5 s after download
uv run rh release 800ea9c58e0a4852 --tag v1          # independent gate: re-hash, SQL recompute, policy
```

Then `uv run rh report <id>`, `uv run rh findings <id>` and `uv run rh evaluate <id> --split both`
regenerate everything under `docs/`. `uv run pytest` runs 82 offline tests on committed
fixtures (2.5 s). The download is ~650 MB (mostly DROID video).

## How it works

```
 configs/sources.lock.yaml   registry/embodiments/*.yaml   rules/*.yaml
           |                            |                       |
   1 FETCH (pinned SHA, sha256 lock)    |                       |
           v                            v                       |
   2 ADAPT  source -> canonical (convert exactly what the registry declares; never judge)
           v                                                    |
   3 PROBE  demux video packets per episode window (no decode, no re-encode)
           v                                                    v
   4 VALIDATE  34 rules -> verdicts (measured value + threshold + frames)
           v
   5 ROUTE  ERROR -> quarantine (kept, with reasons); WARN -> admitted + flagged
           v
   6 SNAPSHOT  content-addressed, read-only, manifest with sha256 + row count of every file
           v
   7 RELEASE GATE  separate process, no shared code with the build: re-hash, re-count,
                   recompute key checks in DuckDB SQL, metric parity, release policy
```

- **Registry** ([registry/embodiments](registry/embodiments)): units, frames, joint limits and
  reach from datasheets (cited), gripper conventions, and the declared action/state relation
  per channel pair. Pydantic-validated; versioned; the version is recorded in every snapshot.
- **Canonical schema** ([CONVENTIONS.md](CONVENTIONS.md)): SI units, `int64` ns time,
  scalar-last quaternions with sign continuity, gripper 0 = closed / 1 = open, native vector
  widths (no padding), and a `source_frames` sidecar that keeps every source column.
- **Validators** ([rule catalogue](docs/report/rules.md)): 34 rules in 7 families: schema,
  metadata vs. content, time, units, rotations, action semantics, distribution. The strongest
  use robotics rather than statistics: whether each action channel explains its state
  channel at the declared lookahead (sign flips, swapped axes, non-tracking targets), the
  best lookahead, and whether EE deltas live in the base or the tool frame.
- **Release** ([releases/](releases)): tags point at snapshot ids; the gate writes a report for
  every attempt (including rejections) and a changelog entry. The v0 candidate and the first
  v1 attempt were rejected, for documented reasons ([DECISIONS.md](DECISIONS.md) D12, D20).

| dataset | robot | what it stresses | admitted |
|---|---|---|---|
| `lerobot/pusht` | planar pusher (sim, 10 Hz) | non-arm embodiment, pixel units, missing `robot_type`, degenerate success flag | 206/206 |
| `lerobot/aloha_sim_transfer_cube_human` | 2x ViperX 300 (sim, 50 Hz) | bimanual 14-D joint targets, joint limits, gripper ranges | 50/50 |
| `lerobot/droid_100` | Franka Panda (real, 15 Hz) | EE-pose state, normalised velocity actions, language, unmarked failures, Euler wrap | 46/100 |
| `IPEC-COMMUNITY/bridge_orig_lerobot` | WidowX 250 (real, 5 Hz) | LeRobot v2.0 layout, EE-delta Euler actions, 4 optional cameras, subset handling | 68/100 |

## Repository

```
configs/        release_v0.yaml (composition), sources.lock.yaml, release_policy.yaml
registry/       embodiments/*.yaml
rules/          thresholds per family (versioned)
src/rh/         fetch, adapters/, canonical/, video, validators/, pipeline, snapshot, metrics,
                gate (independent), report/, cli
src/inject/     corruption harness (validators may not import it)
tests/          unit, property (hypothesis), golden adapter, integration, gate tamper tests
releases/       v1.json, v1/ (manifest, metrics, DATASHEET), CHANGELOG.md, gate_reports/
docs/           FINDINGS.md, VALIDATOR_EVAL.md, validator_eval/, report/, external/
```

Docs: [DECISIONS.md](DECISIONS.md) (what was chosen, why, what was rejected),
[METRICS.md](METRICS.md), [CONVENTIONS.md](CONVENTIONS.md),
[snapshot report](docs/report/report.md), [validator evaluation](docs/validator_eval/README.md),
[DATASHEET](releases/v1/DATASHEET.md).

## Limits and next steps

- **FK residual (V-FRAME-02) is not implemented**: no pinned dataset has joint angles and an EE
  pose together (DROID's port dropped the joints). It is the natural first check for SO-101
  logs from a real arm, added through a new registry entry with no code changes.
- **Frame identification needs tool rotation**: V-FRAME-04 cannot separate base and tool frames
  when the tool stays near the base orientation (most WidowX misses).
- **Timing checks are limited by the ports**: timestamps are synthesised, so real clock
  jitter cannot be measured from these datasets.
- **Bridge is a 100-episode sample**: rates (e.g. 32% missing language) carry sampling error
  (95% CI 24-42%).
- An RLDS adapter diffed against the LeRobot port of the same dataset would turn conversion
  bugs into findings directly.
