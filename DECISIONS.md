# Decision log

Each entry: what was decided, why, and what was rejected. Newest last. Dates are 2026-12-19
unless noted. Numbers quoted here come from snapshots on disk; snapshot ids are given.

## Scope and inputs

**D1. Four datasets chosen to disagree, not to be big.** `lerobot/pusht` (planar sim, 2-D,
`robot_type: unknown`), `lerobot/aloha_sim_transfer_cube_human` (bimanual, 14-D joint
targets, 50 Hz), `lerobot/droid_100` (real Franka, EE pose state + normalised velocity
actions, language, publicly reported defects), `IPEC-COMMUNITY/bridge_orig_lerobot`
(WidowX, 5 Hz, EE-delta actions with Euler angles, LeRobot **v2.0** layout).
*Rejected:* only LeRobot-v3 datasets (too uniform: they would never exercise a second
adapter); raw RLDS (adds TensorFlow and a second reader for no new defect class).

**D2. Pin commit SHAs and lock file hashes.** Every source is fetched at a 40-char commit
SHA; every file's sha256 goes into `configs/sources.lock.yaml` and is **cross-checked
against the Hub's own LFS sha256** at fetch time. The build refuses to run on any mismatch.
*Rejected:* `main` (Hub datasets get re-uploaded; v2.1 -> v3.0 migrations happen).

**D3. Bridge: a seeded 100-episode subset of 53,192.** `{sample: 100, seed: 0}`; only those
100 parquet files and 400 mp4s are downloaded. Scale is a config change. Subset-aware rules
(V-META-06 containment mode, V-META-08 totals) know they are looking at a subset.

## Registry and schema

**D4. Registry entries describe embodiments; adapter config describes datasets.** Units,
frames, limits, gripper conventions and the action/state relation live in
`registry/embodiments/*.yaml` (Pydantic-validated, a typo in a unit fails at load).
Dataset quirks (success source, language requirement, subset) live in the build config.

**D5. The registry DECLARES the action/state relation; validators TEST it.** Each
(action channel, state channel) pair is declared `absolute`, `delta` or `delta_wrapped`,
with a lookahead k. *Rejected:* inferring the relation from data inside the pipeline
(circular: data validated against assumptions learned from the same data). A human may
update the registry from measured evidence; that is a versioned change (D12).

**D6. Measured semantics before writing the registry.** Exploration showed what the
names do not say: DROID `observation.state` is an EE pose `[x,y,z,roll,pitch,yaw,gripper]`
(names are `motor_0..6`), and its action is a normalised Cartesian velocity in [-1, 1];
Bridge actions are exactly `state[t+1] - state[t]` (r = 1.000), with rotation deltas computed
as raw Euler differences; DROID gripper action is anti-correlated with gripper state
(r = -0.99), so state uses 1 = closed and action 1 = open. All recorded in the registry.

**D7. Gripper column is a list, not a scalar.** Bimanual ALOHA has two grippers.

**D8. Padding is dropped from canonical vectors** (Bridge `pad`), kept in `source_frames`.

**D9. Planar PushT keeps pixels.** Converting to metres would invent a scale.

**D10. Franka reach is measured from the shoulder.** The first build quarantined 13 DROID
episodes for EE positions up to 0.997 m from the base origin, beyond the 0.855 m datasheet
reach. The datasheet reach is from the shoulder (joint 2 axis, DH d1 = 0.333 m); with the
sphere centred there the maximum over all 32,212 frames is 0.852 m. The validator caught a
wrong registry assumption, which is the design working. Fixed before any release
(`reach_center`).

## Validators

**D11. Rule thresholds in YAML, rule code versioned, evidence stored.** Every verdict
stores the measured value and threshold as JSON. Heuristics are WARN unless two independent
signals agree (V-UNIT-02 range + speed).

**D12. Registry v2: measured lookaheads (v0 candidate -> v1).** Registry v1 declared the
generic LeRobot convention (k = 1) for every embodiment. V-FRAME-03 on candidate snapshot
`3883f392448e532b` measured k* = 2 for PushT (206/206 episodes), 2-3 for ALOHA, 3 for DROID
(83/100), 1 for Bridge (93/100). The release gate rejected that candidate
(`releases/gate_reports/v0-3883f392448e532b.json`). Registry v2 declares the measured values
with the evidence in `provenance.notes`. Physical reading: PushT's PD-controlled agent
reaches the mouse target two steps (200 ms) later; ALOHA's follower lags its leader by
40-60 ms; a DROID velocity command shows up in the EE pose ~200 ms later.

**D13. Rules v2, tuned on the dev split only.** After the first dev evaluation:
V-FRAME-01 also requires absolute targets to *track* the state (nMAE <= 0.25; clean dev max
0.082), because co-moving joints still correlate after an axis swap (ALOHA recall 77% ->
100%); V-FRAME-04 compares unexplained variance (1 - r^2) between base and EE frame fits
instead of a fixed correlation margin (Bridge's base-frame fit is r = 1.000 while the EE-frame
fit is 0.918, so a 0.1 margin could not see it); V-SCHEMA-04's frozen-run floor is in
seconds, not frames (10 frames is 2 s at 5 Hz but 0.2 s at 50 Hz). The test split was not
looked at until rules were frozen.

**D14. V-FRAME-02 (FK residual) is not implemented.** No pinned dataset carries both joint
angles and an EE pose (DROID's port dropped the joints). It belongs to Project 2's SO-101
logs. `fk_residual_mm_p95` is reported as n/a rather than faked.

**D15. V-TIME-06 checks state+action identity, not images.** Videos are demuxed, not
decoded (D18); image identity would need decoding every frame.

## Snapshots and release

**D16. Snapshot identity is content, not location or commit.** `snapshot_id = sha256` of
{build config minus filesystem paths, source lock, registry versions + file hashes, rule
versions + file hashes, adapter versions, code hash}. The code hash covers only modules that
can change snapshot bytes (adapters, canonical, validators, pipeline, ...) plus `uv.lock`, so
editing the report, the gate or the docs does not change identity; the git SHA is recorded in
the manifest's build info, which is excluded from the content hash. A test builds twice in
two different directories and asserts identical ids and file hashes (it caught paths leaking
into the id).

**D17. Plain Python stages, no orchestrator.** Each stage caches under a key of its input
hashes with a `_SUCCESS` marker. *Rejected for v0:* Prefect/Airflow; the DAG is linear,
on one machine, and a full rebuild takes ~5 s.

**D18. Videos are referenced and demuxed, never re-encoded.** PyAV packet timestamps give
frame counts per episode window without decoding (AV1 included: PyAV ships dav1d).

**D19. Independent gate.** `rh.gate` may not import validators, adapters, pipeline or
snapshot code (import-linter contract). It re-hashes, re-counts rows with DuckDB, recomputes
contiguity, monotonicity, gaps, NaN, routing, admit rate, task and success coverage, rate
error and video alignment **in SQL**, and requires parity with the build's pandas numbers.

**D20. Release policy v2: documented DROID override.** Under policy v1 (admit_rate >= 0.50)
the gate rejected v1's snapshot because DROID admits 46/100 episodes; 54 lack language
labels, a known upstream defect (HF discussion lerobot/droid_100#2). Options: drop DROID,
relax `language: required`, or override DROID's admit floor. Chosen: override to 0.40 with
the reason in the policy file; quarantined episodes are kept with reasons and can be
re-admitted once labels are restored. Both gate outcomes are in `releases/gate_reports/`.

**D21. Data and snapshots live outside iCloud.** The repo sits in an iCloud-synced folder;
sync interfered with the snapshot's atomic directory rename (it created a conflict copy) and
hid the venv's `.pth` file. `data/` and `snapshots/` are symlinks to a non-synced directory
on the build machine; both are git-ignored.

## Evaluation

**D22. Recall counts only new firings on episodes where the expected rule was silent.**
Clean = admitted. A WARN that already fires on real data (e.g. ALOHA gripper commands > 1)
makes that (episode, rule) pair non-evaluable rather than a free detection.

**D23. False positives come from negative controls.** Since "clean" means "passes all ERROR
rules", ERROR false-positive rate on clean data is 0 by construction. Instead: an identity
copy, Gaussian noise at 1% and 5% of the per-step change, and random q -> -q sign flips
(which must not fire V-ROT-03 after the continuity fix) are run through every rule.
