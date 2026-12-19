# Rule catalogue

Generated from snapshot `800ea9c58e0a4852` (`rules_catalog.json` + `rules/*.yaml`). ERROR quarantines the episode; WARN admits it with a flag; INFO is statistics only. Some rules escalate (WARN -> ERROR) when two independent signals agree or the dataset declares a requirement; the doc says when.

## schema

| rule | severity | scope | v | rule and thresholds |
|---|---|---|---|---|
| V-SCHEMA-01 | ERROR | episode | 1 | Episode has frames, and state/action vector widths equal the registry dims. |
| V-SCHEMA-02 | ERROR | episode | 1 | No NaN/Inf in state, action or quaternion. |
| V-SCHEMA-03 | ERROR | episode | 1 | frame_index is contiguous from 0, no duplicates. |
| V-SCHEMA-04 | WARN | episode | 2 | No state channel is frozen: exactly constant for a run of at least max(min_run_s seconds, min_run_fraction of the episode) (dead sensor, stuck joint, logging freeze). Grippers and declared-static channels exempt. Thresholds: `{"min_run_s": 1.0, "min_run_fraction": 0.25}`. |

## meta

| rule | severity | scope | v | rule and thresholds |
|---|---|---|---|---|
| V-META-01 | ERROR | episode | 1 | Episode length claimed in metadata equals the rows present in the data. |
| V-META-02 | WARN | episode | 1 | fps claimed in info.json matches the measured median frame rate. Thresholds: `{"tolerance_pct": 5.0}`. |
| V-META-03 | WARN | dataset | 1 | info.json robot_type is present and maps to the registry embodiment. |
| V-META-04 | WARN | episode | 1 | Task text present. ERROR when the dataset is declared language-conditioned. |
| V-META-05 | WARN | episode | 1 | Success label present (null = unknown, never assumed true). |
| V-META-06 | WARN | dataset | 1 | stats.json (mean/std/min/max) agrees with statistics recomputed from the data. On a subset only containment is checked: data must lie inside the claimed [min, max]. Thresholds: `{"max_drift_std": 0.05}`. |
| V-META-07 | WARN | episode | 1 | Outcome signal exists but is unlabeled: no success flag, yet the final reward says the episode did not succeed (probable unmarked failure). Thresholds: `{"failure_reward_at_most": 0.0}`. |
| V-META-08 | ERROR | dataset | 1 | info.json total_episodes / total_frames equal what is present (full datasets only). |
| V-META-09 | WARN | dataset | 1 | A success flag that exists must carry information: not constant across the dataset. Thresholds: `{"min_episodes": 20}`. |

## time

| rule | severity | scope | v | rule and thresholds |
|---|---|---|---|---|
| V-TIME-01 | ERROR | episode | 1 | Timestamps strictly increasing within an episode. |
| V-TIME-02 | ERROR | episode | 1 | No gap larger than gap_factor x median dt (dropped frames). Thresholds: `{"gap_factor": 1.5}`. |
| V-TIME-03 | WARN | episode | 1 | Measured rate within registry expected_rate_hz +/- tolerance. |
| V-TIME-04 | WARN | episode | 1 | dt jitter (coefficient of variation) below threshold. Thresholds: `{"max_cv": 0.1}`. |
| V-TIME-05 | ERROR | episode | 1 | Each required camera exists, its frame count in the episode window equals the parquet rows (+/- tolerance) and the window length matches the episode duration. Thresholds: `{"frame_tolerance": 1}`. |
| V-TIME-06 | WARN | episode | 1 | No run of consecutive frames with identical state AND action (logging stall). Image identity is not checked (videos are not decoded). Thresholds: `{"max_identical_run": 3}`. |
| V-TIME-07 | INFO | dataset | 1 | Timestamps look synthesised (dt == 1/fps to float precision in every episode): the source does not preserve real capture times, so jitter checks are vacuous. Thresholds: `{"rel_tol": 0.001}`. |

## units

| rule | severity | scope | v | rule and thresholds |
|---|---|---|---|---|
| V-UNIT-01 | ERROR | episode | 1 | State and action stay inside datasheet joint limits / workspace reach (+ margin). Thresholds: `{"margin_frac": 0.02}`. |
| V-UNIT-02 | WARN | episode | 1 | Degrees-vs-radians detector for angle channels. Signal A: max|theta| > 2*pi*1.1. Signal B: p95 implied speed (if radians) > k x datasheet velocity limit. Both signals -> ERROR, one -> WARN. Thresholds: `{"range_factor": 1.1, "speed_ratio": 3.0}`. |
| V-UNIT-03 | ERROR | episode | 1 | Finite-difference speed never exceeds k x the datasheet velocity limit (teleport / glitch). Orientation speed uses quaternion geodesic steps, so Euler wrap-around cannot trigger it. Thresholds: `{"k": 3.0}`. |
| V-UNIT-04 | WARN | episode | 1 | Canonical gripper values within [0, 1] (+tol) and the episode starts in the state the registry expects (gripper-flip detector). Thresholds: `{"range_tol": 0.05}`. |

## rotations

| rule | severity | scope | v | rule and thresholds |
|---|---|---|---|---|
| V-ROT-01 | ERROR | episode | 1 | Quaternion norm deviates from 1 by at most tol. Thresholds: `{"tol": 0.001}`. |
| V-ROT-02 | WARN | episode | 1 | Quaternion component order (xyzw vs wxyz). When an independent Euler orientation exists, the stored quaternion must match it under the declared order; if the swapped order fits better, flag. Heuristic -> WARN only. Thresholds: `{"tol_rad": 0.05}`. |
| V-ROT-03 | WARN | episode | 1 | No orientation discontinuity: geodesic step between consecutive quaternions (after sign continuity) stays below max_step_rad. Sign flips q -> -q must NOT trigger this. Thresholds: `{"max_step_rad": 0.5}`. |
| V-ROT-04 | WARN | episode | 1 | Raw Euler channels wrap across +-pi (state) or delta-Euler actions exceed pi in magnitude (action computed as a raw Euler difference across the wrap). Consumers that difference raw Euler values get 2*pi spikes. |

## frames

| rule | severity | scope | v | rule and thresholds |
|---|---|---|---|---|
| V-FRAME-01 | ERROR | episode | 2 | Action-state consistency at the declared lookahead: every evaluable (action, state) pair must correlate positively (negative => sign flip) and no action channel may explain another pair's state better than its own (=> axis permutation). Weak but positive correlation is WARN. A pair is evaluable when its state channel moves at least min_motion (by unit). Absolute (non-gripper) pairs must also TRACK: mean |a_t - s_t+k| / range(s) <= max_nmae, since an absolute target equals the future state up to tracking error (catches swapped axes that happen to co-move). Gripper pairs get the sign test only: contact saturation makes their linear correlation weak by design. Thresholds: `{"min_std": 1e-06, "min_corr_error": 0.0, "min_corr_warn": 0.5, "permutation_margin": 0.2, "permutation_min_corr": 0.5, "max_nmae": 0.25, "min_motion": {"rad": 0.1, "m": 0.02, "px": 10.0, "normalized": 0.1}}`. |
| V-FRAME-03 | WARN | episode | 1 | Best lookahead k* in [0, k_max] (min normalised residual for absolute targets, max correlation for deltas) is within tolerance of the declared lookahead. A mismatch means latency or an off-by-one alignment between action and observation. Thresholds: `{"k_max": 10, "min_std": 1e-06, "min_motion": {"rad": 0.1, "m": 0.02, "px": 10.0, "normalized": 0.1}}`. |
| V-FRAME-04 | ERROR | episode | 2 | Reference frame of EE delta/velocity actions: compare the translational action against the measured EE displacement expressed in the base frame and in the EE frame. Flag when the frame the registry does NOT declare fits better: higher correlation by min_margin AND at least `ratio` x less unexplained variance (1 - r^2). ERROR when the declared frame does not fit at all, WARN otherwise. Inconclusive when the EE stays close to the base orientation (the two frames then coincide). Thresholds: `{"min_std": 1e-06, "min_margin": 0.02, "ratio": 2.0, "declared_fails_below": 0.3}`. |

## dist

| rule | severity | scope | v | rule and thresholds |
|---|---|---|---|---|
| V-DIST-01 | WARN | episode | 1 | Episode length is not an outlier: within [low, high] x the dataset median (truncated or runaway episodes). Thresholds: `{"low": 0.2, "high": 5.0}`. |
| V-DIST-02 | INFO | dataset | 1 | Per-channel state/action statistics (for the report). |
| V-DIST-03 | WARN | episode | 1 | No near-duplicate episode: RMS distance between this episode's resampled, per-channel standardised state trajectory and any other episode with the same task text is above threshold. Duplicates inflate datasets and leak across train/test splits. Thresholds: `{"max_rms_std": 0.02}`. |
