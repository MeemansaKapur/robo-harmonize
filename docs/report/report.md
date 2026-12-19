# robo-harmonize report — snapshot `800ea9c58e0a4852`

Content hash `ce575b9c7f89e355`, code `d944e0b16fcd`, built from git `153c10eb00ac2dd96f27c2b476938806a7ba6101`.

## Composition

| dataset | source | ingested | admitted | quarantined |
|---|---|---|---|---|
| aloha_transfer_cube | `lerobot/aloha_sim_transfer_cube_human`@`6a43d500f1` | 50 | 50 | 0 |
| bridge_orig | `IPEC-COMMUNITY/bridge_orig_lerobot`@`0e9d76d07e` | 100 | 68 | 32 |
| droid_100 | `lerobot/droid_100`@`87301a2d2e` | 100 | 46 | 54 |
| pusht | `lerobot/pusht`@`7628202a21` | 206 | 206 | 0 |

## Quality metrics (per dataset)

| metric | aloha_transfer_cube | bridge_orig | droid_100 | pusht |
|---|---|---|---|---|
| `action_state_r2` | 0.9953 | 1 | 0.8421 | 0.9961 |
| `admit_rate` | 1 | 0.68 | 0.46 | 1 |
| `episodes_admitted` | 50 | 68 | 46 | 206 |
| `fk_residual_mm_p95` | n/a | n/a | n/a | n/a |
| `frames_admitted` | 20000 | 2392 | 15898 | 25650 |
| `limit_violation_rate` | 0 | 0 | 0 | 0 |
| `lookahead_match_rate` | 1 | 1 | 1 | 1 |
| `rate_error_pct` | 9.5e-05 | 9e-06 | 9.6e-05 | 9.5e-05 |
| `stats_containment_ok` | True | True | True | True |
| `stats_drift` | 1e-06 | n/a | 1e-06 | 0 |
| `success_label_coverage` | 0 | 0 | 0 | 1 |
| `task_coverage` | 1 | 1 | 1 | 1 |
| `timing_jitter_cv` | 4e-06 | 1e-06 | 3e-06 | 3e-06 |
| `video_alignment_rate` | 1 | 1 | 1 | 1 |
| `warn_episode_rate` | 1 | 1 | 1 | 0 |

## Quarantine reasons

| dataset | rule | episodes |
|---|---|---|
| bridge_orig | V-META-04 | 32 |
| droid_100 | V-FRAME-01 | 1 |
| droid_100 | V-META-04 | 54 |

## Rule outcomes

Failed / evaluated, per dataset. Rules return no verdict when they do not apply.

| rule | severity | scope | aloha_transfer_cube | bridge_orig | droid_100 | pusht | rule |
|---|---|---|---|---|---|---|---|
| V-DIST-01 | WARN | episode | 0/50 | 0/100 | 4/100 | 0/206 | Episode length is not an outlier: within [low, high] x the dataset median (truncated or runaway episodes). |
| V-DIST-02 | INFO | dataset | 0/1 | 0/1 | 0/1 | 0/1 | Per-channel state/action statistics (for the report). |
| V-DIST-03 | WARN | episode | 0/50 | 0/9 | — | 0/206 | No near-duplicate episode: RMS distance between this episode's resampled, per-channel standardised state traje... |
| V-FRAME-01 | ERROR | episode | 0/50 | 0/98 | 6/100 | 0/206 | Action-state consistency at the declared lookahead: every evaluable (action, state) pair must correlate positi... |
| V-FRAME-03 | WARN | episode | 0/50 | 0/93 | 1/99 | 0/206 | Best lookahead k* in [0, k_max] (min normalised residual for absolute targets, max correlation for deltas) is ... |
| V-FRAME-04 | ERROR | episode | — | 0/98 | 0/99 | — | Reference frame of EE delta/velocity actions: compare the translational action against the measured EE displac... |
| V-META-01 | ERROR | episode | 0/50 | 0/100 | 0/100 | 0/206 | Episode length claimed in metadata equals the rows present in the data. |
| V-META-02 | WARN | episode | 0/50 | 0/100 | 0/100 | 0/206 | fps claimed in info.json matches the measured median frame rate. |
| V-META-03 | WARN | dataset | 0/1 | 0/1 | 1/1 | 1/1 | info.json robot_type is present and maps to the registry embodiment. |
| V-META-04 | WARN | episode | 0/50 | 32/100 | 54/100 | 0/206 | Task text present. ERROR when the dataset is declared language-conditioned. |
| V-META-05 | WARN | episode | 50/50 | 100/100 | 100/100 | 0/206 | Success label present (null = unknown, never assumed true). |
| V-META-06 | WARN | dataset | 0/2 | 0/2 | 0/2 | 0/2 | stats.json (mean/std/min/max) agrees with statistics recomputed from the data. On a subset only containment is... |
| V-META-07 | WARN | episode | — | — | 19/100 | — | Outcome signal exists but is unlabeled: no success flag, yet the final reward says the episode did not succeed... |
| V-META-08 | ERROR | dataset | 0/1 | 0/1 | 0/1 | 0/1 | info.json total_episodes / total_frames equal what is present (full datasets only). |
| V-META-09 | WARN | dataset | — | — | — | 1/1 | A success flag that exists must carry information: not constant across the dataset. |
| V-ROT-01 | ERROR | episode | — | 0/100 | 0/100 | — | Quaternion norm deviates from 1 by at most tol. |
| V-ROT-02 | WARN | episode | — | 0/100 | 0/100 | — | Quaternion component order (xyzw vs wxyz). When an independent Euler orientation exists, the stored quaternion... |
| V-ROT-03 | WARN | episode | — | 0/100 | 0/100 | — | No orientation discontinuity: geodesic step between consecutive quaternions (after sign continuity) stays belo... |
| V-ROT-04 | WARN | episode | — | 0/100 | 84/100 | — | Raw Euler channels wrap across +-pi (state) or delta-Euler actions exceed pi in magnitude (action computed as ... |
| V-SCHEMA-01 | ERROR | episode | 0/50 | 0/100 | 0/100 | 0/206 | Episode has frames, and state/action vector widths equal the registry dims. |
| V-SCHEMA-02 | ERROR | episode | 0/50 | 0/100 | 0/100 | 0/206 | No NaN/Inf in state, action or quaternion. |
| V-SCHEMA-03 | ERROR | episode | 0/50 | 0/100 | 0/100 | 0/206 | frame_index is contiguous from 0, no duplicates. |
| V-SCHEMA-04 | WARN | episode | 0/50 | 0/100 | 1/100 | 0/206 | No state channel is frozen: exactly constant for a run of at least max(min_run_s seconds, min_run_fraction of ... |
| V-TIME-01 | ERROR | episode | 0/50 | 0/100 | 0/100 | 0/206 | Timestamps strictly increasing within an episode. |
| V-TIME-02 | ERROR | episode | 0/50 | 0/100 | 0/100 | 0/206 | No gap larger than gap_factor x median dt (dropped frames). |
| V-TIME-03 | WARN | episode | 0/50 | 0/100 | 0/100 | 0/206 | Measured rate within registry expected_rate_hz +/- tolerance. |
| V-TIME-04 | WARN | episode | 0/50 | 0/100 | 0/100 | 0/206 | dt jitter (coefficient of variation) below threshold. |
| V-TIME-05 | ERROR | episode | 0/50 | 0/100 | 0/100 | 0/206 | Each required camera exists, its frame count in the episode window equals the parquet rows (+/- tolerance) and... |
| V-TIME-06 | WARN | episode | 0/50 | 0/100 | 2/100 | 0/206 | No run of consecutive frames with identical state AND action (logging stall). Image identity is not checked (v... |
| V-TIME-07 | INFO | dataset | 1/1 | 1/1 | 1/1 | 1/1 | Timestamps look synthesised (dt == 1/fps to float precision in every episode): the source does not preserve re... |
| V-UNIT-01 | ERROR | episode | 0/50 | 0/100 | 0/100 | 0/206 | State and action stay inside datasheet joint limits / workspace reach (+ margin). |
| V-UNIT-02 | WARN | episode | 0/50 | 0/100 | 0/100 | — | Degrees-vs-radians detector for angle channels. Signal A: max|theta| > 2*pi*1.1. Signal B: p95 implied speed (... |
| V-UNIT-03 | ERROR | episode | 0/50 | 0/100 | 0/100 | — | Finite-difference speed never exceeds k x the datasheet velocity limit (teleport / glitch). Orientation speed ... |
| V-UNIT-04 | WARN | episode | 47/50 | 3/100 | 0/100 | — | Canonical gripper values within [0, 1] (+tol) and the episode starts in the state the registry expects (grippe... |

## Measured lookahead (V-FRAME-03)

| dataset | declared k | measured k* (episodes) |
|---|---|---|
| aloha_transfer_cube | 3 | k=2: 21, k=3: 29 |
| bridge_orig | 1 | k=1: 93 |
| droid_100 | 3 | k=2: 8, k=3: 83, k=4: 7, k=10: 1 |
| pusht | 2 | k=2: 206 |
