# Dataset quality metrics

Computed per snapshot for each dataset, each embodiment and overall
(`snapshots/<id>/metrics.json`, implementation `src/rh/metrics.py`). Each metric has a
release threshold in `configs/release_policy.yaml`. A snapshot can be **built** with failing
metrics but not **released**. The release gate recomputes the starred (*) metrics
independently in DuckDB SQL and requires parity with the build's values.

| dimension | metric | definition | v1 policy |
|---|---|---|---|
| Completeness | `admit_rate`* | admitted episodes / ingested episodes | >= 0.50 (DROID: >= 0.40, see DECISIONS D20) |
| Completeness | `task_coverage`* | admitted episodes with non-empty task text / admitted | >= 0.95 |
| Completeness | `success_label_coverage`* | admitted episodes with a non-null success label / admitted | report only |
| Accuracy | `limit_violation_rate` | admitted frames outside datasheet limits or reach (V-UNIT-01) / admitted frames | = 0 |
| Accuracy | `action_state_r2` | median over admitted episodes of V-FRAME-01's mean max(r, 0)^2 across evaluable non-gripper pairs | >= 0.50 |
| Accuracy | `lookahead_match_rate` | admitted episodes whose best lookahead k* is within tolerance of the registry (V-FRAME-03) | >= 0.90 |
| Accuracy | `fk_residual_mm_p95` | p95 FK residual (V-FRAME-02) | n/a: no dataset has joints and EE pose |
| Consistency | `rate_error_pct`* | median over admitted episodes of abs(measured Hz - registry Hz) / registry Hz x 100 | <= 5 |
| Consistency | `timing_jitter_cv` | median over admitted episodes of std(dt) / mean(dt) | <= 0.10 |
| Consistency | `stats_drift` | max over channels and stats of abs(stats.json - recomputed) / recomputed std (full datasets) | <= 0.05 |
| Consistency | `stats_containment_ok` | subsets: every channel inside the claimed [min, max] | true |
| Integrity | `video_alignment_rate`* | ingested episodes passing V-TIME-05 / episodes with a probed or missing-required camera | >= 0.99 |
| Flagging | `warn_episode_rate` | admitted episodes with at least one failed WARN rule / admitted | report only |

Notes on reading them:

- `timing_jitter_cv` near 1e-6 is not a sign of good clocks. V-TIME-07 shows every dataset's
  timestamps are synthesised as `frame_index / fps`, so jitter checks cannot see real timing
  problems in these ports.
- `warn_episode_rate` is 1.0 for ALOHA, Bridge and DROID because none of them carries a
  success label (V-META-05). It is informative only per rule; see the report.
- `action_state_r2` is scale-free (correlation based) so it works for normalised velocity
  commands (DROID) as well as absolute targets.
