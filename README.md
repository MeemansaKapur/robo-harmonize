# robo-harmonize

Public robot-learning datasets are messy in ways that silently break training: joint
angles in degrees in one dataset and radians in another, quaternions stored `wxyz` here
and `xyzw` there, end-effector deltas in the base frame vs. the tool frame, gripper
conventions that flip between state and action, failed episodes with no failure flag.

`robo-harmonize` ingests four public LeRobot datasets (at pinned commits) into **one
canonical, lossless schema**, describes every robot in a versioned **embodiment
registry**, runs a **library of validators** that catch these defects, **quarantines** bad
episodes with a recorded reason, and publishes **immutable, content-addressed
snapshots** that must pass an **independent release gate**. The validators themselves
are **measured**: known corruptions are injected into clean data and recall and
false-positive rate are reported.

> Results are filled in below after the build. The success criteria were written
> before any code (see git history).

## Success criteria (set before building)

| # | Criterion | Target |
|---|---|---|
| C1 | `rh build --config configs/release_v0.yaml` produces the same `snapshot_id` and manifest hash when run twice on the same inputs | identical |
| C2 | Validator recall on injected corruptions, per corruption family where detection is well defined, at default severity, on the held-out **test** split | ≥ 0.95 |
| C3 | False-positive rate: new rule firings on **negative controls** (identity copy, sub-noise perturbation, quaternion sign flips) on clean test episodes | ≤ 2 % |
| C4 | Release gate rejects a snapshot with one tampered byte and one dropped row (tests exist) | both rejected |
| C5 | `docs/FINDINGS.md` lists every defect found in the real datasets with episode IDs, rule ID, measured value and source revision | complete |
| C6 | Pipeline independently rediscovers the defects reported publicly on `lerobot/droid_100` (HF discussion #2: blank language labels, 19 unmarked failures) | agreement reported |

Misses are reported, not hidden.
