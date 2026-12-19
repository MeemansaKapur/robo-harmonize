# Canonical conventions — the contract

Every table in a snapshot follows these conventions. Adapters convert **to** them using
what the embodiment registry says the **source** uses; validators check that the result
is physically plausible. Nothing robot-specific lives in code.

## Quantities

| Quantity | Canonical | Why |
|---|---|---|
| Length | metres (`m`) | SI; MuJoCo and ROS default. Planar sims keep their native unit (`px`) and say so in the registry, because inventing a pixel→metre scale would be fabrication. |
| Angle | radians | SI; every kinematics library expects it. |
| Time | `t_ns`: `int64` nanoseconds from episode start. The source timestamp is kept as `t_source_s`. | Integer time avoids float drift in `dt` over long episodes. |
| Quaternion | scalar-last `xyzw`, unit norm, sign chosen for **temporal continuity** (flip `q → −q` when `q_t · q_{t−1} < 0`) | Matches `scipy.spatial.transform.Rotation`. Continuity rather than `w ≥ 0` hemisphere canonicalisation, because the hemisphere rule creates artificial jumps in time series and breaks finite differences. MuJoCo uses `wxyz`: convert at that boundary only. |
| Euler angles | kept in `state`/`action` exactly as the source defines them (convention declared in the registry, e.g. `euler_xyz_extrinsic`), **plus** a canonical quaternion in `ee_quat_xyzw` | Euler is ambiguous (12 orders × intrinsic/extrinsic) and wraps at ±π. Never difference raw Euler channels; use the quaternion. |
| Gripper | `[0, 1]`, **0 = closed, 1 = open** | Datasets disagree, sometimes within one dataset (DROID: state uses 1 = closed, action uses 1 = open). One convention + a per-group mapping in the registry. |
| Frames | positions and orientations are in the embodiment's `base` frame unless the column or registry group says otherwise | A frame in the name makes mistakes visible in review. |
| Floats | `float32` for state/action vectors | Matches source precision. |

## Tables

`canonical/<table>/embodiment_id=<id>/dataset_id=<id>/part-0.parquet`

### `episodes` — one row per episode

| column | type | notes |
|---|---|---|
| `episode_uid` | string | `"{dataset_id}:{source_episode_index}"` |
| `dataset_id`, `source_repo`, `source_revision` | string | pinned commit SHA |
| `source_episode_index` | int64 | |
| `embodiment_id`, `embodiment_version` | string, int32 | registry entry used |
| `n_frames` | int32 | rows in `frames` |
| `duration_s` | float64 | `t_ns[-1] / 1e9` |
| `task_text` | string, nullable | |
| `task_text_source` | string | `dataset` or `missing` |
| `success` | bool, **nullable** | null = unknown. Never defaulted to true. |
| `success_source` | string | which source field produced it, or `none` |
| `is_sim` | bool | |
| `adapter_id`, `adapter_version` | string | |

### `frames` — one row per timestep

| column | type | notes |
|---|---|---|
| `episode_uid` | string | |
| `frame_index` | int32 | 0-based, contiguous (validated) |
| `t_ns` | int64 | from episode start |
| `t_source_s` | float64 | source timestamp, untouched |
| `state` | `list<float32>` | native dimensionality; meaning of each index = registry `state` group labels (padding groups dropped) |
| `action` | `list<float32>` | registry `action` group labels |
| `ee_pos_m` | `list<float32>[3]`, nullable | from the registry's `position` state group |
| `ee_quat_xyzw` | `list<float32>[4]`, nullable | from the registry's `orientation` state group |
| `gripper` | `list<float32>`, nullable | one value per gripper (two for bimanual), canonical 0 = closed, 1 = open |
| `is_first`, `is_last` | bool | |

`gripper` is a list, not a scalar as first sketched, because bimanual robots have two.

### `source_frames` — untouched source columns

Every source column, keyed by `episode_uid` + `frame_index`. Lossless guarantee and the
way to audit an adapter: diff canonical vs. source.

### `video_index` — pointers, never re-encoded

`episode_uid`, `camera_key`, `source_path`, `from_timestamp_s`, `to_timestamp_s`,
`codec`, `width`, `height`, `fps_container`, `n_frames_container` (packets inside the
episode's time window, measured by the probe stage).

### `verdicts`

`episode_uid` (`"{dataset_id}:*"` for dataset-scope rules), `rule_id`, `rule_version`,
`family`, `severity`, `passed`, `measured` (JSON), `threshold` (JSON), `message`,
`frame_indices` (first 20).

## Derived views are not canonical

Resampling, padding to a common action dimension and normalisation are modelling
choices. They are functions of a snapshot, never stored in it.
