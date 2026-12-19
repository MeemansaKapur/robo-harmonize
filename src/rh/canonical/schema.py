"""Arrow schemas for the canonical tables (see CONVENTIONS.md)."""

from __future__ import annotations

import pyarrow as pa

F32_LIST = pa.list_(pa.float32())

EPISODES = pa.schema([
    ("episode_uid", pa.string()),
    ("dataset_id", pa.string()),
    ("source_repo", pa.string()),
    ("source_revision", pa.string()),
    ("source_episode_index", pa.int64()),
    ("embodiment_id", pa.string()),
    ("embodiment_version", pa.int32()),
    ("n_frames", pa.int32()),
    ("duration_s", pa.float64()),
    ("task_text", pa.string()),
    ("task_text_source", pa.string()),
    ("success", pa.bool_()),
    ("success_source", pa.string()),
    ("final_reward", pa.float64()),
    ("is_sim", pa.bool_()),
    ("adapter_id", pa.string()),
    ("adapter_version", pa.string()),
])

FRAMES = pa.schema([
    ("episode_uid", pa.string()),
    ("frame_index", pa.int32()),
    ("t_ns", pa.int64()),
    ("t_source_s", pa.float64()),
    ("state", F32_LIST),
    ("action", F32_LIST),
    ("ee_pos_m", F32_LIST),
    ("ee_quat_xyzw", F32_LIST),
    ("gripper", F32_LIST),
    ("is_first", pa.bool_()),
    ("is_last", pa.bool_()),
])

VIDEO_INDEX = pa.schema([
    ("episode_uid", pa.string()),
    ("camera_key", pa.string()),
    ("source_path", pa.string()),
    ("from_timestamp_s", pa.float64()),
    ("to_timestamp_s", pa.float64()),
    ("present", pa.bool_()),
    ("probed", pa.bool_()),
    ("codec", pa.string()),
    ("width", pa.float64()),
    ("height", pa.float64()),
    ("fps_container", pa.float64()),
    ("n_frames_container", pa.float64()),
    ("first_pts_offset_s", pa.float64()),
])

VERDICTS = pa.schema([
    ("episode_uid", pa.string()),
    ("dataset_id", pa.string()),
    ("rule_id", pa.string()),
    ("rule_version", pa.int32()),
    ("family", pa.string()),
    ("severity", pa.string()),
    ("passed", pa.bool_()),
    ("measured", pa.string()),
    ("threshold", pa.string()),
    ("message", pa.string()),
    ("frame_indices", pa.list_(pa.int32())),
])

QUARANTINE_REASONS = pa.schema([
    ("episode_uid", pa.string()),
    ("dataset_id", pa.string()),
    ("rule_ids", pa.list_(pa.string())),
    ("messages", pa.list_(pa.string())),
])
