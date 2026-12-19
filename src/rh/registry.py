"""Embodiment registry: Pydantic models + loader.

The registry is the single source of truth for conventions. Adapters read it to
convert; validators read it to judge. Code never contains robot-specific constants.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rh.hashing import sha256_file

GroupKind = Literal[
    "revolute",  # joint angle
    "prismatic",  # joint displacement
    "position",  # Cartesian EE position
    "orientation",  # EE orientation (Euler or quaternion; see rotation_repr)
    "gripper",  # gripper opening, canonical 0 = closed, 1 = open
    "planar",  # 2-D position in a planar workspace
    "velocity_command",  # normalised velocity command (unitless)
    "padding",  # carries no information; dropped from canonical vectors
]
Unit = Literal["rad", "deg", "m", "mm", "px", "normalized"]
RotationRepr = Literal[
    "euler_xyz_extrinsic", "euler_xyz_intrinsic", "euler_zyx_extrinsic", "quat_xyzw", "quat_wxyz"
]
PairKind = Literal["absolute", "delta", "delta_wrapped"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Group(_Strict):
    """A contiguous slice of a source vector with one meaning and one unit."""

    name: str
    kind: GroupKind
    dims: int = Field(gt=0)
    labels: list[str] = []
    unit: Unit = "normalized"
    source_unit: Unit = "normalized"
    rotation_repr: RotationRepr | None = None
    limits_lower: list[float] | None = None
    limits_upper: list[float] | None = None
    limit_source: str | None = None
    reach_m: float | None = None  # for position groups: max distance from reach_center
    reach_center: list[float] | None = None  # sphere centre in the base frame (default: origin)
    velocity_limit: list[float] | None = None  # rad/s, m/s or unit/s, per channel or one value
    velocity_limit_source: str | None = None
    # gripper mapping
    source_convention: Literal["1=open", "1=closed"] | None = None
    source_range: tuple[float, float] | None = None
    expected_initial: Literal["open", "closed"] | None = None
    static_channels: list[int] = []  # channels allowed to be constant (exempt from V-SCHEMA-04)

    @model_validator(mode="after")
    def _check(self) -> Group:
        if self.labels and len(self.labels) != self.dims:
            raise ValueError(f"group {self.name}: {len(self.labels)} labels for {self.dims} dims")
        for lim in (self.limits_lower, self.limits_upper):
            if lim is not None and len(lim) != self.dims:
                raise ValueError(f"group {self.name}: limit length != dims")
        if self.velocity_limit is not None and len(self.velocity_limit) not in (1, self.dims):
            raise ValueError(f"group {self.name}: velocity_limit must have 1 or dims entries")
        if self.kind == "gripper" and self.source_convention is None:
            raise ValueError(f"group {self.name}: gripper groups must declare source_convention")
        if self.kind == "orientation" and self.rotation_repr is None:
            raise ValueError(f"group {self.name}: orientation groups must declare rotation_repr")
        return self


class Pair(_Strict):
    action: int
    state: int
    kind: PairKind


class ActionStateRelation(_Strict):
    kind: Literal["absolute_target", "delta"]
    lookahead_steps: int = Field(ge=0)
    lookahead_tolerance: int = Field(default=1, ge=0)
    pairs: list[Pair]


class FrameSpec(_Strict):
    name: str
    convention: Literal["right_handed", "left_handed", "unknown"] = "right_handed"
    up_axis: str | None = None


class Frames(_Strict):
    base: FrameSpec
    ee: FrameSpec | None = None
    # For EE delta / velocity actions: which frame the translational part is expressed in.
    action_reference: Literal["base", "ee"] | None = None
    action_position_channels: list[int] | None = None
    state_position_channels: list[int] | None = None


class Control(_Strict):
    expected_rate_hz: float = Field(gt=0)
    rate_tolerance_pct: float = Field(default=5, ge=0)


class ActionSpec(_Strict):
    type: Literal["joint_position", "joint_delta", "ee_pose", "ee_delta", "ee_velocity", "planar_xy"]
    reference_frame: Literal["base", "ee"] | None = None
    is_delta: bool
    groups: list[Group]
    action_state_relation: ActionStateRelation


class Camera(_Strict):
    key: str
    role: Literal["third_person", "wrist", "top", "other"]
    required: bool = True


class Provenance(_Strict):
    sources: list[str] = []
    notes: str = ""


class Embodiment(_Strict):
    id: str
    version: int = Field(ge=1)
    display_name: str
    morphology: Literal["single_arm", "bimanual", "planar", "mobile_manipulator"]
    source_robot_types: list[str] = []  # robot_type strings in info.json that map here
    control: Control
    frames: Frames
    state: list[Group]
    action: ActionSpec
    cameras: list[Camera] = []
    provenance: Provenance = Provenance()

    @model_validator(mode="after")
    def _check(self) -> Embodiment:
        sd, ad = self.state_dims, self.action_dims
        for p in self.action.action_state_relation.pairs:
            if not (0 <= p.action < ad and 0 <= p.state < sd):
                raise ValueError(f"{self.id}: pair {p} out of range (action {ad}, state {sd})")
        return self

    # -- canonical layout helpers (padding groups dropped) ------------------------------
    @staticmethod
    def _kept(groups: list[Group]) -> list[Group]:
        return [g for g in groups if g.kind != "padding"]

    @property
    def state_dims(self) -> int:
        return sum(g.dims for g in self._kept(self.state))

    @property
    def action_dims(self) -> int:
        return sum(g.dims for g in self._kept(self.action.groups))

    @property
    def source_state_dims(self) -> int:
        return sum(g.dims for g in self.state)

    @property
    def source_action_dims(self) -> int:
        return sum(g.dims for g in self.action.groups)

    def state_slices(self) -> list[tuple[Group, slice]]:
        """(group, slice into the canonical state vector) for kept groups."""
        return _slices(self._kept(self.state))

    def action_slices(self) -> list[tuple[Group, slice]]:
        return _slices(self._kept(self.action.groups))

    def state_labels(self) -> list[str]:
        return _labels(self._kept(self.state))

    def action_labels(self) -> list[str]:
        return _labels(self._kept(self.action.groups))


def _slices(groups: list[Group]) -> list[tuple[Group, slice]]:
    out, i = [], 0
    for g in groups:
        out.append((g, slice(i, i + g.dims)))
        i += g.dims
    return out


def _labels(groups: list[Group]) -> list[str]:
    out: list[str] = []
    for g in groups:
        out += g.labels or [f"{g.name}_{i}" for i in range(g.dims)]
    return out


class Registry:
    def __init__(self, entries: dict[str, Embodiment], file_hashes: dict[str, str]):
        self.entries = entries
        self.file_hashes = file_hashes

    def __getitem__(self, key: str) -> Embodiment:
        return self.entries[key]

    def versions(self) -> dict[str, int]:
        return {k: v.version for k, v in sorted(self.entries.items())}


def load_registry(directory: str | Path) -> Registry:
    directory = Path(directory)
    entries: dict[str, Embodiment] = {}
    hashes: dict[str, str] = {}
    for path in sorted(directory.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text())
        emb = Embodiment.model_validate(raw)
        if emb.id != path.stem:
            raise ValueError(f"{path}: id {emb.id!r} must match file name")
        entries[emb.id] = emb
        hashes[path.name] = sha256_file(path)
    if not entries:
        raise ValueError(f"no embodiments found in {directory}")
    return Registry(entries, hashes)
