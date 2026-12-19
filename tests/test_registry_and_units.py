import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from rh.adapters.base import convert_block, unit_factor
from rh.registry import Embodiment, Group, load_registry

from .conftest import ROOT


def test_all_registry_entries_load():
    reg = load_registry(ROOT / "registry" / "embodiments")
    assert set(reg.entries) == {"pusht_planar", "aloha_vx300s_bimanual", "franka_droid", "widowx_bridge"}
    assert reg["widowx_bridge"].state_dims == 7  # pad dropped
    assert reg["widowx_bridge"].source_state_dims == 8
    assert reg["aloha_vx300s_bimanual"].state_dims == 14


def test_registry_rejects_bad_entries():
    with pytest.raises(ValidationError):
        Group(name="g", kind="gripper", dims=1)  # no source_convention
    with pytest.raises(ValidationError):
        Group(name="g", kind="revolute", dims=2, labels=["a"])
    with pytest.raises(ValidationError):
        Group(name="g", kind="revolute", dims=1, unit="radians")  # typo in unit


def test_registry_rejects_out_of_range_pair():
    reg = load_registry(ROOT / "registry" / "embodiments")
    raw = reg["pusht_planar"].model_dump()
    raw["action"]["action_state_relation"]["pairs"].append({"action": 5, "state": 0, "kind": "absolute"})
    with pytest.raises(ValidationError):
        Embodiment.model_validate(raw)


@given(st.lists(st.floats(-1000, 1000), min_size=1, max_size=20))
def test_unit_round_trip(xs):
    x = np.asarray(xs)
    assert np.allclose(x * unit_factor("deg", "rad") * unit_factor("rad", "deg"), x)
    assert np.allclose(x * unit_factor("mm", "m") * unit_factor("m", "mm"), x)


def test_convert_block_gripper_flip_and_padding():
    groups = [Group(name="p", kind="position", dims=1, unit="m", source_unit="mm"),
              Group(name="pad", kind="padding", dims=1),
              Group(name="g", kind="gripper", dims=1, source_convention="1=closed", source_range=(0.0, 2.0))]
    out = convert_block(np.array([[1000.0, 0.0, 2.0], [500.0, 0.0, 0.0]]), groups)
    assert out.shape == (2, 2)
    assert np.allclose(out, [[1.0, 0.0], [0.5, 1.0]])
