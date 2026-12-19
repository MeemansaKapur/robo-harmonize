import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.spatial.transform import Rotation

from rh.quat import angular_steps, geodesic, make_continuous, normalize, to_quat_xyzw, wrap_to_pi

quats = arrays(np.float64, st.tuples(st.integers(2, 40), st.just(4)),
               elements=st.floats(-1, 1, allow_nan=False)).filter(lambda a: (np.linalg.norm(a, axis=1) > 1e-3).all())


@given(quats)
def test_continuity_only_flips_signs(q):
    q = normalize(q)
    c = make_continuous(q)
    same = np.isclose(c, q).all(1) | np.isclose(c, -q).all(1)
    assert same.all()
    assert (np.sum(c[1:] * c[:-1], axis=1) >= -1e-12).all()
    assert np.allclose(np.linalg.norm(c, axis=1), 1.0)


@given(quats)
def test_angular_steps_sign_invariant(q):
    q = normalize(q)
    flipped = q * np.where(np.arange(len(q)) % 2 == 0, 1, -1)[:, None]
    assert np.allclose(angular_steps(q), angular_steps(flipped), atol=1e-6)


@settings(max_examples=50)
@given(arrays(np.float64, st.tuples(st.integers(1, 20), st.just(3)), elements=st.floats(-3.1, 3.1)))
def test_euler_to_quat_matches_scipy(e):
    q = to_quat_xyzw(e, "euler_xyz_extrinsic")
    ref = Rotation.from_euler("xyz", e).as_quat()
    assert np.allclose(geodesic(q, ref), 0.0, atol=1e-6)


@given(st.floats(-100, 100))
def test_wrap_to_pi_range(x):
    w = float(wrap_to_pi(x))
    assert -np.pi < w <= np.pi + 1e-12
    assert np.isclose(np.cos(w), np.cos(x), atol=1e-9) and np.isclose(np.sin(w), np.sin(x), atol=1e-9)


def test_wxyz_input_converts():
    q = np.array([[0.0, 0.0, 0.0, 1.0]])  # identity as xyzw
    assert np.allclose(to_quat_xyzw(q[:, [3, 0, 1, 2]], "quat_wxyz"), q)
