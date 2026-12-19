"""Quaternion and angle utilities. Canonical quaternion = scalar-last xyzw (scipy)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

F64 = npt.NDArray[np.float64]

_EULER_SEQ = {
    "euler_xyz_extrinsic": "xyz",
    "euler_xyz_intrinsic": "XYZ",
    "euler_zyx_extrinsic": "zyx",
}


def wrap_to_pi(x: npt.ArrayLike) -> F64:
    """Map angles to (-pi, pi]."""
    a = np.asarray(x, dtype=np.float64)
    return np.asarray(-(np.mod(-a + np.pi, 2 * np.pi) - np.pi), dtype=np.float64)


def make_continuous(q: npt.ArrayLike) -> F64:
    """Flip signs so consecutive quaternions have non-negative dot product.

    Continuity, not hemisphere (w >= 0): hemisphere canonicalisation introduces
    artificial jumps when w crosses zero, which breaks finite differences.
    """
    out = np.array(q, dtype=np.float64, copy=True)
    if out.ndim != 2 or out.shape[1] != 4 or len(out) == 0:
        return out
    for t in range(1, len(out)):
        if np.dot(out[t], out[t - 1]) < 0:
            out[t] = -out[t]
    return out


def normalize(q: npt.ArrayLike) -> F64:
    a = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.asarray(a / np.where(n == 0, 1.0, n), dtype=np.float64)


def to_quat_xyzw(values: npt.ArrayLike, repr_: str) -> F64:
    """Convert an orientation block (N, k) in `repr_` to unit quaternions (N, 4) xyzw."""
    v = np.asarray(values, dtype=np.float64)
    if repr_ in _EULER_SEQ:
        q = Rotation.from_euler(_EULER_SEQ[repr_], v).as_quat()
    elif repr_ == "quat_xyzw":
        q = normalize(v)
    elif repr_ == "quat_wxyz":
        q = normalize(v[:, [1, 2, 3, 0]])
    else:
        raise ValueError(f"unknown rotation_repr {repr_!r}")
    return make_continuous(np.asarray(q, dtype=np.float64))


def euler_seq(repr_: str) -> str:
    return _EULER_SEQ[repr_]


def angular_steps(q: npt.ArrayLike) -> F64:
    """Geodesic angle (rad) between consecutive unit quaternions; sign-invariant."""
    a = normalize(q)
    if len(a) < 2:
        return np.zeros(0)
    d = np.abs(np.sum(a[1:] * a[:-1], axis=1)).clip(0.0, 1.0)
    return np.asarray(2.0 * np.arccos(d), dtype=np.float64)


def geodesic(q1: npt.ArrayLike, q2: npt.ArrayLike) -> F64:
    """Per-row geodesic angle between two quaternion arrays."""
    a, b = normalize(q1), normalize(q2)
    d = np.abs(np.sum(a * b, axis=-1)).clip(0.0, 1.0)
    return np.asarray(2.0 * np.arccos(d), dtype=np.float64)
