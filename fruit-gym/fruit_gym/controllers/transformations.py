"""Quaternion helpers used by the operational-space controllers.

The controllers use MuJoCo's quaternion convention: ``[w, x, y, z]``.
SciPy uses ``[x, y, z, w]``, so conversions stay isolated here.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a MuJoCo-style wxyz quaternion."""
    quat_xyzw = Rotation.from_matrix(np.asarray(mat).reshape(3, 3)).as_quat()
    return np.roll(quat_xyzw, 1)


def quat_to_axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert a MuJoCo-style wxyz quaternion to a rotation vector."""
    quat_xyzw = np.roll(np.asarray(quat, dtype=float), -1)
    return Rotation.from_quat(quat_xyzw).as_rotvec()


def quat_diff_active(source_quat: np.ndarray, target_quat: np.ndarray) -> np.ndarray:
    """Return active rotation from ``source_quat`` to ``target_quat`` in wxyz."""
    source = Rotation.from_quat(np.roll(np.asarray(source_quat, dtype=float), -1))
    target = Rotation.from_quat(np.roll(np.asarray(target_quat, dtype=float), -1))
    return np.roll((target * source.inv()).as_quat(), 1)
