"""Configuration and transform loading helpers for ur5_graspgenx."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML file {path}")
    return data


def save_yaml(path: str | Path, data: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def build_flange_to_gripper_transform(
    z_mount_offset_m: float, yaw_mount_offset_deg: float
) -> np.ndarray:
    """Return 4x4 T_flange_gripper mapping gripper base_link into UR5 tool0 flange."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("z", yaw_mount_offset_deg, degrees=True).as_matrix()
    T[2, 3] = float(z_mount_offset_m)
    return T


def load_calibration(path: str | Path) -> Dict[str, Any]:
    """Load calibration YAML and parse T_base_cam as a (4, 4) float64 numpy array."""
    cal = load_yaml(path)
    T = np.asarray(cal["T_base_cam"], dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"T_base_cam must be 4x4, got {T.shape}")
    cal["T_base_cam"] = T
    return cal


def ur_pose_to_matrix(pose_6d: np.ndarray | list[float]) -> np.ndarray:
    """Convert UR5 pose [x, y, z, rx, ry, rz] (meters, axis-angle rad) to 4x4 SE(3)."""
    p = np.asarray(pose_6d, dtype=np.float64).reshape(6)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = p[:3]
    T[:3, :3] = Rotation.from_rotvec(p[3:]).as_matrix()
    return T


def matrix_to_ur_pose(T: np.ndarray) -> list[float]:
    """Convert 4x4 SE(3) matrix to UR5 pose [x, y, z, rx, ry, rz]."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) transform, got {T.shape}")
    rotvec = Rotation.from_matrix(T[:3, :3]).as_rotvec()
    return [
        float(T[0, 3]),
        float(T[1, 3]),
        float(T[2, 3]),
        float(rotvec[0]),
        float(rotvec[1]),
        float(rotvec[2]),
    ]
