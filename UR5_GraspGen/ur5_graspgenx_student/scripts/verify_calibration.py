#!/usr/bin/env python3
"""Physical hover verification of Eye-to-Hand (T_base_cam) and T_flange_gripper.

Place a single printed ArUco marker flat on the table inside the workspace.
This script detects the marker center with the D435, transforms it into the UR5
base frame, and slowly positions the closed OnRobot RG2/RG6 fingertips 5 cm
(then optionally 1 cm) directly above the marker center so you can visually
verify XY (< 5 mm) and Z alignment before enabling autonomous grasping.

Usage:
    python scripts/verify_calibration.py \
        --robot-config config/robot.yaml \
        --calibration config/calibration.yaml \
        --marker-size-m 0.050 \
        --dry-run
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from ur5_graspgenx.camera import RealSenseCamera
from ur5_graspgenx.config import (
    build_flange_to_gripper_transform,
    load_calibration,
    load_yaml,
)
from ur5_graspgenx.ur5_controller import UR5Controller

ARUCO_DICT_MAP = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
}


def detect_single_marker_center_cam(
    color_bgr: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    marker_size_m: float,
    dict_name: str,
    target_id: int | None = None,
) -> tuple[bool, np.ndarray | None, int | None]:
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_MAP[dict_name])
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(color_bgr)
    if ids is None or len(ids) == 0:
        return False, None, None

    ids_flat = ids.reshape(-1).tolist()
    idx = 0
    if target_id is not None:
        if target_id not in ids_flat:
            return False, None, None
        idx = ids_flat.index(target_id)

    half = marker_size_m * 0.5
    obj_pts = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    img_pts = corners[idx].reshape(4, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok:
        return False, None, None
    return True, tvec.reshape(3), int(ids_flat[idx])


def make_top_down_gripper_pose(fingertip_xyz_base: np.ndarray, fingertip_depth_m: float) -> np.ndarray:
    """Build T_base_gripper pointing straight down (-Z_base) with fingertips at fingertip_xyz_base."""
    # Gripper +Z -> -Z_base, gripper +X -> +X_base, gripper +Y -> -Y_base (det = +1)
    T_base_gripper = np.eye(4, dtype=np.float64)
    T_base_gripper[:3, :3] = np.diag([1.0, -1.0, -1.0])
    # fingertip = p_gripper + T_base_gripper[:3, 2] * fingertip_depth_m
    T_base_gripper[:3, 3] = fingertip_xyz_base - T_base_gripper[:3, 2] * fingertip_depth_m
    return T_base_gripper


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hover fingertips over a table ArUco marker to verify calibration")
    p.add_argument("--robot-config", type=str, default="config/robot.yaml")
    p.add_argument("--calibration", type=str, default="config/calibration.yaml")
    p.add_argument("--marker-size-m", type=float, default=0.050)
    p.add_argument("--aruco-dict", type=str, default="DICT_5X5_100", choices=sorted(ARUCO_DICT_MAP))
    p.add_argument("--marker-id", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="Print target flange poses without moving UR5")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    robot_cfg = load_yaml(args.robot_config)
    cal = load_calibration(args.calibration)
    T_base_cam = cal["T_base_cam"]

    cam_cfg = robot_cfg["camera"]
    gripper_cfg = robot_cfg["gripper"]
    T_flange_gripper = build_flange_to_gripper_transform(
        gripper_cfg["z_mount_offset_m"], gripper_cfg["yaw_mount_offset_deg"]
    )
    T_flange_gripper_inv = np.linalg.inv(T_flange_gripper)
    fingertip_depth = float(gripper_cfg["fingertip_depth_m"])

    with RealSenseCamera(
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
        warmup_frames=cam_cfg.get("warmup_frames", 30),
        enable_filters=False,
        serial_number=cam_cfg.get("serial_number"),
    ) as cam:
        frame = cam.capture(num_temporal_frames=1)

    ok, p_cam, found_id = detect_single_marker_center_cam(
        frame.color_bgr,
        frame.intrinsics,
        frame.dist_coeffs,
        args.marker_size_m,
        args.aruco_dict,
        args.marker_id,
    )
    if not ok or p_cam is None:
        raise RuntimeError("No ArUco marker detected in D435 frame.")

    p_base = (T_base_cam[:3, :3] @ p_cam) + T_base_cam[:3, 3]
    z_table = float(cal["table"]["z_table_m"])
    print(f"Detected marker ID={found_id}:")
    print(f"  Camera frame : {np.round(p_cam, 4)} m")
    print(f"  UR5 base     : {np.round(p_base, 4)} m  (calibrated z_table={z_table:.4f} m)")

    hover_5cm_tip = p_base + np.array([0.0, 0.0, 0.05])
    hover_1cm_tip = p_base + np.array([0.0, 0.0, 0.01])

    T_flange_5cm = make_top_down_gripper_pose(hover_5cm_tip, fingertip_depth) @ T_flange_gripper_inv
    T_flange_1cm = make_top_down_gripper_pose(hover_1cm_tip, fingertip_depth) @ T_flange_gripper_inv

    print(f"  Target flange (5cm hover): {np.round(T_flange_5cm[:3, 3], 4)} m")
    print(f"  Target flange (1cm hover): {np.round(T_flange_1cm[:3, 3], 4)} m")

    if args.dry_run:
        print("[DRY-RUN] Skipping UR5 motion.")
        return 0

    with UR5Controller(robot_cfg, dry_run=False, speed_scale=0.35) as ur5:
        if not (ur5.has_ik(T_flange_5cm) and ur5.has_ik(T_flange_1cm)):
            raise RuntimeError("UR5 reports no IK solution for hover target!")

        ans = input("Close gripper and move fingertips to 5 cm above marker? [y/N]: ").strip().lower()
        if ans != "y":
            return 0
        ur5.gripper.close()
        ur5.move_l(T_flange_5cm, speed=0.05, accel=0.10)

        ans = input("Check alignment. Descend to 1 cm above marker? [y/N]: ").strip().lower()
        if ans == "y":
            ur5.move_l(T_flange_1cm, speed=0.03, accel=0.05)
            input("Verify <5mm XY alignment and ~1cm Z gap. Press Enter to retract...")
            ur5.move_l(T_flange_5cm, speed=0.05, accel=0.10)

    print("Calibration verification complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
