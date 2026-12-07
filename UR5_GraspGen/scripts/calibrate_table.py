#!/usr/bin/env python3
"""Calibrate tabletop plane height/normal in the UR5 base frame.

Park the UR5 outside the D435 view, clear objects from the table, and run:
    python scripts/calibrate_table.py \
        --robot-config config/robot.yaml \
        --calibration config/calibration.yaml \
        --visualize
"""

from __future__ import annotations

import argparse

import numpy as np

from ur5_graspgenx.camera import RealSenseCamera
from ur5_graspgenx.config import load_calibration, load_yaml, save_yaml
from ur5_graspgenx.segmentation import crop_workspace, fit_table_plane, transform_points


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit empty table plane in UR5 base frame")
    p.add_argument("--robot-config", type=str, default="config/robot.yaml")
    p.add_argument("--calibration", type=str, default="config/calibration.yaml")
    p.add_argument("--ransac-thresh-m", type=float, default=0.008)
    p.add_argument("--visualize", action="store_true", help="Inspect table inliers in Open3D")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    robot_cfg = load_yaml(args.robot_config)
    cal = load_calibration(args.calibration)
    if not cal.get("calibrated", False):
        print("WARNING: calibration.yaml has calibrated=false. Run calibrate_eye_to_hand.py first!")

    cam_cfg = robot_cfg["camera"]
    T_base_cam = cal["T_base_cam"]

    with RealSenseCamera(
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
        warmup_frames=cam_cfg.get("warmup_frames", 30),
        enable_filters=cam_cfg.get("enable_filters", True),
        serial_number=cam_cfg.get("serial_number"),
    ) as cam:
        frame = cam.capture(num_temporal_frames=10)

    pts_cam, cols_rgb, _ = frame.deproject(
        min_depth_m=cam_cfg.get("min_depth_m", 0.25),
        max_depth_m=cam_cfg.get("max_depth_m", 2.0),
    )
    pts_base = transform_points(pts_cam, T_base_cam)
    ws_pts, ws_cols, _ = crop_workspace(pts_base, cols_rgb, cal["workspace_bounds_m"])
    if len(ws_pts) < 500:
        raise RuntimeError(
            f"Only {len(ws_pts)} points inside workspace_bounds_m! "
            "Check T_base_cam and workspace_bounds_m in config/calibration.yaml."
        )

    normal, d, inliers = fit_table_plane(
        ws_pts, distance_threshold=args.ransac_thresh_m
    )
    inlier_pts = ws_pts[inliers]
    z_table = float(np.median(inlier_pts[:, 2]))
    tilt_deg = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))

    print(f"Table plane fit ({len(inliers)} / {len(ws_pts)} workspace points):")
    print(f"  normal    : {np.round(normal, 5)}")
    print(f"  d         : {d:.5f}")
    print(f"  z_table_m : {z_table:.4f} m (median inlier Z)")
    print(f"  tilt_deg  : {tilt_deg:.2f} deg from UR5 +Z")

    if tilt_deg > 5.0:
        print("WARNING: Table tilt > 5 deg from UR5 +Z. Double-check T_base_cam or robot mounting!")

    if args.visualize:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(ws_pts.astype(np.float64))
        colors = ws_cols.astype(np.float64) / 255.0
        colors[inliers] = np.array([0.1, 0.85, 0.2])  # highlight table inliers green
        pcd.colors = o3d.utility.Vector3dVector(colors)
        base_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.15)
        o3d.visualization.draw_geometries([pcd, base_frame], window_name="Table Plane Calibration")

    cal_raw = load_yaml(args.calibration)
    cal_raw["table"] = {
        "z_table_m": round(z_table, 5),
        "normal": [round(float(v), 6) for v in normal],
        "d": round(float(d), 6),
    }
    save_yaml(args.calibration, cal_raw)
    print(f"Saved table plane to {args.calibration}")
    print("Next step: place an ArUco marker on the table and run `python scripts/verify_calibration.py`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
