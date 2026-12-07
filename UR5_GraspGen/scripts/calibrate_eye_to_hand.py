#!/usr/bin/env python3
"""Eye-to-Hand calibration (static D435 -> UR5 base) using a ChArUco board.

Usage:
    # 1) Generate a printable ChArUco board image (measure printed square size!):
    python scripts/calibrate_eye_to_hand.py --generate-board charuco_5x7.png

    # 2) Attach board rigidly to UR5 flange / closed RG2 jaws, ensure UR5 TCP is
    #    zeroed ([0,0,0,0,0,0]), and run interactive collection (15-25 diverse poses):
    python scripts/calibrate_eye_to_hand.py \
        --robot-config config/robot.yaml \
        --calibration-out config/calibration.yaml \
        --square-size-m 0.030 --marker-size-m 0.022
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ur5_graspgenx.camera import RealSenseCamera
from ur5_graspgenx.config import load_yaml, save_yaml, ur_pose_to_matrix

ARUCO_DICT_MAP = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
}


def make_charuco_board(
    squares_x: int,
    squares_y: int,
    square_size_m: float,
    marker_size_m: float,
    dict_name: str,
):
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_MAP[dict_name])
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_size_m, marker_size_m, aruco_dict
    )
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def detect_charuco_pose(
    image_bgr: np.ndarray,
    board,
    detector,
    K: np.ndarray,
    dist: np.ndarray,
    min_corners: int = 6,
) -> Tuple[bool, np.ndarray | None, np.ndarray, int]:
    """Detect ChArUco board and return (ok, T_cam_board, annotated_bgr, num_corners)."""
    vis = image_bgr.copy()
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)

    if marker_ids is not None and len(marker_ids) > 0:
        cv2.aruco.drawDetectedMarkers(vis, marker_corners, marker_ids)

    n_corners = 0 if charuco_ids is None else len(charuco_ids)
    if charuco_corners is None or charuco_ids is None or n_corners < min_corners:
        return False, None, vis, n_corners

    cv2.aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids)
    obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
    if obj_pts is None or len(obj_pts) < min_corners:
        return False, None, vis, n_corners

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)
    if not ok:
        return False, None, vis, n_corners

    cv2.drawFrameAxes(vis, K, dist, rvec, tvec, 0.08)
    R, _ = cv2.Rodrigues(rvec)
    T_cam_board = np.eye(4, dtype=np.float64)
    T_cam_board[:3, :3] = R
    T_cam_board[:3, 3] = tvec.reshape(3)
    return True, T_cam_board, vis, n_corners


def solve_eye_to_hand(
    T_base_flange_list: List[np.ndarray],
    T_cam_board_list: List[np.ndarray],
    method: int = cv2.CALIB_HAND_EYE_PARK,
) -> Tuple[np.ndarray, float, float]:
    """Solve Eye-to-Hand calibration returning (T_base_cam, trans_std_m, rot_std_deg).

    OpenCV's calibrateHandEye expects Eye-in-Hand inputs (T_base_gripper).
    For Eye-to-Hand (fixed camera, target on flange), invert each robot pose to
    T_flange_base = inv(T_base_flange); OpenCV then returns T_base_cam directly.
    """
    R_flange2base_inv = []
    t_flange2base_inv = []
    R_board2cam = []
    t_board2cam = []

    for T_bf, T_cb in zip(T_base_flange_list, T_cam_board_list):
        T_fb = np.linalg.inv(T_bf)
        R_flange2base_inv.append(T_fb[:3, :3])
        t_flange2base_inv.append(T_fb[:3, 3].reshape(3, 1))
        R_board2cam.append(T_cb[:3, :3])
        t_board2cam.append(T_cb[:3, 3].reshape(3, 1))

    R_bc, t_bc = cv2.calibrateHandEye(
        R_flange2base_inv,
        t_flange2base_inv,
        R_board2cam,
        t_board2cam,
        method=method,
    )
    T_base_cam = np.eye(4, dtype=np.float64)
    T_base_cam[:3, :3] = R_bc
    T_base_cam[:3, 3] = t_bc.reshape(3)

    # Evaluate consistency: T_flange_board[i] = inv(T_base_flange[i]) @ T_base_cam @ T_cam_board[i]
    implied_t = []
    implied_R = []
    for T_bf, T_cb in zip(T_base_flange_list, T_cam_board_list):
        T_fb_board = np.linalg.inv(T_bf) @ T_base_cam @ T_cb
        implied_t.append(T_fb_board[:3, 3])
        implied_R.append(T_fb_board[:3, :3])

    implied_t_arr = np.asarray(implied_t)
    t_mean = implied_t_arr.mean(axis=0)
    trans_err_m = np.linalg.norm(implied_t_arr - t_mean, axis=1)
    trans_std_m = float(np.sqrt(np.mean(trans_err_m**2)))

    R_mean = Rotation.from_matrix(implied_R).mean().as_matrix()
    rot_errs_deg = [
        float(np.degrees(np.linalg.norm(Rotation.from_matrix(R_mean.T @ R_i).as_rotvec())))
        for R_i in implied_R
    ]
    rot_std_deg = float(np.sqrt(np.mean(np.square(rot_errs_deg))))
    return T_base_cam, trans_std_m, rot_std_deg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Eye-to-Hand ChArUco calibration (D435 -> UR5 base)")
    p.add_argument("--robot-config", type=str, default="config/robot.yaml")
    p.add_argument(
        "--robot-ip",
        type=str,
        default="10.23.9.116",
        help="UR5 IP address (defaults to 10.23.9.116; overrides config/robot.yaml if set)",
    )
    p.add_argument("--calibration-out", type=str, default="config/calibration.yaml")
    p.add_argument("--squares-x", type=int, default=5)
    p.add_argument("--squares-y", type=int, default=7)
    p.add_argument("--square-size-m", type=float, default=0.030)
    p.add_argument("--marker-size-m", type=float, default=0.022)
    p.add_argument("--aruco-dict", type=str, default="DICT_5X5_100", choices=sorted(ARUCO_DICT_MAP))
    p.add_argument(
        "--generate-board",
        type=str,
        default=None,
        help="Generate printable ChArUco PNG image at this path and exit",
    )
    p.add_argument("--min-samples", type=int, default=12)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    board, detector = make_charuco_board(
        args.squares_x, args.squares_y, args.square_size_m, args.marker_size_m, args.aruco_dict
    )

    if args.generate_board:
        # 300 DPI sizing from physical square dimensions
        dpi = 300
        px_per_m = dpi / 0.0254
        w_px = int(round(args.squares_x * args.square_size_m * px_per_m))
        h_px = int(round(args.squares_y * args.square_size_m * px_per_m))
        img = board.generateImage((w_px, h_px), marginSize=40, borderBits=1)
        out = Path(args.generate_board)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        print(
            f"Saved ChArUco board ({args.squares_x}x{args.squares_y}, "
            f"square={args.square_size_m*1000:.1f}mm, marker={args.marker_size_m*1000:.1f}mm) to {out}"
        )
        print("IMPORTANT: Print at 100% scale (no fit-to-page) and verify square size with a ruler!")
        return 0

    robot_cfg = load_yaml(args.robot_config)
    cam_cfg = robot_cfg["camera"]
    ur5_ip = args.robot_ip or robot_cfg["robot"]["ip"]

    import rtde_receive

    print(f"Connecting to UR5 RTDEReceiveInterface at {ur5_ip} ...")
    print("IMPORTANT: Ensure active UR5 TCP on teach pendant is [0, 0, 0, 0, 0, 0] (flange frame)!")
    rtde_r = rtde_receive.RTDEReceiveInterface(ur5_ip)

    T_base_flange_samples: List[np.ndarray] = []
    T_cam_board_samples: List[np.ndarray] = []

    with RealSenseCamera(
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
        warmup_frames=cam_cfg.get("warmup_frames", 30),
        enable_filters=False,
        serial_number=cam_cfg.get("serial_number"),
    ) as cam:
        K = cam.intrinsics
        dist = cam.dist_coeffs
        print("Camera ready.")
        print("Controls: [SPACE]=capture sample  [d]=delete last  [s]=solve & save  [q]=quit")
        print("Collect 15-25 poses with LARGE roll/pitch/yaw tilts across the workspace.")

        win = "Eye-to-Hand ChArUco Calibration"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        while True:
            frame = cam.capture(num_temporal_frames=1)
            ok, T_cb, vis, n_corners = detect_charuco_pose(
                frame.color_bgr, board, detector, K, dist
            )
            status_color = (0, 255, 0) if ok else (0, 0, 255)
            cv2.putText(
                vis,
                f"Samples: {len(T_base_flange_samples)} (min {args.min_samples}) | "
                f"Corners: {n_corners} | Pose OK: {ok}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                status_color,
                2,
            )
            cv2.putText(
                vis,
                "[SPACE] capture  [d] undo  [s] solve & save  [q] quit",
                (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            cv2.imshow(win, vis)
            key = cv2.waitKey(20) & 0xFF

            if key == ord(" "):
                if not ok or T_cb is None:
                    print("Board not clearly detected; reposition and retry.")
                    continue
                pose_6d = rtde_r.getActualTCPPose()
                T_bf = ur_pose_to_matrix(pose_6d)
                T_base_flange_samples.append(T_bf)
                T_cam_board_samples.append(T_cb)
                print(
                    f"Captured sample #{len(T_base_flange_samples)}: "
                    f"flange xyz={np.round(T_bf[:3, 3], 4)} board_z={T_cb[2, 3]:.3f}m"
                )
            elif key == ord("d") and T_base_flange_samples:
                T_base_flange_samples.pop()
                T_cam_board_samples.pop()
                print(f"Deleted last sample. Remaining: {len(T_base_flange_samples)}")
            elif key == ord("s"):
                if len(T_base_flange_samples) < max(4, args.min_samples):
                    print(f"Need at least {args.min_samples} samples (have {len(T_base_flange_samples)}).")
                    continue
                break
            elif key in (ord("q"), 27):
                cv2.destroyAllWindows()
                rtde_r.disconnect()
                print("Aborted without saving.")
                return 1

        cv2.destroyAllWindows()
    rtde_r.disconnect()

    methods = [
        ("PARK", cv2.CALIB_HAND_EYE_PARK),
        ("TSAI", cv2.CALIB_HAND_EYE_TSAI),
        ("HORAUD", cv2.CALIB_HAND_EYE_HORAUD),
    ]
    results = {}
    print("\n--- Eye-to-Hand Calibration Comparison ---")
    for name, m in methods:
        T_bc, t_rmse, r_rmse = solve_eye_to_hand(
            T_base_flange_samples, T_cam_board_samples, method=m
        )
        results[name] = (T_bc, t_rmse, r_rmse)
        print(
            f"  {name:7s}: t_base_cam={np.round(T_bc[:3, 3], 4)}  "
            f"consistency RMSE: {t_rmse*1000:.2f} mm, {r_rmse:.2f} deg"
        )

    best_name = "PARK"
    T_base_cam, trans_rmse, rot_rmse = results[best_name]
    print(f"\nSelected {best_name} solution:")
    print(np.array2string(T_base_cam, precision=5, suppress_small=True))
    if trans_rmse > 0.006 or rot_rmse > 1.5:
        print(
            "WARNING: Residual error exceeds 6mm / 1.5deg. Check that TCP was zeroed, "
            "board did not slip, and poses had strong rotation diversity."
        )

    cal_path = Path(args.calibration_out)
    cal_data = load_yaml(cal_path) if cal_path.exists() else {}
    cal_data["calibrated"] = True
    cal_data["T_base_cam"] = [[float(v) for v in row] for row in T_base_cam]
    cal_data["hand_eye_stats"] = {
        "method": best_name,
        "num_poses": len(T_base_flange_samples),
        "translation_std_m": round(trans_rmse, 6),
        "rotation_std_deg": round(rot_rmse, 3),
    }
    save_yaml(cal_path, cal_data)
    print(f"\nSaved T_base_cam to {cal_path}")
    print("Next step: run `python scripts/calibrate_table.py` with the arm parked out of view.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
