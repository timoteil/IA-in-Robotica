#!/usr/bin/env python3
"""End-to-end RealSense D435 -> Remote GraspGenX -> UR5 + OnRobot RG2/RG6 runner.

Prerequisites:
    1) Connect to the lab Wi-Fi ("Robotica") and confirm server.host in config/robot.yaml
       points to the instructor's GraspGenX relay (default: 10.23.9.60:5556).
    2) Set robot.ip and gripper.compute_box.host in config/robot.yaml to your UR5 IP.
    3) Calibrate once (or copy your station's calibration.yaml):
         python scripts/calibrate_eye_to_hand.py
         python scripts/calibrate_table.py
         python scripts/verify_calibration.py

Examples:
    # Verify connection to the GraspGenX server (no robot/camera needed):
    python scripts/smoke_test_server.py --host 10.23.9.60 --port 5556

    # Safe dry-run with Open3D 3D grasp preview (no robot motion):
    python scripts/run_grasp_loop.py --dry-run

    # Live continuous loop with interactive object selection:
    python scripts/run_grasp_loop.py --auto --select-object --park-first --no-preview
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Optional

import numpy as np

from ur5_graspgenx.camera import RealSenseCamera
from ur5_graspgenx.client import GRIPPER_SWEEP_PRESETS, RemoteGraspGenXClient
from ur5_graspgenx.config import (
    build_flange_to_gripper_transform,
    load_calibration,
    load_yaml,
)
from ur5_graspgenx.grasp_selector import SelectedGrasp, rank_feasible_grasps
from ur5_graspgenx.segmentation import (
    SegmentedObject,
    segment_tabletop_objects,
    select_object_interactive,
)
from ur5_graspgenx.ur5_controller import UR5Controller

logger = logging.getLogger("run_grasp_loop")


def _make_gripper_wireframe(
    T_base_gripper: np.ndarray,
    jaw_width: float,
    fingertip_depth: float,
    color: list[float],
):
    """Build an Open3D LineSet fork depicting a 2-finger parallel/revolute gripper."""
    import open3d as o3d

    hw = jaw_width * 0.5
    d_base = max(0.0, fingertip_depth - 0.05)
    pts_local = np.array(
        [
            [0.0, 0.0, 0.0],              # 0: gripper base origin
            [0.0, 0.0, d_base],           # 1: palm center
            [-hw, 0.0, d_base],           # 2: left knuckle
            [hw, 0.0, d_base],            # 3: right knuckle
            [-hw, 0.0, fingertip_depth],  # 4: left fingertip
            [hw, 0.0, fingertip_depth],   # 5: right fingertip
        ],
        dtype=np.float64,
    )
    pts_world = (pts_local @ T_base_gripper[:3, :3].T) + T_base_gripper[:3, 3]
    lines = [[0, 1], [2, 3], [2, 4], [3, 5]]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(pts_world)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector([color] * len(lines))
    return ls


def preview_grasp_open3d(
    scene_pts_base: np.ndarray,
    scene_colors_rgb: np.ndarray,
    target_obj: SegmentedObject,
    selected: Optional[SelectedGrasp],
    gripper_model: str,
    fingertip_depth: float,
    other_feasible: Optional[list[SelectedGrasp]] = None,
    raw_grasps: Optional[np.ndarray] = None,
    raw_scores: Optional[np.ndarray] = None,
    preview_raw_n: int = 0,
) -> None:
    """Open an interactive Open3D window showing scene, target object, and candidate grasps."""
    import open3d as o3d

    geoms = []

    scene_pcd = o3d.geometry.PointCloud()
    scene_pcd.points = o3d.utility.Vector3dVector(scene_pts_base.astype(np.float64))
    scene_pcd.colors = o3d.utility.Vector3dVector(scene_colors_rgb.astype(np.float64) / 255.0)
    geoms.append(scene_pcd)

    obj_pcd = o3d.geometry.PointCloud()
    obj_pcd.points = o3d.utility.Vector3dVector(target_obj.points_base.astype(np.float64))
    obj_pcd.paint_uniform_color([0.1, 0.65, 1.0])
    geoms.append(obj_pcd)

    jaw_width = float(
        GRIPPER_SWEEP_PRESETS.get(gripper_model, {}).get("extents_open", [0.102])[0]
    )

    # Optional raw GraspGenX proposals (before filtering) in muted red/magenta
    n_raw_shown = 0
    if raw_grasps is not None and len(raw_grasps) > 0 and preview_raw_n > 0:
        if raw_scores is not None and len(raw_scores) == len(raw_grasps):
            raw_order = np.argsort(-raw_scores)[:preview_raw_n]
        else:
            raw_order = np.arange(min(preview_raw_n, len(raw_grasps)))
        for idx in raw_order:
            geoms.append(
                _make_gripper_wireframe(
                    np.asarray(raw_grasps[idx], dtype=np.float64),
                    jaw_width,
                    fingertip_depth,
                    [0.85, 0.25, 0.35],
                )
            )
            n_raw_shown += 1

    # Other ranked feasible grasps (#2..#K) in cyan -> yellow gradient
    others = other_feasible or []
    n_other = len(others)
    for i, cand in enumerate(others):
        frac = i / max(1, n_other - 1) if n_other > 1 else 0.0
        col = [0.15 + 0.80 * frac, 0.85, 0.90 * (1.0 - frac)]  # cyan -> yellow
        geoms.append(
            _make_gripper_wireframe(
                cand.T_base_gripper, jaw_width, fingertip_depth, col
            )
        )

    base_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.12)
    geoms.append(base_frame)

    if selected is not None:
        geoms.append(
            _make_gripper_wireframe(
                selected.T_base_gripper, jaw_width, fingertip_depth, [0.0, 0.95, 0.1]
            )
        )
        geoms.append(
            _make_gripper_wireframe(
                selected.T_base_gripper_pre, jaw_width, fingertip_depth, [1.0, 0.60, 0.0]
            )
        )
        grasp_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.06)
        grasp_frame.transform(selected.T_base_gripper)
        geoms.append(grasp_frame)

    legend = ["blue = target object"]
    if selected is not None:
        legend.extend(["green = #1 selected grasp", "orange = pre-grasp"])
    if n_other > 0:
        legend.append(f"cyan->yellow = {n_other} other feasible grasp(s)")
    if n_raw_shown > 0:
        legend.append(f"red = top {n_raw_shown} raw GraspGenX proposals")
    print("Open3D preview: " + ", ".join(legend) + ".")
    print("Close the Open3D window to continue...")
    o3d.visualization.draw_geometries(geoms, window_name="GraspGenX Plan Preview (UR5 Base Frame)")


def _print_ranked_grasps(ranked: list[SelectedGrasp]) -> None:
    if not ranked:
        return
    print(f"\nTop {len(ranked)} feasible grasp(s):")
    print("  #  |  rank  | score | branch | tilt(deg) | backoff(mm) | wrist(deg) | tip XYZ (m)")
    print("  ---+--------+-------+--------+-----------+-------------+------------+---------------------------")
    for i, g in enumerate(ranked, start=1):
        tip_s = np.array2string(np.round(g.fingertip_pos_base, 3), separator=", ")
        print(
            f"  {i:2d} | {g.rank_score:6.3f} | {g.score:5.3f} | {g.branch_tag:6s} | "
            f"{g.approach_tilt_deg:9.1f} | {g.table_backoff_m * 1000.0:11.1f} | "
            f"{g.wrist_rotation_deg:10.1f} | {tip_s}"
        )
    print()


def _pick_grasp_interactive(
    ranked: list[SelectedGrasp],
    scene_pts_base: np.ndarray,
    scene_colors_rgb: np.ndarray,
    target_obj: SegmentedObject,
    gripper_model: str,
    fingertip_depth: float,
) -> Optional[SelectedGrasp]:
    """Let operator inspect or choose any grasp #1..#K from the ranked feasible list."""
    while True:
        ans = input(
            f"Choose grasp [1-{len(ranked)}, Enter=1, 'v N' to preview #N alone, q=skip]: "
        ).strip().lower()
        if ans == "":
            return ranked[0]
        if ans in ("q", "quit", "n", "skip"):
            return None
        if ans.startswith("v"):
            parts = ans.split()
            if len(parts) == 2 and parts[1].isdigit():
                idx = int(parts[1]) - 1
                if 0 <= idx < len(ranked):
                    preview_grasp_open3d(
                        scene_pts_base,
                        scene_colors_rgb,
                        target_obj,
                        ranked[idx],
                        gripper_model,
                        fingertip_depth,
                    )
                    continue
            print("Usage: v <number> (e.g. 'v 3')")
            continue
        if ans.isdigit():
            idx = int(ans) - 1
            if 0 <= idx < len(ranked):
                return ranked[idx]
        print(f"Please enter a number 1..{len(ranked)}, 'v <num>', Enter, or q.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RealSense -> Remote H200 GraspGenX -> UR5 grasping")
    p.add_argument("--robot-config", type=str, default="config/robot.yaml")
    p.add_argument("--calibration", type=str, default="config/calibration.yaml")
    p.add_argument("--dry-run", action="store_true", help="Do not move UR5 or actuate gripper")
    p.add_argument(
        "--offline-ur5",
        action="store_true",
        help="Skip connecting to UR5 RTDE entirely (implies --dry-run, useful for camera+server tests)",
    )
    p.add_argument("--confirm", action="store_true", help="Ask y/N confirmation before each motion step")
    p.add_argument("--auto", action="store_true", help="Loop continuously without per-cycle prompt")
    p.add_argument("--select-object", action="store_true", help="Click target object in RGB window")
    p.add_argument("--no-preview", action="store_true", help="Skip Open3D 3D grasp preview")
    p.add_argument(
        "--preview-topk",
        type=int,
        default=15,
        help="Number of top-ranked feasible grasps to show in Open3D preview (0 = only #1; default 15)",
    )
    p.add_argument(
        "--preview-raw",
        type=int,
        default=0,
        help="Also overlay top-N raw unfiltered GraspGenX proposals in red (auto-shows 20 if 0 pass filtering)",
    )
    p.add_argument(
        "--pick-grasp",
        action="store_true",
        help="Interactively choose which ranked feasible grasp (#1..#K) to execute (or 'v N' to preview alone)",
    )
    p.add_argument("--no-place", action="store_true", help="Stop after lifting object (skip place pose)")
    p.add_argument("--speed", type=float, default=1.0, help="Speed scale factor in (0.05, 1.0]")
    p.add_argument("--park-first", action="store_true", help="Move UR5 to park pose before capturing")
    return p.parse_args()


def _extract_obstacle_points(
    scene_pts_base: np.ndarray,
    target_pts_base: np.ndarray,
    calibration: dict,
    seg_cfg: dict,
    target_exclusion_radius_m: float = 0.012,
) -> np.ndarray:
    """Return above-table scene points belonging to neighbouring objects / clutter."""
    from scipy.spatial import cKDTree

    if len(scene_pts_base) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    table_cfg = calibration["table"]
    n_table = np.asarray(table_cfg.get("normal", [0.0, 0.0, 1.0]), dtype=np.float64)
    n_table = n_table / np.linalg.norm(n_table)
    if n_table[2] < 0:
        n_table = -n_table
    d_table = (
        float(table_cfg["d"])
        if table_cfg.get("d") is not None
        else -float(table_cfg["z_table_m"])
    )
    table_margin = float(seg_cfg.get("table_margin_m", 0.012))

    above = (scene_pts_base.astype(np.float64) @ n_table + d_table) > table_margin
    above_pts = scene_pts_base[above]
    if len(above_pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    # Keep only points within 40 cm of the target object for fast collision checking
    centroid = target_pts_base.mean(axis=0)
    near_mask = np.linalg.norm(above_pts - centroid, axis=1) <= 0.40
    above_pts = above_pts[near_mask]
    if len(above_pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    # Exclude points belonging to the target object itself
    tree = cKDTree(target_pts_base.astype(np.float64))
    dists, _ = tree.query(above_pts.astype(np.float64), k=1)
    obs = above_pts[dists > target_exclusion_radius_m]
    return np.ascontiguousarray(obs, dtype=np.float32)


def _prompt_step(step_desc: str) -> bool:
    ans = input(f"[CONFIRM] {step_desc} — proceed? [y/N]: ").strip().lower()
    return ans == "y"


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    dry_run = bool(args.dry_run or args.offline_ur5)

    robot_cfg = load_yaml(args.robot_config)
    cal = load_calibration(args.calibration)

    if not cal.get("calibrated", False) and not dry_run:
        raise RuntimeError(
            f"{args.calibration} has calibrated=false. Run calibration scripts first "
            "(or pass --dry-run for testing)."
        )

    srv_cfg = robot_cfg["server"]
    cam_cfg = robot_cfg["camera"]
    gripper_cfg = robot_cfg["gripper"]
    seg_cfg = robot_cfg["segmentation"]
    grasp_cfg = robot_cfg["grasp"]

    T_base_cam = cal["T_base_cam"]
    T_flange_gripper = build_flange_to_gripper_transform(
        gripper_cfg["z_mount_offset_m"], gripper_cfg["yaw_mount_offset_deg"]
    )
    gripper_model = str(gripper_cfg["model"])
    fingertip_depth = float(gripper_cfg["fingertip_depth_m"])

    # 1) Connect to remote H200 GraspGenX server (via SSH tunnel on localhost:5556)
    client = RemoteGraspGenXClient(
        host=srv_cfg["host"],
        port=int(srv_cfg["port"]),
        timeout_ms=int(srv_cfg.get("timeout_ms", 60_000)),
    )
    client.connect()
    health = client.health()
    meta = client.metadata()
    logger.info(
        "Connected to GraspGenX server %s (health=%s, backend=%s)",
        client.address,
        health.get("status"),
        meta.get("precision", {}).get("backend"),
    )

    fast_inference = bool(meta.get("precision", {}).get("fast_inference", False))
    moe_kwargs: dict = {}
    for key in (
        "moe_obb_density",
        "moe_obb_position_spacing_cm",
        "moe_num_yaws",
        "moe_z_offsets_cm",
        "moe_obb_mode",
        "moe_skip_obb_rule",
    ):
        if srv_cfg.get(key) is not None:
            moe_kwargs[key] = srv_cfg[key]
    if fast_inference and moe_kwargs:
        logger.warning(
            "Server is running native C++ fast-inference; ignoring custom moe_* overrides %s.",
            sorted(moe_kwargs),
        )
        moe_kwargs = {}

    # 2) Optionally connect to UR5
    ur5: Optional[UR5Controller] = None
    if not args.offline_ur5:
        ur5 = UR5Controller(
            robot_cfg,
            dry_run=dry_run,
            read_only=False,
            speed_scale=args.speed,
        )
        ur5.connect()

    try:
        with RealSenseCamera(
            width=cam_cfg["width"],
            height=cam_cfg["height"],
            fps=cam_cfg["fps"],
            warmup_frames=cam_cfg.get("warmup_frames", 30),
            enable_filters=cam_cfg.get("enable_filters", True),
            serial_number=cam_cfg.get("serial_number"),
        ) as cam:
            while True:
                if args.park_first and ur5 is not None and not dry_run:
                    ur5.move_to_park()
                    time.sleep(0.3)

                logger.info("Capturing aligned D435 frame...")
                frame = cam.capture()
                pts_cam, cols_rgb, _ = frame.deproject(
                    min_depth_m=cam_cfg.get("min_depth_m", 0.25),
                    max_depth_m=cam_cfg.get("max_depth_m", 2.0),
                )

                objects, scene_pts_base, scene_cols_rgb = segment_tabletop_objects(
                    pts_cam,
                    cols_rgb,
                    T_base_cam,
                    cal,
                    seg_cfg,
                    min_object_points=int(grasp_cfg.get("min_object_points", 100)),
                )
                if not objects:
                    logger.warning("No tabletop objects segmented inside workspace_bounds_m.")
                    if not args.auto:
                        break
                    time.sleep(1.0)
                    continue

                logger.info("Found %d segmented tabletop object(s).", len(objects))
                if args.select_object:
                    target_obj = select_object_interactive(
                        frame.color_bgr, objects, T_base_cam, frame.intrinsics
                    )
                    if target_obj is None:
                        logger.info("Object selection cancelled.")
                        break
                else:
                    target_obj = objects[0]

                logger.info(
                    "Sending object ID=%d (%d pts, centroid=%s) to H200 GraspGenX...",
                    target_obj.instance_id,
                    len(target_obj.points_base),
                    np.round(target_obj.centroid_base, 3),
                )
                t0 = time.monotonic()
                grasps, scores, tags, infer_ms = client.infer_object(
                    target_obj.points_base,
                    gripper_model=gripper_model,
                    planner=str(srv_cfg.get("planner", "graspmoe")),
                    num_grasps=int(srv_cfg.get("num_grasps", 300)),
                    grasp_threshold=-1.0,  # let select_best_grasp apply threshold & log stats
                    topk_num_grasps=int(srv_cfg.get("topk_num_grasps", -1)),
                    **moe_kwargs,
                )
                rtt_ms = (time.monotonic() - t0) * 1000.0
                n_diff = sum(1 for t in tags if t == "diff")
                n_obb = sum(1 for t in tags if t == "obb")
                logger.info(
                    "Received %d candidate grasps (diff=%d, obb=%d, H200 infer=%.1f ms, total RTT=%.1f ms)",
                    len(grasps),
                    n_diff,
                    n_obb,
                    infer_ms,
                    rtt_ms,
                )

                current_flange = ur5.get_flange_pose() if ur5 is not None else None
                ik_fn = ur5.has_ik if ur5 is not None else None

                # Build neighbouring-obstacle point cloud: all above-table workspace points
                # that are > 1 cm away from the target object (catches neighbour objects, walls, box rims).
                obstacle_pts = _extract_obstacle_points(
                    scene_pts_base, target_obj.points_base, cal, seg_cfg
                )

                want_k = 1
                if (not args.no_preview and args.preview_topk > 1) or args.pick_grasp:
                    want_k = max(1, int(args.preview_topk))

                ranked, rej = rank_feasible_grasps(
                    grasps,
                    scores,
                    T_flange_gripper,
                    cal,
                    robot_cfg,
                    branch_tags=tags,
                    current_flange_pose=current_flange,
                    ik_check_fn=ik_fn,
                    obstacle_points_base=obstacle_pts,
                    object_points_base=target_obj.points_base,
                    max_results=want_k,
                )
                logger.info("Grasp filter stats: %s", rej)

                if not ranked:
                    logger.warning("No feasible grasp passed filtering/IK checks.")
                    if not args.no_preview and len(grasps) > 0:
                        raw_n = args.preview_raw if args.preview_raw > 0 else 20
                        preview_grasp_open3d(
                            scene_pts_base,
                            scene_cols_rgb,
                            target_obj,
                            None,
                            gripper_model,
                            fingertip_depth,
                            raw_grasps=grasps,
                            raw_scores=scores,
                            preview_raw_n=raw_n,
                        )
                    if not args.auto:
                        break
                    time.sleep(1.0)
                    continue

                selected = ranked[0]
                if not args.no_preview or args.pick_grasp:
                    _print_ranked_grasps(ranked)

                logger.info(
                    "Selected grasp: rank=%.3f, score=%.3f (%s), tilt=%.1f deg, "
                    "backoff=%.1f mm, wrist_rot=%.1f deg, tip=%s, flange=%s",
                    selected.rank_score,
                    selected.score,
                    selected.branch_tag,
                    selected.approach_tilt_deg,
                    selected.table_backoff_m * 1000.0,
                    selected.wrist_rotation_deg,
                    np.round(selected.fingertip_pos_base, 4),
                    np.round(selected.T_base_flange[:3, 3], 4),
                )

                if not args.no_preview:
                    other_feasible = ranked[1:] if args.preview_topk > 1 else []
                    preview_grasp_open3d(
                        scene_pts_base,
                        scene_cols_rgb,
                        target_obj,
                        selected,
                        gripper_model,
                        fingertip_depth,
                        other_feasible=other_feasible,
                        raw_grasps=grasps,
                        raw_scores=scores,
                        preview_raw_n=max(0, int(args.preview_raw)),
                    )

                if args.pick_grasp:
                    picked = _pick_grasp_interactive(
                        ranked,
                        scene_pts_base,
                        scene_cols_rgb,
                        target_obj,
                        gripper_model,
                        fingertip_depth,
                    )
                    if picked is None:
                        logger.info("Grasp skipped by operator.")
                        if not args.auto:
                            break
                        continue
                    selected = picked

                if dry_run:
                    logger.info("[DRY-RUN] Skipping UR5 execution.")
                else:
                    assert ur5 is not None
                    if not args.auto and not args.confirm:
                        ans = input("Execute pick-and-place on real UR5? [y/N]: ").strip().lower()
                        if ans != "y":
                            logger.info("Skipped execution.")
                            break
                    step_fn = _prompt_step if args.confirm else None
                    executed = ur5.execute_pick_and_place(
                        selected,
                        place_after_lift=(not args.no_place),
                        step_confirm_fn=step_fn,
                    )
                    logger.info("Pick-and-place finished (executed=%s).", executed)

                if not args.auto:
                    break
    finally:
        client.close()
        if ur5 is not None:
            ur5.disconnect()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
