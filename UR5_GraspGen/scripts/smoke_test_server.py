#!/usr/bin/env python3
"""End-to-end smoke test of the remote GraspGenX server + laptop client + grasp selector.

Runs without RealSense or UR5 hardware by synthesizing a tabletop box point cloud
in the UR5 base frame, querying the ZMQ server (both `infer_object` and `infer_scene_pc`),
and verifying `select_best_grasp` produces valid UR5 flange waypoints.

Usage:
    python scripts/smoke_test_server.py --host 127.0.0.1 --port 5556 --gripper onrobot_RG2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ur5_graspgenx.client import RemoteGraspGenXClient
from ur5_graspgenx.config import build_flange_to_gripper_transform, load_yaml
from ur5_graspgenx.grasp_selector import select_best_grasp


def make_synthetic_tabletop_box(
    center=(0.0, -0.45, 0.04),
    size=(0.06, 0.09, 0.08),
    num_points=1200,
    seed=42,
) -> np.ndarray:
    """Sample surface points on the visible top + 2 sides of a box resting at z=0."""
    rng = np.random.default_rng(seed)
    cx, cy, cz = center
    sx, sy, sz = size
    n_face = num_points // 3

    # Top face
    top = np.column_stack(
        [
            rng.uniform(cx - sx / 2, cx + sx / 2, n_face),
            rng.uniform(cy - sy / 2, cy + sy / 2, n_face),
            np.full(n_face, cz + sz / 2),
        ]
    )
    # Front face (-Y)
    front = np.column_stack(
        [
            rng.uniform(cx - sx / 2, cx + sx / 2, n_face),
            np.full(n_face, cy - sy / 2),
            rng.uniform(cz - sz / 2, cz + sz / 2, n_face),
        ]
    )
    # Side face (+X)
    side = np.column_stack(
        [
            np.full(n_face, cx + sx / 2),
            rng.uniform(cy - sy / 2, cy + sy / 2, n_face),
            rng.uniform(cz - sz / 2, cz + sz / 2, n_face),
        ]
    )
    pts = np.vstack([top, front, side]).astype(np.float32)
    pts += rng.normal(0.0, 0.001, size=pts.shape).astype(np.float32)
    return pts


def main() -> int:
    p = argparse.ArgumentParser(description="Smoke-test GraspGenX server + grasp selector")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=5556)
    p.add_argument("--gripper", type=str, default="onrobot_RG2", choices=["onrobot_RG2", "onrobot_RG6"])
    p.add_argument("--robot-config", type=str, default=str(Path(__file__).resolve().parents[1] / "config" / "robot.yaml"))
    args = p.parse_args()

    robot_cfg = load_yaml(args.robot_config)
    robot_cfg["gripper"]["model"] = args.gripper
    robot_cfg["gripper"]["fingertip_depth_m"] = 0.18 if args.gripper == "onrobot_RG2" else 0.22
    robot_cfg["server"]["grasp_threshold"] = 0.2  # relaxed threshold for synthetic partial box

    cal = {
        "calibrated": True,
        "T_base_cam": np.eye(4),
        "table": {"z_table_m": 0.0, "normal": [0.0, 0.0, 1.0], "d": 0.0},
    }
    T_flange_gripper = build_flange_to_gripper_transform(
        robot_cfg["gripper"]["z_mount_offset_m"],
        robot_cfg["gripper"]["yaw_mount_offset_deg"],
    )

    obj_pc = make_synthetic_tabletop_box()

    with RemoteGraspGenXClient(host=args.host, port=args.port) as client:
        print("1. Health:", client.health())
        meta = client.metadata()
        print("2. Metadata:", meta.get("precision"), "default_gripper=", meta.get("default_gripper"))

        t0 = time.monotonic()
        grasps, scores, tags, infer_ms = client.infer_object(
            obj_pc, gripper_model=args.gripper, planner="graspmoe", num_grasps=100
        )
        rtt_ms = (time.monotonic() - t0) * 1000.0
        print(
            f"3. infer_object: {len(grasps)} grasps, score range [{scores.min():.3f}, {scores.max():.3f}], "
            f"infer={infer_ms:.1f} ms, RTT={rtt_ms:.1f} ms"
        )

        # Also test infer_scene_pc
        mask = np.ones(len(obj_pc), dtype=np.int32)
        scene_res, scene_ms = client.infer_scene_pc(
            obj_pc, mask, gripper_model=args.gripper, planner="graspmoe", num_grasps=50
        )
        assert 1 in scene_res, "Expected instance 1 in infer_scene_pc response"
        print(f"4. infer_scene_pc: instance 1 -> {len(scene_res[1][0])} grasps ({scene_ms:.1f} ms)")

    selected, rej = select_best_grasp(
        grasps,
        scores,
        T_flange_gripper,
        cal,
        robot_cfg,
        branch_tags=tags,
        object_points_base=obj_pc,
    )
    print("5. Grasp selector stats:", rej)
    if selected is None:
        raise RuntimeError("No grasp survived filtering in smoke test!")
    print(
        f"   Selected grasp: rank={selected.rank_score:.3f}, score={selected.score:.3f} "
        f"({selected.branch_tag}), tilt={selected.approach_tilt_deg:.1f} deg, "
        f"backoff={selected.table_backoff_m * 1000.0:.1f} mm"
    )
    print(f"   Fingertip XYZ (UR5 base): {np.round(selected.fingertip_pos_base, 4)}")
    print(f"   UR5 Flange pre-grasp XYZ: {np.round(selected.T_base_flange_pre[:3, 3], 4)}")
    print(f"   UR5 Flange grasp XYZ    : {np.round(selected.T_base_flange[:3, 3], 4)}")
    print(f"   UR5 Flange lift XYZ     : {np.round(selected.T_base_flange_lift[:3, 3], 4)}")
    print("SMOKE TEST PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
