"""Base-frame point cloud transformation and tabletop object segmentation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SegmentedObject:
    """A single segmented tabletop object in the UR5 base frame."""

    instance_id: int
    points_base: np.ndarray     # (M, 3) float32 in UR5 base frame
    colors_rgb: np.ndarray      # (M, 3) uint8
    centroid_base: np.ndarray   # (3,) float32


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply 4x4 rigid transform T to (N, 3) points."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points, got {pts.shape}")
    R = T[:3, :3]
    t = T[:3, 3]
    return (pts @ R.T + t).astype(np.float32)


def crop_workspace(
    points_base: np.ndarray,
    colors_rgb: np.ndarray,
    bounds: Dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep points inside axis-aligned workspace bounding box (UR5 base frame)."""
    mask = (
        (points_base[:, 0] >= bounds["x_min"])
        & (points_base[:, 0] <= bounds["x_max"])
        & (points_base[:, 1] >= bounds["y_min"])
        & (points_base[:, 1] <= bounds["y_max"])
        & (points_base[:, 2] >= bounds["z_min"])
        & (points_base[:, 2] <= bounds["z_max"])
    )
    return points_base[mask], colors_rgb[mask], mask


def fit_table_plane(
    points_base: np.ndarray,
    distance_threshold: float = 0.008,
    ransac_n: int = 3,
    num_iterations: int = 1000,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Fit dominant horizontal table plane n . p + d = 0 with n pointing +Z."""
    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_base.astype(np.float64))
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations,
    )
    a, b, c, d = [float(v) for v in plane_model]
    normal = np.array([a, b, c], dtype=np.float64)
    norm = np.linalg.norm(normal)
    if norm < 1e-8:
        raise RuntimeError("Degenerate table plane fit")
    normal /= norm
    d /= norm
    # Ensure normal points upward (+Z in UR5 base frame).
    if normal[2] < 0:
        normal = -normal
        d = -d
    return normal, float(d), np.asarray(inliers, dtype=np.int64)


def segment_tabletop_objects(
    points_cam: np.ndarray,
    colors_rgb: np.ndarray,
    T_base_cam: np.ndarray,
    calibration: Dict,
    seg_cfg: Dict,
    min_object_points: int = 100,
) -> Tuple[List[SegmentedObject], np.ndarray, np.ndarray]:
    """Transform camera cloud to UR5 base frame, remove table, cluster objects.

    Returns:
        objects: List of SegmentedObject sorted by descending point count.
        scene_points_base: (M, 3) float32 cropped workspace point cloud (incl. table)
        scene_colors_rgb:  (M, 3) uint8 corresponding colors
    """
    import open3d as o3d

    points_base = transform_points(points_cam, T_base_cam)
    bounds = calibration["workspace_bounds_m"]
    ws_pts, ws_colors, _ = crop_workspace(points_base, colors_rgb, bounds)
    if len(ws_pts) == 0:
        return [], ws_pts, ws_colors

    # Remove table plane using calibrated plane (n . p + d > table_margin_m)
    table_cfg = calibration["table"]
    normal = np.asarray(table_cfg.get("normal", [0.0, 0.0, 1.0]), dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    if normal[2] < 0:
        normal = -normal
    if "d" in table_cfg and table_cfg["d"] is not None:
        d = float(table_cfg["d"])
    else:
        d = -float(table_cfg["z_table_m"])

    table_margin = float(seg_cfg.get("table_margin_m", 0.012))
    signed_h = ws_pts.astype(np.float64) @ normal + d
    above_table = signed_h > table_margin
    obj_pts = ws_pts[above_table]
    obj_colors = ws_colors[above_table]

    # Optional RANSAC plane check if residual table points remain near the bottom
    if seg_cfg.get("use_ransac_refinement", True) and len(obj_pts) > 500:
        near_table = (obj_pts.astype(np.float64) @ normal + d) < (table_margin + 0.025)
        if np.count_nonzero(near_table) > 300:
            try:
                r_norm, r_d, _ = fit_table_plane(
                    ws_pts, distance_threshold=0.008, num_iterations=500
                )
                # Only trust refined plane if nearly parallel to calibrated table normal
                if float(np.dot(r_norm, normal)) > 0.985:
                    refined_h = ws_pts.astype(np.float64) @ r_norm + r_d
                    above_table = refined_h > table_margin
                    obj_pts = ws_pts[above_table]
                    obj_colors = ws_colors[above_table]
                    cal_z = float(table_cfg.get("z_table_m", -d))
                    inlier_z = float(np.median(ws_pts[~above_table, 2])) if np.any(~above_table) else -r_d
                    if abs(inlier_z - cal_z) > 0.004:
                        logger.warning(
                            "RANSAC live table median Z=%.1f mm differs from calibration.yaml "
                            "z_table_m=%.1f mm (delta=%+.1f mm, normal=%s); grasp table clearance "
                            "still uses calibration.yaml.",
                            inlier_z * 1000.0,
                            cal_z * 1000.0,
                            (inlier_z - cal_z) * 1000.0,
                            np.round(r_norm, 4),
                        )
            except RuntimeError:
                pass

    if len(obj_pts) < min_object_points:
        return [], ws_pts, ws_colors

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(obj_pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(obj_colors.astype(np.float64) / 255.0)

    voxel_size = float(seg_cfg.get("voxel_size_m", 0.004))
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)

    # Remove isolated depth noise specks
    if len(pcd.points) >= 30:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    if len(pcd.points) < min_object_points:
        return [], ws_pts, ws_colors

    eps = float(seg_cfg.get("dbscan_eps_m", 0.020))
    dbscan_min = int(seg_cfg.get("dbscan_min_points", 30))
    labels = np.asarray(
        pcd.cluster_dbscan(eps=eps, min_points=dbscan_min, print_progress=False),
        dtype=np.int32,
    )

    pts_down = np.asarray(pcd.points, dtype=np.float32)
    cols_down = np.clip(np.asarray(pcd.colors) * 255.0, 0, 255).astype(np.uint8)

    objects: List[SegmentedObject] = []
    unique_labels = [int(lbl) for lbl in np.unique(labels) if lbl >= 0]
    next_id = 1
    for lbl in unique_labels:
        mask = labels == lbl
        if int(np.count_nonzero(mask)) < min_object_points:
            continue
        c_pts = pts_down[mask]
        c_cols = cols_down[mask]
        objects.append(
            SegmentedObject(
                instance_id=next_id,
                points_base=np.ascontiguousarray(c_pts, dtype=np.float32),
                colors_rgb=c_cols,
                centroid_base=c_pts.mean(axis=0).astype(np.float32),
            )
        )
        next_id += 1

    objects.sort(key=lambda o: len(o.points_base), reverse=True)
    # Reassign 1-based instance IDs cleanly after sorting
    for idx, obj in enumerate(objects, start=1):
        obj.instance_id = idx

    return objects, ws_pts, ws_colors


def pack_objects_as_scene_pc(
    objects: List[SegmentedObject],
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate SegmentedObject list into (N, 3) point cloud + (N,) int32 instance_mask."""
    if not objects:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.int32)
    pcs = [obj.points_base for obj in objects]
    masks = [
        np.full(len(obj.points_base), obj.instance_id, dtype=np.int32)
        for obj in objects
    ]
    return (
        np.ascontiguousarray(np.concatenate(pcs, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(masks, axis=0), dtype=np.int32),
    )


def select_object_interactive(
    color_bgr: np.ndarray,
    objects: List[SegmentedObject],
    T_base_cam: np.ndarray,
    intrinsics: np.ndarray,
) -> Optional[SegmentedObject]:
    """Project segmented clusters onto RGB image and let the operator click one."""
    import cv2

    if not objects:
        return None
    if len(objects) == 1:
        return objects[0]

    T_cam_base = np.linalg.inv(T_base_cam)
    overlay = color_bgr.copy()
    centroids_uv: dict[int, tuple[int, int]] = {}
    palette = [
        (0, 220, 0),
        (255, 160, 0),
        (0, 165, 255),
        (255, 0, 200),
        (255, 255, 0),
        (0, 255, 255),
    ]

    for obj in objects:
        pts_cam = transform_points(obj.points_base, T_cam_base)
        valid = pts_cam[:, 2] > 0.05
        pts_cam = pts_cam[valid]
        if len(pts_cam) == 0:
            continue
        proj = (intrinsics @ pts_cam.T).T
        uv = (proj[:, :2] / proj[:, 2:3]).astype(np.int32)
        h, w = overlay.shape[:2]
        in_img = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        uv = uv[in_img]
        if len(uv) == 0:
            continue
        col = palette[(obj.instance_id - 1) % len(palette)]
        overlay[uv[:, 1], uv[:, 0]] = col
        cu, cv_y = int(np.median(uv[:, 0])), int(np.median(uv[:, 1]))
        centroids_uv[obj.instance_id] = (cu, cv_y)
        cv2.circle(overlay, (cu, cv_y), 8, (0, 0, 0), -1)
        cv2.circle(overlay, (cu, cv_y), 6, col, -1)
        cv2.putText(
            overlay,
            f"ID {obj.instance_id} ({len(obj.points_base)} pts)",
            (cu + 10, cv_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

    cv2.putText(
        overlay,
        "Click an object to grasp | Enter = ID 1 | Esc/q = cancel",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )

    chosen: list[Optional[int]] = [None]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and centroids_uv:
            best_id = min(
                centroids_uv.keys(),
                key=lambda k: (centroids_uv[k][0] - x) ** 2 + (centroids_uv[k][1] - y) ** 2,
            )
            chosen[0] = best_id

    win = "Select Object to Grasp"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    cv2.imshow(win, overlay)

    while chosen[0] is None:
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            cv2.destroyWindow(win)
            return None
        if key in (13, 10):  # Enter -> pick largest / ID 1
            chosen[0] = objects[0].instance_id
            break

    cv2.destroyWindow(win)
    for obj in objects:
        if obj.instance_id == chosen[0]:
            return obj
    return None
