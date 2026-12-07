"""Grasp filtering, symmetry resolution, composite ranking, and UR5 flange waypoints."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from ur5_graspgenx.client import GRIPPER_SWEEP_PRESETS

logger = logging.getLogger(__name__)


@dataclass
class SelectedGrasp:
    """Validated grasp candidate with pre-grasp, grasp, and lift poses."""

    score: float
    branch_tag: str
    # Gripper base_link poses in UR5 base frame
    T_base_gripper: np.ndarray
    T_base_gripper_pre: np.ndarray
    T_base_gripper_lift: np.ndarray
    # Corresponding UR5 tool0 flange poses in UR5 base frame
    T_base_flange: np.ndarray
    T_base_flange_pre: np.ndarray
    T_base_flange_lift: np.ndarray
    fingertip_pos_base: np.ndarray
    approach_tilt_deg: float
    rank_score: float = 0.0
    table_backoff_m: float = 0.0
    wrist_rotation_deg: float = 0.0
    close_width_mm: Optional[float] = None
    finger_overlap_m: float = 0.0


@dataclass
class ObjectGeom:
    """Size of one segmented object, measured in the table frame."""

    height_m: float
    span_m: float
    width_min_m: float
    width_max_m: float
    xy_radius_m: float
    centroid: np.ndarray


def _rotation_distance_rad(R1: np.ndarray, R2: np.ndarray) -> float:
    rel = Rotation.from_matrix(R1.T @ R2)
    return float(np.linalg.norm(rel.as_rotvec()))


def _resolve_180_symmetry(
    T_base_gripper: np.ndarray,
    T_flange_gripper_inv: np.ndarray,
    current_flange_R: Optional[np.ndarray],
) -> tuple[np.ndarray, float]:
    """Pick the 0-deg or 180-deg z-rotated symmetric pose closest to current wrist.

    Returns:
        (chosen_T_base_gripper, wrist_rotation_rad)
    """
    if current_flange_R is None:
        return T_base_gripper, 0.0
    flip_z = np.diag([-1.0, -1.0, 1.0, 1.0])
    T_alt = T_base_gripper @ flip_z
    R1 = (T_base_gripper @ T_flange_gripper_inv)[:3, :3]
    R2 = (T_alt @ T_flange_gripper_inv)[:3, :3]
    d1 = _rotation_distance_rad(current_flange_R, R1)
    d2 = _rotation_distance_rad(current_flange_R, R2)
    if d2 < d1:
        return T_alt, d2
    return T_base_gripper, d1


def _revolute_tip_depth(
    abs_x: np.ndarray | float,
    half_jaw: float,
    open_depth: float,
    closed_depth: float,
) -> np.ndarray:
    """Fingertip +Z depth along a revolute 2F linkage closing arc at jaw half-width |x|."""
    ax = np.asarray(abs_x, dtype=np.float64)
    dz = closed_depth - open_depth
    if dz <= 1e-6 or half_jaw <= 1e-6:
        return np.full_like(ax, closed_depth, dtype=np.float64)
    radius = (half_jaw * half_jaw + dz * dz) / (2.0 * dz)
    clamped_x = np.minimum(ax, half_jaw)
    sagitta = radius - np.sqrt(np.maximum(0.0, radius * radius - clamped_x * clamped_x))
    return closed_depth - sagitta


def _analyze_jaw_engagement(
    T_base_gripper: np.ndarray,
    object_points_base: np.ndarray,
    half_jaw: float,
    open_depth: float,
    closed_depth: float,
    pad_half_thickness: float = 0.012,
    min_finger_overlap: float = 0.002,
    corridor_z_margin: float = 0.006,
) -> tuple[int, float, int, float]:
    """Analyze target-object points swept by the closing revolute finger pads.

    Returns:
        (engaged_count, x_outer_m, outer_sweep_hits, finger_overlap_m)
        - engaged_count: number of object points reached by closing fingertips with at
          least ``min_finger_overlap`` vertical margin past the points (0 if the
          upper-quartile overlap across the corridor is below ``min_finger_overlap``).
        - x_outer_m: 95th-percentile half-width of object material inside the jaw corridor.
        - outer_sweep_hits: number of object points sitting in the finger-pad outer entry zone
          just outside x_outer (relevant for verifying clean side-straddling on complex flat shapes).
        - finger_overlap_m: 75th-percentile fingertip extension past corridor points
          (positive = fingertips extend past object surface; negative = closing in thin air).
    """
    if len(object_points_base) == 0:
        return 0, half_jaw, 0, -np.inf

    R = T_base_gripper[:3, :3]
    t = T_base_gripper[:3, 3]
    pts_g = (object_points_base - t) @ R

    z_palm = max(0.0, open_depth - 0.045)
    z = pts_g[:, 2]
    ax = np.abs(pts_g[:, 0])
    ay = np.abs(pts_g[:, 1])

    in_corridor = (
        (ax <= max(0.005, half_jaw - 0.002))
        & (ay <= pad_half_thickness)
        & (z >= z_palm)
        & (z <= closed_depth + corridor_z_margin)
    )
    if not np.any(in_corridor):
        return 0, half_jaw, 0, -np.inf

    # Evaluate fingertip depth at the object's outer half-width inside the jaw
    # corridor: if the revolute fingers stop closing above the object's top
    # surface (e.g. wide span across a flat phone or plate), they will close in
    # thin air or graze the top bevel instead of pinching the sides.
    x_outer = float(np.percentile(ax[in_corridor], 95))
    tip_z_at_outer = float(_revolute_tip_depth(x_outer, half_jaw, open_depth, closed_depth))
    z_corr = z[in_corridor]
    finger_overlap_m = float(tip_z_at_outer - np.percentile(z_corr, 25))
    engaged_mask = z_corr <= (tip_z_at_outer - min_finger_overlap)
    engaged_count = (
        int(np.count_nonzero(engaged_mask))
        if finger_overlap_m >= min_finger_overlap
        else 0
    )

    # Check if object material sits in the outer jaw entry zone near/beyond half_jaw
    # where descending/closing finger pads would collide with another arm/protrusion.
    outer_zone = (
        (ax >= max(x_outer + 0.005, half_jaw - 0.006))
        & (ax <= half_jaw + 0.014)
        & (ay <= pad_half_thickness + 0.003)
        & (z >= open_depth - 0.020)
        & (z <= closed_depth + corridor_z_margin)
    )
    return engaged_count, x_outer, int(np.count_nonzero(outer_zone)), finger_overlap_m


def _closing_axis_half_width(
    T_base_gripper: np.ndarray,
    object_points_base: np.ndarray,
    open_depth: float,
    closed_depth: float,
    pad_half_thickness: float = 0.012,
    depth_tolerance: float = 0.006,
) -> Optional[float]:
    """95th-percentile |x| of object points in the finger-pad slab.

    X is not clipped to the open jaw. A cloud wider than the gripper therefore
    reports a half-width past the fingertips, instead of saturating at the jaw.
    Returns None when the pad slab contains no object points.
    """
    if len(object_points_base) == 0:
        return None

    R = T_base_gripper[:3, :3]
    t = T_base_gripper[:3, 3]
    pts_g = (object_points_base - t) @ R
    z_palm = max(0.0, open_depth - 0.045)
    in_slab = (
        (np.abs(pts_g[:, 1]) <= pad_half_thickness)
        & (pts_g[:, 2] >= z_palm)
        & (pts_g[:, 2] <= closed_depth + depth_tolerance)
    )
    if not np.any(in_slab):
        return None
    return float(np.percentile(np.abs(pts_g[in_slab, 0]), 95))


def _count_engaged_object_points(
    T_base_gripper: np.ndarray,
    object_points_base: np.ndarray,
    half_jaw: float,
    open_depth: float,
    closed_depth: float,
    pad_half_thickness: float = 0.012,
    min_finger_overlap: float = 0.002,
) -> int:
    """Count target-object points swept by the closing revolute finger pads.

    Rejects grasps that would close in thin air above a flat/low object (e.g.
    after vertical table backoff or when wide jaws stop short of the object).
    """
    engaged, _, _, _ = _analyze_jaw_engagement(
        T_base_gripper,
        object_points_base,
        half_jaw=half_jaw,
        open_depth=open_depth,
        closed_depth=closed_depth,
        pad_half_thickness=pad_half_thickness,
        min_finger_overlap=min_finger_overlap,
    )
    return engaged


def _compute_object_height_metrics(
    object_points_base: np.ndarray,
    n_table: np.ndarray,
    d_table: float,
) -> tuple[float, float]:
    """Return (top_height_above_table_m, vertical_span_m) for a segmented object."""
    heights = object_points_base @ n_table + d_table
    top_h = float(np.percentile(heights, 95))
    span_h = float(np.percentile(heights, 98) - np.percentile(heights, 2))
    return top_h, span_h


def _inplane_extents_m(points: np.ndarray, n_table: np.ndarray) -> tuple[float, float]:
    """5th–95th percentile extents along the two in-plane principal axes."""
    if len(points) < 3:
        return 0.0, 0.0

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref, n_table))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_axis = ref - float(np.dot(ref, n_table)) * n_table
    u_norm = float(np.linalg.norm(u_axis))
    if u_norm < 1e-8:
        return 0.0, 0.0
    u_axis = u_axis / u_norm
    v_axis = np.cross(n_table, u_axis)

    rel = points - points.mean(axis=0)
    coords = np.column_stack([rel @ u_axis, rel @ v_axis])
    cov = np.atleast_2d(np.cov(coords, rowvar=False))
    _, evecs = np.linalg.eigh(cov)
    principal = coords @ evecs
    extents = [
        max(0.0, float(np.percentile(principal[:, i], 95) - np.percentile(principal[:, i], 5)))
        for i in range(principal.shape[1])
    ]
    if len(extents) < 2:
        return extents[0], extents[0]
    return min(extents), max(extents)


def _measure_object_geom(
    object_points_base: np.ndarray,
    n_table: np.ndarray,
    d_table: float,
) -> ObjectGeom:
    """Height, in-plane widths, and footprint of a segmented object."""
    height_m, span_m = _compute_object_height_metrics(object_points_base, n_table, d_table)
    width_min_m, width_max_m = _inplane_extents_m(object_points_base, n_table)
    centroid = object_points_base.mean(axis=0)
    xy_dist = np.hypot(
        object_points_base[:, 0] - centroid[0],
        object_points_base[:, 1] - centroid[1],
    )
    xy_radius_m = float(max(0.02, np.percentile(xy_dist, 90)))
    return ObjectGeom(
        height_m=height_m,
        span_m=span_m,
        width_min_m=width_min_m,
        width_max_m=width_max_m,
        xy_radius_m=xy_radius_m,
        centroid=centroid,
    )


def _approach_tilt_limit_deg(
    height_m: float,
    flat_deg: float,
    tall_deg: float,
    flat_height_m: float,
    tall_height_m: float,
) -> float:
    """Interpolate the approach-tilt cap from a short object to a tall one."""
    span = max(float(tall_height_m - flat_height_m), 1e-6)
    t = float(np.clip((height_m - flat_height_m) / span, 0.0, 1.0))
    return float(flat_deg + t * (tall_deg - flat_deg))


def _tip_band_limits(
    height_m: float,
    table_clearance: float,
    low_frac: float,
    high_frac: float,
    floor_m: float,
    floor_min_height_m: float,
    high_margin_m: float,
) -> tuple[float, float]:
    """Fingertip-height window above the table.

    Below ``floor_min_height_m`` the bottom of the object is the whole grasp.
    The lower bound is then table clearance, so a top-down pose whose closed
    fingertip was backed off onto that plane still counts. The absolute floor
    applies once the object is tall enough that a foot pinch is distinct from
    a mid-body pinch.
    """
    if height_m < floor_min_height_m:
        min_tip_h = float(table_clearance)
        max_tip_h = float(height_m + high_margin_m)
    else:
        min_tip_h = max(float(floor_m), float(low_frac) * height_m)
        max_tip_h = float(high_frac) * height_m + float(high_margin_m)
    if max_tip_h < min_tip_h:
        max_tip_h = min_tip_h
    return min_tip_h, max_tip_h


def _max_half_width_for_height(
    height_m: float,
    half_jaw: float,
    open_depth: float,
    closed_depth: float,
    table_clearance: float,
    min_finger_overlap: float,
) -> float:
    """Largest jaw half-width whose full-close sagitta still achieves min_finger_overlap."""
    # After placing closed-tip at table_clearance, reaching >= min_finger_overlap
    # below the object's top requires height_m - (table_clearance + sagitta) >= min_finger_overlap.
    budget = float(height_m - table_clearance - min_finger_overlap)
    if budget <= 0.0:
        return 0.008
    for x in np.linspace(half_jaw, 0.0, 61):
        tip_z = float(_revolute_tip_depth(x, half_jaw, open_depth, closed_depth))
        sagitta = closed_depth - tip_z
        if sagitta <= budget:
            return float(max(0.008, x))
    return 0.008


def _estimate_table_tip_depth(
    T_base_gripper: np.ndarray,
    object_points_base: np.ndarray,
    half_jaw: float,
    open_depth: float,
    closed_depth: float,
    width_margin_m: float = 0.004,
    pad_half_thickness: float = 0.014,
) -> tuple[float, float]:
    """Estimate safe closing tip depth and stop half-width for a low object.

    Uses a loose XY corridor (ignores Z) so deep/penetrating proposals still yield a
    useful width estimate. Returns (closed_depth, 0.0) when no object support is found
    (most conservative table check).
    """
    if len(object_points_base) == 0:
        return closed_depth, 0.0

    R = T_base_gripper[:3, :3]
    t = T_base_gripper[:3, 3]
    pts_g = (object_points_base - t) @ R
    ax = np.abs(pts_g[:, 0])
    ay = np.abs(pts_g[:, 1])
    in_xy = (ax <= half_jaw + 0.005) & (ay <= pad_half_thickness)
    if not np.any(in_xy):
        return closed_depth, 0.0

    x_outer = float(np.percentile(ax[in_xy], 95))
    # Command gripper to stop slightly tighter than the observed outer half-width
    # so it applies full force on the object while stopping safely above the table on a miss.
    x_stop = max(0.0, x_outer - width_margin_m)
    tip_depth = float(_revolute_tip_depth(x_stop, half_jaw, open_depth, closed_depth))
    return tip_depth, x_stop


def _make_table_check_points(
    half_jaw: float,
    open_depth: float,
    closed_depth: float,
    tip_depth: float,
    table_clearance: float,
    stop_half_width: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fingertip/base checkpoints for table clearance at an expected closing tip depth."""
    tip_depth = float(np.clip(tip_depth, open_depth, closed_depth))
    mid_depth = float(
        min(
            tip_depth,
            float(_revolute_tip_depth(0.5 * half_jaw, half_jaw, open_depth, closed_depth)),
        )
    )
    pts = [
        [0.0, 0.0, tip_depth, 1.0],
        [0.5 * half_jaw, 0.0, mid_depth, 1.0],
        [-0.5 * half_jaw, 0.0, mid_depth, 1.0],
        [half_jaw, 0.0, open_depth, 1.0],
        [-half_jaw, 0.0, open_depth, 1.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    req = [
        table_clearance,
        table_clearance,
        table_clearance,
        table_clearance,
        table_clearance,
        table_clearance + 0.03,
    ]
    if stop_half_width > 1e-4:
        clamped_stop = float(min(stop_half_width, half_jaw))
        pts.extend(
            [
                [clamped_stop, 0.0, tip_depth, 1.0],
                [-clamped_stop, 0.0, tip_depth, 1.0],
            ]
        )
        req.extend([table_clearance, table_clearance])
    return np.array(pts, dtype=np.float64), np.array(req, dtype=np.float64)


def _generate_low_object_topdown_grasps(
    object_points_base: np.ndarray,
    n_table: np.ndarray,
    d_table: float,
    half_jaw: float,
    open_depth: float,
    closed_depth: float,
    table_clearance: float,
    max_half_width: Optional[float],
    min_grasp_points: int,
    pad_half_thickness: float = 0.014,
    min_finger_overlap: float = 0.002,
    close_width_margin_m: float = 0.004,
    grid_spacing_m: float = 0.010,
    num_yaws: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize table-safe straight top-down antipodal grasps for low-height (1-2 cm) objects.

    Finds narrow, well-centered cross-sections (e.g. arms or diagonal center of a '+'
    sign, thin blocks, tools) where the closing revolute RG2 fingertips descend cleanly
    past the object sides without colliding with neighbouring arms or the table.
    """
    if len(object_points_base) < max(1, min_grasp_points):
        return np.zeros((0, 4, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    # Orthonormal table plane basis (u_axis, v_axis, n_table)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref, n_table))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_axis = ref - float(np.dot(ref, n_table)) * n_table
    u_axis /= np.linalg.norm(u_axis)
    v_axis = np.cross(n_table, u_axis)
    v_axis /= np.linalg.norm(v_axis)

    p0 = -d_table * n_table
    rel = object_points_base - p0
    u_pts = rel @ u_axis
    v_pts = rel @ v_axis
    h_pts = object_points_base @ n_table + d_table

    # Object points that can sit inside the open->closed finger sweep for some top-down pose.
    z_palm = max(0.0, open_depth - 0.045)
    height_ok = (h_pts >= table_clearance) & (h_pts <= closed_depth)
    if int(np.count_nonzero(height_ok)) < min_grasp_points:
        return np.zeros((0, 4, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    u_com = float(np.mean(u_pts))
    v_com = float(np.mean(v_pts))
    r_obj = float(
        np.percentile(np.hypot(u_pts - u_com, v_pts - v_com), 95)
    )
    r_obj = max(r_obj, 0.02)

    # Candidate 2D centers from voxelized object footprint + 2D center of mass
    grid_u = np.round(u_pts / grid_spacing_m).astype(np.int64)
    grid_v = np.round(v_pts / grid_spacing_m).astype(np.int64)
    unique_cells = np.unique(np.column_stack([grid_u, grid_v]), axis=0)
    centers_uv = unique_cells.astype(np.float64) * grid_spacing_m
    centers_uv = np.vstack([np.array([[u_com, v_com]], dtype=np.float64), centers_uv])

    # Cap centers if object is huge (keep closest to COM + uniform stride)
    if len(centers_uv) > 80:
        stride = max(1, len(centers_uv) // 80)
        centers_uv = np.vstack([centers_uv[:1], centers_uv[1::stride]])

    z_g = -n_table
    corridor_x_limit = max(0.005, half_jaw - 0.002)
    eff_max_hw = (
        min(float(max_half_width), corridor_x_limit)
        if max_half_width is not None
        else corridor_x_limit
    )

    raw_candidates: list[tuple[float, float, float, float, np.ndarray]] = []
    yaws = np.linspace(0.0, np.pi, num_yaws, endpoint=False)

    for yaw in yaws:
        c_yaw = float(np.cos(yaw))
        s_yaw = float(np.sin(yaw))
        x_g = c_yaw * u_axis + s_yaw * v_axis
        y_g = np.cross(z_g, x_g)
        y_g /= np.linalg.norm(y_g)
        R_g = np.column_stack([x_g, y_g, z_g])

        # Project object points into rotated 2D frame (x along jaw closing, y along pad thickness)
        px = u_pts * c_yaw + v_pts * s_yaw
        py = u_pts * s_yaw - v_pts * c_yaw

        for uc, vc in centers_uv:
            cx0 = uc * c_yaw + vc * s_yaw
            cy0 = uc * s_yaw - vc * c_yaw

            dy = np.abs(py - cy0)
            in_y = height_ok & (dy <= pad_half_thickness)
            if int(np.count_nonzero(in_y)) < min_grasp_points:
                continue

            dx0 = px[in_y] - cx0
            # Keep points inside the open jaw span to estimate local feature center
            near_x = np.abs(dx0) <= corridor_x_limit
            if int(np.count_nonzero(near_x)) < min_grasp_points:
                continue

            dx_near = dx0[near_x]
            # Auto-center jaws along X onto the local object cross-section
            x_min_local = float(np.percentile(dx_near, 5))
            x_max_local = float(np.percentile(dx_near, 95))
            x_shift = 0.5 * (x_min_local + x_max_local)
            if abs(x_shift) > 0.015:
                continue

            cx = cx0 + x_shift
            # Re-evaluate all points in corridor at the centered pose
            dx_all = px - cx
            ax_all = np.abs(dx_all)

            in_corr = in_y & (ax_all <= corridor_x_limit)
            n_corr = int(np.count_nonzero(in_corr))
            if n_corr < min_grasp_points:
                continue

            dx_corr = dx_all[in_corr]
            ax_corr = ax_all[in_corr]
            dy_corr = py[in_corr] - cy0
            h_corr = h_pts[in_corr]

            # Must have material spanning across x = 0 (true antipodal pinch)
            if float(np.min(dx_corr)) >= 0.002 or float(np.max(dx_corr)) <= -0.002:
                continue

            # Require antipodal support on both halves of the finger pad along Y
            # with roughly parallel left/right edges — rejects 90-deg corner wedges
            # and half-off-the-edge pinches that cam/shoot flat objects out of the jaws.
            pos_y = dy_corr >= 0.0
            neg_y = dy_corr < 0.0
            if int(np.count_nonzero(pos_y)) < 3 or int(np.count_nonzero(neg_y)) < 3:
                continue
            dx_pos = dx_corr[pos_y]
            dx_neg = dx_corr[neg_y]
            edge_taper_max = abs(
                float(np.percentile(dx_pos, 95)) - float(np.percentile(dx_neg, 95))
            )
            edge_taper_min = abs(
                float(np.percentile(dx_pos, 5)) - float(np.percentile(dx_neg, 5))
            )
            if max(edge_taper_max, edge_taper_min) > 0.008:
                continue

            x_outer = float(np.percentile(ax_corr, 97))
            if x_outer > eff_max_hw:
                continue

            # Ensure closing finger pads have clean clearance outside the pinched feature
            outer_pad_mask = (
                height_ok
                & (dy <= pad_half_thickness + 0.003)
                & (ax_all > x_outer + 0.005)
                & (ax_all <= half_jaw + 0.012)
            )
            if int(np.count_nonzero(outer_pad_mask)) > 2:
                continue

            x_stop = max(0.0, x_outer - close_width_margin_m)
            tip_z_stop = float(_revolute_tip_depth(x_stop, half_jaw, open_depth, closed_depth))
            tip_z_outer = float(_revolute_tip_depth(x_outer, half_jaw, open_depth, closed_depth))
            # Place gripper so the bounded closing stop width clears the table, and
            # require real vertical fingertip overlap at the object's outer half-width.
            z_base_above_table = tip_z_stop + table_clearance
            z_corr = z_base_above_table - h_corr
            overlap_m = float(tip_z_outer - np.percentile(z_corr, 25))
            if overlap_m < min_finger_overlap:
                continue
            in_sweep = (z_corr >= z_palm) & (z_corr <= tip_z_outer - min_finger_overlap)
            engaged = int(np.count_nonzero(in_sweep))
            if engaged < min_grasp_points:
                continue

            # Convert centered (cx, cy0) back to (u, v) on table plane
            uc_final = cx * c_yaw + cy0 * s_yaw
            vc_final = cx * s_yaw - cy0 * c_yaw
            p_table = p0 + uc_final * u_axis + vc_final * v_axis
            t_g = p_table + z_base_above_table * n_table

            T_g = np.eye(4, dtype=np.float64)
            T_g[:3, :3] = R_g
            T_g[:3, 3] = t_g

            dist_com = float(np.hypot(uc_final - u_com, vc_final - v_com))
            width_score = float(np.clip(1.0 - x_outer / max(eff_max_hw, 1e-3), 0.0, 1.0))
            com_score = float(np.exp(-0.5 * (dist_com / max(0.025, 0.45 * r_obj)) ** 2))
            density_score = float(np.clip(engaged / 40.0, 0.0, 1.0))
            geom_score = 0.45 + 0.20 * width_score + 0.14 * com_score + 0.06 * density_score

            raw_candidates.append((geom_score, uc_final, vc_final, float(yaw), T_g))

    if not raw_candidates:
        return np.zeros((0, 4, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    # Sort best-first and non-maximum suppress near-duplicate (u, v, yaw) poses
    raw_candidates.sort(key=lambda item: item[0], reverse=True)
    kept_T: list[np.ndarray] = []
    kept_scores: list[float] = []
    kept_meta: list[tuple[float, float, float]] = []

    for sc, uf, vf, yw, T_g in raw_candidates:
        dup = False
        for ku, kv, kyw in kept_meta:
            if np.hypot(uf - ku, vf - kv) < 0.008:
                dyaw = abs(yw - kyw)
                dyaw = min(dyaw, np.pi - dyaw)
                if dyaw < np.radians(12.0):
                    dup = True
                    break
        if dup:
            continue
        kept_T.append(T_g)
        kept_scores.append(sc)
        kept_meta.append((uf, vf, yw))
        if len(kept_T) >= 120:
            break

    return np.asarray(kept_T, dtype=np.float64), np.asarray(kept_scores, dtype=np.float64)


def _has_scene_collision(
    T_base_gripper: np.ndarray,
    obstacle_points_base: np.ndarray,
    half_jaw: float,
    closed_fingertip_depth: float,
    pre_offset: float,
    margin: float,
    max_collision_points: int,
) -> bool:
    """Check whether neighbouring-object points intersect the gripper body, jaws, or approach corridor.

    All checks are performed in the gripper base_link frame (+Z = approach, +X = jaw closing):
      1) Gripper body + wrist corridor: z in [-pre_offset, 0.145], |x| <= body_hx, |y| <= body_hy
      2) Open jaws / finger sweep:      z in [0.135, closed_fingertip_depth + 0.005], |x| <= jaw_hx, |y| <= jaw_hy
    """
    if len(obstacle_points_base) == 0:
        return False

    # Transform obstacle points from UR5 base frame into gripper base_link frame
    R = T_base_gripper[:3, :3]
    t = T_base_gripper[:3, 3]
    pts_g = (obstacle_points_base - t) @ R

    # Quick coarse radial/Z cull
    z = pts_g[:, 2]
    in_z_all = (z >= -pre_offset - margin) & (z <= closed_fingertip_depth + 0.005)
    if not np.any(in_z_all):
        return False
    pts_g = pts_g[in_z_all]
    ax = np.abs(pts_g[:, 0])
    ay = np.abs(pts_g[:, 1])
    z = pts_g[:, 2]

    # 1) Gripper body + linear approach corridor above fingers
    body_hx = max(0.075, half_jaw + 0.025) + margin
    body_hy = 0.042 + margin
    in_body = (z >= -pre_offset) & (z <= 0.145) & (ax <= body_hx) & (ay <= body_hy)

    # 2) Finger / jaw zone (other objects must not sit inside or hit the open fingers)
    jaw_hx = half_jaw + 0.018 + margin
    jaw_hy = 0.022 + margin
    in_jaws = (z >= 0.135) & (z <= closed_fingertip_depth + 0.005) & (ax <= jaw_hx) & (ay <= jaw_hy)

    n_hits = int(np.count_nonzero(in_body | in_jaws))
    return n_hits > max_collision_points


def rank_feasible_grasps(
    grasps_base: np.ndarray,
    scores: np.ndarray,
    T_flange_gripper: np.ndarray,
    calibration: Dict,
    robot_cfg: Dict,
    branch_tags: Optional[list[str]] = None,
    current_flange_pose: Optional[np.ndarray] = None,
    ik_check_fn: Optional[Callable[[np.ndarray], bool]] = None,
    obstacle_points_base: Optional[np.ndarray] = None,
    object_points_base: Optional[np.ndarray] = None,
    max_results: Optional[int] = None,
) -> tuple[list[SelectedGrasp], Dict[str, int]]:
    """Filter and rank GraspGenX candidates in UR5 base frame, returning up to max_results feasible grasps.

    Feasibility depends on the measured object (height, in-plane width) and the
    gripper: discriminator score, a height-scaled tilt cap, jaw span, table
    clearance, fingertip engagement, a fingertip-height band, behind-object
    approaches, collision, and reach. Survivors are ordered by discriminator
    score minus small approach costs. IK is checked lazily in descending rank
    order until `max_results` IK-feasible grasps are collected (or all
    candidates are checked when `max_results is None`).

    Args:
        grasps_base: (K, 4, 4) SE(3) poses of gripper base_link in UR5 base frame.
        scores: (K,) discriminator confidence scores.
        T_flange_gripper: (4, 4) static transform from UR5 tool0 flange to gripper base_link.
        calibration: Parsed calibration.yaml dict (contains table plane).
        robot_cfg: Parsed robot.yaml dict.
        branch_tags: Optional list of "diff" | "obb" tags per grasp.
        current_flange_pose: Optional (4, 4) current UR5 flange pose to avoid 180-deg wrist flips.
        ik_check_fn: Optional callback taking a (4, 4) T_base_flange and returning True if IK exists.
        obstacle_points_base: Optional (M, 3) points of neighbouring objects / obstacles (excluding
            the target object) used for gripper + approach-corridor collision filtering.
        object_points_base: Optional (N, 3) target object points in UR5 base frame used to reject
            air-grasps whose closing finger sweep would miss the object.
        max_results: Optional cap on number of IK-validated grasps to return (None = all).

    Returns:
        (ranked_feasible_grasps, rejection_counts_dict)
    """
    stats = {
        "total": len(grasps_base),
        "synthesized_topdown": 0,
        "rejected_score": 0,
        "rejected_tilt": 0,
        "rejected_table": 0,
        "rejected_air": 0,
        "rejected_jaw": 0,
        "rejected_tip_height": 0,
        "rejected_behind": 0,
        "rejected_collision": 0,
        "rejected_reach": 0,
        "rejected_ik": 0,
        "feasible_before_ik": 0,
        "object_top_height_mm": -1.0,
        "object_span_mm": -1.0,
        "object_width_min_mm": -1.0,
        "object_width_max_mm": -1.0,
        "max_tilt_deg": -1.0,
        "needs_topdown": 0,
    }
    if len(grasps_base) == 0:
        return [], stats

    grasp_cfg = robot_cfg["grasp"]
    gripper_cfg = robot_cfg["gripper"]
    arm_cfg = robot_cfg["robot"]
    server_cfg = robot_cfg["server"]

    score_thresh = float(server_cfg.get("grasp_threshold", 0.5))
    tilt_ceiling_deg = float(grasp_cfg.get("max_approach_tilt_deg", 50.0))
    table_clearance = float(grasp_cfg.get("table_clearance_m", 0.005))
    max_table_backoff = float(grasp_cfg.get("max_table_backoff_m", 0.085))
    collision_margin = float(grasp_cfg.get("collision_margin_m", 0.015))
    max_collision_points = int(grasp_cfg.get("max_collision_points", 5))
    min_grasp_points = int(grasp_cfg.get("min_object_grasp_points", 8))
    min_finger_overlap = float(grasp_cfg.get("min_finger_overlap_m", 0.002))
    low_object_close_margin = float(grasp_cfg.get("low_object_close_margin_m", 0.004))
    pre_offset = float(grasp_cfg.get("pre_grasp_offset_m", 0.10))
    lift_height = float(grasp_cfg.get("lift_height_m", 0.15))
    min_reach = float(arm_cfg.get("min_reach_m", 0.18))
    max_reach = float(arm_cfg.get("max_reach_m", 0.80))

    # Height-scaled tilt cap. max_approach_tilt_deg remains a safety ceiling.
    synthesize_topdown = bool(grasp_cfg.get("synthesize_topdown_grasps", True))
    tilt_flat_deg = float(grasp_cfg.get("tilt_flat_deg", 20.0))
    tilt_tall_deg = float(grasp_cfg.get("tilt_tall_deg", 50.0))
    tilt_flat_height_m = float(grasp_cfg.get("tilt_flat_height_m", 0.015))
    tilt_tall_height_m = float(grasp_cfg.get("tilt_tall_height_m", 0.045))
    tip_band_low_frac = float(grasp_cfg.get("tip_band_low_frac", 0.18))
    tip_band_high_frac = float(grasp_cfg.get("tip_band_high_frac", 0.92))
    tip_band_min_height_m = float(grasp_cfg.get("tip_band_min_height_m", 0.025))
    tip_band_floor_m = float(grasp_cfg.get("tip_band_floor_m", 0.012))
    tip_band_floor_min_height_m = float(grasp_cfg.get("tip_band_floor_min_height_m", 0.050))
    tip_band_high_margin_m = float(grasp_cfg.get("tip_band_high_margin_m", 0.010))
    jaw_width_margin_m = float(grasp_cfg.get("jaw_width_margin_m", 0.004))

    # Discriminator score dominates. Costs only reorder near-ties.
    rank_tilt_cost = float(grasp_cfg.get("rank_tilt_cost", 0.15))
    rank_tip_cost = float(grasp_cfg.get("rank_tip_cost", 0.10))
    rank_lateral_cost = float(grasp_cfg.get("rank_lateral_cost", 0.15))
    rank_behind_cost = float(grasp_cfg.get("rank_behind_cost", 0.20))
    rank_backoff_cost = float(grasp_cfg.get("rank_backoff_cost", 0.10))
    rank_wrist_cost = float(grasp_cfg.get("rank_wrist_cost", 0.05))
    # Reject side approaches that come from the far side of the object (away from UR5 base).
    reject_behind_approaches = bool(grasp_cfg.get("reject_behind_approaches", True))
    behind_approach_dot_thresh = float(grasp_cfg.get("behind_approach_dot_thresh", -0.15))

    gripper_model = gripper_cfg.get("model", "onrobot_RG2")
    fingertip_depth = float(
        gripper_cfg.get(
            "fingertip_depth_m",
            GRIPPER_SWEEP_PRESETS.get(gripper_model, {}).get("fingertip_depth", 0.18),
        )
    )
    default_closed_depth = 0.228 if gripper_model == "onrobot_RG2" else 0.270
    closed_fingertip_depth = float(
        gripper_cfg.get("closed_fingertip_depth_m", max(fingertip_depth + 0.045, default_closed_depth))
    )
    half_jaw = (
        float(
            GRIPPER_SWEEP_PRESETS.get(gripper_model, {}).get(
                "extents_open", [0.102]
            )[0]
        )
        * 0.5
    )
    open_width_mm = float(
        gripper_cfg.get("compute_box", {}).get("open_width_mm", half_jaw * 2000.0)
    )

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

    T_flange_gripper_inv = np.linalg.inv(T_flange_gripper)
    current_flange_R = (
        current_flange_pose[:3, :3] if current_flange_pose is not None else None
    )

    pre_local = np.eye(4, dtype=np.float64)
    pre_local[2, 3] = -pre_offset

    obs_pts = (
        np.asarray(obstacle_points_base, dtype=np.float64).reshape(-1, 3)
        if obstacle_points_base is not None and len(obstacle_points_base) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    obj_pts = (
        np.asarray(object_points_base, dtype=np.float64).reshape(-1, 3)
        if object_points_base is not None and len(object_points_base) > 0
        else np.zeros((0, 3), dtype=np.float64)
    )

    # Measure the object once. Top-down poses are synthesized only when a side
    # pinch cannot land: the revolute sagitta at the thinnest in-plane half-width
    # exceeds the height budget (_max_half_width_for_height).
    tags_list: list[str] = (
        [str(t) for t in branch_tags]
        if branch_tags is not None and len(branch_tags) == len(grasps_base)
        else ["unknown"] * len(grasps_base)
    )
    scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    grasps_arr = np.asarray(grasps_base, dtype=np.float64).reshape(-1, 4, 4)

    geom: Optional[ObjectGeom] = None
    needs_topdown = False
    if len(obj_pts) > 0:
        geom = _measure_object_geom(obj_pts, n_table, d_table)
        explicit_max_hw = (
            float(grasp_cfg["low_object_max_half_width_m"])
            if "low_object_max_half_width_m" in grasp_cfg
            else None
        )
        if explicit_max_hw is not None:
            max_hw = explicit_max_hw
        else:
            max_hw = _max_half_width_for_height(
                max(geom.height_m, geom.span_m),
                half_jaw,
                fingertip_depth,
                closed_fingertip_depth,
                table_clearance,
                min_finger_overlap,
            )
        needs_topdown = bool(geom.width_min_m * 0.5 > max_hw)
        stats["object_top_height_mm"] = round(geom.height_m * 1000.0, 1)
        stats["object_span_mm"] = round(geom.span_m * 1000.0, 1)
        stats["object_width_min_mm"] = round(geom.width_min_m * 1000.0, 1)
        stats["object_width_max_mm"] = round(geom.width_max_m * 1000.0, 1)
        stats["needs_topdown"] = int(needs_topdown)
        if geom.height_m > tip_band_min_height_m:
            band_lo, band_hi = _tip_band_limits(
                geom.height_m,
                table_clearance,
                tip_band_low_frac,
                tip_band_high_frac,
                tip_band_floor_m,
                tip_band_floor_min_height_m,
                tip_band_high_margin_m,
            )
            stats["tip_band_min_mm"] = round(band_lo * 1000.0, 1)
            stats["tip_band_max_mm"] = round(band_hi * 1000.0, 1)
        logger.info(
            "Object size: height=%.1f mm, span=%.1f mm, width=%.1f–%.1f mm "
            "(topdown_synthesis=%s, side_half_width_budget=%.1f mm, tip_band=%s)",
            geom.height_m * 1000.0,
            geom.span_m * 1000.0,
            geom.width_min_m * 1000.0,
            geom.width_max_m * 1000.0,
            needs_topdown,
            max_hw * 1000.0,
            (
                "%.1f–%.1f mm" % (stats["tip_band_min_mm"], stats["tip_band_max_mm"])
                if "tip_band_min_mm" in stats
                else "off"
            ),
        )

        if needs_topdown and synthesize_topdown:
            syn_T, syn_scores = _generate_low_object_topdown_grasps(
                obj_pts,
                n_table=n_table,
                d_table=d_table,
                half_jaw=half_jaw,
                open_depth=fingertip_depth,
                closed_depth=closed_fingertip_depth,
                table_clearance=table_clearance,
                max_half_width=explicit_max_hw,
                min_grasp_points=min_grasp_points,
                min_finger_overlap=min_finger_overlap,
                close_width_margin_m=low_object_close_margin,
                grid_spacing_m=float(grasp_cfg.get("low_object_grid_spacing_m", 0.010)),
                num_yaws=int(grasp_cfg.get("low_object_num_yaws", 12)),
            )
            if len(syn_T) > 0:
                grasps_arr = np.concatenate([syn_T, grasps_arr], axis=0)
                scores_arr = np.concatenate([syn_scores, scores_arr], axis=0)
                tags_list = ["topdown"] * len(syn_T) + tags_list
                stats["synthesized_topdown"] = int(len(syn_T))
                stats["total"] = int(len(grasps_arr))
                logger.info(
                    "Synthesized %d table-safe top-down grasp(s) "
                    "(min_finger_overlap=%.1f mm)",
                    len(syn_T),
                    min_finger_overlap * 1000.0,
                )
            else:
                logger.warning(
                    "Low/wide object (height=%.1f mm, width=%.1f–%.1f mm): no table-safe "
                    "top-down grasp achieves >= %.1f mm fingertip overlap at table_clearance=%.1f mm.",
                    geom.height_m * 1000.0,
                    geom.width_min_m * 1000.0,
                    geom.width_max_m * 1000.0,
                    min_finger_overlap * 1000.0,
                    table_clearance * 1000.0,
                )

    if geom is not None:
        max_tilt_deg = _approach_tilt_limit_deg(
            geom.height_m,
            tilt_flat_deg,
            tilt_tall_deg,
            tilt_flat_height_m,
            tilt_tall_height_m,
        )
    else:
        max_tilt_deg = tilt_tall_deg
    max_tilt_deg = min(max_tilt_deg, tilt_ceiling_deg)
    stats["max_tilt_deg"] = round(max_tilt_deg, 1)

    # Diagnostics for debugging why no grasp survived
    best_score_in_tilt = -np.inf
    min_tilt_in_score = np.inf
    min_table_deficit_rejected = np.inf
    best_finger_overlap_m = -np.inf
    candidates: list[SelectedGrasp] = []

    for idx in range(len(grasps_arr)):
        score = float(scores_arr[idx])
        tag = tags_list[idx] if idx < len(tags_list) else "unknown"
        T_g = np.asarray(grasps_arr[idx], dtype=np.float64).copy()
        T_g[3, :] = [0.0, 0.0, 0.0, 1.0]

        # Re-orthonormalize rotation in case of float32 drift
        U, _, Vt = np.linalg.svd(T_g[:3, :3])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        T_g[:3, :3] = R

        # Compute approach tilt from straight down (-Z_base)
        approach_vec = T_g[:3, 2]
        cos_down = float(np.clip(np.dot(approach_vec, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))
        tilt_deg = float(np.degrees(np.arccos(cos_down)))

        # Geometric top-down poses carry a geometry score, not a discriminator
        # confidence, so the learned floor does not apply to them.
        passes_score = tag == "topdown" or score_thresh <= 0.0 or score >= score_thresh

        if tilt_deg <= max_tilt_deg and score > best_score_in_tilt:
            best_score_in_tilt = score
        if passes_score and tilt_deg < min_tilt_in_score:
            min_tilt_in_score = tilt_deg

        if not passes_score:
            stats["rejected_score"] += 1
            continue

        if tilt_deg > max_tilt_deg:
            stats["rejected_tilt"] += 1
            continue

        # Table clearance:
        # - Objects a side pinch cannot land on: use expected closing tip depth
        #   (width-aware) and enforce a matching stop width so the jaws never
        #   close past the checked depth into the table on a miss.
        # - Other objects: use full empty-close depth so fingertips are not left
        #   scraping the table at the object's base (which blocks jaw close).
        if needs_topdown:
            tip_depth_table, stop_hw = _estimate_table_tip_depth(
                T_g,
                obj_pts,
                half_jaw=half_jaw,
                open_depth=fingertip_depth,
                closed_depth=closed_fingertip_depth,
                width_margin_m=low_object_close_margin,
            )
            close_width_mm: Optional[float] = (
                round(float(np.clip(2.0 * stop_hw * 1000.0, 0.0, open_width_mm)), 1)
                if stop_hw > 0.002
                else None
            )
        else:
            tip_depth_table = closed_fingertip_depth
            stop_hw = 0.0
            close_width_mm = None
        check_pts_local, required_clearances = _make_table_check_points(
            half_jaw=half_jaw,
            open_depth=fingertip_depth,
            closed_depth=closed_fingertip_depth,
            tip_depth=tip_depth_table,
            table_clearance=table_clearance,
            stop_half_width=stop_hw,
        )
        pts_world = (T_g @ check_pts_local.T).T[:, :3]
        heights = pts_world @ n_table + d_table
        deficits = required_clearances - heights
        max_deficit = float(np.max(deficits))
        backoff_m = 0.0
        if max_deficit > 0.0:
            if max_deficit <= max_table_backoff:
                backoff_m = max_deficit
                T_g[:3, 3] += n_table * backoff_m
                pts_world = (T_g @ check_pts_local.T).T[:, :3]
            else:
                if max_deficit < min_table_deficit_rejected:
                    min_table_deficit_rejected = max_deficit
                stats["rejected_table"] += 1
                continue

        tip_pos = pts_world[0]
        tip_h = float(tip_pos @ n_table + d_table)
        obj_centroid = geom.centroid if geom is not None else np.zeros(3, dtype=np.float64)
        obj_xy_radius = geom.xy_radius_m if geom is not None else 0.05
        lateral_m = float(
            np.hypot(tip_pos[0] - obj_centroid[0], tip_pos[1] - obj_centroid[1])
        ) if geom is not None else 0.0

        # Anti-air-grasp check: ensure target object points actually sit inside the
        # closing revolute finger sweep with real vertical fingertip overlap.
        finger_overlap_m = 0.0
        if min_grasp_points > 0 and len(obj_pts) > 0:
            engaged, _, _, finger_overlap_m = _analyze_jaw_engagement(
                T_g,
                obj_pts,
                half_jaw=half_jaw,
                open_depth=fingertip_depth,
                closed_depth=closed_fingertip_depth,
                min_finger_overlap=min_finger_overlap,
            )
            if np.isfinite(finger_overlap_m) and finger_overlap_m > best_finger_overlap_m:
                best_finger_overlap_m = finger_overlap_m
            if engaged < min_grasp_points:
                stats["rejected_air"] += 1
                continue
            jaw_half_width = _closing_axis_half_width(
                T_g,
                obj_pts,
                open_depth=fingertip_depth,
                closed_depth=closed_fingertip_depth,
            )
            if jaw_half_width is not None and jaw_half_width > half_jaw - jaw_width_margin_m:
                stats["rejected_jaw"] += 1
                continue

        # Fingertip band for objects tall enough to have one. Under
        # tip_band_floor_min_height_m the lower bound is table clearance:
        # top-down poses are backed off until the closed tip sits on that plane,
        # and a fixed 12 mm floor rejects that whole family on a ~3 cm object.
        use_tip_band = geom is not None and geom.height_m > tip_band_min_height_m
        min_tip_h = 0.0
        max_tip_h = 0.0
        if use_tip_band and geom is not None:
            min_tip_h, max_tip_h = _tip_band_limits(
                geom.height_m,
                table_clearance,
                tip_band_low_frac,
                tip_band_high_frac,
                tip_band_floor_m,
                tip_band_floor_min_height_m,
                tip_band_high_margin_m,
            )
            if tip_h < min_tip_h or tip_h > max_tip_h:
                stats["rejected_tip_height"] += 1
                continue

        # Horizontal approach vs object radial direction from UR5 base.
        # Positive => from robot side; negative => from behind the object.
        behind_dot = 0.0
        if geom is not None:
            radial_xy = obj_centroid[:2].copy()
            radial_n = float(np.linalg.norm(radial_xy))
            approach_xy = approach_vec[:2].copy()
            approach_h = float(np.linalg.norm(approach_xy))
            if radial_n > 1e-6 and approach_h > 0.20:
                behind_dot = float(np.dot(approach_xy / approach_h, radial_xy / radial_n))
                if reject_behind_approaches and behind_dot < behind_approach_dot_thresh:
                    stats["rejected_behind"] += 1
                    continue

        # Resolve 180-deg jaw symmetry to minimize wrist rotation
        T_g, wrist_rot_rad = _resolve_180_symmetry(
            T_g, T_flange_gripper_inv, current_flange_R
        )

        # Scene obstacle collision check against neighbouring objects
        if _has_scene_collision(
            T_g,
            obs_pts,
            half_jaw=half_jaw,
            closed_fingertip_depth=closed_fingertip_depth,
            pre_offset=pre_offset,
            margin=collision_margin,
            max_collision_points=max_collision_points,
        ):
            stats["rejected_collision"] += 1
            continue

        # Compute pre-grasp and post-grasp lift in gripper frame
        T_g_pre = T_g @ pre_local
        T_g_lift = T_g.copy()
        T_g_lift[2, 3] += lift_height

        # Convert to UR5 tool0 flange poses
        T_f = T_g @ T_flange_gripper_inv
        T_f_pre = T_g_pre @ T_flange_gripper_inv
        T_f_lift = T_g_lift @ T_flange_gripper_inv

        # Reach envelope check around UR5 base
        reaches = [
            float(np.linalg.norm(T_f[:3, 3])),
            float(np.linalg.norm(T_f_pre[:3, 3])),
            float(np.linalg.norm(T_f_lift[:3, 3])),
        ]
        if any(r < min_reach or r > max_reach for r in reaches):
            stats["rejected_reach"] += 1
            continue

        tilt_cost = tilt_deg / max(max_tilt_deg, 1e-3)
        tip_cost = 0.0
        if use_tip_band and geom is not None and geom.height_m > 1e-3:
            if tip_h < min_tip_h:
                tip_cost = (min_tip_h - tip_h) / geom.height_m
            elif tip_h > max_tip_h:
                tip_cost = (tip_h - max_tip_h) / geom.height_m
        lateral_cost = 0.0
        if geom is not None:
            lateral_cost = lateral_m / max(obj_xy_radius, 0.02)
        behind_cost = max(0.0, -behind_dot)
        backoff_cost = backoff_m / max(max_table_backoff, 1e-6)

        rank_score = (
            score
            - rank_tilt_cost * tilt_cost
            - rank_tip_cost * tip_cost
            - rank_lateral_cost * lateral_cost
            - rank_behind_cost * behind_cost
            - rank_backoff_cost * backoff_cost
            - rank_wrist_cost * (wrist_rot_rad / np.pi)
        )

        candidates.append(
            SelectedGrasp(
                score=score,
                branch_tag=tag,
                T_base_gripper=T_g,
                T_base_gripper_pre=T_g_pre,
                T_base_gripper_lift=T_g_lift,
                T_base_flange=T_f,
                T_base_flange_pre=T_f_pre,
                T_base_flange_lift=T_f_lift,
                fingertip_pos_base=tip_pos.copy(),
                approach_tilt_deg=tilt_deg,
                rank_score=float(rank_score),
                table_backoff_m=float(backoff_m),
                wrist_rotation_deg=float(np.degrees(wrist_rot_rad)),
                close_width_mm=close_width_mm,
                finger_overlap_m=float(finger_overlap_m),
            )
        )

    stats["feasible_before_ik"] = len(candidates)
    if not candidates:
        logger.warning(
            "Grasp selector diagnostics: best_score_within_tilt=%.3f (thresh=%.2f), "
            "min_tilt_above_score=%.1f deg (max=%.1f deg), min_rejected_table_deficit=%.3f m (max_backoff=%.3f m), "
            "best_finger_overlap=%.1f mm (min=%.1f mm)",
            best_score_in_tilt if np.isfinite(best_score_in_tilt) else -1.0,
            score_thresh,
            min_tilt_in_score if np.isfinite(min_tilt_in_score) else -1.0,
            max_tilt_deg,
            min_table_deficit_rejected if np.isfinite(min_table_deficit_rejected) else -1.0,
            max_table_backoff,
            best_finger_overlap_m * 1000.0 if np.isfinite(best_finger_overlap_m) else -999.0,
            min_finger_overlap * 1000.0,
        )
        if (
            geom is not None
            and needs_topdown
            and stats["rejected_air"] > 0
            and best_finger_overlap_m < min_finger_overlap
        ):
            logger.warning(
                "Object (height=%.1f mm, width=%.1f–%.1f mm) is too thin/wide for the %s "
                "revolute closing arc at table_clearance=%.1f mm (best overlap=%.1f mm < %.1f mm). "
                "Try raising the object on a mat/coaster or grasping a thicker/narrower object.",
                geom.height_m * 1000.0,
                geom.width_min_m * 1000.0,
                geom.width_max_m * 1000.0,
                gripper_model,
                table_clearance * 1000.0,
                best_finger_overlap_m * 1000.0 if np.isfinite(best_finger_overlap_m) else -999.0,
                min_finger_overlap * 1000.0,
            )
        return [], stats

    # Rank all geometrically feasible grasps best-first, then verify UR5 IK lazily
    candidates.sort(key=lambda c: (c.rank_score, c.score), reverse=True)
    accepted: list[SelectedGrasp] = []
    for cand in candidates:
        if ik_check_fn is not None:
            if not (
                ik_check_fn(cand.T_base_flange_pre)
                and ik_check_fn(cand.T_base_flange)
                and ik_check_fn(cand.T_base_flange_lift)
            ):
                stats["rejected_ik"] += 1
                continue
        accepted.append(cand)
        if max_results is not None and len(accepted) >= max_results:
            break

    return accepted, stats


def select_best_grasp(
    grasps_base: np.ndarray,
    scores: np.ndarray,
    T_flange_gripper: np.ndarray,
    calibration: Dict,
    robot_cfg: Dict,
    branch_tags: Optional[list[str]] = None,
    current_flange_pose: Optional[np.ndarray] = None,
    ik_check_fn: Optional[Callable[[np.ndarray], bool]] = None,
    obstacle_points_base: Optional[np.ndarray] = None,
    object_points_base: Optional[np.ndarray] = None,
) -> tuple[Optional[SelectedGrasp], Dict[str, int]]:
    """Filter and rank GraspGenX candidates and return the single best IK-feasible grasp."""
    accepted, stats = rank_feasible_grasps(
        grasps_base,
        scores,
        T_flange_gripper,
        calibration,
        robot_cfg,
        branch_tags=branch_tags,
        current_flange_pose=current_flange_pose,
        ik_check_fn=ik_check_fn,
        obstacle_points_base=obstacle_points_base,
        object_points_base=object_points_base,
        max_results=1,
    )
    return (accepted[0] if accepted else None), stats

