#!/usr/bin/env python3
"""Real-time RGB and Depth viewer for Intel RealSense D435."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

import cv2
import numpy as np
import pyrealsense2 as rs


WINDOW_NAME = "Intel RealSense D435 - RGB | Depth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream and display real-time RGB and Depth images from an Intel RealSense D435."
    )
    parser.add_argument("--width", type=int, default=640, help="Stream width in pixels (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Stream height in pixels (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Stream framerate (default: 30)")
    parser.add_argument(
        "--max-depth",
        type=float,
        default=3.0,
        help="Maximum depth in meters for colormap scaling (default: 3.0)",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Disable aligning the depth frame to the color frame",
    )
    parser.add_argument(
        "--serial",
        type=str,
        default=None,
        help="Optional RealSense device serial number",
    )
    return parser.parse_args()


def colorize_depth(depth_m: np.ndarray, max_depth_m: float) -> np.ndarray:
    """Convert a depth map in meters to a BGR visualization image."""
    clipped = np.clip(depth_m, 0.0, max_depth_m)
    scaled = (clipped / max(max_depth_m, 1e-6) * 255.0).astype(np.uint8)
    depth_bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    depth_bgr[depth_m <= 0.0] = (0, 0, 0)
    return depth_bgr


def start_pipeline(
    width: int,
    height: int,
    fps: int,
    serial: Optional[str] = None,
    use_color_intrinsics: bool = True,
) -> tuple[rs.pipeline, float, tuple[float, float, float, float]]:
    """Configure and start the RealSense RGB + Depth pipeline."""
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        raise RuntimeError("No Intel RealSense device detected. Check the USB connection.")

    pipeline = rs.pipeline()
    config = rs.config()
    if serial:
        config.enable_device(serial)

    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

    profile = pipeline.start(config)
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = float(depth_sensor.get_depth_scale())
    stream_type = rs.stream.color if use_color_intrinsics else rs.stream.depth
    intr = profile.get_stream(stream_type).as_video_stream_profile().get_intrinsics()
    intrinsics = (float(intr.fx), float(intr.fy), float(intr.ppx), float(intr.ppy))
    return pipeline, depth_scale, intrinsics


def fit_dominant_plane(
    depth_m: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    min_depth_m: float = 0.20,
    max_depth_m: float = 2.50,
    stride: int = 8,
    dist_thresh_m: float = 0.012,
    num_iters: int = 80,
) -> Optional[tuple[np.ndarray, float]]:
    """Fit dominant plane n . p + d = 0 in camera optical frame (n pointing toward camera)."""
    fx, fy, cx, cy = intrinsics
    sub = depth_m[::stride, ::stride]
    v_sub, u_sub = np.nonzero((sub >= min_depth_m) & (sub <= max_depth_m))
    if len(v_sub) < 100:
        return None

    z = sub[v_sub, u_sub].astype(np.float64)
    u = (u_sub * stride).astype(np.float64)
    v = (v_sub * stride).astype(np.float64)
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)

    rng = np.random.default_rng(0)
    n_pts = len(pts)
    best_inliers: Optional[np.ndarray] = None
    best_count = 0

    for _ in range(num_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        d = -float(np.dot(normal, p0))
        inliers = np.abs(pts @ normal + d) < dist_thresh_m
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 60:
        return None

    inlier_pts = pts[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    normal /= float(np.linalg.norm(normal))
    d = -float(np.dot(normal, centroid))
    # Orient normal toward the camera origin (so origin is on the positive side: d > 0)
    if d < 0.0:
        normal = -normal
        d = -d
    return normal, d


def ray_downward_angle_deg(ray_cam: np.ndarray, table_normal_cam: np.ndarray) -> float:
    """Return downward angle (0=horizontal, 90=straight down) of ray_cam relative to table."""
    ray_unit = ray_cam / max(float(np.linalg.norm(ray_cam)), 1e-9)
    sin_angle = float(np.clip(np.dot(ray_unit, -table_normal_cam), -1.0, 1.0))
    return float(np.degrees(np.arcsin(sin_angle)))


def draw_label(image: np.ndarray, text: str, org: tuple[int, int]) -> None:
    """Draw readable white text with a dark outline."""
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> int:
    args = parse_args()

    try:
        pipeline, depth_scale, intrinsics = start_pipeline(
            width=args.width,
            height=args.height,
            fps=args.fps,
            serial=args.serial,
            use_color_intrinsics=not args.no_align,
        )
    except Exception as exc:
        print(f"Error starting RealSense pipeline: {exc}", file=sys.stderr)
        return 1

    align = None if args.no_align else rs.align(rs.stream.color)
    mouse_pos: list[int] = [-1, -1]

    def on_mouse(_event: int, x: int, y: int, _flags: int, _param: object) -> None:
        mouse_pos[0] = x
        mouse_pos[1] = y

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    fps_smoothed = 0.0
    prev_time = time.perf_counter()
    last_plane_time = 0.0
    table_plane: Optional[tuple[np.ndarray, float]] = None
    fx, fy, cx, cy = intrinsics

    print("Streaming RealSense D435 RGB + Depth. Press 'q' or ESC to quit.")
    try:
        while True:
            frames = pipeline.wait_for_frames()
            if align is not None:
                frames = align.process(frames)

            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            color_bgr = np.asanyarray(color_frame.get_data())
            depth_raw = np.asanyarray(depth_frame.get_data())
            depth_m = depth_raw.astype(np.float32) * depth_scale
            depth_vis = colorize_depth(depth_m, args.max_depth)

            # Match heights if color and depth streams differ when --no-align is used.
            if depth_vis.shape[:2] != color_bgr.shape[:2]:
                depth_vis = cv2.resize(
                    depth_vis,
                    (color_bgr.shape[1], color_bgr.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps_smoothed = inst_fps if fps_smoothed == 0.0 else (0.9 * fps_smoothed + 0.1 * inst_fps)

            if now - last_plane_time >= 0.35:
                fitted = fit_dominant_plane(depth_m, intrinsics)
                if fitted is not None:
                    table_plane = fitted
                last_plane_time = now

            rgb_panel = color_bgr.copy()
            h, w = rgb_panel.shape[:2]

            draw_label(rgb_panel, f"RGB  |  {fps_smoothed:.1f} FPS", (10, 28))
            draw_label(depth_vis, f"Depth (0 - {args.max_depth:.1f} m)", (10, 28))

            if table_plane is not None:
                n_cam, d_cam = table_plane
                cam_angle = ray_downward_angle_deg(np.array([0.0, 0.0, 1.0]), n_cam)
                draw_label(
                    rgb_panel,
                    f"Cam vs table: {cam_angle:.1f} deg down ({90.0 - cam_angle:.1f} off nadir) | h={d_cam:.2f}m",
                    (10, 56),
                )

            # Show depth & viewing angle at hovered pixel (mapped across both panes when aligned).
            mx, my = mouse_pos
            if 0 <= my < h and 0 <= mx < 2 * w:
                px = mx - w if mx >= w else mx
                if align is not None or mx >= w:
                    d_y = int(my * depth_m.shape[0] / h)
                    d_x = int(px * depth_m.shape[1] / w)
                    z_val = float(depth_m[d_y, d_x])
                    if z_val > 0:
                        depth_text = f"({px}, {my}): z={z_val:.3f}m"
                        if table_plane is not None:
                            n_cam, d_cam = table_plane
                            p_cam = np.array([(d_x - cx) * z_val / fx, (d_y - cy) * z_val / fy, z_val])
                            pt_angle = ray_downward_angle_deg(p_cam, n_cam)
                            pt_h_cm = (float(np.dot(p_cam, n_cam)) + d_cam) * 100.0
                            depth_text += f" | {pt_angle:.1f} deg down | +{pt_h_cm:.1f}cm"
                    else:
                        depth_text = f"({px}, {my}): invalid"
                    draw_label(depth_vis, depth_text, (10, h - 14))
                    cv2.drawMarker(rgb_panel, (px, my), (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
                    cv2.drawMarker(depth_vis, (px, my), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)

            combined = np.hstack((rgb_panel, depth_vis))
            cv2.imshow(WINDOW_NAME, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 'q' or ESC
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
