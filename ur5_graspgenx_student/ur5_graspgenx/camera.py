"""Intel RealSense D435 capture and depth-to-point-cloud projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class RealSenseFrame:
    """Aligned RGB-D frame in the D435 color optical frame."""

    color_bgr: np.ndarray        # (H, W, 3) uint8
    depth_m: np.ndarray          # (H, W) float32, meters (0 = invalid)
    intrinsics: np.ndarray       # (3, 3) float64 camera matrix K
    dist_coeffs: np.ndarray      # (5,) float64 OpenCV distortion coeffs

    def deproject(
        self, min_depth_m: float = 0.15, max_depth_m: float = 2.5
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Deproject aligned depth image to 3D points in camera optical frame.

        Returns:
            points_cam: (N, 3) float32 XYZ in meters
            colors_rgb: (N, 3) uint8 RGB
            pixel_uv:   (N, 2) int32 pixel coordinates (u, v)
        """
        h, w = self.depth_m.shape
        valid = (
            np.isfinite(self.depth_m)
            & (self.depth_m >= min_depth_m)
            & (self.depth_m <= max_depth_m)
        )
        v_idx, u_idx = np.nonzero(valid)
        z = self.depth_m[v_idx, u_idx].astype(np.float32)

        fx = float(self.intrinsics[0, 0])
        fy = float(self.intrinsics[1, 1])
        cx = float(self.intrinsics[0, 2])
        cy = float(self.intrinsics[1, 2])

        x = (u_idx.astype(np.float32) - cx) * z / fx
        y = (v_idx.astype(np.float32) - cy) * z / fy

        points_cam = np.stack([x, y, z], axis=-1).astype(np.float32)
        colors_rgb = self.color_bgr[v_idx, u_idx, ::-1].copy()
        pixel_uv = np.stack([u_idx, v_idx], axis=-1).astype(np.int32)
        return points_cam, colors_rgb, pixel_uv


class RealSenseCamera:
    """Context-managed Intel RealSense D435 wrapper with color-aligned depth."""

    def __init__(
        self,
        width: int = 848,
        height: int = 480,
        fps: int = 30,
        warmup_frames: int = 30,
        enable_filters: bool = True,
        serial_number: Optional[str] = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.warmup_frames = int(warmup_frames)
        self.enable_filters = bool(enable_filters)
        self.serial_number = serial_number

        self._rs = None
        self._pipeline = None
        self._align = None
        self._depth_scale: float = 0.001
        self._K: Optional[np.ndarray] = None
        self._dist: Optional[np.ndarray] = None
        self._filters: list = []

    @property
    def intrinsics(self) -> np.ndarray:
        if self._K is None:
            raise RuntimeError("Camera not started yet")
        return self._K.copy()

    @property
    def dist_coeffs(self) -> np.ndarray:
        if self._dist is None:
            raise RuntimeError("Camera not started yet")
        return self._dist.copy()

    def start(self) -> None:
        import pyrealsense2 as rs

        self._rs = rs
        self._pipeline = rs.pipeline()
        cfg = rs.config()
        if self.serial_number:
            cfg.enable_device(str(self.serial_number))
        cfg.enable_stream(
            rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps
        )
        cfg.enable_stream(
            rs.stream.depth, self.width, self.height, rs.format.z16, self.fps
        )

        profile = self._pipeline.start(cfg)
        depth_sensor = profile.get_device().first_depth_sensor()
        self._depth_scale = float(depth_sensor.get_depth_scale())

        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_stream.get_intrinsics()
        self._K = np.array(
            [
                [intr.fx, 0.0, intr.ppx],
                [0.0, intr.fy, intr.ppy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._dist = np.array(intr.coeffs[:5], dtype=np.float64)
        self._align = rs.align(rs.stream.color)

        if self.enable_filters:
            spatial = rs.spatial_filter()
            spatial.set_option(rs.option.filter_magnitude, 2)
            spatial.set_option(rs.option.filter_smooth_alpha, 0.5)
            spatial.set_option(rs.option.filter_smooth_delta, 20)
            temporal = rs.temporal_filter()
            hole_filling = rs.hole_filling_filter()
            self._filters = [spatial, temporal, hole_filling]
        else:
            self._filters = []

        # Allow auto-exposure and temporal filter to stabilize.
        for _ in range(self.warmup_frames):
            self._pipeline.wait_for_frames()

    def capture(self, num_temporal_frames: int = 5) -> RealSenseFrame:
        """Capture an aligned RGB-D frame (optionally feeding N frames through temporal filter)."""
        if self._pipeline is None or self._align is None:
            raise RuntimeError("Camera not started; call start() or use context manager.")

        depth_frame = None
        color_frame = None
        n_frames = max(1, int(num_temporal_frames)) if self.enable_filters else 1
        for _ in range(n_frames):
            frames = self._pipeline.wait_for_frames()
            aligned = self._align.process(frames)
            d_frame = aligned.get_depth_frame()
            c_frame = aligned.get_color_frame()
            if not d_frame or not c_frame:
                continue
            for flt in self._filters:
                d_frame = flt.process(d_frame)
            depth_frame = d_frame
            color_frame = c_frame

        if depth_frame is None or color_frame is None:
            raise RuntimeError("Failed to capture aligned RGB-D frame from RealSense.")

        color_bgr = np.asanyarray(color_frame.get_data()).copy()
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_m = depth_raw.astype(np.float32) * np.float32(self._depth_scale)

        return RealSenseFrame(
            color_bgr=color_bgr,
            depth_m=depth_m,
            intrinsics=self.intrinsics,
            dist_coeffs=self.dist_coeffs,
        )

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    def __enter__(self) -> "RealSenseCamera":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
