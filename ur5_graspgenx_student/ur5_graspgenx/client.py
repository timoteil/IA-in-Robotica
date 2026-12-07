"""Lightweight torch-free ZMQ/msgpack client for GraspGenXZMQServer."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import msgpack
import msgpack_numpy
import numpy as np
import zmq

msgpack_numpy.patch()

# Exact sweep-volume v2 presets matching GraspGenX's gripper_descriptions configs.
# Allows using infer_object / infer_scene_pc (GraspMoE) from a laptop without
# installing the full GraspGenX repository or gripper asset files.
GRIPPER_SWEEP_PRESETS: Dict[str, dict] = {
    "onrobot_RG2": {
        "extents_open": np.array([0.102, 0.02, 0.028], dtype=np.float32),
        "offset_open": np.array([0.0, 0.0, 0.175], dtype=np.float32),
        "extents_mid": np.array([0.065, 0.02, 0.028], dtype=np.float32),
        "offset_mid": np.array([0.0, 0.0, 0.207], dtype=np.float32),
        "gripper_type": 1,  # revolute_2f
        "fingertip_depth": 0.18,
    },
    "onrobot_RG6": {
        "extents_open": np.array([0.15, 0.025, 0.036], dtype=np.float32),
        "offset_open": np.array([0.0, 0.0, 0.209], dtype=np.float32),
        "extents_mid": np.array([0.09, 0.025, 0.036], dtype=np.float32),
        "offset_mid": np.array([0.0, 0.0, 0.25], dtype=np.float32),
        "gripper_type": 1,  # revolute_2f
        "fingertip_depth": 0.22,
    },
}


def get_sweep_volume_params(gripper_model: str) -> dict:
    """Return msgpack-ready sweep_volume_params dict for a supported OnRobot gripper."""
    if gripper_model not in GRIPPER_SWEEP_PRESETS:
        raise ValueError(
            f"Unsupported preset {gripper_model!r}. Available: {sorted(GRIPPER_SWEEP_PRESETS)}"
        )
    preset = GRIPPER_SWEEP_PRESETS[gripper_model]
    return {
        k: (v.copy() if isinstance(v, np.ndarray) else v)
        for k, v in preset.items()
    }


def _filter_threshold_topk(
    grasps: np.ndarray,
    confidences: np.ndarray,
    tags: list[str],
    grasp_threshold: float,
    topk_num_grasps: int,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    if len(grasps) == 0:
        return (
            np.zeros((0, 4, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            [],
        )
    if grasp_threshold > 0.0:
        keep = confidences >= grasp_threshold
        grasps = grasps[keep]
        confidences = confidences[keep]
        tags = [t for t, k in zip(tags, keep) if k]
    if len(grasps) == 0:
        return (
            np.zeros((0, 4, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            [],
        )
    order = np.argsort(-confidences)
    if topk_num_grasps > 0:
        order = order[:topk_num_grasps]
    grasps = grasps[order]
    confidences = confidences[order]
    tags = [tags[i] for i in order] if tags else []
    return grasps, confidences, tags


class RemoteGraspGenXClient:
    """ZMQ REQ client compatible with GraspGenX's client-server/graspgenx_server.py."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5556,
        timeout_ms: Optional[int] = 60_000,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_ms = timeout_ms
        self._ctx: Optional[zmq.Context] = None
        self._sock: Optional[zmq.Socket] = None

    @property
    def address(self) -> str:
        return f"tcp://{self.host}:{self.port}"

    def connect(self) -> None:
        if self._sock is not None:
            return
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.REQ)
        if self.timeout_ms is not None:
            self._sock.setsockopt(zmq.RCVTIMEO, int(self.timeout_ms))
            self._sock.setsockopt(zmq.SNDTIMEO, int(self.timeout_ms))
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(self.address)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None

    def __enter__(self) -> "RemoteGraspGenXClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _request(self, payload: dict) -> dict:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        try:
            self._sock.send(msgpack.packb(payload, use_bin_type=True))
            raw = self._sock.recv()
        except zmq.error.Again as exc:
            self.close()
            raise TimeoutError(
                f"GraspGenX server at {self.address} timed out after {self.timeout_ms} ms. "
                "Check that you are connected to the Robotica Wi-Fi and the GraspGenX relay is running."
            ) from exc
        response = msgpack.unpackb(raw, raw=False)
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"GraspGenX server error: {response['error']}")
        return response

    def health(self) -> dict:
        return self._request({"action": "health"})

    def metadata(self) -> dict:
        return self._request({"action": "metadata"})

    def infer_by_name(
        self,
        point_cloud: np.ndarray,
        gripper_name: str = "onrobot_RG2",
        num_grasps: int = 100,
        grasp_threshold: float = -1.0,
        topk_num_grasps: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run name-based diffusion inference (`action: infer`)."""
        pc = np.ascontiguousarray(point_cloud, dtype=np.float32)
        resp = self._request(
            {
                "action": "infer",
                "point_cloud": pc,
                "gripper_name": gripper_name,
                "num_grasps": int(num_grasps),
                "grasp_threshold": float(grasp_threshold),
                "topk_num_grasps": int(topk_num_grasps),
            }
        )
        grasps = np.asarray(resp["grasps"], dtype=np.float32).reshape(-1, 4, 4)
        conf = np.asarray(resp["confidences"], dtype=np.float32).reshape(-1)
        infer_ms = float(resp.get("timing", {}).get("infer_ms", 0.0))
        return grasps, conf, infer_ms

    def infer_object(
        self,
        point_cloud: np.ndarray,
        gripper_model: str = "onrobot_RG2",
        planner: str = "graspmoe",
        num_grasps: int = 100,
        grasp_threshold: float = -1.0,
        topk_num_grasps: int = 100,
        sweep_volume_params: Optional[dict] = None,
        moe_obb_density: Optional[str] = None,
        moe_obb_position_spacing_cm: Optional[float] = None,
        moe_num_yaws: Optional[int] = None,
        moe_z_offsets_cm: Optional[Sequence[float]] = None,
        moe_obb_mode: Optional[str] = None,
        moe_skip_obb_rule: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, list[str], float]:
        """Run GraspMoE or diffusion on a single segmented object point cloud.

        Returns:
            (grasps (K,4,4), confidences (K,), branch_tags, infer_ms) in the
            coordinate frame of the input point cloud.
        """
        pc = np.ascontiguousarray(point_cloud, dtype=np.float32)
        params = (
            sweep_volume_params
            if sweep_volume_params is not None
            else get_sweep_volume_params(gripper_model)
        )
        payload: dict = {
            "action": "infer_object",
            "point_cloud": pc,
            "sweep_volume_params": params,
            "planner": str(planner),
            "num_grasps": int(num_grasps),
        }
        if moe_obb_density is not None:
            payload["moe_obb_density"] = str(moe_obb_density)
        if moe_obb_position_spacing_cm is not None:
            payload["moe_obb_position_spacing_cm"] = float(moe_obb_position_spacing_cm)
        if moe_num_yaws is not None:
            payload["moe_num_yaws"] = int(moe_num_yaws)
        if moe_z_offsets_cm is not None:
            payload["moe_z_offsets_cm"] = [float(x) for x in moe_z_offsets_cm]
        if moe_obb_mode is not None:
            payload["moe_obb_mode"] = str(moe_obb_mode)
        if moe_skip_obb_rule is not None:
            payload["moe_skip_obb_rule"] = str(moe_skip_obb_rule)

        resp = self._request(payload)
        grasps = np.asarray(resp["grasps"], dtype=np.float32).reshape(-1, 4, 4)
        conf = np.asarray(resp["confidences"], dtype=np.float32).reshape(-1)
        tags = list(resp.get("branch_tags", []))
        infer_ms = float(resp.get("timing", {}).get("infer_ms", 0.0))
        grasps, conf, tags = _filter_threshold_topk(
            grasps, conf, tags, grasp_threshold, topk_num_grasps
        )
        return grasps, conf, tags, infer_ms

    def infer_scene_pc(
        self,
        point_cloud: np.ndarray,
        instance_mask: np.ndarray,
        gripper_model: str = "onrobot_RG2",
        planner: str = "graspmoe",
        min_object_points: int = 100,
        num_grasps: int = 100,
        grasp_threshold: float = -1.0,
        topk_num_grasps: int = 100,
        sweep_volume_params: Optional[dict] = None,
        moe_obb_density: Optional[str] = None,
        moe_obb_position_spacing_cm: Optional[float] = None,
        moe_num_yaws: Optional[int] = None,
        moe_z_offsets_cm: Optional[Sequence[float]] = None,
        moe_obb_mode: Optional[str] = None,
        moe_skip_obb_rule: Optional[str] = None,
    ) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray, list[str]]], float]:
        """Run batched multi-object inference on a labeled scene point cloud."""
        pc = np.ascontiguousarray(point_cloud, dtype=np.float32)
        mask = np.ascontiguousarray(instance_mask, dtype=np.int32)
        params = (
            sweep_volume_params
            if sweep_volume_params is not None
            else get_sweep_volume_params(gripper_model)
        )
        payload: dict = {
            "action": "infer_scene_pc",
            "point_cloud": pc,
            "instance_mask": mask,
            "sweep_volume_params": params,
            "planner": str(planner),
            "min_object_points": int(min_object_points),
            "num_grasps": int(num_grasps),
        }
        if moe_obb_density is not None:
            payload["moe_obb_density"] = str(moe_obb_density)
        if moe_obb_position_spacing_cm is not None:
            payload["moe_obb_position_spacing_cm"] = float(moe_obb_position_spacing_cm)
        if moe_num_yaws is not None:
            payload["moe_num_yaws"] = int(moe_num_yaws)
        if moe_z_offsets_cm is not None:
            payload["moe_z_offsets_cm"] = [float(x) for x in moe_z_offsets_cm]
        if moe_obb_mode is not None:
            payload["moe_obb_mode"] = str(moe_obb_mode)
        if moe_skip_obb_rule is not None:
            payload["moe_skip_obb_rule"] = str(moe_skip_obb_rule)

        resp = self._request(payload)
        ids = np.asarray(resp["instance_ids"]).reshape(-1).tolist()
        grasps_list = resp["grasps"]
        conf_list = resp["confidences"]
        tags_list = resp.get("branch_tags", [[]] * len(grasps_list))
        infer_ms = float(resp.get("timing", {}).get("infer_ms", 0.0))

        results: Dict[int, Tuple[np.ndarray, np.ndarray, list[str]]] = {}
        for i, inst_id in enumerate(ids):
            g = np.asarray(grasps_list[i], dtype=np.float32).reshape(-1, 4, 4)
            c = np.asarray(conf_list[i], dtype=np.float32).reshape(-1)
            t = list(tags_list[i])
            g, c, t = _filter_threshold_topk(g, c, t, grasp_threshold, topk_num_grasps)
            if len(g) > 0:
                results[int(inst_id)] = (g, c, t)
        return results, infer_ms
