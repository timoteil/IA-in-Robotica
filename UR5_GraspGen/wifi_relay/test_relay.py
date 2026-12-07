"""Unit and integration tests for the Robotica Wi-Fi GraspGenX ZMQ relay."""

from __future__ import annotations

import concurrent.futures
import sys
import threading
import time
import unittest
from pathlib import Path

import msgpack
import msgpack_numpy
import numpy as np
import zmq

msgpack_numpy.patch()

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ur5_graspgenx.client import RemoteGraspGenXClient
from wifi_relay.relay import GraspGenXRelay, RelayConfig


class _MockH200Server:
    """In-process ZMQ REP server mimicking graspgenx_server.py on the H200."""

    def __init__(self, delay_s: float = 0.02) -> None:
        self.delay_s = delay_s
        self.slow_next = False
        self.slow_delay_s = 1.0
        self.received_order: list[int] = []
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REP)
        self._sock.setsockopt(zmq.LINGER, 0)
        self.port = self._sock.bind_to_random_port("tcp://127.0.0.1")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        poller = zmq.Poller()
        poller.register(self._sock, zmq.POLLIN)
        while not self._stop.is_set():
            events = dict(poller.poll(timeout=50))
            if self._sock not in events:
                continue
            raw = self._sock.recv()
            req = msgpack.unpackb(raw, raw=False)
            action = req.get("action")

            if self.slow_next:
                self.slow_next = False
                time.sleep(self.slow_delay_s)
            elif self.delay_s > 0:
                time.sleep(self.delay_s)

            if action == "health":
                resp = {"status": "ok", "device": "mock-h200"}
            elif action == "metadata":
                resp = {
                    "default_gripper": "onrobot_RG2",
                    "precision": {"backend": "mock", "fast_inference": False},
                }
            elif action == "infer_object":
                pc = np.asarray(req["point_cloud"], dtype=np.float32)
                # Tag response with mean x of input cloud so tests verify exact routing!
                tag_val = float(pc[:, 0].mean())
                self.received_order.append(int(round(tag_val)))
                grasp = np.eye(4, dtype=np.float32)
                grasp[0, 3] = tag_val
                resp = {
                    "grasps": grasp[None, :, :],
                    "confidences": np.array([0.92], dtype=np.float32),
                    "branch_tags": ["diff"],
                    "timing": {"infer_ms": self.delay_s * 1000.0},
                }
            else:
                resp = {"error": f"Unknown action: {action}"}

            self._sock.send(msgpack.packb(resp, use_bin_type=True))

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)
        self._sock.close(linger=0)
        self._ctx.term()


class TestGraspGenXRelay(unittest.TestCase):
    def test_concurrent_students_exact_routing(self) -> None:
        mock_h200 = _MockH200Server(delay_s=0.03)
        cfg = RelayConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=mock_h200.port,
            upstream_timeout_ms=5_000,
            max_queue_size=32,
            manage_tunnel=False,
        )
        try:
            with GraspGenXRelay(cfg) as relay:
                def run_student(student_id: int) -> tuple[int, float]:
                    pc = np.full((256, 3), float(student_id), dtype=np.float32)
                    with RemoteGraspGenXClient(
                        host="127.0.0.1", port=relay.bound_port, timeout_ms=10_000
                    ) as client:
                        h = client.health()
                        self.assertEqual(h["status"], "ok")
                        grasps, scores, tags, _ = client.infer_object(
                            pc, gripper_model="onrobot_RG2", num_grasps=10
                        )
                        self.assertEqual(grasps.shape, (1, 4, 4))
                        self.assertEqual(tags, ["diff"])
                        self.assertAlmostEqual(float(scores[0]), 0.92, places=3)
                        return student_id, float(grasps[0, 0, 3])

                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(run_student, range(1, 9)))

                for student_id, echoed_x in results:
                    self.assertAlmostEqual(echoed_x, float(student_id), places=4)

                # Verify local relay_status endpoint works without hitting H200
                with RemoteGraspGenXClient(
                    host="127.0.0.1", port=relay.bound_port, timeout_ms=5_000
                ) as client:
                    status = client._request({"action": "relay_status"})
                    self.assertEqual(status["status"], "ok")
                    self.assertTrue(status["relay"])
                    self.assertEqual(status["total_succeeded"], 16)  # 8 health + 8 infer_object
                    self.assertEqual(status["total_errors"], 0)
        finally:
            mock_h200.close()

    def test_upstream_timeout_recovers_for_next_student(self) -> None:
        mock_h200 = _MockH200Server(delay_s=0.01)
        mock_h200.slow_delay_s = 0.6
        cfg = RelayConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=mock_h200.port,
            upstream_timeout_ms=200,
            max_queue_size=16,
            manage_tunnel=False,
        )
        try:
            with GraspGenXRelay(cfg) as relay:
                # Trigger a slow H200 call that exceeds relay upstream timeout
                mock_h200.slow_next = True
                with RemoteGraspGenXClient(
                    host="127.0.0.1", port=relay.bound_port, timeout_ms=5_000
                ) as client1:
                    with self.assertRaises(RuntimeError) as ctx:
                        client1.health()
                    self.assertIn("timed out", str(ctx.exception).lower())

                # Wait for mock REP to finish its stale reply and ensure next student succeeds
                time.sleep(0.7)
                with RemoteGraspGenXClient(
                    host="127.0.0.1", port=relay.bound_port, timeout_ms=5_000
                ) as client2:
                    self.assertEqual(client2.health()["status"], "ok")
                    self.assertEqual(relay.stats.total_timeouts, 1)
                    self.assertEqual(relay.stats.total_succeeded, 1)
        finally:
            mock_h200.close()

    def test_queue_full_returns_clean_error(self) -> None:
        mock_h200 = _MockH200Server(delay_s=0.25)
        cfg = RelayConfig(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream_host="127.0.0.1",
            upstream_port=mock_h200.port,
            upstream_timeout_ms=5_000,
            max_queue_size=1,
            manage_tunnel=False,
        )
        try:
            with GraspGenXRelay(cfg) as relay:
                def call_health(_idx: int) -> str:
                    with RemoteGraspGenXClient(
                        host="127.0.0.1", port=relay.bound_port, timeout_ms=5_000
                    ) as c:
                        try:
                            c.health()
                            return "ok"
                        except RuntimeError as exc:
                            return str(exc)

                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                    outcomes = list(pool.map(call_health, range(6)))

                self.assertTrue(any(o == "ok" for o in outcomes))
                self.assertTrue(any("queue is full" in o.lower() for o in outcomes))
                self.assertGreaterEqual(relay.stats.total_rejected_full, 1)
        finally:
            mock_h200.close()


if __name__ == "__main__":
    unittest.main()
