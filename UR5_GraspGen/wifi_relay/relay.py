"""Thread-safe multi-student ZMQ relay with a managed SSH tunnel to the H200 server.

Students on the Robotica Wi-Fi connect their existing ``RemoteGraspGenXClient``
(``zmq.REQ``) directly to this laptop's LAN IP (e.g. ``10.23.9.60:5556``).
This relay:
  1. Accepts concurrent student requests on a ``zmq.ROUTER`` frontend without blocking.
  2. Queues requests in strict FIFO order (matching single-GPU inference on the H200).
  3. Forwards raw msgpack frames byte-for-byte over a managed SSH tunnel to the H200
     ``graspgenx_server.py`` (``zmq.REP``).
  4. Isolates upstream timeouts/disconnects so one failed request resets the backend
     socket and returns a clean error frame instead of wedging other students.
"""

from __future__ import annotations

import errno
import fcntl
import logging
import queue
import socket
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

import msgpack
import zmq

logger = logging.getLogger(__name__)


def _get_interface_ipv4(interface: str) -> Optional[str]:
    """Return IPv4 address bound to a Linux network interface (e.g. 'wlo1'), or None."""
    SIOCGIFADDR = 0x8915
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        packed_ifname = struct.pack("256s", interface[:15].encode("utf-8"))
        res = fcntl.ioctl(sock.fileno(), SIOCGIFADDR, packed_ifname)
        return socket.inet_ntoa(res[20:24])
    except OSError:
        return None
    finally:
        sock.close()


def detect_lan_ip(preferred_interfaces: tuple[str, ...] = ("wlo1", "wlan0", "eth0", "enp0s31f6")) -> str:
    """Best-effort detection of this laptop's Wi-Fi / LAN IPv4 address."""
    for iface in preferred_interfaces:
        ip = _get_interface_ipv4(iface)
        if ip and not ip.startswith("127."):
            return ip

    # Fallback: ask the OS routing table which local IP reaches the LAN / default route.
    for probe in ("10.23.9.1", "192.168.1.1", "8.8.8.8"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect((probe, 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        except OSError:
            continue
        finally:
            sock.close()

    return "127.0.0.1"


def _summarize_request(raw_payload: bytes) -> tuple[str, str]:
    """Extract (action, brief_detail) from a msgpack request without altering raw bytes."""
    try:
        # Unpack without numpy object_hook so large point clouds stay as raw bytes/metadata.
        obj = msgpack.unpackb(raw_payload, raw=False)
        if not isinstance(obj, dict):
            return "unknown", f"{len(raw_payload)}B"
        action = str(obj.get("action", "unknown"))
        details: list[str] = []
        pc = obj.get("point_cloud")
        if isinstance(pc, dict):
            shape = pc.get("shape") or pc.get(b"shape")
            if shape and len(shape) >= 1:
                details.append(f"pts={shape[0]}")
        elif hasattr(pc, "shape"):
            details.append(f"pts={pc.shape[0]}")
        planner = obj.get("planner")
        if planner:
            details.append(f"planner={planner}")
        num_grasps = obj.get("num_grasps")
        if num_grasps is not None:
            details.append(f"n={num_grasps}")
        return action, ", ".join(details) if details else f"{len(raw_payload)}B"
    except Exception:
        return "binary", f"{len(raw_payload)}B"


def _pack_error(message: str) -> bytes:
    return msgpack.packb({"error": message}, use_bin_type=True)


class SSHTunnelManager:
    """Spawns and auto-restarts a local SSH port-forward tunnel to the H200 server."""

    def __init__(
        self,
        ssh_target: str = "ai@100.111.12.103",
        local_port: int = 15556,
        remote_port: int = 5556,
        remote_host: str = "127.0.0.1",
        ssh_port: int = 22,
        identity_file: Optional[str] = None,
    ) -> None:
        self.ssh_target = ssh_target
        self.local_port = int(local_port)
        self.remote_port = int(remote_port)
        self.remote_host = remote_host
        self.ssh_port = int(ssh_port)
        self.identity_file = identity_file

        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._lock = threading.Lock()
        self._last_restart_ts: float = 0.0

    @property
    def is_alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _build_cmd(self) -> list[str]:
        cmd = [
            "ssh",
            "-N",
            "-T",
            "-p",
            str(self.ssh_port),
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-L",
            f"127.0.0.1:{self.local_port}:{self.remote_host}:{self.remote_port}",
        ]
        if self.identity_file:
            cmd.extend(["-i", self.identity_file])
        cmd.append(self.ssh_target)
        return cmd

    def _wait_tcp_ready(self, proc: subprocess.Popen[bytes], timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ret = proc.poll()
            if ret is not None:
                err = ""
                if proc.stderr is not None:
                    err = proc.stderr.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"SSH tunnel to {self.ssh_target} exited immediately (rc={ret}): {err}"
                )
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.25)
            try:
                s.connect(("127.0.0.1", self.local_port))
                return
            except OSError:
                time.sleep(0.1)
            finally:
                s.close()
        raise TimeoutError(
            f"Timed out after {timeout_s:.1f}s waiting for SSH tunnel on 127.0.0.1:{self.local_port}"
        )

    def start(self, wait_timeout_s: float = 15.0) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            cmd = self._build_cmd()
            logger.info(
                "[SSH] Starting tunnel 127.0.0.1:%d -> %s (%s:%d)",
                self.local_port,
                self.ssh_target,
                self.remote_host,
                self.remote_port,
            )
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            try:
                self._wait_tcp_ready(proc, wait_timeout_s)
            except Exception:
                self._terminate_proc(proc)
                raise
            self._proc = proc
            self._last_restart_ts = time.monotonic()
            logger.info("[SSH] Tunnel established (pid=%d).", proc.pid)

    def ensure_running(self, min_retry_interval_s: float = 2.0) -> bool:
        """Restart the SSH tunnel if it died. Returns True if running."""
        if self.is_alive:
            return True
        now = time.monotonic()
        if now - self._last_restart_ts < min_retry_interval_s:
            return False
        self._last_restart_ts = now
        try:
            logger.warning("[SSH] Tunnel is down; attempting reconnect to %s...", self.ssh_target)
            self.start(wait_timeout_s=10.0)
            return True
        except Exception as exc:
            logger.error("[SSH] Tunnel reconnect failed: %s", exc)
            return False

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            logger.info("[SSH] Stopping tunnel (pid=%d).", proc.pid)
            self._terminate_proc(proc)


@dataclass
class RelayConfig:
    """Configuration for ``GraspGenXRelay``."""

    listen_host: str = "auto"
    listen_port: int = 5556
    upstream_host: str = "127.0.0.1"
    upstream_port: int = 15556
    upstream_timeout_ms: int = 45_000
    max_queue_size: int = 64
    manage_tunnel: bool = True
    ssh_target: str = "ai@100.111.12.103"
    remote_port: int = 5556
    ssh_port: int = 22
    ssh_identity_file: Optional[str] = None


@dataclass
class RelayStats:
    """Runtime counters for the relay."""

    started_at: float = 0.0
    total_requests: int = 0
    total_succeeded: int = 0
    total_errors: int = 0
    total_rejected_full: int = 0
    total_timeouts: int = 0


@dataclass
class _QueuedRequest:
    req_id: int
    client_tag: str
    envelope: list[bytes]
    payload: bytes
    action: str
    detail: str
    enqueued_at: float


class GraspGenXRelay:
    """Multi-student ZMQ ROUTER -> FIFO Queue -> ZMQ REQ relay to remote H200 GraspGenX."""

    def __init__(self, config: RelayConfig) -> None:
        self.config = config
        self.stats = RelayStats()
        self.lan_ip = detect_lan_ip()

        self._tunnel: Optional[SSHTunnelManager] = None
        if config.manage_tunnel:
            self._tunnel = SSHTunnelManager(
                ssh_target=config.ssh_target,
                local_port=config.upstream_port,
                remote_port=config.remote_port,
                ssh_port=config.ssh_port,
                identity_file=config.ssh_identity_file,
            )

        self._ctx: Optional[zmq.Context] = None
        self._queue: queue.Queue[_QueuedRequest] = queue.Queue(
            maxsize=max(1, int(config.max_queue_size))
        )
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._start_error: Optional[BaseException] = None
        self._frontend_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._inproc_replies = f"inproc://graspgenx-relay-replies-{id(self)}"
        self._req_counter = 0

        self.bound_host: str = ""
        self.bound_port: int = 0

    @property
    def upstream_address(self) -> str:
        return f"tcp://{self.config.upstream_host}:{self.config.upstream_port}"

    @property
    def student_connect_address(self) -> str:
        host = self.lan_ip if self.bound_host in ("0.0.0.0", "*") else self.bound_host
        return f"tcp://{host}:{self.bound_port}"

    def _bind_frontend(self, sock: zmq.Socket) -> tuple[str, int]:
        req_host = self.config.listen_host.strip()
        req_port = int(self.config.listen_port)

        if req_host.lower() == "auto":
            candidates = ["0.0.0.0"]
            if self.lan_ip not in ("0.0.0.0", "127.0.0.1"):
                candidates.append(self.lan_ip)
            else:
                candidates.append("127.0.0.1")
        else:
            candidates = [req_host]

        last_exc: Optional[Exception] = None
        for idx, host in enumerate(candidates):
            addr = f"tcp://{host}:{req_port}"
            try:
                if req_port == 0:
                    actual_port = sock.bind_to_random_port(f"tcp://{host}")
                else:
                    sock.bind(addr)
                    actual_port = req_port
                if idx > 0:
                    logger.warning(
                        "[Relay] 0.0.0.0:%d is already in use (likely local loopback tunnel); "
                        "bound directly to LAN interface %s:%d instead.",
                        req_port,
                        host,
                        actual_port,
                    )
                return host, actual_port
            except zmq.ZMQError as exc:
                last_exc = exc
                if exc.errno == errno.EADDRINUSE and idx + 1 < len(candidates):
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def start(self, startup_timeout_s: float = 20.0) -> None:
        """Start the optional SSH tunnel, backend worker, and ZMQ ROUTER frontend."""
        if self._frontend_thread is not None and self._frontend_thread.is_alive():
            return

        self._stop_event.clear()
        self._ready_event.clear()
        self._start_error = None
        self.stats = RelayStats(started_at=time.monotonic())

        if self._tunnel is not None:
            self._tunnel.start(wait_timeout_s=min(15.0, startup_timeout_s))

        self._ctx = zmq.Context()

        self._frontend_thread = threading.Thread(
            target=self._frontend_loop,
            name="graspgenx-relay-frontend",
            daemon=True,
        )
        self._frontend_thread.start()

        if not self._ready_event.wait(timeout=startup_timeout_s):
            self.stop()
            raise TimeoutError("Timed out waiting for relay frontend socket to bind.")

        if self._start_error is not None:
            err = self._start_error
            self.stop()
            raise err

        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="graspgenx-relay-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self) -> None:
        """Stop frontend, backend worker, ZMQ context, and managed SSH tunnel."""
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None
        if self._frontend_thread is not None:
            self._frontend_thread.join(timeout=5.0)
            self._frontend_thread = None
        if self._ctx is not None:
            try:
                self._ctx.term()
            except Exception:
                pass
            self._ctx = None
        if self._tunnel is not None:
            self._tunnel.stop()

    def __enter__(self) -> "GraspGenXRelay":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def _build_status_payload(self) -> bytes:
        uptime = time.monotonic() - self.stats.started_at if self.stats.started_at else 0.0
        return msgpack.packb(
            {
                "status": "ok",
                "relay": True,
                "listen_address": f"tcp://{self.bound_host}:{self.bound_port}",
                "student_connect_address": self.student_connect_address,
                "upstream_address": self.upstream_address,
                "tunnel_managed": self._tunnel is not None,
                "tunnel_alive": self._tunnel.is_alive if self._tunnel is not None else None,
                "pending_queue": self._queue.qsize(),
                "max_queue_size": self.config.max_queue_size,
                "uptime_s": round(uptime, 2),
                "total_requests": self.stats.total_requests,
                "total_succeeded": self.stats.total_succeeded,
                "total_errors": self.stats.total_errors,
                "total_timeouts": self.stats.total_timeouts,
                "total_rejected_full": self.stats.total_rejected_full,
            },
            use_bin_type=True,
        )

    def _frontend_loop(self) -> None:
        assert self._ctx is not None
        frontend: Optional[zmq.Socket] = None
        reply_pull: Optional[zmq.Socket] = None
        try:
            frontend = self._ctx.socket(zmq.ROUTER)
            frontend.setsockopt(zmq.LINGER, 0)
            self.bound_host, self.bound_port = self._bind_frontend(frontend)

            reply_pull = self._ctx.socket(zmq.PULL)
            reply_pull.setsockopt(zmq.LINGER, 0)
            reply_pull.bind(self._inproc_replies)
        except BaseException as exc:
            self._start_error = exc
            if frontend is not None:
                frontend.close(linger=0)
            if reply_pull is not None:
                reply_pull.close(linger=0)
            self._ready_event.set()
            return

        self._ready_event.set()
        logger.info(
            "[Relay] Listening on tcp://%s:%d -> upstream %s (max_queue=%d)",
            self.bound_host,
            self.bound_port,
            self.upstream_address,
            self.config.max_queue_size,
        )

        poller = zmq.Poller()
        poller.register(frontend, zmq.POLLIN)
        poller.register(reply_pull, zmq.POLLIN)

        try:
            while not self._stop_event.is_set():
                try:
                    events = dict(poller.poll(timeout=100))
                except zmq.ZMQError as exc:
                    if self._stop_event.is_set() or exc.errno == zmq.ETERM:
                        break
                    logger.warning("[Relay] Poller error: %s", exc)
                    continue

                if reply_pull in events:
                    while True:
                        try:
                            reply_frames = reply_pull.recv_multipart(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        try:
                            frontend.send_multipart(reply_frames, flags=zmq.NOBLOCK)
                        except zmq.ZMQError as exc:
                            logger.warning("[Relay] Failed sending reply to client: %s", exc)

                if frontend in events:
                    while True:
                        try:
                            frames = frontend.recv_multipart(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        self._handle_incoming_frames(frontend, frames)
        finally:
            poller.unregister(frontend)
            poller.unregister(reply_pull)
            frontend.close(linger=0)
            reply_pull.close(linger=0)

    def _handle_incoming_frames(self, frontend: zmq.Socket, frames: list[bytes]) -> None:
        try:
            sep_idx = frames.index(b"")
        except ValueError:
            logger.warning("[Relay] Dropping malformed ZMQ frame without empty delimiter.")
            return
        if sep_idx + 1 >= len(frames):
            logger.warning("[Relay] Dropping empty ZMQ request frame.")
            return

        envelope = frames[:sep_idx]
        payload = frames[sep_idx + 1]
        client_tag = envelope[0].hex()[:8] if envelope else "anon"
        action, detail = _summarize_request(payload)

        if action == "relay_status":
            frontend.send_multipart([*envelope, b"", self._build_status_payload()])
            return

        self._req_counter += 1
        req_id = self._req_counter
        self.stats.total_requests += 1

        item = _QueuedRequest(
            req_id=req_id,
            client_tag=client_tag,
            envelope=envelope,
            payload=payload,
            action=action,
            detail=detail,
            enqueued_at=time.monotonic(),
        )
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.stats.total_rejected_full += 1
            self.stats.total_errors += 1
            logger.warning(
                "[req #%d client=%s] Rejected %s (%s): relay queue full (%d).",
                req_id,
                client_tag,
                action,
                detail,
                self.config.max_queue_size,
            )
            err_reply = _pack_error(
                f"GraspGenX relay queue is full ({self.config.max_queue_size} pending). "
                "Please retry in a moment."
            )
            frontend.send_multipart([*envelope, b"", err_reply])

    def _connect_backend(self) -> zmq.Socket:
        assert self._ctx is not None
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        timeout = int(self.config.upstream_timeout_ms)
        sock.setsockopt(zmq.RCVTIMEO, timeout)
        sock.setsockopt(zmq.SNDTIMEO, timeout)
        sock.connect(self.upstream_address)
        return sock

    def _worker_loop(self) -> None:
        assert self._ctx is not None
        reply_push = self._ctx.socket(zmq.PUSH)
        reply_push.setsockopt(zmq.LINGER, 0)
        reply_push.connect(self._inproc_replies)

        backend: Optional[zmq.Socket] = None
        try:
            while not self._stop_event.is_set():
                try:
                    req = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                wait_ms = (time.monotonic() - req.enqueued_at) * 1000.0
                t_up0 = time.monotonic()
                reply_bytes: bytes

                try:
                    if self._tunnel is not None and not self._tunnel.ensure_running():
                        raise RuntimeError(
                            f"SSH tunnel to {self.config.ssh_target} is currently disconnected."
                        )

                    if backend is None:
                        backend = self._connect_backend()

                    backend.send(req.payload)
                    reply_bytes = backend.recv()
                    up_ms = (time.monotonic() - t_up0) * 1000.0
                    total_ms = (time.monotonic() - req.enqueued_at) * 1000.0
                    self.stats.total_succeeded += 1
                    logger.info(
                        "[req #%d client=%s] action=%s (%s) queue=%.1fms upstream=%.1fms "
                        "total=%.1fms pending=%d",
                        req.req_id,
                        req.client_tag,
                        req.action,
                        req.detail,
                        wait_ms,
                        up_ms,
                        total_ms,
                        self._queue.qsize(),
                    )
                except zmq.Again:
                    # Reset REQ socket immediately to avoid EFSM on the next student request.
                    if backend is not None:
                        backend.close(linger=0)
                        backend = None
                    self.stats.total_timeouts += 1
                    self.stats.total_errors += 1
                    logger.error(
                        "[req #%d client=%s] action=%s TIMED OUT after %d ms (pending=%d); "
                        "resetting upstream socket.",
                        req.req_id,
                        req.client_tag,
                        req.action,
                        self.config.upstream_timeout_ms,
                        self._queue.qsize(),
                    )
                    if self._tunnel is not None and not self._tunnel.is_alive:
                        self._tunnel.ensure_running()
                    reply_bytes = _pack_error(
                        f"H200 GraspGenX server timed out after {self.config.upstream_timeout_ms} ms "
                        "via relay."
                    )
                except Exception as exc:
                    if backend is not None:
                        backend.close(linger=0)
                        backend = None
                    self.stats.total_errors += 1
                    logger.error(
                        "[req #%d client=%s] action=%s upstream error: %s",
                        req.req_id,
                        req.client_tag,
                        req.action,
                        exc,
                    )
                    reply_bytes = _pack_error(f"Relay upstream error: {exc}")

                try:
                    reply_push.send_multipart([*req.envelope, b"", reply_bytes])
                except zmq.ZMQError as exc:
                    if not self._stop_event.is_set():
                        logger.warning("[Relay] Could not forward reply to frontend: %s", exc)
                finally:
                    self._queue.task_done()
        finally:
            if backend is not None:
                backend.close(linger=0)
            reply_push.close(linger=0)
