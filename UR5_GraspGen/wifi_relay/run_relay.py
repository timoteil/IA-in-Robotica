#!/usr/bin/env python3
"""Run the Robotica Wi-Fi -> H200 GraspGenX relay on the instructor laptop.

Usage:
    # Default: auto-manages SSH tunnel to ai@100.111.12.103 and listens on Wi-Fi port 5556
    python wifi_relay/run_relay.py

    # Reuse an already-running local SSH tunnel on 127.0.0.1:5556:
    python wifi_relay/run_relay.py --no-ssh-tunnel --upstream-port 5556
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

# Allow invoking as `python wifi_relay/run_relay.py` from repo root or anywhere.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ur5_graspgenx.client import RemoteGraspGenXClient
from wifi_relay.relay import GraspGenXRelay, RelayConfig

logger = logging.getLogger("wifi_relay")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Relay GraspGenX ZMQ requests from Robotica Wi-Fi student laptops to H200 over SSH."
    )
    p.add_argument(
        "--listen-host",
        type=str,
        default="auto",
        help="Interface IP to bind ('auto' tries 0.0.0.0 and falls back to Wi-Fi LAN IP if loopback 5556 is busy)",
    )
    p.add_argument("--listen-port", type=int, default=5556, help="Port students connect to (default: 5556)")
    p.add_argument(
        "--ssh-target",
        type=str,
        default="ai@100.111.12.103",
        help="SSH user@host for the H200 server (default: ai@100.111.12.103)",
    )
    p.add_argument("--ssh-port", type=int, default=22, help="SSH port on the H200 server (default: 22)")
    p.add_argument("--ssh-identity", type=str, default=None, help="Optional SSH private key path")
    p.add_argument(
        "--remote-port",
        type=int,
        default=5556,
        help="GraspGenX ZMQ port on the H200 server (default: 5556)",
    )
    p.add_argument(
        "--tunnel-port",
        type=int,
        default=15556,
        help="Local loopback port for the managed SSH tunnel (default: 15556)",
    )
    p.add_argument(
        "--no-ssh-tunnel",
        action="store_true",
        help="Do not spawn SSH; connect directly to an existing upstream at --upstream-host:--upstream-port",
    )
    p.add_argument("--upstream-host", type=str, default="127.0.0.1", help="Upstream ZMQ host (default: 127.0.0.1)")
    p.add_argument(
        "--upstream-port",
        type=int,
        default=None,
        help="Upstream ZMQ port (defaults to --tunnel-port, or 5556 when --no-ssh-tunnel is set)",
    )
    p.add_argument(
        "--upstream-timeout-ms",
        type=int,
        default=45_000,
        help="Per-request upstream timeout in ms (keep lower than client 60000 ms; default: 45000)",
    )
    p.add_argument(
        "--max-queue",
        type=int,
        default=64,
        help="Maximum queued concurrent student requests before returning queue-full errors (default: 64)",
    )
    p.add_argument(
        "--skip-initial-health",
        action="store_true",
        help="Skip probing the H200 health/metadata endpoint on startup",
    )
    p.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p.parse_args()


def _probe_h200(relay: GraspGenXRelay) -> None:
    probe_host = relay.lan_ip if relay.bound_host in ("0.0.0.0", "*") else relay.bound_host
    logger.info("Probing end-to-end relay -> H200 via tcp://%s:%d ...", probe_host, relay.bound_port)
    with RemoteGraspGenXClient(host=probe_host, port=relay.bound_port, timeout_ms=10_000) as client:
        health = client.health()
        meta = client.metadata()
    logger.info(
        "H200 ready! health=%s, backend=%s, default_gripper=%s",
        health.get("status"),
        meta.get("precision", {}).get("backend"),
        meta.get("default_gripper"),
    )


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    manage_tunnel = not args.no_ssh_tunnel
    if args.upstream_port is not None:
        upstream_port = int(args.upstream_port)
    else:
        upstream_port = int(args.tunnel_port) if manage_tunnel else 5556

    cfg = RelayConfig(
        listen_host=args.listen_host,
        listen_port=int(args.listen_port),
        upstream_host=args.upstream_host,
        upstream_port=upstream_port,
        upstream_timeout_ms=int(args.upstream_timeout_ms),
        max_queue_size=int(args.max_queue),
        manage_tunnel=manage_tunnel,
        ssh_target=args.ssh_target,
        remote_port=int(args.remote_port),
        ssh_port=int(args.ssh_port),
        ssh_identity_file=args.ssh_identity,
    )

    relay = GraspGenXRelay(cfg)
    stopping = False

    def _handle_signal(signum, _frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            logger.info("Received signal %d, shutting down relay...", signum)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        relay.start()
        if not args.skip_initial_health:
            try:
                _probe_h200(relay)
            except Exception as exc:
                logger.warning(
                    "Initial H200 probe failed (%s). Relay is still running; "
                    "make sure graspgenx_server.py is started on %s.",
                    exc,
                    args.ssh_target,
                )

        student_host = relay.lan_ip if relay.bound_host in ("0.0.0.0", "*") else relay.bound_host
        print("\n" + "=" * 72)
        print("  GraspGenX Robotica Wi-Fi Relay READY")
        print("=" * 72)
        print(f"  Bound endpoint   : tcp://{relay.bound_host}:{relay.bound_port}")
        print(f"  Students connect : {student_host}:{relay.bound_port}")
        print(f"  Upstream H200    : {relay.upstream_address} (ssh_tunnel={'on -> ' + args.ssh_target if manage_tunnel else 'external'})")
        print("-" * 72)
        print("  On each student laptop (Wi-Fi 'Robotica'):")
        print(f"    1) Set server.host: \"{student_host}\" and server.port: {relay.bound_port} in config/robot.yaml")
        print(f"    2) Smoke test: python scripts/smoke_test_server.py --host {student_host} --port {relay.bound_port}")
        print("    3) Run loop  : python scripts/run_grasp_loop.py --auto --select-object --park-first --no-preview")
        print("-" * 72)
        print("  If students cannot connect, open UFW on this laptop once:")
        print(f"    bash wifi_relay/setup_firewall.sh {relay.bound_port}")
        print("=" * 72 + "\n", flush=True)

        while not stopping:
            time.sleep(0.25)
    finally:
        stats = relay.stats
        relay.stop()
        logger.info(
            "Relay stopped. served=%d succeeded=%d errors=%d timeouts=%d rejected_full=%d",
            stats.total_requests,
            stats.total_succeeded,
            stats.total_errors,
            stats.total_timeouts,
            stats.total_rejected_full,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
