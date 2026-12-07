"""UR5 arm control via ur-rtde and pluggable OnRobot RG2/RG6 gripper backends."""

from __future__ import annotations

import http.client
import logging
import time
import xmlrpc.client
from typing import Callable, Dict, Optional

import numpy as np

from ur5_graspgenx.config import matrix_to_ur_pose, ur_pose_to_matrix
from ur5_graspgenx.grasp_selector import SelectedGrasp

logger = logging.getLogger(__name__)


class _TimeoutTransport(xmlrpc.client.Transport):
    """XML-RPC transport with an explicit socket timeout and no stale keep-alive reuse."""

    def __init__(self, timeout: float = 3.0) -> None:
        super().__init__()
        self.timeout = float(timeout)

    def make_connection(self, host):
        conn = http.client.HTTPConnection(host, timeout=self.timeout)
        self._connection = (host, conn)
        return conn


class OnRobotGripper:
    """Unified open/close interface for OnRobot RG2 / RG6 grippers.

    Preferred live backend is ``ur_rtde_script``: call ``rg_grip`` from a URScript
    snippet on the controller (``localhost:41414``). That is the path proven to work
    in ``robot_control_interface - v2.py``. Direct laptop→Compute-Box XML-RPC often
    returns success while the jaws never move — especially when
    ``rg_get_safety_failed`` is True.
    """

    def __init__(self, gripper_cfg: Dict, robot_ip: str, dry_run: bool = False) -> None:
        self.cfg = gripper_cfg
        self.robot_ip = robot_ip
        self.backend = "dry_run" if dry_run else str(gripper_cfg.get("backend", "dry_run"))
        self._xmlrpc_url: Optional[str] = None
        self._rtde_io = None
        self._rtde_c = None  # attached by UR5Controller.connect() for ur_rtde_script

    def attach_rtde_control(self, rtde_c) -> None:
        """Provide the live RTDEControlInterface used by ``ur_rtde_script``."""
        self._rtde_c = rtde_c

    def _xmlrpc_call(self, fn_name: str, *args, timeout: float = 3.0):
        """Perform a single XML-RPC call over a fresh socket with a hard timeout."""
        if self._xmlrpc_url is None:
            self.connect()
        assert self._xmlrpc_url is not None
        transport = _TimeoutTransport(timeout=timeout)
        proxy = xmlrpc.client.ServerProxy(self._xmlrpc_url, transport=transport, allow_none=True)
        try:
            return getattr(proxy, fn_name)(*args)
        finally:
            transport.close()

    def _tool_id(self) -> int:
        return int(self.cfg.get("compute_box", {}).get("tool_id", 0))

    def connect(self) -> None:
        if self.backend == "dry_run":
            logger.info("[Gripper] Running in dry_run mode (no hardware actuation).")
            return
        if self.backend in ("compute_box_xmlrpc", "ur_rtde_script"):
            cb = self.cfg.get("compute_box", {})
            host = cb.get("host", self.robot_ip)
            port = int(cb.get("port", 41414))
            self._xmlrpc_url = f"http://{host}:{port}/"
            logger.info(
                "[Gripper] Backend=%s, status XML-RPC at %s",
                self.backend,
                self._xmlrpc_url,
            )
            self.check_health(raise_on_safety=False)
            return
        if self.backend == "ur_tool_io":
            import rtde_io

            self._rtde_io = rtde_io.RTDEIOInterface(self.robot_ip)
            logger.info("[Gripper] Connected UR5 RTDEIOInterface at %s", self.robot_ip)
            return
        raise ValueError(f"Unsupported gripper backend: {self.backend!r}")

    def close_connection(self) -> None:
        if self._rtde_io is not None:
            self._rtde_io.disconnect()
            self._rtde_io = None
        self._xmlrpc_url = None
        self._rtde_c = None

    def get_width_mm(self) -> Optional[float]:
        """Best-effort current OnRobot finger width in mm (None if unavailable)."""
        if self._xmlrpc_url is None:
            return None
        try:
            return float(self._xmlrpc_call("rg_get_width", self._tool_id(), timeout=1.5))
        except Exception:
            return None

    def check_health(self, raise_on_safety: bool = True) -> dict:
        """Read width / busy / safety; optionally abort if the jaws are faulted."""
        info = {
            "width_mm": None,
            "busy": None,
            "safety_failed": None,
            "status": None,
            "grip_detected": None,
        }
        if self.backend == "dry_run" or self._xmlrpc_url is None:
            return info
        tool_id = self._tool_id()
        try:
            info["width_mm"] = float(self._xmlrpc_call("rg_get_width", tool_id, timeout=1.5))
            info["busy"] = bool(self._xmlrpc_call("rg_get_busy", tool_id, timeout=1.5))
            info["safety_failed"] = bool(
                self._xmlrpc_call("rg_get_safety_failed", tool_id, timeout=1.5)
            )
            info["status"] = int(self._xmlrpc_call("rg_get_status", tool_id, timeout=1.5))
            info["grip_detected"] = bool(
                self._xmlrpc_call("rg_get_grip_detected", tool_id, timeout=1.5)
            )
        except Exception as exc:
            logger.warning("[Gripper] Health query failed: %s", exc)
            return info

        logger.info(
            "[Gripper] Health: width=%.1f mm, busy=%s, safety_failed=%s, status=%s, grip=%s",
            info["width_mm"] if info["width_mm"] is not None else -1.0,
            info["busy"],
            info["safety_failed"],
            info["status"],
            info["grip_detected"],
        )
        if raise_on_safety and info["safety_failed"]:
            raise RuntimeError(
                "OnRobot RG gripper reports safety_failed=True "
                f"(status={info['status']}, width={info['width_mm']} mm). "
                "Jaws will not move until the fault is cleared: power-cycle the OnRobot "
                "Compute Box and/or clear the RG safety on the teach pendant, then re-run. "
                "While this flag is set, rg_grip returns success but width never changes."
            )
        return info

    def _wait_compute_box_idle(self, tool_id: int, timeout_s: float = 5.0) -> float:
        deadline = time.monotonic() + timeout_s
        time.sleep(0.20)
        last_width: Optional[float] = None
        stable_since: Optional[float] = None
        final_w = float("nan")
        while time.monotonic() < deadline:
            try:
                busy = bool(self._xmlrpc_call("rg_get_busy", tool_id, timeout=1.5))
                if not busy:
                    break
            except Exception:
                pass

            try:
                w = float(self._xmlrpc_call("rg_get_width", tool_id, timeout=1.5))
                final_w = w
                if last_width is not None and abs(w - last_width) < 0.4:
                    if stable_since is None:
                        stable_since = time.monotonic()
                    elif time.monotonic() - stable_since >= 0.30:
                        logger.info("[Gripper] Width stabilized at %.1f mm.", w)
                        return w
                else:
                    stable_since = None
                last_width = w
            except Exception:
                pass

            time.sleep(0.08)

        try:
            final_w = float(self._xmlrpc_call("rg_get_width", tool_id, timeout=1.5))
            logger.info("[Gripper] Done (width=%.1f mm).", final_w)
        except Exception:
            logger.info("[Gripper] Done (wait timeout reached).")
        return final_w

    def set_width(self, width_mm: float, force_n: Optional[float] = None) -> None:
        if self.backend == "dry_run":
            logger.info("[Gripper DRY-RUN] set_width(%.1f mm, force=%s N)", width_mm, force_n)
            return

        cb = self.cfg.get("compute_box", {})
        tool_id = int(cb.get("tool_id", 0))
        force = float(force_n if force_n is not None else cb.get("force_n", 30.0))
        target = float(width_mm)

        # Abort early if the Compute Box is faulted — otherwise motion looks fine and
        # the close step silently does nothing (exactly the cylinder failure mode).
        before = self.check_health(raise_on_safety=True)
        width_before = before.get("width_mm")

        if self.backend == "ur_rtde_script":
            if self._rtde_c is None:
                raise RuntimeError(
                    "Gripper backend ur_rtde_script requires an attached RTDEControlInterface. "
                    "Ensure UR5Controller.connect() ran successfully."
                )
            body = (
                'rpc = rpc_factory("xmlrpc", "http://localhost:41414")\n'
                f"rpc.rg_grip({tool_id}, {target:.3f}, {force:.3f})\n"
            )
            logger.info(
                "[Gripper] URScript rg_grip(tool=%d, width=%.1f mm, force=%.1f N) width_before=%s",
                tool_id,
                target,
                force,
                f"{width_before:.1f} mm" if width_before is not None else "?",
            )
            ok = bool(self._rtde_c.sendCustomScriptFunction("gui_grip", body))
            if not ok:
                try:
                    self._rtde_c.reconnect()
                except Exception as exc:
                    logger.warning("[Gripper] RTDE reconnect after failed grip: %s", exc)
                raise RuntimeError(
                    f"URScript rg_grip to {target:.1f} mm failed "
                    "(sendCustomScriptFunction returned false)."
                )
            width_after = self._wait_compute_box_idle(tool_id, timeout_s=5.0)
        elif self.backend == "compute_box_xmlrpc":
            logger.info(
                "[Gripper] XML-RPC rg_grip(target=%.1f mm, force=%.1f N) width_before=%s",
                target,
                force,
                f"{width_before:.1f} mm" if width_before is not None else "?",
            )
            try:
                self._xmlrpc_call("rg_grip", tool_id, target, force, timeout=5.0)
            except Exception as exc:
                logger.warning("[Gripper] rg_grip call timed out/warned (%s); continuing to wait.", exc)
            width_after = self._wait_compute_box_idle(tool_id, timeout_s=5.0)
        elif self.backend == "ur_tool_io":
            if self._rtde_io is None:
                self.connect()
            assert self._rtde_io is not None
            io_cfg = self.cfg["ur_tool_io"]
            pin = int(io_cfg.get("pin_width", 0))
            is_open = target > 5.0
            state = bool(io_cfg["open_state"] if is_open else io_cfg["close_state"])
            self._rtde_io.setToolDigitalOut(pin, state)
            time.sleep(float(io_cfg.get("actuation_wait_s", 1.0)))
            return
        else:
            raise ValueError(f"Unsupported gripper backend: {self.backend!r}")

        logger.info(
            "[Gripper] width_after=%s",
            f"{width_after:.1f} mm" if np.isfinite(width_after) else "?",
        )

        # Verify the jaws actually moved toward the target (catches silent no-ops).
        if width_before is not None and np.isfinite(width_after):
            moved = abs(float(width_after) - float(width_before))
            remaining = abs(float(width_after) - target)
            if moved < 1.0 and remaining > 8.0:
                health = self.check_health(raise_on_safety=False)
                raise RuntimeError(
                    f"OnRobot gripper did not move: width stayed at {width_after:.1f} mm "
                    f"(target {target:.1f} mm). safety_failed={health.get('safety_failed')}, "
                    f"status={health.get('status')}. Clear the Compute Box safety fault and retry."
                )

    def open(self) -> None:
        width = float(self.cfg.get("compute_box", {}).get("open_width_mm", 100.0))
        logger.info("[Gripper] Opening gripper (target=%.1f mm)", width)
        self.set_width(width)

    def close(self, width_mm: Optional[float] = None) -> None:
        default_width = float(self.cfg.get("compute_box", {}).get("close_width_mm", 0.0))
        width = max(float(width_mm), default_width) if width_mm is not None else default_width
        logger.info("[Gripper] Closing gripper (target=%.1f mm)", width)
        self.set_width(width)


class UR5Controller:
    """Safe ur-rtde wrapper operating strictly in the UR5 tool0 flange frame."""

    def __init__(
        self,
        robot_cfg: Dict,
        dry_run: bool = False,
        read_only: bool = False,
        speed_scale: float = 1.0,
    ) -> None:
        self.cfg = robot_cfg
        self.arm_cfg = robot_cfg["robot"]
        self.ip = str(self.arm_cfg["ip"])
        self.dry_run = bool(dry_run)
        self.read_only = bool(read_only)
        self.speed_scale = float(np.clip(speed_scale, 0.05, 1.0))

        self._rtde_r = None
        self._rtde_c = None
        self.gripper = OnRobotGripper(
            robot_cfg["gripper"], self.ip, dry_run=(self.dry_run or self.read_only)
        )

    @property
    def move_l_speed(self) -> float:
        return float(self.arm_cfg.get("move_l_speed", 0.12)) * self.speed_scale

    @property
    def move_l_accel(self) -> float:
        return float(self.arm_cfg.get("move_l_accel", 0.20)) * self.speed_scale

    @property
    def move_j_speed(self) -> float:
        return float(self.arm_cfg.get("move_j_speed", 0.40)) * self.speed_scale

    @property
    def move_j_accel(self) -> float:
        return float(self.arm_cfg.get("move_j_accel", 0.60)) * self.speed_scale

    def connect(self) -> None:
        import rtde_receive

        self._rtde_r = rtde_receive.RTDEReceiveInterface(self.ip)
        logger.info("[UR5] Connected RTDEReceiveInterface at %s", self.ip)

        if not self.read_only:
            import rtde_control

            self._rtde_c = rtde_control.RTDEControlInterface(self.ip)
            # Zero the active TCP so all poses match the UR5 tool0 flange frame.
            self._rtde_c.setTcp([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            logger.info("[UR5] Connected RTDEControlInterface at %s (TCP zeroed to tool0)", self.ip)
            self.gripper.attach_rtde_control(self._rtde_c)

        self.gripper.connect()

    def disconnect(self) -> None:
        self.gripper.close_connection()
        if self._rtde_c is not None:
            self._rtde_c.stopScript()
            self._rtde_c.disconnect()
            self._rtde_c = None
        if self._rtde_r is not None:
            self._rtde_r.disconnect()
            self._rtde_r = None

    def __enter__(self) -> "UR5Controller":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.disconnect()

    def get_flange_pose_6d(self) -> list[float]:
        if self._rtde_r is None:
            raise RuntimeError("UR5 not connected")
        return list(self._rtde_r.getActualTCPPose())

    def get_flange_pose(self) -> np.ndarray:
        """Return current 4x4 T_base_flange (requires zeroed TCP)."""
        return ur_pose_to_matrix(self.get_flange_pose_6d())

    def get_joint_positions(self) -> list[float]:
        if self._rtde_r is None:
            raise RuntimeError("UR5 not connected")
        return list(self._rtde_r.getActualQ())

    def has_ik(self, T_base_flange: np.ndarray) -> bool:
        """Check whether UR5 controller reports a valid IK solution for T_base_flange."""
        if self._rtde_c is None:
            return True
        pose_6d = matrix_to_ur_pose(T_base_flange)
        return bool(self._rtde_c.getInverseKinematicsHasSolution(pose_6d))

    def move_j(
        self,
        joints_rad: list[float],
        speed: Optional[float] = None,
        accel: Optional[float] = None,
    ) -> None:
        v = float(speed if speed is not None else self.move_j_speed)
        a = float(accel if accel is not None else self.move_j_accel)
        if self.dry_run or self.read_only:
            logger.info("[UR5 DRY-RUN] moveJ(%s, v=%.3f, a=%.3f)", np.round(joints_rad, 3), v, a)
            return
        assert self._rtde_c is not None
        ok = self._rtde_c.moveJ(list(joints_rad), v, a)
        if not ok:
            raise RuntimeError(f"UR5 moveJ failed for target {joints_rad}")

    def move_j_ik(
        self,
        T_base_flange: np.ndarray,
        speed: Optional[float] = None,
        accel: Optional[float] = None,
    ) -> None:
        """Joint-space move to a Cartesian flange pose (avoids moveL shoulder singularities)."""
        pose_6d = matrix_to_ur_pose(T_base_flange)
        v = float(speed if speed is not None else self.move_j_speed)
        a = float(accel if accel is not None else self.move_j_accel)
        if self.dry_run or self.read_only:
            logger.info(
                "[UR5 DRY-RUN] moveJ_IK(xyz=%s, rotvec=%s, v=%.3f, a=%.3f)",
                np.round(pose_6d[:3], 4),
                np.round(pose_6d[3:], 3),
                v,
                a,
            )
            return
        assert self._rtde_c is not None
        ok = self._rtde_c.moveJ_IK(pose_6d, v, a)
        if not ok:
            raise RuntimeError(f"UR5 moveJ_IK failed for pose {pose_6d}")

    def move_l(
        self,
        T_base_flange: np.ndarray,
        speed: Optional[float] = None,
        accel: Optional[float] = None,
    ) -> None:
        pose_6d = matrix_to_ur_pose(T_base_flange)
        v = float(speed if speed is not None else self.move_l_speed)
        a = float(accel if accel is not None else self.move_l_accel)
        if self.dry_run or self.read_only:
            logger.info(
                "[UR5 DRY-RUN] moveL(xyz=%s, rotvec=%s, v=%.3f, a=%.3f)",
                np.round(pose_6d[:3], 4),
                np.round(pose_6d[3:], 3),
                v,
                a,
            )
            return
        assert self._rtde_c is not None
        ok = self._rtde_c.moveL(pose_6d, v, a)
        if not ok:
            raise RuntimeError(f"UR5 moveL failed for pose {pose_6d}")

    def move_to_park(self) -> None:
        park_q = self.arm_cfg["park_joints_rad"]
        logger.info("[UR5] Moving to park joint pose.")
        self.move_j(park_q)

    def move_to_place(self) -> None:
        place_q = self.arm_cfg["place_joints_rad"]
        logger.info("[UR5] Moving to place joint pose.")
        self.move_j(place_q)

    def execute_pick_and_place(
        self,
        grasp: SelectedGrasp,
        place_after_lift: bool = True,
        step_confirm_fn: Optional[Callable[[str], bool]] = None,
    ) -> bool:
        """Execute open -> pre-grasp -> grasp -> close -> lift -> box-safe vertical place -> park."""

        def _confirm(step_name: str) -> bool:
            if step_confirm_fn is None:
                return True
            return bool(step_confirm_fn(step_name))

        # Fail fast if jaws are faulted before committing to arm motion.
        if not self.dry_run and not self.read_only:
            self.gripper.check_health(raise_on_safety=True)

        if not _confirm("1/6 Open gripper & move to PRE-GRASP pose (moveJ_IK)"):
            return False
        self.gripper.open()
        logger.info("[UR5] Moving to PRE-GRASP pose...")
        self.move_j_ik(grasp.T_base_flange_pre)

        if not _confirm("2/6 Descend linearly to GRASP pose (half speed)"):
            return False
        logger.info("[UR5] Descending to GRASP pose...")
        self.move_l(
            grasp.T_base_flange,
            speed=self.move_l_speed * 0.5,
            accel=self.move_l_accel * 0.5,
        )

        close_w = grasp.close_width_mm
        close_prompt = (
            f"3/6 Close gripper (stop width {close_w:.1f} mm)"
            if close_w is not None
            else "3/6 Close gripper"
        )
        if not _confirm(close_prompt):
            return False
        self.gripper.close(width_mm=close_w)

        if not _confirm("4/6 Lift object vertically"):
            return False
        logger.info("[UR5] Lifting object vertically...")
        self.move_l(grasp.T_base_flange_lift)
        logger.info("[UR5] Lift complete.")

        if place_after_lift:
            if not _confirm("5/6 Move ABOVE box, descend straight down, release, & retract straight up"):
                return False

            place_above_q = self.arm_cfg.get("place_above_joints_rad")
            place_pose_6d = self.arm_cfg.get("place_pose_6d")

            if place_above_q is not None:
                logger.info("[UR5] Moving ABOVE drop-off box (place_above_joints_rad)...")
                self.move_j(list(place_above_q))
                logger.info("[UR5] Descending into drop-off box (place_joints_rad)...")
                self.move_j(
                    list(self.arm_cfg["place_joints_rad"]),
                    speed=self.move_j_speed * 0.5,
                    accel=self.move_j_accel * 0.5,
                )
                self.gripper.open()
                logger.info("[UR5] Retracting straight UP above drop-off box...")
                self.move_j(list(place_above_q))
            elif place_pose_6d is not None:
                z_offset = float(self.arm_cfg.get("place_z_offset_m", 0.0))
                approach_h = float(self.arm_cfg.get("place_approach_height_m", 0.15))
                T_place = ur_pose_to_matrix(place_pose_6d)
                T_place[2, 3] += z_offset
                T_above = T_place.copy()
                T_above[2, 3] += approach_h
                logger.info(
                    "[UR5] Box-safe Cartesian place: above_z=%.3fm -> place_z=%.3fm",
                    T_above[2, 3],
                    T_place[2, 3],
                )
                self.move_j_ik(T_above)
                self.move_l(
                    T_place,
                    speed=self.move_l_speed * 0.6,
                    accel=self.move_l_accel * 0.6,
                )
                self.gripper.open()
                self.move_l(T_above)
            else:
                logger.warning(
                    "[UR5] Neither place_above_joints_rad nor place_pose_6d is set in config/robot.yaml; "
                    "using direct place_joints_rad (set place_above_joints_rad to avoid touching box walls)."
                )
                self.move_to_place()
                self.gripper.open()

            if not _confirm("6/6 Return to PARK pose"):
                return False
            self.move_to_park()

        return True
