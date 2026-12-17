#!/usr/bin/env python3
"""Numbat robot agent for Mission Control (Jetson, port 8893).

New, separate process: it does not change the navigation page (:8888) or the VLA page (:8892).

- ``POST /api/release {forward_m, drop_m, open_value}``: gripper moves ``forward_m`` (default 5 cm) forward and
  ``drop_m`` (default 4 cm) down in a straight line in ``base_footprint``, keeping its orientation (FK from config/robot.yaml + damped least-squares IK),
  opens, then goes back to the carry pose (``/arm/carry_pose``, which keeps the open gripper).
- ``POST /api/nudge {dx, dy, dz}``: small Cartesian move, for custom skills.
- ``POST /api/stop``: stop the current arm action; the arm holds where it is.
- ``GET /api/status``: release state, Jetson telemetry (tegrastats: power, energy, GPU/CPU, RAM, temp).
- ``GET /depth.jpg``: base depth camera, magma colour map (near = bright).
- ``GET /api/depth_points``: down-sampled depth points in ``base_footprint`` for the 3D map.

It publishes ``/arm/joint_targets`` only during release/nudge, and refuses while a VLA episode runs.

Run on the Jetson (ROS sourced, robot stack up):
    python3 tools/demo/robot_agent.py            # --port 8893 --no-depth --no-tegrastats
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for sub in ("ros2_ws/src/numbat_kinematics", "bench", "config"):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
CARRY_DEG = [9.9, -15.0, -56.0, -10.0, 4.0, -126.7]
VLA_STATUS_URL = "http://127.0.0.1:8892/api/status"


# ----------------------------------------------------------------------------------------------------
# Kinematics (pure numpy, tested on the laptop)
# ----------------------------------------------------------------------------------------------------

def load_robot_yaml(config_dir: str | None = None) -> dict:
    import yaml

    p = Path(config_dir) / "robot.yaml" if config_dir else REPO / "config" / "robot.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def load_kinematics(robot: dict):
    from numbat_kinematics.core import ArmKinematics

    return ArmKinematics.from_robot_config(robot)


def joint_limits_rad(robot: dict) -> list[tuple[float, float]]:
    lims = (robot.get("arm") or {}).get("joint_limits_deg") or []
    out = [(math.radians(float(l["min"])), math.radians(float(l["max"]))) for l in lims if "min" in l]
    return out if len(out) == 6 else [(-math.radians(165), math.radians(165))] * 5 + [(-math.radians(179), math.radians(179))]


def _rot_err(r_goal: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    """Rotation vector of r_goal * r_cur^T (base frame)."""
    r = r_goal @ r_cur.T
    cos = max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))
    ang = math.acos(cos)
    if ang < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s = math.sin(ang)
    if abs(s) < 1e-6:  # ~180°, not expected for small moves
        return np.zeros(3)
    return v * (ang / (2.0 * s))


def ik_to_pose(fk, q0: Sequence[float], goal: np.ndarray, limits: list[tuple[float, float]],
               iters: int = 200, damping: float = 0.02, rot_weight: float = 0.08) -> tuple[np.ndarray, float, float]:
    """Damped least squares with a numeric Jacobian. Returns (q, pos_err_m, rot_err_rad).

    ``fk(q) -> 4x4``. ``rot_weight`` (m per rad) trades orientation against position: the myCobot has
    6 DoF, so both are usually reachable, but position wins near the workspace edge.
    """
    q = np.array(q0, dtype=float)
    lo = np.array([l[0] for l in limits])
    hi = np.array([l[1] for l in limits])
    eps = 1e-5
    for _ in range(iters):
        cur = fk(q)
        e_p = goal[:3, 3] - cur[:3, 3]
        e_r = _rot_err(goal[:3, :3], cur[:3, :3])
        err = np.concatenate([e_p, rot_weight * e_r])
        if np.linalg.norm(e_p) < 2e-4 and np.linalg.norm(e_r) < 2e-3:
            break
        jac = np.zeros((6, len(q)))
        for i in range(len(q)):
            dq = q.copy()
            dq[i] += eps
            c2 = fk(dq)
            jac[:3, i] = (c2[:3, 3] - cur[:3, 3]) / eps
            jac[3:, i] = rot_weight * _rot_err(c2[:3, :3], cur[:3, :3]) / eps
        jjt = jac @ jac.T + (damping ** 2) * np.eye(6)
        step = jac.T @ np.linalg.solve(jjt, err)
        n = np.linalg.norm(step)
        if n > 0.15:
            step *= 0.15 / n
        q = np.clip(q + step, lo, hi)
    cur = fk(q)
    return q, float(np.linalg.norm(goal[:3, 3] - cur[:3, 3])), float(np.linalg.norm(_rot_err(goal[:3, :3], cur[:3, :3])))


def plan_cartesian(fk, q_start: Sequence[float], delta_xyz: Sequence[float], limits: list[tuple[float, float]],
                   step_m: float = 0.01, max_pos_err_m: float = 0.003, max_joint_jump_deg: float = 15.0) -> list[np.ndarray]:
    """Joint waypoints that move the TCP by ``delta_xyz`` (base frame) in a straight line, orientation kept."""
    start = fk(np.array(q_start, dtype=float))
    delta = np.array(delta_xyz, dtype=float)
    dist = float(np.linalg.norm(delta))
    if dist < 1e-4:
        return []
    n = max(1, int(math.ceil(dist / step_m)))
    q = np.array(q_start, dtype=float)
    out = []
    for i in range(1, n + 1):
        goal = start.copy()
        goal[:3, 3] = start[:3, 3] + delta * (i / n)
        q_new, pe, re_ = ik_to_pose(fk, q, goal, limits)
        if pe > max_pos_err_m:
            raise ValueError(f"target out of reach ({pe * 1000:.1f} mm off at {dist * i / n * 100:.1f} cm)")
        if np.degrees(np.max(np.abs(q_new - q))) > max_joint_jump_deg:
            raise ValueError("IK jumped to another arm configuration; not moving")
        if re_ > math.radians(8):
            raise ValueError(f"cannot keep the gripper orientation ({math.degrees(re_):.0f}° off)")
        out.append(q_new)
        q = q_new
    return out


# ----------------------------------------------------------------------------------------------------
# Telemetry (tegrastats)
# ----------------------------------------------------------------------------------------------------

class Telemetry:
    def __init__(self, enabled: bool = True):
        self.logger = None
        self.error = ""
        self.energy_j = 0.0
        self._last_t: float | None = None
        self._last_idx = 0
        self._latest: dict = {"available": False}
        if not enabled:
            self.error = "disabled"
            return
        try:
            from numbat_bench.tegrastats import TegrastatsLogger

            self.logger = TegrastatsLogger(interval_ms=500, sample_meminfo=True).start()
            if not self.logger.available:
                self.error, self.logger = "tegrastats not found", None
        except Exception as exc:  # noqa: BLE001
            self.error, self.logger = f"tegrastats: {exc}", None

    def latest(self) -> dict:
        if self.logger is None:
            return {"available": False, "error": self.error}
        with self.logger._lock:
            new = self.logger.samples[self._last_idx:]
            self._last_idx = len(self.logger.samples)
            if len(self.logger.samples) > 5000:
                del self.logger.samples[:4000]
                self._last_idx = len(self.logger.samples)
        for s in new:
            mw = s.power_mw.get("VDD_IN") or s.power_mw.get("POM_5V_IN") or (sum(s.power_mw.values()) or None)
            t = s.t_mono or time.monotonic()
            if mw is not None:
                if self._last_t is not None:
                    self.energy_j += mw / 1000.0 * (t - self._last_t)
                self._last_t = t
            temps = [v for k, v in s.temps_c.items() if k.lower().startswith(("cpu", "gpu", "soc", "tj"))]
            self._latest = {
                "available": True, "source": "tegrastats", "t": time.time(),
                "power_w": round(mw / 1000.0, 2) if mw is not None else None,
                "rails_w": {k: round(v / 1000.0, 2) for k, v in s.power_mw.items()},
                "energy_j": round(self.energy_j, 1),
                "gpu_pct": s.gpu_pct, "cpu_pct": round(s.cpu_avg_pct, 1) if s.cpu_avg_pct is not None else None,
                "ram_total_gb": round(s.ram_total_mb / 1024, 2) if s.ram_total_mb else None,
                "ram_free_gb": round(s.mem_available_mb / 1024, 2) if s.mem_available_mb else
                (round((s.ram_total_mb - s.ram_used_mb) / 1024, 2) if s.ram_total_mb and s.ram_used_mb else None),
                "temp_c": max(temps) if temps else None,
            }
        return self._latest


# ----------------------------------------------------------------------------------------------------
# Depth helpers
# ----------------------------------------------------------------------------------------------------

def depth_to_magma_jpeg(depth_mm: np.ndarray, near_m: float = 0.3, far_m: float = 3.0) -> bytes:
    import cv2

    d = depth_mm.astype(np.float32) / 1000.0
    valid = (d > 0.05)
    v = np.clip((far_m - d) / (far_m - near_m), 0.0, 1.0)          # near = 1 (bright)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
    img[~valid] = (20, 10, 10)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return buf.tobytes() if ok else b""


def depth_points(depth_mm: np.ndarray, hfov_deg: float, vfov_deg: float, cam_to_base: np.ndarray,
                 stride: int = 12, max_m: float = 2.5) -> list[list[float]]:
    """Back-project a strided depth grid into base_footprint (x fwd, y left, z up), rounded to cm."""
    h, w = depth_mm.shape
    fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    fy = (h / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
    vs, us = np.mgrid[stride // 2:h:stride, stride // 2:w:stride]
    z = depth_mm[vs, us].astype(np.float32) / 1000.0
    keep = (z > 0.25) & (z < max_m)
    us, vs, z = us[keep], vs[keep], z[keep]
    x = (us - w / 2.0) / fx * z
    y = (vs - h / 2.0) / fy * z
    pts = np.stack([x, y, z, np.ones_like(z)], axis=0)            # optical frame
    base = (cam_to_base @ pts)[:3].T
    base = base[(base[:, 2] > -0.05) & (base[:, 2] < 0.6)]
    return np.round(base, 2).tolist()


def optical_to_base_default(x: float = 0.12, y: float = 0.0, z: float = 0.12, pitch_deg: float = 0.0) -> np.ndarray:
    """Fallback camera pose when TF is not available: optical (z fwd, x right, y down) → base."""
    r_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    p = math.radians(pitch_deg)
    r_pitch = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    m = np.eye(4)
    m[:3, :3] = r_pitch @ r_opt
    m[:3, 3] = [x, y, z]
    return m


def _quat_to_matrix(q: Any, t: Any) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = [t.x, t.y, t.z]
    return m


# ----------------------------------------------------------------------------------------------------
# ROS node + HTTP
# ----------------------------------------------------------------------------------------------------

def vla_busy() -> bool:
    try:
        with urllib.request.urlopen(VLA_STATUS_URL, timeout=1.0) as r:
            ep = (json.loads(r.read()) or {}).get("episode") or {}
        return ep.get("state") in ("running", "moving_carry", "canceling")
    except Exception:  # noqa: BLE001 - VLA page down: nothing else drives the arm
        return False


def run(args: argparse.Namespace) -> int:
    import rclpy
    from builtin_interfaces.msg import Duration
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from std_srvs.srv import Trigger
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    robot = load_robot_yaml(args.config_dir)
    kin = load_kinematics(robot)
    limits = joint_limits_rad(robot)
    depth_cfg = ((robot.get("sensors") or {}).get("depth") or {}).get("fov_deg") or {}
    hfov, vfov = float(depth_cfg.get("horizontal", 67.9)), float(depth_cfg.get("vertical", 45.3))

    class Agent(Node):
        def __init__(self) -> None:
            super().__init__("numbat_demo_agent")
            cb = ReentrantCallbackGroup()
            self.lock = threading.Lock()
            self.joints: list[float] | None = None
            self.gripper: float | None = None
            self.js_t = 0.0
            self.release = {"state": "idle", "message": ""}
            self.stop_flag = threading.Event()
            self.busy = False
            self.depth: np.ndarray | None = None
            self.depth_frame = ""
            self.depth_t = 0.0
            self.depth_n = 0
            self._jpg: tuple[float, bytes] = (0.0, b"")
            self.cam_to_base: np.ndarray | None = None
            self.pub = self.create_publisher(JointTrajectory, "/arm/joint_targets", 10)
            self.create_subscription(JointState, "/joint_states", self.on_js, 20, callback_group=cb)
            self.carry_cli = self.create_client(Trigger, "/arm/carry_pose", callback_group=cb)
            if not args.no_depth:
                self.create_subscription(Image, args.depth_topic, self.on_depth, qos_profile_sensor_data,
                                         callback_group=cb)
                try:
                    import tf2_ros

                    self.tf_buf = tf2_ros.Buffer()
                    self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
                except Exception:  # noqa: BLE001
                    self.tf_buf = None

        def on_js(self, msg: JointState) -> None:
            pos = dict(zip(msg.name, msg.position))
            if not all(n in pos for n in JOINT_NAMES):
                return
            with self.lock:
                self.joints = [float(pos[n]) for n in JOINT_NAMES]
                g = float(pos.get("gripper", float("nan")))
                self.gripper = g if math.isfinite(g) else None
                self.js_t = time.time()

        def on_depth(self, msg: Any) -> None:
            if msg.encoding not in ("16UC1", "mono16"):
                return
            d = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width].copy()
            with self.lock:
                self.depth, self.depth_frame, self.depth_t = d, msg.header.frame_id, time.time()
                self.depth_n += 1

        def cam_tf(self) -> np.ndarray:
            if self.cam_to_base is not None:
                return self.cam_to_base
            buf = getattr(self, "tf_buf", None)
            if buf is not None and self.depth_frame:
                try:
                    from rclpy.time import Time

                    tf = buf.lookup_transform("base_footprint", self.depth_frame, Time())
                    self.cam_to_base = _quat_to_matrix(tf.transform.rotation, tf.transform.translation)
                    return self.cam_to_base
                except Exception:  # noqa: BLE001
                    pass
            return optical_to_base_default(args.cam_x, 0.0, args.cam_z, args.cam_pitch)

        # --- arm -----------------------------------------------------------------------------
        def send(self, q: Sequence[float], grip: float, duration_s: float) -> None:
            traj = JointTrajectory(joint_names=JOINT_NAMES + ["gripper"])
            sec = int(duration_s)
            traj.points = [JointTrajectoryPoint(
                positions=[float(v) for v in q] + [float(max(0.0, min(1.0, grip)))],
                time_from_start=Duration(sec=sec, nanosec=int((duration_s - sec) * 1e9)))]
            self.pub.publish(traj)

        def send_path(self, qs: Sequence[Sequence[float]], grip: float, step_s: float = 0.35) -> None:
            if not qs:
                return
            traj = JointTrajectory()
            traj.joint_names = list(JOINT_NAMES) + ["gripper"]
            g_val = float(max(0.0, min(1.0, grip)))
            points = []
            for idx, q in enumerate(qs):
                t = (idx + 1) * step_s
                sec = int(t)
                points.append(JointTrajectoryPoint(
                    positions=[float(v) for v in q] + [g_val],
                    time_from_start=Duration(sec=sec, nanosec=int((t - sec) * 1e9)),
                ))
            traj.points = points
            self.pub.publish(traj)

        def wait_pose(self, q: Sequence[float], timeout_s: float = 6.0, tol_deg: float = 3.0) -> bool:
            t0 = time.time()
            while time.time() - t0 < timeout_s:
                if self.stop_flag.is_set():
                    return False
                with self.lock:
                    cur = list(self.joints) if self.joints else None
                if cur and max(abs(math.degrees(a - b)) for a, b in zip(cur, q)) <= tol_deg:
                    return True
                time.sleep(0.05)
            return False

        def wait_settled(
            self,
            q_start: Sequence[float],
            q_goal: Sequence[float],
            timeout_s: float = 5.0,
            tol_deg: float = 6.0,
        ) -> tuple[bool, float, float]:
            t0 = time.time()
            last_cur: list[float] | None = None
            still_since: float | None = None
            err_deg = 999.0
            moved_deg = 0.0
            while time.time() - t0 < timeout_s:
                if self.stop_flag.is_set():
                    return False, err_deg, moved_deg
                with self.lock:
                    cur = list(self.joints) if self.joints else None
                if cur:
                    err_deg = max(abs(math.degrees(a - b)) for a, b in zip(cur, q_goal))
                    moved_deg = max(abs(math.degrees(a - b)) for a, b in zip(cur, q_start))
                    if err_deg <= tol_deg:
                        return True, err_deg, moved_deg
                    now = time.time()
                    if last_cur is not None and max(abs(math.degrees(a - b)) for a, b in zip(cur, last_cur)) < 0.5:
                        if still_since is None:
                            still_since = now
                        elif (now - t0) >= 1.2 and moved_deg >= 3.0 and (now - still_since) >= 0.6:
                            return True, err_deg, moved_deg
                    else:
                        still_since = None
                    last_cur = cur
                time.sleep(0.05)
            return False, err_deg, moved_deg

        def hold(self) -> None:
            with self.lock:
                cur, g = (list(self.joints) if self.joints else None), self.gripper
            if cur:
                self.send(cur, g if g is not None else 0.5, 0.3)

        def current(self) -> tuple[list[float], float]:
            with self.lock:
                if self.joints is None or time.time() - self.js_t > 1.0:
                    raise RuntimeError("no fresh /joint_states")
                return list(self.joints), (self.gripper if self.gripper is not None else 0.0)

        def move_cartesian(self, delta: Sequence[float], grip: float | None = None) -> None:
            q, g = self.current()
            fk = kin.tcp_in_base_footprint
            path = plan_cartesian(fk, q, delta, limits)
            if not path:
                return
            if self.stop_flag.is_set():
                raise InterruptedError("stopped")
            q1 = path[-1]
            q0_deg = [round(math.degrees(x), 1) for x in q]
            q1_deg = [round(math.degrees(x), 1) for x in q1]
            print(f"[release] move_cartesian q0={q0_deg} -> q1={q1_deg} (delta={list(delta)})", flush=True)
            self.send(q1, g if grip is None else grip, 0.0)
            ok, err_deg, moved_deg = self.wait_settled(q, q1, timeout_s=6.0, tol_deg=6.0)
            print(f"[release] settled ok={ok} moved={moved_deg:.1f}deg err={err_deg:.1f}deg", flush=True)
            if not ok and moved_deg < 2.0:
                if self.stop_flag.is_set():
                    raise InterruptedError("stopped")
                raise RuntimeError(f"arm did not move to forward pose (moved {moved_deg:.1f} deg, err {err_deg:.1f} deg)")
            time.sleep(0.5)

        def carry(self) -> bool:
            if not self.carry_cli.wait_for_service(timeout_sec=2.0):
                q = [math.radians(v) for v in robot.get("arm", {}).get("carry_pose_deg", CARRY_DEG)]
                _, g = self.current()
                self.send(q, g, 2.0)
                return self.wait_pose(q, 8.0, 5.0)
            fut = self.carry_cli.call_async(Trigger.Request())
            t0 = time.time()
            while not fut.done() and time.time() - t0 < 15.0:
                time.sleep(0.05)
            return bool(fut.done() and fut.result() and fut.result().success)

        def do_release(self, forward_m: float, drop_m: float, open_value: float) -> None:
            def setm(state: str, msg: str) -> None:
                with self.lock:
                    self.release = {"state": state, "message": msg, "t": time.time()}

            try:
                setm("running", f"Moving {forward_m * 100:.1f} cm forward, {drop_m * 100:.1f} cm down")
                self.move_cartesian([forward_m, 0.0, -drop_m])
                setm("running", "Opening gripper")
                q, _ = self.current()
                self.send(q, open_value, 0.0)
                print(f"[release] gripper open sent (value={open_value})", flush=True)
                t0 = time.time()
                while time.time() - t0 < 2.2:
                    if self.stop_flag.is_set():
                        raise InterruptedError("stopped")
                    time.sleep(0.05)
                setm("running", "Back to carry pose")
                ok = False
                for attempt in range(3):
                    if self.stop_flag.is_set():
                        raise InterruptedError("stopped")
                    print(f"[release] carry attempt {attempt + 1}/3", flush=True)
                    if self.carry():
                        ok = True
                        break
                    if attempt < 2:
                        time.sleep(1.0)
                if not ok:
                    raise RuntimeError("carry pose not reached")
                setm("done", f"Released {forward_m * 100:.1f} cm forward")
            except InterruptedError:
                self.hold()
                setm("stopped", "Stopped: arm holds")
            except Exception as exc:  # noqa: BLE001
                self.hold()
                setm("failed", str(exc))
            finally:
                self.busy = False

        def start(self, fn, *a) -> tuple[bool, str]:
            if self.busy:
                return False, "Arm agent is busy"
            if vla_busy():
                return False, "A VLA episode is running"
            self.busy = True
            self.stop_flag.clear()
            threading.Thread(target=fn, args=a, daemon=True).start()
            return True, "Started"

        def do_nudge(self, delta: Sequence[float]) -> None:
            try:
                with self.lock:
                    self.release = {"state": "running", "message": "Nudge"}
                self.move_cartesian(delta)
                with self.lock:
                    self.release = {"state": "done", "message": "Nudge done"}
            except Exception as exc:  # noqa: BLE001
                self.hold()
                with self.lock:
                    self.release = {"state": "failed", "message": str(exc)}
            finally:
                self.busy = False

        def depth_jpeg(self) -> bytes:
            with self.lock:
                d, t = self.depth, self.depth_t
            if d is None:
                return b""
            if self._jpg[0] != t:
                self._jpg = (t, depth_to_magma_jpeg(d))
            return self._jpg[1]

    rclpy.init()
    node = Agent()
    tel = Telemetry(enabled=not args.no_tegrastats)
    exe = MultiThreadedExecutor(num_threads=4)
    exe.add_node(node)
    threading.Thread(target=exe.spin, daemon=True).start()
    t_start = time.time()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:
            pass

        def _send(self, code: int, ctype: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, "application/json", json.dumps(obj).encode())

        def do_GET(self) -> None:  # noqa: N802
            p = self.path.split("?")[0]
            if p == "/api/status":
                with node.lock:
                    st = {"release": dict(node.release), "busy": node.busy,
                          "joints_deg": [round(math.degrees(v), 1) for v in node.joints] if node.joints else None,
                          "gripper": node.gripper,
                          "depth": {"available": node.depth is not None,
                                    "age_s": round(time.time() - node.depth_t, 2) if node.depth_t else None,
                                    "fps": round(node.depth_n / max(1.0, time.time() - t_start), 1)}}
                st["telemetry"] = tel.latest()
                return self._json(200, st)
            if p == "/depth.jpg":
                data = node.depth_jpeg()
                return self._send(200 if data else 503, "image/jpeg", data)
            if p == "/api/depth_points":
                with node.lock:
                    d = node.depth
                if d is None:
                    return self._json(200, {"frame": "base_footprint", "points": []})
                return self._json(200, {"frame": "base_footprint", "t": node.depth_t,
                                        "points": depth_points(d, hfov, vfov, node.cam_tf())})
            self._json(404, {"ok": False, "message": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            except ValueError:
                body = {}
            p = self.path.split("?")[0]
            if p == "/api/release":
                fwd = max(0.0, min(0.10, float(body.get("forward_m", 0.05))))
                drop = max(0.0, min(0.08, float(body.get("drop_m", 0.04))))
                ok, msg = node.start(node.do_release, fwd, drop, float(body.get("open_value", 0.95)))
                if ok:
                    with node.lock:
                        node.release = {"state": "running", "message": "Starting", "t": time.time()}
                return self._json(200 if ok else 409, {"ok": ok, "message": msg})
            if p == "/api/nudge":
                d = [max(-0.05, min(0.05, float(body.get(k, 0.0)))) for k in ("dx", "dy", "dz")]
                ok, msg = node.start(node.do_nudge, d)
                return self._json(200 if ok else 409, {"ok": ok, "message": msg})
            if p == "/api/stop":
                node.stop_flag.set()
                return self._json(200, {"ok": True, "message": "Stop requested"})
            self._json(404, {"ok": False, "message": "not found"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"Numbat robot agent on http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        exe.shutdown()
        rclpy.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8893)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--depth-topic", default="/camera/depth/image_raw")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-tegrastats", action="store_true")
    ap.add_argument("--cam-x", type=float, default=0.12, help="fallback camera x in base_footprint when TF is missing")
    ap.add_argument("--cam-z", type=float, default=0.12)
    ap.add_argument("--cam-pitch", type=float, default=0.0)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
