#!/usr/bin/env python3
"""Web dashboard for live VLA testing on the robot (http://<robot>:8892).

Features:
  - Dual live MJPEG camera feeds (wrist + base)
  - Hot-switchable GPU VLA model selection & chunk parameters (via PolicyServer IPC)
  - Go to Carry Pose (open gripper or keep gripper), Open/Close Gripper
  - Start / Cancel VLA pick episode with class presets & custom instruction
  - Live joint angles, gripper bar, episode chunk feedback, and event log
"""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlparse
import uuid

import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from numbat_interfaces.action import Manipulate
from numbat_interfaces.msg import ActionChunk

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "vla" / "policy") not in sys.path:
    sys.path.insert(0, str(REPO / "vla" / "policy"))
from numbat_vla_policy import ipc  # noqa: E402

CARRY_DEG = [9.9, -15.0, -56.0, -10.0, 4.0, -126.7]
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
PRESETS = [
    {"id": "screwdriver", "label": "Screwdriver", "object_class": "screwdriver", "instruction": "pick up the screwdriver"},
    {"id": "glue_stick", "label": "Glue Stick", "object_class": "glue_stick", "instruction": "pick up the glue stick"},
    {"id": "cube", "label": "Cube / Small Block", "object_class": "small_block", "instruction": "pick up the cube"},
    {"id": "eraser", "label": "Eraser", "object_class": "eraser", "instruction": "pick up the eraser"},
]


def _read_linux_compute_stats(prev_cpu: tuple[int, int] | None) -> tuple[dict, tuple[int, int] | None]:
    """Read live RAM, CPU %, Jetson GPU load %, and SoC temperature without sudo or psutil."""
    stats: dict = {
        "ram_used_gb": None,
        "ram_total_gb": None,
        "ram_free_gb": None,
        "cpu_pct": None,
        "gpu_pct": None,
        "temp_c": None,
    }
    try:
        mem: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                mem[parts[0].rstrip(":")] = int(parts[1])
        tot_kb = mem.get("MemTotal", 0)
        avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0))
        if tot_kb > 0:
            tot_gb = tot_kb * 1024.0 / 1e9
            free_gb = avail_kb * 1024.0 / 1e9
            stats["ram_total_gb"] = round(tot_gb, 2)
            stats["ram_free_gb"] = round(free_gb, 2)
            stats["ram_used_gb"] = round(max(0.0, tot_gb - free_gb), 2)
    except OSError:
        pass
    next_cpu = prev_cpu
    try:
        first = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()
        if first[0] == "cpu":
            vals = [int(x) for x in first[1:9]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            next_cpu = (idle, total)
            if prev_cpu is not None and total > prev_cpu[1]:
                d_tot = total - prev_cpu[1]
                d_idle = idle - prev_cpu[0]
                stats["cpu_pct"] = round(100.0 * max(0.0, (d_tot - d_idle) / d_tot), 1)
    except (OSError, IndexError, ValueError):
        pass
    for gpu_load in ("/sys/devices/gpu.0/load", "/sys/devices/platform/gpu.0/load"):
        try:
            raw = int(Path(gpu_load).read_text(encoding="utf-8").strip())
            stats["gpu_pct"] = round(raw / 10.0, 1)  # Jetson sysfs reports 0..1000
            break
        except (OSError, ValueError):
            pass
    try:
        temps = []
        for zp in sorted(Path("/sys/devices/virtual/thermal").glob("thermal_zone*/temp")):
            try:
                v = int(zp.read_text(encoding="utf-8").strip())
                if 10000 <= v <= 120000:
                    temps.append(v / 1000.0)
            except (OSError, ValueError):
                pass
        if temps:
            stats["temp_c"] = round(max(temps), 1)
    except OSError:
        pass
    return stats, next_cpu


def _wilson_ci_pct(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, c - h)
    hi = 1.0 if k == n else min(1.0, c + h)
    return round(lo * 100.0, 1), round(hi * 100.0, 1)


def _load_carry_deg(config_dir: str) -> list[float]:
    try:
        import yaml
        p = Path(config_dir) / "robot.yaml" if config_dir else REPO / "config" / "robot.yaml"
        cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        pose = cfg.get("arm", {}).get("carry_pose_deg")
        if isinstance(pose, list) and len(pose) == 6:
            return [float(v) for v in pose]
    except Exception:
        pass
    return list(CARRY_DEG)


class DashboardNode(Node):
    def __init__(self, endpoint: str, config_dir: str = "", jpeg_quality: int = 75) -> None:
        super().__init__("vla_dashboard")
        self.endpoint = endpoint
        self.jpeg_quality = int(jpeg_quality)
        self.carry_deg = _load_carry_deg(config_dir)
        self.carry_rad = [math.radians(v) for v in self.carry_deg]

        self._lock = threading.Lock()
        self._cam_jpg: dict[str, bytes | None] = {"wrist": None, "base": None}
        self._cam_meta: dict[str, dict] = {
            "wrist": {"t": 0.0, "fps": 0.0, "count": 0, "last_enc": 0.0},
            "base": {"t": 0.0, "fps": 0.0, "count": 0, "last_enc": 0.0},
        }
        self._joints_deg: list[float] | None = None
        self._joints_rad: list[float] | None = None
        self._gripper: float | None = None
        self._js_time: float = 0.0

        self._episode: dict = {
            "state": "idle",
            "goal_id": "",
            "object_class": "",
            "instruction": "",
            "chunks": 0,
            "image_age_ms": 0.0,
            "elapsed_s": 0.0,
            "outcome": "",
            "reason": "",
        }
        self._goal_handle = None
        self._goal_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._models_cache: dict = {"active": "", "models": [], "params": {}, "error": "", "switching": False}
        self._logs: deque[str] = deque(maxlen=120)
        self._compute: dict = {
            "ram_used_gb": None, "ram_total_gb": None, "ram_free_gb": None,
            "cpu_pct": None, "gpu_pct": None, "temp_c": None,
            "last_chunk_gap_ms": None, "chunk_hz": None, "last_image_age_ms": None,
        }
        self._chunk_times: deque[float] = deque(maxlen=20)
        self._trials: deque[dict] = deque(maxlen=50)
        self._prev_cpu: tuple[int, int] | None = None

        cb = ReentrantCallbackGroup()
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

        self.create_subscription(Image, "/wrist_camera/image_raw", lambda m: self._on_image("wrist", m),
                                 qos_profile_sensor_data, callback_group=cb)
        self.create_subscription(Image, "/camera/color/image_raw", lambda m: self._on_image("base", m),
                                 qos_profile_sensor_data, callback_group=cb)
        self.create_subscription(JointState, "/joint_states", self._on_js, reliable, callback_group=cb)
        self.create_subscription(ActionChunk, "/action_chunks", self._on_chunk, reliable, callback_group=cb)
        self.tgt_pub = self.create_publisher(JointTrajectory, "/arm/joint_targets", reliable)
        self.interlock_pub = self.create_publisher(Bool, "/interlock/base_stopped", latched)
        self.carry_cli = self.create_client(Trigger, "/arm/carry_pose", callback_group=cb)
        self.manip_cli = ActionClient(self, Manipulate, "/manipulate", callback_group=cb)

        self.log(f"Dashboard ready (policy endpoint {endpoint})")
        threading.Thread(target=self.refresh_models, daemon=True).start()
        threading.Thread(target=self._poll_compute_loop, daemon=True).start()

    def _poll_compute_loop(self) -> None:
        while True:
            stats, self._prev_cpu = _read_linux_compute_stats(self._prev_cpu)
            with self._lock:
                self._compute.update(stats)
            time.sleep(1.0)

    def _on_chunk(self, msg: ActionChunk) -> None:
        now = time.monotonic()
        with self._lock:
            if self._chunk_times:
                dt = now - self._chunk_times[-1]
                if 0.02 <= dt <= 30.0:
                    self._compute["last_chunk_gap_ms"] = round(dt * 1000.0, 1)
                    self._compute["chunk_hz"] = round(1.0 / dt, 2)
            self._chunk_times.append(now)

    def log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {text}"
        with self._lock:
            self._logs.append(line)
        self.get_logger().info(text)

    # ------------------------------------------------------------------ ROS callbacks
    def _on_image(self, key: str, msg: Image) -> None:
        now = time.monotonic()
        meta = self._cam_meta[key]
        # Limit JPEG encoding to ~12 Hz per camera to keep Jetson CPU light
        if now - meta["last_enc"] < 0.08:
            return
        try:
            arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
            arr = arr.reshape(msg.height, msg.width, 3)
            bgr = arr[:, :, ::-1] if msg.encoding == "rgb8" else arr
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                return
            jpg = buf.tobytes()
        except Exception:
            return
        dt = now - meta["last_enc"] if meta["last_enc"] > 0 else 0.1
        with self._lock:
            self._cam_jpg[key] = jpg
            meta["t"] = time.time()
            meta["last_enc"] = now
            meta["count"] += 1
            meta["fps"] = round(0.7 * meta["fps"] + 0.3 * (1.0 / max(dt, 1e-3)), 1)

    def _on_js(self, msg: JointState) -> None:
        pos = dict(zip(msg.name, msg.position))
        if not all(n in pos for n in JOINT_NAMES):
            return
        rads = [float(pos[n]) for n in JOINT_NAMES]
        degs = [round(math.degrees(v), 1) for v in rads]
        grip = float(pos.get("gripper", float("nan")))
        with self._lock:
            self._joints_rad = rads
            self._joints_deg = degs
            self._gripper = round(grip, 3) if math.isfinite(grip) else None
            self._js_time = time.time()

    # ------------------------------------------------------------------ policy server IPC
    def _ipc_req(self, header: dict, timeout_s: float = 60.0) -> dict:
        cli = ipc.Client(self.endpoint, timeout_s=timeout_s)
        try:
            rep, _ = cli.request(header)
            return rep
        finally:
            cli.close()

    def refresh_models(self) -> dict:
        try:
            rep = self._ipc_req({"type": "list_models"}, timeout_s=10.0)
            with self._lock:
                self._models_cache.update(
                    active=rep.get("active", ""),
                    models=rep.get("models", []),
                    params=rep.get("params", {}),
                    error="",
                )
        except Exception as exc:
            with self._lock:
                self._models_cache["error"] = str(exc)
        with self._lock:
            return dict(self._models_cache)

    def select_model(self, model_id: str, params: dict) -> tuple[bool, str]:
        with self._model_lock:
            with self._lock:
                if self._episode["state"] in ("running", "moving_carry"):
                    return False, "Cannot switch model while an episode is active"
                self._models_cache["switching"] = True
            self.log(f"Selecting model '{model_id}' ({params})...")
            try:
                req = {"type": "select_model", "model": model_id}
                for k in ("max_chunks", "chunk_steps", "stride", "dt_s"):
                    if params.get(k) is not None:
                        req[k] = params[k]
                rep = self._ipc_req(req, timeout_s=90.0)
                with self._lock:
                    self._models_cache["active"] = rep.get("active", model_id)
                    self._models_cache["params"] = rep.get("params", {})
                    self._models_cache["error"] = ""
                    self._models_cache["switching"] = False
                reloaded = rep.get("reloaded", False)
                self.log(f"Model ready: {rep.get('active')} (reloaded={reloaded}, params={rep.get('params')})")
                return True, f"Loaded {rep.get('active')}"
            except Exception as exc:
                with self._lock:
                    self._models_cache["error"] = str(exc)
                    self._models_cache["switching"] = False
                self.log(f"Model switch failed: {exc}")
                return False, str(exc)

    # ------------------------------------------------------------------ arm motions
    def _send_joint_target(self, rads: list[float], gripper: float, duration_s: float = 1.0) -> None:
        traj = JointTrajectory(joint_names=JOINT_NAMES + ["gripper"])
        sec = int(duration_s)
        nsec = int((duration_s - sec) * 1e9)
        pt = JointTrajectoryPoint(
            positions=[float(v) for v in rads] + [float(max(0.0, min(1.0, gripper)))],
            time_from_start=Duration(sec=sec, nanosec=nsec),
        )
        traj.points = [pt]
        self.tgt_pub.publish(traj)

    def _is_at_pose(self, target_rad: list[float], target_grip: float | None) -> bool:
        with self._lock:
            cur = list(self._joints_rad) if self._joints_rad else None
            g = self._gripper
        if cur is None:
            return False
        j_err = max(abs(math.degrees(a - b)) for a, b in zip(cur, target_rad))
        g_ok = target_grip is None or (g is not None and abs(g - target_grip) <= 0.18)
        return j_err <= 4.0 and g_ok

    def _wait_for_pose(self, target_rad: list[float], target_grip: float | None, timeout_s: float = 10.0,
                       min_wait_s: float = 0.0) -> bool:
        t0 = time.monotonic()
        reached_at: float | None = None
        while time.monotonic() - t0 < timeout_s:
            if self._is_at_pose(target_rad, target_grip):
                if reached_at is None:
                    reached_at = time.monotonic()
                if time.monotonic() - t0 >= min_wait_s:
                    return True
            time.sleep(0.08)
        return False

    def go_carry(self, open_gripper: bool = True) -> tuple[bool, str]:
        with self._lock:
            if self._episode["state"] == "running":
                return False, "Episode is running; cancel it first"
            cur_g = self._gripper if self._gripper is not None else 0.95
        target_g = 0.95 if open_gripper else cur_g
        self.log(f"Moving to carry pose (gripper={'open 0.95' if open_gripper else f'keep {cur_g:.2f}'})...")
        if not open_gripper and self.carry_cli.service_is_ready():
            fut = self.carry_cli.call_async(Trigger.Request())
            done = threading.Event()
            fut.add_done_callback(lambda _: done.set())
            if done.wait(15.0):
                res = fut.result()
                self.log(f"Carry pose service: success={res.success} ({res.message})")
                return bool(res.success), res.message
            return False, "carry_pose service timed out"
        self._send_joint_target(self.carry_rad, target_g, duration_s=1.0)
        ok = self._wait_for_pose(self.carry_rad, target_g if open_gripper else None, timeout_s=12.0, min_wait_s=1.6)
        self.log(f"Carry pose {'reached' if ok else 'timed out'}")
        return ok, "Carry pose reached" if ok else "Carry pose timed out"

    def set_gripper(self, val: float) -> tuple[bool, str]:
        with self._lock:
            if self._episode["state"] == "running":
                return False, "Episode is running; cancel it first"
            rads = list(self._joints_rad) if self._joints_rad else None
        if rads is None:
            return False, "No /joint_states received yet"
        self._send_joint_target(rads, val, duration_s=0.8)
        self.log(f"Commanded gripper -> {val:.2f}")
        return True, f"Gripper -> {val:.2f}"

    def start_episode(self, object_class: str, instruction: str, auto_carry: bool = True,
                      timeout_s: float = 90.0) -> tuple[bool, str]:
        with self._lock:
            if self._episode["state"] in ("running", "moving_carry"):
                return False, "Episode already running"
            if self._models_cache.get("switching"):
                return False, "Model is currently loading"
            self._episode.update(
                state="moving_carry" if auto_carry else "running",
                goal_id="",
                object_class=object_class,
                instruction=instruction,
                chunks=0,
                image_age_ms=0.0,
                elapsed_s=0.0,
                outcome="",
                reason="",
            )
        threading.Thread(
            target=self._run_episode_thread,
            args=(object_class, instruction, auto_carry, timeout_s),
            daemon=True,
        ).start()
        return True, f"Started episode: {instruction}"

    def _run_episode_thread(self, object_class: str, instruction: str, auto_carry: bool, timeout_s: float) -> None:
        try:
            if auto_carry:
                if self._is_at_pose(self.carry_rad, 0.95):
                    self.log("Auto-carry: already at carry pose (open gripper), starting VLA directly")
                else:
                    self.log("Auto-carry: moving to carry pose (open gripper)...")
                    self._send_joint_target(self.carry_rad, 0.95, duration_s=1.0)
                    if not self._wait_for_pose(self.carry_rad, 0.95, timeout_s=12.0, min_wait_s=1.8):
                        with self._lock:
                            self._episode.update(state="failed", outcome="failure", reason="Carry pose not reached")
                        self.log("Aborted episode: carry pose not reached")
                        return
                    time.sleep(0.6)
            with self._lock:
                if self._episode["state"] == "canceling":
                    self._episode.update(state="canceled", outcome="canceled", reason="Canceled before pick")
                    return
                self._episode["state"] = "running"

            if not self.manip_cli.wait_for_server(timeout_sec=5.0):
                with self._lock:
                    self._episode.update(state="failed", outcome="failure", reason="/manipulate action server unavailable")
                self.log("Error: /manipulate action server unavailable")
                return

            gid = str(uuid.uuid4())
            goal = Manipulate.Goal(
                goal_id=gid,
                primitive=Manipulate.Goal.PRIMITIVE_PICK,
                instruction=instruction,
                object_class=object_class,
                timeout_s=float(timeout_s),
            )
            with self._lock:
                self._episode["goal_id"] = gid[:8]
            self.log(f"Sending VLA PICK {gid[:8]}: '{instruction}'")

            def on_fb(fb_msg):
                fb = fb_msg.feedback
                with self._lock:
                    self._episode["chunks"] = int(fb.chunks_executed)
                    self._episode["image_age_ms"] = round(float(fb.last_image_age_ms), 0)
                    self._episode["elapsed_s"] = round(float(fb.elapsed_s), 1)
                self.log(f"Chunk #{fb.chunks_executed} | age={fb.last_image_age_ms:.0f} ms | elapsed={fb.elapsed_s:.1f} s")

            done_gh = threading.Event()
            gh_box = [None]
            fut = self.manip_cli.send_goal_async(goal, feedback_callback=on_fb)

            def _got_gh(f):
                gh_box[0] = f.result()
                done_gh.set()

            fut.add_done_callback(_got_gh)
            if not done_gh.wait(10.0) or gh_box[0] is None or not gh_box[0].accepted:
                with self._lock:
                    self._episode.update(state="failed", outcome="failure", reason="Goal rejected by vla_adapter")
                self.log("Manipulate goal rejected")
                return

            gh = gh_box[0]
            with self._goal_lock:
                self._goal_handle = gh

            done_res = threading.Event()
            res_box = [None]
            rfut = gh.get_result_async()

            def _got_res(f):
                res_box[0] = f.result()
                done_res.set()

            rfut.add_done_callback(_got_res)
            done_res.wait(timeout_s + 15.0)

            with self._goal_lock:
                self._goal_handle = None

            if res_box[0] is None:
                with self._lock:
                    self._episode.update(state="failed", outcome="failure", reason="Result wait timed out")
                self.log("Episode timed out waiting for result")
                return

            res = res_box[0].result
            st = "done" if res.outcome == "success" else ("canceled" if "cancel" in (res.reason or "").lower() else "failed")
            with self._lock:
                self._episode.update(
                    state=st,
                    chunks=int(res.chunks_executed),
                    elapsed_s=round(float(res.duration_s), 1),
                    outcome=str(res.outcome),
                    reason=str(res.reason),
                )
                self._trials.append({
                    "goal_id": gid[:8],
                    "model": self._models_cache.get("active", ""),
                    "object_class": object_class,
                    "chunks": int(res.chunks_executed),
                    "duration_s": round(float(res.duration_s), 1),
                    "outcome": "pass" if res.outcome == "success" else ("canceled" if st == "canceled" else "fail"),
                    "reason": str(res.reason),
                })
            self.log(f"Episode finished: outcome={res.outcome} ({res.reason}), chunks={res.chunks_executed}, dur={res.duration_s:.1f}s")
        except Exception as exc:
            with self._lock:
                self._episode.update(state="failed", outcome="failure", reason=str(exc))
            self.log(f"Episode error: {exc}")

    def cancel_episode(self) -> tuple[bool, str]:
        with self._lock:
            if self._episode["state"] in ("running", "moving_carry"):
                self._episode["state"] = "canceling"
        with self._goal_lock:
            gh = self._goal_handle
        if gh is not None:
            gh.cancel_goal_async()
            self.log("Cancel requested on active VLA goal")
            return True, "Cancel requested"
        self.log("Cancel requested (no active goal)")
        return True, "Stopped"

    def mark_last_trial(self, outcome: str) -> tuple[bool, str]:
        with self._lock:
            if outcome == "reset":
                self._trials.clear()
                self.log("Task scorecard reset")
                return True, "Scorecard reset"
            if not self._trials:
                self._trials.append({
                    "goal_id": "manual",
                    "model": self._models_cache.get("active", ""),
                    "object_class": self._episode.get("object_class") or "manual",
                    "chunks": int(self._episode.get("chunks") or 0),
                    "duration_s": float(self._episode.get("elapsed_s") or 0.0),
                    "outcome": outcome,
                    "reason": "manual tag",
                })
            else:
                self._trials[-1]["outcome"] = outcome
                self._trials[-1]["reason"] = "operator verified"
        self.log(f"Marked latest trial as {outcome.upper()}")
        return True, f"Marked {outcome}"

    def status_dict(self) -> dict:
        now = time.time()
        with self._lock:
            scored = [t for t in self._trials if t["outcome"] in ("pass", "fail")]
            n_pass = sum(1 for t in scored if t["outcome"] == "pass")
            n_tot = len(scored)
            lo, hi = _wilson_ci_pct(n_pass, n_tot)
            comp = dict(self._compute)
            comp["last_image_age_ms"] = self._episode.get("image_age_ms")
            return {
                "joints_deg": self._joints_deg,
                "gripper": self._gripper,
                "js_age_s": round(now - self._js_time, 2) if self._js_time > 0 else None,
                "cams": {
                    k: {"fps": m["fps"], "age_s": round(now - m["t"], 2) if m["t"] > 0 else None}
                    for k, m in self._cam_meta.items()
                },
                "episode": dict(self._episode),
                "models": dict(self._models_cache),
                "compute": comp,
                "scorecard": {
                    "passed": n_pass,
                    "total": n_tot,
                    "rate_pct": round(100.0 * n_pass / n_tot, 1) if n_tot > 0 else 0.0,
                    "wilson_lo": lo,
                    "wilson_hi": hi,
                    "recent": list(self._trials)[-8:][::-1],
                },
                "presets": PRESETS,
                "carry_deg": self.carry_deg,
                "logs": list(self._logs)[-40:],
            }

    def latest_jpeg(self, key: str) -> bytes | None:
        with self._lock:
            return self._cam_jpg.get(key)


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Numbat VLA Dashboard</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#2f81f7; --ok:#2ea043; --warn:#d29922; --bad:#f85149; }
  * { box-sizing:border-box; }
  body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; margin-bottom:14px; }
  h1 { margin:0; font-size:20px; letter-spacing:0.2px; }
  .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-weight:600; font-size:12px; background:#21262d; border:1px solid var(--border); }
  .badge.running, .badge.moving_carry { background:#1f3b68; border-color:var(--accent); color:#79c0ff; }
  .badge.done { background:#133920; border-color:var(--ok); color:#7ee787; }
  .badge.failed { background:#4c1a1b; border-color:var(--bad); color:#ffa198; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; margin-bottom:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .card h2 { margin:0 0 10px; font-size:15px; display:flex; justify-content:space-between; align-items:center; }
  .muted { color:var(--muted); font-size:12px; font-weight:400; }
  .cam-wrap { background:#000; border-radius:8px; overflow:hidden; aspect-ratio:4/3; display:flex; align-items:center; justify-content:center; }
  .cam-wrap img { width:100%; height:100%; object-fit:contain; display:block; }
  label { display:block; font-size:12px; color:var(--muted); margin:8px 0 4px; }
  select, input[type=text], input[type=number] {
    width:100%; padding:8px 10px; border-radius:6px; border:1px solid var(--border);
    background:#0d1117; color:var(--fg); font:inherit;
  }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .row > * { flex:1; min-width:90px; }
  .btn-row { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
  button {
    cursor:pointer; border:0; border-radius:8px; padding:10px 14px; font:600 14px system-ui,sans-serif;
    color:#fff; background:#30363d; transition:filter .12s, opacity .12s;
  }
  button:hover { filter:brightness(1.12); }
  button:disabled { opacity:0.45; cursor:not-allowed; }
  .b-go { background:var(--ok); flex:2; }
  .b-stop { background:var(--bad); flex:1; }
  .b-blue { background:var(--accent); }
  .b-warn { background:#9e6a03; }
  .preset-btn { padding:7px 10px; font-size:13px; background:#21262d; border:1px solid var(--border); }
  .preset-btn.active { background:#1f3b68; border-color:var(--accent); color:#79c0ff; }
  .joints { display:grid; grid-template-columns:repeat(6,1fr); gap:6px; margin-top:6px; }
  .jbox { background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:6px; text-align:center; }
  .jbox small { display:block; color:var(--muted); font-size:11px; }
  .jbox b { font-size:14px; }
  .gbar { height:12px; background:#0d1117; border:1px solid var(--border); border-radius:6px; overflow:hidden; margin-top:6px; }
  .gfill { height:100%; background:var(--accent); width:0%; transition:width .15s; }
  pre#log {
    margin:0; padding:10px; background:#0d1117; border:1px solid var(--border); border-radius:8px;
    height:170px; overflow:auto; font:12px/1.4 ui-monospace,SFMono-Regular,Consolas,monospace; color:#c9d1d9;
  }
  .msg { font-size:13px; margin-top:8px; min-height:18px; color:#79c0ff; }
</style>
</head>
<body>
<header>
  <h1>Numbat VLA Dashboard</h1>
  <div class="row" style="flex:0 0 auto; gap:8px;">
    <span id="modelBadge" class="badge">model: ...</span>
    <span id="epBadge" class="badge">idle</span>
  </div>
</header>

<div class="grid">
  <div class="card">
    <h2>Wrist Camera <span id="fpsWrist" class="muted">-- fps</span></h2>
    <div class="cam-wrap"><img src="/stream/wrist.mjpg" alt="Wrist camera"></div>
  </div>
  <div class="card">
    <h2>Base Camera <span id="fpsBase" class="muted">-- fps</span></h2>
    <div class="cam-wrap"><img src="/stream/base.mjpg" alt="Base camera"></div>
  </div>
</div>

<div class="grid">
  <div class="card">
    <h2>Model Selection <span id="modelState" class="muted">GPU server</span></h2>
    <label for="modelSelect">VLA Checkpoint</label>
    <select id="modelSelect"></select>
    <div class="row">
      <div><label for="pMaxChunks">Max Chunks</label><input id="pMaxChunks" type="number" min="1" max="30" value="5"></div>
      <div><label for="pChunkSteps">Chunk Steps</label><input id="pChunkSteps" type="number" min="8" max="50" value="24"></div>
      <div><label for="pStride">Stride</label><input id="pStride" type="number" min="1" max="12" value="8"></div>
      <div><label for="pDt">dt (s)</label><input id="pDt" type="number" step="0.05" min="0.8" max="2.0" value="0.9"></div>
    </div>
    <div class="btn-row">
      <button id="btnLoadModel" class="b-blue" onclick="applyModel()">Load / Apply Model</button>
      <button onclick="refreshModels()">Refresh</button>
    </div>
    <div id="modelMsg" class="msg"></div>
  </div>

  <div class="card">
    <h2>Start VLA Episode <span id="epStats" class="muted">ready</span></h2>
    <label>Object Preset</label>
    <div id="presets" class="btn-row" style="margin-top:0"></div>
    <label for="instInput">Instruction</label>
    <input id="instInput" type="text" value="pick up the screwdriver">
    <div class="row" style="margin-top:8px">
      <label style="display:flex;align-items:center;gap:6px;margin:0;color:var(--fg)">
        <input id="autoCarry" type="checkbox" checked> Move to carry pose + open gripper first
      </label>
    </div>
    <div class="btn-row">
      <button id="btnStart" class="b-go" onclick="startEpisode()">Start VLA Episode</button>
      <button id="btnCancel" class="b-stop" onclick="cancelEpisode()">STOP / Cancel</button>
    </div>
    <div id="epMsg" class="msg"></div>
  </div>

  <div class="card">
    <h2>Arm &amp; Carry Pose <span id="jsAge" class="muted">joints: --</span></h2>
    <div class="btn-row" style="margin-top:0">
      <button class="b-blue" onclick="goCarry(true)">Go to Carry Pose (Open)</button>
      <button class="b-warn" onclick="goCarry(false)">Carry Pose (Keep Grip)</button>
    </div>
    <div class="btn-row">
      <button onclick="setGrip(0.95)">Open Gripper</button>
      <button onclick="setGrip(0.05)">Close Gripper</button>
    </div>
    <div class="joints" id="jointsGrid">
      <div class="jbox"><small>J1</small><b>--</b></div>
      <div class="jbox"><small>J2</small><b>--</b></div>
      <div class="jbox"><small>J3</small><b>--</b></div>
      <div class="jbox"><small>J4</small><b>--</b></div>
      <div class="jbox"><small>J5</small><b>--</b></div>
      <div class="jbox"><small>J6</small><b>--</b></div>
    </div>
    <label>Gripper Open: <b id="gripVal">--</b></label>
    <div class="gbar"><div id="gripBar" class="gfill"></div></div>
    <div id="armMsg" class="msg"></div>
  </div>
</div>

<div class="grid">
  <div class="card">
    <h2>Live Computing Performance <span id="sysHealth" class="muted">Jetson telemetry</span></h2>
    <div class="joints" style="grid-template-columns:repeat(3,1fr);">
      <div class="jbox"><small>RAM Free / Used</small><b id="cRam">--</b></div>
      <div class="jbox"><small>CPU / GPU</small><b id="cCpuGpu">--</b></div>
      <div class="jbox"><small>SoC Temp</small><b id="cTemp">--</b></div>
      <div class="jbox"><small>Chunk Rate</small><b id="cHz">--</b></div>
      <div class="jbox"><small>Chunk Gap</small><b id="cGap">--</b></div>
      <div class="jbox"><small>Image Age</small><b id="cAge">--</b></div>
    </div>
  </div>
  <div class="card">
    <h2>Live Task Performance <span id="scSummary" class="muted">0/0 (0%)</span></h2>
    <div class="btn-row" style="margin-top:0">
      <button class="b-go" style="flex:1;padding:7px 10px" onclick="markTrial('pass')">Mark Pass</button>
      <button class="b-stop" style="flex:1;padding:7px 10px" onclick="markTrial('fail')">Mark Fail</button>
      <button style="flex:0 0 auto;padding:7px 10px" onclick="markTrial('reset')">Reset</button>
    </div>
    <pre id="trialsBox" style="margin:8px 0 0;padding:8px;background:#0d1117;border:1px solid var(--border);border-radius:6px;height:110px;overflow:auto;font:12px/1.35 ui-monospace,Consolas,monospace;color:#c9d1d9;">No completed trials yet.</pre>
  </div>
</div>

<div class="card">
  <h2>Live Log <span class="muted">auto-updated</span></h2>
  <pre id="log">Connecting...</pre>
</div>

<script>
let selectedClass = 'screwdriver';
let presetsDone = false;
let modelsDone = false;

async function post(url, body={}) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  return r.json();
}

function selectPreset(p) {
  selectedClass = p.object_class;
  document.getElementById('instInput').value = p.instruction;
  document.querySelectorAll('.preset-btn').forEach(b => b.classList.toggle('active', b.dataset.id === p.id));
}

async function applyModel() {
  const btn = document.getElementById('btnLoadModel');
  const msg = document.getElementById('modelMsg');
  btn.disabled = true;
  msg.textContent = 'Loading model on GPU...';
  try {
    const r = await post('/api/model', {
      model: document.getElementById('modelSelect').value,
      max_chunks: parseInt(document.getElementById('pMaxChunks').value, 10),
      chunk_steps: parseInt(document.getElementById('pChunkSteps').value, 10),
      stride: parseInt(document.getElementById('pStride').value, 10),
      dt_s: parseFloat(document.getElementById('pDt').value),
    });
    msg.textContent = r.message || (r.ok ? 'Applied' : 'Failed');
    msg.style.color = r.ok ? '#7ee787' : '#ffa198';
  } catch (e) {
    msg.textContent = String(e);
    msg.style.color = '#ffa198';
  } finally {
    btn.disabled = false;
  }
}

async function refreshModels() {
  modelsDone = false;
  await post('/api/models/refresh');
}

async function goCarry(openGrip) {
  const msg = document.getElementById('armMsg');
  msg.textContent = 'Moving to carry pose...';
  const r = await post('/api/carry', {open_gripper: openGrip});
  msg.textContent = r.message;
  msg.style.color = r.ok ? '#7ee787' : '#ffa198';
}

async function setGrip(val) {
  const msg = document.getElementById('armMsg');
  const r = await post('/api/gripper', {value: val});
  msg.textContent = r.message;
  msg.style.color = r.ok ? '#7ee787' : '#ffa198';
}

async function startEpisode() {
  const msg = document.getElementById('epMsg');
  const r = await post('/api/episode/start', {
    object_class: selectedClass,
    instruction: document.getElementById('instInput').value.trim(),
    auto_carry: document.getElementById('autoCarry').checked,
  });
  msg.textContent = r.message;
  msg.style.color = r.ok ? '#7ee787' : '#ffa198';
}

async function cancelEpisode() {
  const msg = document.getElementById('epMsg');
  const r = await post('/api/episode/cancel');
  msg.textContent = r.message;
  msg.style.color = '#d29922';
}

async function markTrial(outcome) {
  await post('/api/trial/mark', {outcome});
}

let busy = false;
async function poll() {
  if (busy) return;
  busy = true;
  try {
    const s = await (await fetch('/api/status', {cache:'no-store'})).json();
    document.getElementById('fpsWrist').textContent = s.cams.wrist.age_s !== null && s.cams.wrist.age_s < 2 ? s.cams.wrist.fps + ' fps' : 'offline';
    document.getElementById('fpsBase').textContent = s.cams.base.age_s !== null && s.cams.base.age_s < 2 ? s.cams.base.fps + ' fps' : 'offline';

    if (!presetsDone && s.presets) {
      presetsDone = true;
      const box = document.getElementById('presets');
      s.presets.forEach((p, idx) => {
        const b = document.createElement('button');
        b.className = 'preset-btn' + (idx === 0 ? ' active' : '');
        b.dataset.id = p.id;
        b.textContent = p.label;
        b.onclick = () => selectPreset(p);
        box.appendChild(b);
      });
    }

    const m = s.models || {};
    document.getElementById('modelBadge').textContent = m.switching ? 'model: switching...' : ('model: ' + (m.active || 'disconnected'));
    document.getElementById('modelState').textContent = m.error ? ('err: ' + m.error) : (m.switching ? 'loading on GPU...' : 'connected');
    if (!modelsDone && m.models && m.models.length) {
      modelsDone = true;
      const sel = document.getElementById('modelSelect');
      sel.innerHTML = '';
      m.models.forEach(item => {
        const opt = document.createElement('option');
        opt.value = item.id;
        opt.textContent = item.label || item.id;
        if (item.id === m.active) opt.selected = true;
        sel.appendChild(opt);
      });
      if (m.params) {
        if (m.params.max_chunks) document.getElementById('pMaxChunks').value = m.params.max_chunks;
        if (m.params.chunk_steps) document.getElementById('pChunkSteps').value = m.params.chunk_steps;
        if (m.params.stride) document.getElementById('pStride').value = m.params.stride;
        if (m.params.dt_s) document.getElementById('pDt').value = m.params.dt_s;
      }
    }

    const ep = s.episode || {};
    const epBadge = document.getElementById('epBadge');
    epBadge.textContent = ep.state + (ep.chunks ? (' #' + ep.chunks) : '');
    epBadge.className = 'badge ' + (ep.state || '');
    const active = ep.state === 'running' || ep.state === 'moving_carry';
    document.getElementById('btnStart').disabled = active || m.switching;
    document.getElementById('epStats').textContent = ep.chunks ? (`chunks ${ep.chunks} · age ${ep.image_age_ms} ms · ${ep.elapsed_s}s`) : (ep.outcome || 'ready');

    if (s.joints_deg) {
      const cells = document.querySelectorAll('#jointsGrid .jbox b');
      s.joints_deg.forEach((v, i) => { if (cells[i]) cells[i].textContent = v.toFixed(1) + '°'; });
      document.getElementById('jsAge').textContent = 'age ' + s.js_age_s + 's';
    }
    if (s.gripper !== null && s.gripper !== undefined) {
      const pct = Math.round(Math.max(0, Math.min(1, s.gripper)) * 100);
      document.getElementById('gripVal').textContent = pct + '% (' + s.gripper.toFixed(2) + ')';
      document.getElementById('gripBar').style.width = pct + '%';
    }

    const c = s.compute || {};
    document.getElementById('cRam').textContent = (c.ram_free_gb !== null && c.ram_free_gb !== undefined) ? (c.ram_free_gb + ' / ' + c.ram_used_gb + ' GB') : '--';
    document.getElementById('cCpuGpu').textContent = (c.cpu_pct !== null && c.cpu_pct !== undefined ? c.cpu_pct + '%' : '--') + ' / ' + (c.gpu_pct !== null && c.gpu_pct !== undefined ? c.gpu_pct + '%' : '--');
    document.getElementById('cTemp').textContent = (c.temp_c !== null && c.temp_c !== undefined) ? (c.temp_c + ' °C') : '--';
    document.getElementById('cHz').textContent = (c.chunk_hz !== null && c.chunk_hz !== undefined) ? (c.chunk_hz + ' Hz') : '--';
    document.getElementById('cGap').textContent = (c.last_chunk_gap_ms !== null && c.last_chunk_gap_ms !== undefined) ? (c.last_chunk_gap_ms + ' ms') : '--';
    document.getElementById('cAge').textContent = (c.last_image_age_ms !== null && c.last_image_age_ms !== undefined && c.last_image_age_ms > 0) ? (c.last_image_age_ms + ' ms') : '--';
    if (c.ram_free_gb !== null && c.ram_free_gb !== undefined) {
      const sh = document.getElementById('sysHealth');
      sh.textContent = c.ram_free_gb >= 1.0 ? 'SYS-01 OK (>=1 GB free)' : 'LOW RAM (<1 GB)';
      sh.style.color = c.ram_free_gb >= 1.0 ? '#7ee787' : '#ffa198';
    }

    const sc = s.scorecard || {};
    document.getElementById('scSummary').textContent = sc.total ? `${sc.passed}/${sc.total} (${sc.rate_pct}%, 95% CI ${sc.wilson_lo}–${sc.wilson_hi}%)` : '0/0 (0%)';
    const tb = document.getElementById('trialsBox');
    if (sc.recent && sc.recent.length) {
      tb.textContent = sc.recent.map(t => `${t.outcome.toUpperCase().padEnd(8)} ${t.object_class.padEnd(11)} ${t.chunks}ch ${t.duration_s}s [${t.model}] ${t.reason}`).join('\n');
    } else {
      tb.textContent = 'No completed trials yet.';
    }

    const logEl = document.getElementById('log');
    const txt = (s.logs || []).join('\n');
    if (logEl.textContent !== txt) {
      logEl.textContent = txt || 'No events yet.';
      logEl.scrollTop = logEl.scrollHeight;
    }
  } catch (e) {}
  finally { busy = false; }
}
poll();
setInterval(poll, 350);
</script>
</body>
</html>
"""


def make_handler(node: DashboardNode):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def _stream_mjpeg(self, cam_key: str) -> None:
            self.send_response(200)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpg = node.latest_jpeg(cam_key)
                    if jpg:
                        part = (
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode()
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                    time.sleep(0.09)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/":
                data = HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif p == "/api/status":
                self._send_json(200, node.status_dict())
            elif p == "/stream/wrist.mjpg":
                self._stream_mjpeg("wrist")
            elif p == "/stream/base.mjpg":
                self._stream_mjpeg("base")
            else:
                self._send_json(404, {"ok": False, "message": "not found"})

        def do_POST(self):
            p = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception:
                return self._send_json(400, {"ok": False, "message": "invalid JSON"})

            if p == "/api/models/refresh":
                return self._send_json(200, {"ok": True, "models": node.refresh_models()})
            if p == "/api/model":
                ok, msg = node.select_model(str(body.get("model", "")), body)
                return self._send_json(200 if ok else 400, {"ok": ok, "message": msg})
            if p == "/api/carry":
                ok, msg = node.go_carry(open_gripper=bool(body.get("open_gripper", True)))
                return self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
            if p == "/api/gripper":
                ok, msg = node.set_gripper(float(body.get("value", 0.95)))
                return self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
            if p == "/api/episode/start":
                ok, msg = node.start_episode(
                    object_class=str(body.get("object_class", "screwdriver")),
                    instruction=str(body.get("instruction", "pick up the screwdriver")),
                    auto_carry=bool(body.get("auto_carry", True)),
                    timeout_s=float(body.get("timeout_s", 90.0)),
                )
                return self._send_json(200 if ok else 409, {"ok": ok, "message": msg})
            if p == "/api/episode/cancel":
                ok, msg = node.cancel_episode()
                return self._send_json(200, {"ok": ok, "message": msg})
            if p == "/api/trial/mark":
                ok, msg = node.mark_last_trial(str(body.get("outcome", "pass")))
                return self._send_json(200, {"ok": ok, "message": msg})
            return self._send_json(404, {"ok": False, "message": "not found"})

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Live VLA web dashboard")
    ap.add_argument("--port", type=int, default=8892)
    ap.add_argument("--endpoint", default="tcp://127.0.0.1:5571")
    ap.add_argument("--config-dir", default=os.environ.get("NUMBAT_CONFIG_DIR", ""))
    ap.add_argument("--jpeg-quality", type=int, default=75)
    args, ros_args = ap.parse_known_args(argv)

    rclpy.init(args=ros_args)
    node = DashboardNode(args.endpoint, config_dir=args.config_dir, jpeg_quality=args.jpeg_quality)
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(node))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    print(f"VLA dashboard listening on http://0.0.0.0:{args.port}", flush=True)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
