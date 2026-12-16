#!/usr/bin/env python3
"""Unified deadman-safe web teleop + live YOLO/AprilTag camera + dynamic map UI."""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
import signal
import struct
import subprocess
import threading
import time
import types
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from arena_geometry import (
    _build_costmap, _cell_to_world, _plan_avoidance_path, _segment_clear,
    _straight_corridor_clear, _world_to_cell, anchored_pose, item_range, map_quality,
)

import cv2
import numpy as np
import rclpy
import tf2_ros
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from numbat_interfaces.msg import DetectionArray
from numbat_station_align.core import estimate_tag_pose_from_corners
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from std_msgs.msg import Bool

VX_MAX, WZ_MAX, DEADMAN_S, PORT = 0.20, 0.6, 0.3, 8888
DV_STEP, DW_STEP = 0.02, 0.06
TAG_SIZE_M = 0.050
BOX_GAP_M = 0.080
CAMERA_TO_BUMPER_M = 0.061
BOX_FORWARD_M = CAMERA_TO_BUMPER_M + BOX_GAP_M
HERE = Path(__file__).resolve().parent
TAG_NAMES = {0: "home", 1: "box_1", 2: "box_2", 3: "box_3", 4: "box_4"}
CLASS_COLORS_BGR = {
    "screwdriver": (0, 120, 255),
    "eraser": (220, 0, 255),
    "glue_stick": (255, 140, 0),
    "small_block": (0, 200, 0),
}
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

lock = threading.Lock()
cmd = {"vx": 0.0, "wz": 0.0, "t": 0.0}
estop = {"on": False}
odom = {"vx": 0.0, "wz": 0.0, "max_vx": 0.0, "t": 0.0, "imu_wz": 0.0, "imu_yaw": None, "imu_t": 0.0, "front_scan_m": None, "x": None, "y": None, "pose": None}
auto = {"vx": 0.0, "wz": 0.0, "t": 0.0}
nav_allow_auto = {"on": False}
src = {"now": "idle"}

mapview = {"png": None, "meta": None, "grid": None, "plan_pts": [], "ver": 0, "pose": None, "trail": [], "scan_pts": [], "amcl_t": 0.0, "pose_t": 0.0, "quality": {}}
map_ctl = {"phase": "MAPPING", "err": "", "proc": None, "busy": False}
scan_job = {"active": False, "cancel": False, "use_auto": False, "status": "", "vx": 0.0, "wz": 0.0}
avoid_cfg = {"on": True}
goal = {"pending": None}
init_pose = {"pending": None}
motion = {"last_moving_t": 0.0}
item_approach = {"active": False, "x": 0.0, "y": 0.0, "standoff": 0.37, "t": 0.0}
perception = {
    "frame_jpg": None,
    "frame_t": 0.0,
    "yolo_model": "",
    "yolo_ms": 0.0,
    "yolo_dets": [],
    "front_depth_m": None,
    "depth_skew_ms": None,
    "objects": [],
    "next_obj_id": 1,
    "apriltags": {},
    "visible_tags": [],
    "live_tags": {},
    "live_yolo": [],
}


def _stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def _is_settled(now: float | None = None) -> bool:
    t = time.monotonic() if now is None else now
    return (t - motion["last_moving_t"]) >= 0.55


def _png_gray(w: int, h: int, rows: bytes) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 6))
        + chunk(b"IEND", b"")
    )


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    x, y, z, w = qx, qy, qz, qw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _step(cur: float, target: float, step: float) -> float:
    if abs(target) < 1e-6 or (cur * target < 0):
        return 0.0
    if abs(target) <= abs(cur):
        return target
    return cur + max(-step, min(step, target - cur))


def _wall_outward_yaw(
    wx: float,
    wy: float,
    robot_xy: tuple[float, float],
    grid: np.ndarray | None,
    meta: dict | None,
) -> float | None:
    if grid is None or meta is None:
        return None
    h, w = grid.shape[:2]
    res = float(meta["res"])
    gx0, gy0 = _world_to_cell(wx, wy, meta)
    rc = max(6, int(round(0.45 / res)))
    pts = []
    for gy in range(max(0, gy0 - rc), min(h, gy0 + rc + 1)):
        for gx in range(max(0, gx0 - rc), min(w, gx0 + rc + 1)):
            if grid[gy, gx] >= 50:
                pts.append(_cell_to_world(gx, gy, meta))
    if len(pts) < 6:
        return None
    arr = np.array(pts, dtype=np.float64)
    cov = np.cov((arr - arr.mean(axis=0)).T)
    vals, vecs = np.linalg.eigh(cov)
    # Avoid inferring a normal across a corner or from a small cluster.
    if vals[1] < 0.01 or vals[0] > 0.1 * vals[1]:
        return None
    # Smallest eigenvalue corresponds to the wall normal
    n = vecs[:, 0]
    center = arr.mean(axis=0)
    if abs(float(np.dot(n, np.asarray([wx, wy]) - center))) > 0.30:
        return None
    to_rob = np.asarray(robot_xy) - center
    if float(np.dot(n, to_rob)) < 0.0:
        n = -n
    return math.atan2(float(n[1]), float(n[0]))


def _pick_tag_staging(
    tag_mem: dict,
    avoid_items: list[tuple[float, float]],
    grid: np.ndarray | None,
    meta: dict | None,
    is_home: bool = False,
) -> tuple[float, float] | None:
    mx, my = float(tag_mem["x"]), float(tag_mem["y"])
    if "nx" in tag_mem and "ny" in tag_mem:
        nx, ny = float(tag_mem["nx"]), float(tag_mem["ny"])
    else:
        nx, ny = float(tag_mem["dock_x"]) - mx, float(tag_mem["dock_y"]) - my
    nn = math.hypot(nx, ny)
    nx, ny = (nx / nn, ny / nn) if nn > 1e-6 else (-1.0, 0.0)
    base_ang = math.atan2(ny, nx)
    dists = [0.55, 0.60, 0.68, 0.74] if is_home else [0.68, 0.74, 0.62, 0.80]
    ang_offs = [0.0, 0.26, -0.26, 0.49, -0.49]

    blocked = None
    if grid is not None and meta is not None:
        blocked, _, _ = _build_costmap(grid, meta, avoid_items)
    dock_end = (mx + 0.25 * nx, my + 0.25 * ny)

    for da in ang_offs:
        ang = base_ang + da
        ca, sa = math.cos(ang), math.sin(ang)
        for d in dists:
            sx, sy = mx + d * ca, my + d * sa
            if blocked is not None and meta is not None:
                gx, gy = _world_to_cell(sx, sy, meta)
                h, w = blocked.shape[:2]
                if not (0 <= gx < w and 0 <= gy < h) or blocked[gy, gx]:
                    continue
            if _straight_corridor_clear((sx, sy), dock_end, avoid_items, grid, meta):
                return sx, sy
    return None


def _pick_item_staging(
    ix: float,
    iy: float,
    robot_xy: tuple[float, float],
    avoid_items: list[tuple[float, float]],
    grid: np.ndarray | None,
    meta: dict | None,
) -> tuple[float, float] | None:
    base_ang = math.atan2(robot_xy[1] - iy, robot_xy[0] - ix)
    radii = [0.55, 0.48, 0.64]
    ang_offs = [0.0, 0.35, -0.35, 0.70, -0.70, 1.05, -1.05, 1.40, -1.40, 1.75, -1.75, 2.10, -2.10, 2.45, -2.45, math.pi]

    blocked = None
    if grid is not None and meta is not None:
        blocked, _, _ = _build_costmap(grid, meta, avoid_items)

    for r in radii:
        for da in ang_offs:
            ang = base_ang + da
            sx, sy = ix + r * math.cos(ang), iy + r * math.sin(ang)
            if blocked is not None and meta is not None:
                gx, gy = _world_to_cell(sx, sy, meta)
                h, w = blocked.shape[:2]
                if not (0 <= gx < w and 0 <= gy < h) or blocked[gy, gx]:
                    continue
            if _straight_corridor_clear((sx, sy), (ix, iy), avoid_items, grid, meta):
                return sx, sy
    return None


class DashboardNode(Node):
    def __init__(
        self,
        tag_size_m: float,
        slam_params: str = str(HERE / "slam_clean.yaml"),
        frozen_loc: str = str(HERE / "frozen_loc.launch.py"),
        log_dir: str = "/home/agilex/friday-logs/live-dash",
        yolo_trt_url: str = "",
        odom_topic: str = "/odom_imu",
    ):
        super().__init__("numbat_live_dashboard")
        self.tag_size_m = tag_size_m
        self.slam_params = slam_params
        self.frozen_loc = frozen_loc
        self.log_dir = log_dir
        self.yolo_trt_url = yolo_trt_url.strip()
        self.odom_topic = odom_topic.strip() or "/odom_imu"
        self._trt_lock = threading.Lock()
        self._trt_pending = None
        self._trt_last_ok_t = 0.0
        os.makedirs(self.log_dir, exist_ok=True)
        self.bridge = CvBridge()
        self.cam_k: np.ndarray | None = None
        # Registered depth arrives ~120 ms after RGB on the Jetson. Keep a
        # bounded capture-time queue instead of pairing by callback arrival.
        self._rgb = deque(maxlen=12)
        self._depth = deque(maxlen=12)
        self._detections = deque(maxlen=12)
        self.create_timer(0.025, self._process_frames)
        self.cur = (0.0, 0.0)
        self.last_estop: bool | None = None
        self._last_scan_t = 0.0
        self._box_stop = None
        self._tag_cand: dict[int, tuple[float, float, int]] = {}

        if hasattr(cv2.aruco, "getPredefinedDictionary"):
            self._aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        else:
            self._aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)
        if hasattr(cv2.aruco, "DetectorParameters_create"):
            params = cv2.aruco.DetectorParameters_create()
        else:
            params = cv2.aruco.DetectorParameters()
        params.minMarkerPerimeterRate = 0.025
        params.adaptiveThreshWinSizeStep = 4
        if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._aruco_params = params
        self._aruco_det = cv2.aruco.ArucoDetector(self._aruco_dict, params) if hasattr(cv2.aruco, "ArucoDetector") else None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_estop = self.create_publisher(Bool, "/teleop/estop", LATCHED)
        self.pub_init = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self._nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self._nav_goal_handle = None
        self._nav_goal_seq = 0

        self.create_subscription(Odometry, self.odom_topic, self._on_odom, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", self._on_amcl_pose, LATCHED)
        self.create_subscription(Imu, "/imu", self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Twist, "/cmd_vel_auto", self._on_auto, 10)
        self.create_subscription(OccupancyGrid, "/map", self._on_map, LATCHED)
        self.create_subscription(LaserScan, "/scan", self._on_scan, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self._on_info, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self._on_depth, qos_profile_sensor_data)
        self.create_subscription(DetectionArray, "/detections", self._on_dets, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/color/image_raw", self._on_img, qos_profile_sensor_data)

        self.create_timer(0.05, self._tick)
        self.create_timer(0.05, self._pose_tick)

        # Explicit one-time restart on an unchanged, stationary robot only.
        resume = os.getenv("NUMBAT_RESUME_DIR")
        if resume:
            directory = Path(resume)
            saved = json.loads((directory / "state.json").read_text())
            if saved["map_phase"] != "LOCKED" or saved["src"] != "idle" or saved["estop"] or saved["scan_active"]:
                raise ValueError("Only a stationary, idle lock can be resumed")
            mapview["pose"] = tuple(saved["pose"])
            perception["objects"] = saved["targets"]
            perception["next_obj_id"] = max((o["id"] for o in saved["targets"]), default=0) + 1
            perception["apriltags"] = {t["id"]: t for t in saved["apriltags"]}
            self.lock_map_async(directory / "frozen_arena_map.yaml")
        else:
            self._start_slam_bg()
        if self.yolo_trt_url:
            threading.Thread(target=self._yolo_trt_worker, daemon=True).start()

    def send_nav2_goal(self, x: float, y: float, yaw: float):
        self.cancel_nav2()
        with lock:
            nav_allow_auto["on"] = True
            self._nav_goal_seq += 1
            seq = self._nav_goal_seq
        if not self._nav_client.wait_for_server(timeout_sec=1.5):
            return
        g = NavigateToPose.Goal()
        g.pose = PoseStamped()
        g.pose.header.frame_id = "map"
        g.pose.header.stamp = self.get_clock().now().to_msg()
        g.pose.pose.position.x = float(x)
        g.pose.pose.position.y = float(y)
        g.pose.pose.orientation.z = math.sin(yaw / 2.0)
        g.pose.pose.orientation.w = math.cos(yaw / 2.0)
        fut = self._nav_client.send_goal_async(g)

        def _on_resp(f):
            try:
                gh = f.result()
                if gh is not None and gh.accepted:
                    with lock:
                        if seq == self._nav_goal_seq and nav_allow_auto["on"]:
                            self._nav_goal_handle = gh
                        else:
                            gh.cancel_goal_async()
            except Exception:
                pass

        fut.add_done_callback(_on_resp)

    def cancel_nav2(self):
        with lock:
            nav_allow_auto["on"] = False
            self._nav_goal_seq += 1
            auto["vx"], auto["wz"], auto["t"] = 0.0, 0.0, 0.0
            gh = self._nav_goal_handle
            self._nav_goal_handle = None
        if gh is not None:
            try:
                gh.cancel_goal_async()
            except Exception:
                pass

    def _kill_map_proc(self):
        proc = map_ctl.get("proc")
        map_ctl["proc"] = None
        if proc is None:
            return
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGINT)
            proc.wait(timeout=4.0)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass

    def _start_slam_bg(self):
        os.makedirs(self.log_dir, exist_ok=True)
        with lock:
            v0 = mapview["ver"]
        log_f = open(os.path.join(self.log_dir, "slam.log"), "w")
        proc = subprocess.Popen(
            ["ros2", "launch", "numbat_nav", "slam.launch.py", "mock:=false", f"slam_params_file:={self.slam_params}"],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        map_ctl["proc"] = proc
        map_ctl["phase"] = "MAPPING"
        map_ctl["err"] = ""

        def _watchdog(expected_proc, ver0: int):
            time.sleep(10.0)
            with lock:
                if map_ctl["proc"] is not expected_proc or map_ctl["phase"] != "MAPPING" or map_ctl["busy"]:
                    return
                if mapview["ver"] > ver0:
                    return
            self.get_logger().warning("slam_toolbox did not publish /map within 10s; restarting slam.launch.py...")
            self._kill_map_proc()
            time.sleep(0.5)
            with lock:
                if map_ctl["phase"] != "MAPPING" or map_ctl["busy"]:
                    return
            self._start_slam_bg()

        threading.Thread(target=_watchdog, args=(proc, v0), daemon=True).start()

    def lock_map_async(self, resume_map: Path | None = None):
        def _worker():
            with lock:
                if map_ctl["busy"]:
                    return
                if map_ctl["phase"] != "MAPPING":
                    return
                if resume_map is None and (not mapview["quality"].get("ready") or mapview["pose"] is None):
                    map_ctl["err"] = "Incomplete arena map. Scan all sides before locking."
                    return
                map_ctl["busy"] = True
                map_ctl["phase"] = "LOCKING"
                map_ctl["err"] = ""
                cmd["vx"], cmd["wz"] = 0.0, 0.0
                item_approach["active"] = False
                saved_pose = mapview["pose"]
            try:
                if resume_map is None:
                    r = subprocess.run(
                        ["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", "/tmp/frozen_arena_map",
                         "--ros-args", "-p", "save_map_timeout:=6.0"],
                        capture_output=True, text=True, timeout=15,
                    )
                    if r.returncode != 0:
                        raise RuntimeError(f"map_saver_cli failed: {r.stderr.strip() or r.stdout.strip()}")
                    self._kill_map_proc()
                os.makedirs(self.log_dir, exist_ok=True)
                rx, ry, ryaw = saved_pose
                amcl_ok = False
                for launch_try in range(2):
                    log_f = open(os.path.join(self.log_dir, "loc.log"), "w")
                    proc = subprocess.Popen(
                        ["ros2", "launch", self.frozen_loc, f"map:={resume_map or '/tmp/frozen_arena_map.yaml'}"],
                        stdout=log_f,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    map_ctl["proc"] = proc
                    t_lock_start = time.monotonic()
                    time.sleep(3.0)
                    for _ in range(8):
                        with lock:
                            if mapview["amcl_t"] > t_lock_start and mapview["quality"].get("ready"):
                                amcl_ok = True
                                break
                            # Covariance entries are variances. This handoff is
                            # stationary and uses the same map and base frame.
                            init_pose["pending"] = {"x": rx, "y": ry, "yaw": ryaw,
                                                    "var_xy": 0.02**2, "var_yaw": math.radians(2)**2}
                        time.sleep(1.2)
                    if amcl_ok:
                        break
                    self.get_logger().warning(f"frozen_loc AMCL did not respond (attempt {launch_try + 1}); restarting...")
                    self._kill_map_proc()
                    time.sleep(0.5)
                if not amcl_ok:
                    raise RuntimeError("AMCL failed to activate after 2 attempts")
                with lock:
                    map_ctl["busy"] = False
                    map_ctl["phase"] = "LOCKED"
            except Exception as exc:
                with lock:
                    map_ctl["err"] = str(exc)
                    map_ctl["busy"] = False
                    map_ctl["phase"] = "MAPPING"
            finally:
                with lock:
                    map_ctl["busy"] = False

        threading.Thread(target=_worker, daemon=True).start()

    def reset_slam_async(self):
        def _worker():
            with lock:
                if map_ctl["busy"]:
                    return
                map_ctl["busy"] = True
                map_ctl["phase"] = "RESETTING"
                map_ctl["err"] = ""
                cmd["vx"], cmd["wz"] = 0.0, 0.0
                item_approach["active"] = False
                if scan_job["active"]:
                    scan_job["cancel"] = True
            self.cancel_nav2()
            try:
                self._kill_map_proc()
                with lock:
                    mapview["png"] = None
                    mapview["meta"] = None
                    mapview["grid"] = None
                    mapview["quality"] = {}
                    mapview["pose"] = None
                    mapview["pose_t"] = 0.0
                    mapview["scan_pts"] = []
                    mapview["plan_pts"] = []
                    mapview["ver"] += 1
                    mapview["trail"] = []
                    perception["objects"] = []
                    perception["apriltags"] = {}
                    self._box_stop = None
                    self._tag_cand.clear()
                self._start_slam_bg()
            except Exception as exc:
                with lock:
                    map_ctl["err"] = str(exc)
            finally:
                with lock:
                    map_ctl["busy"] = False

        threading.Thread(target=_worker, daemon=True).start()

    def _cancel_and_wait_job(self, timeout_s: float = 1.2) -> bool:
        with lock:
            if not scan_job["active"]:
                return True
            scan_job["cancel"] = True
            scan_job["vx"], scan_job["wz"] = 0.0, 0.0
        self.cancel_nav2()
        t_end = time.monotonic() + timeout_s
        while time.monotonic() < t_end:
            with lock:
                if not scan_job["active"]:
                    return True
            time.sleep(0.03)
        with lock:
            return not scan_job["active"]

    def start_scan_async(self, auto_lock: bool = True):
        def _worker():
            self._cancel_and_wait_job()
            need_reset = False
            with lock:
                if estop["on"] or map_ctl["busy"]:
                    return
                if map_ctl["phase"] != "MAPPING":
                    need_reset = True
            if need_reset:
                with lock:
                    scan_job["status"] = "Resetting map before 360° scan..."
                self.reset_slam_async()
                t_w = time.monotonic() + 12.0
                while time.monotonic() < t_w:
                    with lock:
                        if not map_ctl["busy"] and map_ctl["phase"] == "MAPPING" and mapview["grid"] is not None:
                            break
                    time.sleep(0.2)
            with lock:
                if map_ctl["phase"] != "MAPPING":
                    scan_job["status"] = "Map reset timed out — try 'New Fresh Map'"
                    return
                if scan_job["active"] or estop["on"] or map_ctl["busy"]:
                    return
                scan_job["active"] = True
                scan_job["cancel"] = False
                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                scan_job["status"] = "Starting 360° scan: locking initial view (0°)..."

            def _sleep_check(dur: float) -> bool:
                end = time.monotonic() + dur
                while time.monotonic() < end:
                    with lock:
                        if scan_job["cancel"] or estop["on"]:
                            return False
                    time.sleep(0.05)
                return True

            try:
                if not _sleep_check(2.2):
                    return
                target_step = math.radians(45.0)
                # Track signed cumulative yaw, including coast during pauses.
                # Never substitute commanded speed for a missing measurement.
                with lock:
                    y_prev = odom["imu_yaw"]
                turned = 0.0
                for step_i in range(1, 9):
                    deadline = time.monotonic() + 5.0
                    while True:
                        now = time.monotonic()
                        with lock:
                            if scan_job["cancel"] or estop["on"]:
                                return
                            y_now = odom["imu_yaw"]
                            if (y_now is None or y_prev is None or now - odom["imu_t"] > 0.35
                                    or now - self._last_scan_t > 0.55 or now >= deadline):
                                scan_job["status"] = "Scan stopped. Check IMU, LiDAR and turn progress."
                                return
                            turned += math.atan2(math.sin(y_now - y_prev), math.cos(y_now - y_prev))
                            y_prev = y_now
                            remaining = step_i * target_step - turned
                            if remaining < 0.015:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                                scan_job["status"] = f"Step {step_i}/8 ({math.degrees(turned):.0f}°): observing objects and tags"
                                break
                            if remaining > target_step + 0.12:
                                scan_job["status"] = "Scan stopped. Unexpected IMU rotation."
                                return
                            scan_job["status"] = f"Step {step_i}/8: rotating to {step_i * 45}°"
                            scan_job["vx"], scan_job["wz"] = 0.0, min(0.32, max(0.24, remaining))
                            motion["last_moving_t"] = now
                        time.sleep(0.035)
                    if not _sleep_check(2.2):
                        return

                with lock:
                    scan_job["status"] = "360° scan complete!"
                if auto_lock and map_ctl["phase"] == "MAPPING":
                    self.lock_map_async()
            finally:
                with lock:
                    scan_job["active"] = False
                    scan_job["use_auto"] = False
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                    if scan_job["cancel"]:
                        scan_job["status"] = "Scan cancelled"

        threading.Thread(target=_worker, daemon=True).start()

    def _drive_odom_distance(
        self,
        vx: float,
        dist_m: float,
        timeout_s: float,
        aborted_fn,
        status_text: str,
        check_front_lidar: bool = False,
        check_rear_wall: bool = False,
    ) -> float:
        if dist_m <= 0.005:
            return 0.0
        with lock:
            ox0, oy0 = odom["x"], odom["y"]
            p0 = mapview["pose"]
            if ox0 is not None and oy0 is not None:
                ref0 = (ox0, oy0)
                use_odom = True
            elif p0 is not None:
                ref0 = (p0[0], p0[1])
                use_odom = False
            else:
                ref0 = None
                use_odom = False
            scan_job["vx"], scan_job["wz"] = float(vx), 0.0
            scan_job["status"] = status_text

        t_end = time.monotonic() + max(0.2, timeout_s)
        moved = 0.0
        t_prev = time.monotonic()
        while time.monotonic() < t_end and not aborted_fn():
            time.sleep(0.04)
            now = time.monotonic()
            dt = now - t_prev
            t_prev = now
            with lock:
                if check_front_lidar and (odom["front_scan_m"] is None or odom["front_scan_m"] < 0.19):
                    break
                p = mapview["pose"]
                if check_rear_wall and p is not None and mapview["grid"] is not None and mapview["meta"] is not None:
                    rx_b = p[0] - 0.18 * math.cos(p[2])
                    ry_b = p[1] - 0.18 * math.sin(p[2])
                    gx, gy = _world_to_cell(rx_b, ry_b, mapview["meta"])
                    gh, gw = mapview["grid"].shape[:2]
                    if not (0 <= gx < gw and 0 <= gy < gh and 0 <= mapview["grid"][gy, gx] < 50):
                        break
                if use_odom and odom["x"] is not None and odom["y"] is not None and ref0 is not None:
                    moved = math.hypot(odom["x"] - ref0[0], odom["y"] - ref0[1])
                elif (not use_odom) and p is not None and ref0 is not None:
                    moved = math.hypot(p[0] - ref0[0], p[1] - ref0[1])
                else:
                    moved += abs(vx) * dt
                if moved >= dist_m - 0.005:
                    break
        with lock:
            scan_job["vx"], scan_job["wz"] = 0.0, 0.0
        return moved

    def _cell_is_wall(self, wx: float, wy: float, grid: np.ndarray | None, meta: dict | None, rad_m: float = 0.20) -> bool:
        if grid is None or meta is None:
            return False
        h, w = grid.shape[:2]
        res = float(meta["res"])
        gx0, gy0 = _world_to_cell(wx, wy, meta)
        rc = max(1, int(math.ceil(rad_m / res)))
        for dy in range(-rc, rc + 1):
            for dx in range(-rc, rc + 1):
                if dx * dx + dy * dy > rc * rc:
                    continue
                gx, gy = gx0 + dx, gy0 + dy
                if gx < 0 or gx >= w or gy < 0 or gy >= h or grid[gy, gx] >= 50:
                    return True
        return False

    def _depart_clearance(self, avoid_items: list[tuple[float, float]], aborted_fn) -> None:
        with lock:
            p = mapview["pose"]
            fs = odom["front_scan_m"]
            grid = mapview["grid"]
            meta = mapview["meta"]
        if p is None:
            return
        rx, ry, ryaw = p
        front_threat = (fs is not None and fs < 0.30)
        rear_threat = self._cell_is_wall(rx - 0.22 * math.cos(ryaw), ry - 0.22 * math.sin(ryaw), grid, meta, rad_m=0.14)
        for ox, oy in avoid_items:
            d = math.hypot(ox - rx, oy - ry)
            if d < 0.32:
                rel = abs(math.atan2(math.sin(math.atan2(oy - ry, ox - rx) - ryaw), math.cos(math.atan2(oy - ry, ox - rx) - ryaw)))
                if rel < 1.3:
                    front_threat = True
                elif rel > 1.8:
                    rear_threat = True
        if front_threat:
            bx = rx - 0.16 * math.cos(ryaw)
            by = ry - 0.16 * math.sin(ryaw)
            rear_clear = (not self._cell_is_wall(bx, by, grid, meta, rad_m=0.20)) and all(
                math.hypot(bx - ox, by - oy) > 0.23 for ox, oy in avoid_items
            )
            if rear_clear:
                self._drive_odom_distance(-0.12, 0.16, 2.2, aborted_fn, "Backing up slightly for safe turn clearance...", check_rear_wall=True)
                time.sleep(0.25)
                return
        if rear_threat:
            fx_p = rx + 0.16 * math.cos(ryaw)
            fy_p = ry + 0.16 * math.sin(ryaw)
            front_clear = (fs is None or fs > 0.34) and (not self._cell_is_wall(fx_p, fy_p, grid, meta, rad_m=0.20)) and all(
                math.hypot(fx_p - ox, fy_p - oy) > 0.23 for ox, oy in avoid_items
            )
            if front_clear:
                self._drive_odom_distance(0.12, 0.16, 2.2, aborted_fn, "Pulling forward slightly for safe turn clearance...", check_front_lidar=True)
                time.sleep(0.25)

    def _live_blocking_item(self, target_xy: tuple[float, float] | None, target_depth_m: float | None) -> tuple[float, float, str] | None:
        now = time.monotonic()
        with lock:
            if not avoid_cfg["on"]:
                return None
            dets = list(perception["live_yolo"])
            tag_pts = [(t["x"], t["y"]) for t in perception["apriltags"].values()]
            grid = mapview["grid"]
            meta = mapview["meta"]
        for o in dets:
            if (now - o["t"]) > 0.6 or o.get("score", 0.0) < 0.65:
                continue
            dm = o.get("depth_m")
            x_opt = o.get("x_opt")
            mx, my = o.get("mx"), o.get("my")
            if dm is None or x_opt is None or mx is None or my is None:
                continue
            if not (0.28 <= dm <= 0.65) or abs(x_opt) > 0.18:
                continue
            if target_xy is not None and math.hypot(mx - target_xy[0], my - target_xy[1]) < 0.25:
                continue
            if any(math.hypot(mx - tx, my - ty) < 0.26 for tx, ty in tag_pts):
                continue
            if self._cell_is_wall(mx, my, grid, meta, rad_m=0.18):
                continue
            if target_depth_m is not None and dm >= target_depth_m - 0.08:
                continue
            return (mx, my, o["class"])
        return None

    def _follow_avoidance_path(
        self,
        goal_xy: tuple[float, float],
        avoid_items: list[tuple[float, float]],
        target_item_xy: tuple[float, float] | None,
        aborted_fn,
        label: str,
        *,
        map_goal: bool = False,
    ) -> bool:
        for attempt in range(3):
            if aborted_fn():
                return False
            with lock:
                p = mapview["pose"]
                grid = mapview["grid"]
                meta = mapview["meta"]
                start_odom = odom["pose"]
            if p is None or grid is None or meta is None:
                return False
            pts = _plan_avoidance_path((p[0], p[1]), goal_xy, avoid_items, grid, meta)
            if not pts:
                self.get_logger().warning(f"Avoidance A* returned no path from {p[:2]} to {goal_xy} (avoid={len(avoid_items)})")
                with lock:
                    scan_job["status"] = f"No clear path to {label} around obstacles"
                return False
            with lock:
                mapview["plan_pts"] = [[round(x, 3), round(y, 3)] for x, y in pts]

            # A direct leg is at most 90 cm. AMCL can shift map->odom as
            # walls enter view. Such corrections are not chassis motion.
            direct = map_goal and len(pts) == 1
            if direct and start_odom is None:
                return False
            replan_needed = False
            for wi, (wx, wy) in enumerate(pts):
                tol = 0.012 if direct else (0.045 if wi == len(pts) - 1 else 0.055)
                best_d = 99.0
                best_t = time.monotonic()
                t_wp_end = time.monotonic() + 18.0
                while time.monotonic() < t_wp_end and not aborted_fn():
                    time.sleep(0.05)
                    with lock:
                        cp = mapview["pose"]
                        fs = odom["front_scan_m"]
                        current_odom = odom["pose"]
                    if cp is None or (direct and current_odom is None):
                        return False
                    if direct:
                        local = anchored_pose(p, start_odom, current_odom)
                        if (math.dist(local[:2], cp[:2]) > 0.08
                                or abs(math.remainder(local[2] - cp[2], 2 * math.pi)) > 0.20):
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                                scan_job["status"] = "Stopped: map and odometry disagree"
                            return False
                        cp = local
                    d = math.hypot(wx - cp[0], wy - cp[1])
                    if d <= tol:
                        break
                    if d < best_d - 0.03:
                        best_d = d
                        best_t = time.monotonic()
                    elif (time.monotonic() - best_t) > 5.0:
                        replan_needed = True
                        break

                    tyaw = math.atan2(wy - cp[1], wx - cp[0])
                    yaw_err = math.atan2(math.sin(tyaw - cp[2]), math.cos(tyaw - cp[2]))
                    if abs(yaw_err) > 0.42:
                        vx = 0.0
                        wz = max(0.32, min(0.45, 0.9 * abs(yaw_err))) * (1.0 if yaw_err >= 0 else -1.0)
                    else:
                        vx = max(0.06, min(0.18, 0.9 * d) * math.cos(yaw_err))
                        wz = 0.0 if abs(yaw_err) <= 0.05 else max(-0.40, min(0.40, 1.2 * yaw_err))

                    if vx > 0.0 and (fs is None or fs < 0.20):
                        with lock:
                            scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                            scan_job["status"] = "Forward scan blocked or unavailable"
                        return False

                    blk = self._live_blocking_item(target_item_xy, None)
                    if blk is not None and all(math.hypot(blk[0] - ox, blk[1] - oy) > 0.20 for ox, oy in avoid_items):
                        avoid_items.append((blk[0], blk[1]))
                        with lock:
                            scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                        replan_needed = True
                        break
                    with lock:
                        scan_job["vx"], scan_job["wz"] = vx, wz
                        scan_job["status"] = f"Routing around items to {label} ({wi + 1}/{len(pts)}, {d:.2f}m)..."
                else:
                    replan_needed = True
                if replan_needed or aborted_fn():
                    break
            with lock:
                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
            if replan_needed and direct and (time.monotonic() >= t_wp_end or time.monotonic() - best_t > 5.0):
                return False
            if not replan_needed:
                with lock:
                    mapview["plan_pts"] = []
                return not aborted_fn()
        with lock:
            mapview["plan_pts"] = []
        return False

    def start_goto_xy_async(self, tx: float, ty: float, tyaw: float):
        def _worker():
            self._cancel_and_wait_job()
            with lock:
                if estop["on"]:
                    scan_job["status"] = "Blocked: E-STOP is ON — click Clear Stop first"
                    return
                if scan_job["active"] or map_ctl["busy"]:
                    self.get_logger().warning(f"goto_xy({tx:.2f},{ty:.2f}) skipped: active={scan_job['active']} busy={map_ctl['busy']}")
                    return
                if map_ctl["phase"] != "LOCKED" or not mapview["quality"].get("ready"):
                    scan_job["status"] = "Scan and lock a complete arena map first"
                    return
                scan_job["active"] = True
                scan_job["cancel"] = False
                scan_job["use_auto"] = False
                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                avoid_items = [(o["x"], o["y"]) for o in perception["objects"] if o["state"] == "confirmed"] if avoid_cfg["on"] else []

            def _aborted() -> bool:
                with lock:
                    return bool(scan_job["cancel"] or estop["on"])

            try:
                with lock:
                    grid, meta = mapview["grid"], mapview["meta"]
                blocked, _, _ = _build_costmap(grid, meta, avoid_items)
                if not _segment_clear((tx, ty), (tx, ty), blocked, meta):
                    with lock:
                        scan_job["status"] = "Goal outside known clear floor"
                    return
                self._depart_clearance(avoid_items, _aborted)
                ok = self._follow_avoidance_path((tx, ty), avoid_items, None, _aborted, "goal", map_goal=True)
                if ok and not _aborted():
                    ok = False
                    t_turn_end = time.monotonic() + 12.0
                    while time.monotonic() < t_turn_end and not _aborted():
                        with lock:
                            p = mapview["pose"]
                            if p is None:
                                break
                            ye = math.atan2(math.sin(tyaw - p[2]), math.cos(tyaw - p[2]))
                            if abs(ye) < 0.10:
                                ok = math.hypot(tx - p[0], ty - p[1]) <= 0.065
                                break
                            scan_job["vx"] = 0.0
                            scan_job["wz"] = 0.32 if ye >= 0 else -0.32
                        time.sleep(0.05)
                with lock:
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                    mapview["plan_pts"] = []
                    if estop["on"]:
                        scan_job["status"] = "Stopped by E-STOP"
                    elif scan_job["cancel"]:
                        scan_job["status"] = "Cancelled"
                    elif ok:
                        scan_job["status"] = "Arrived at map goal!"
                    elif scan_job["status"] != "Stopped: map and odometry disagree":
                        scan_job["status"] = "Goal not reached. Check path and localization"
            finally:
                self.cancel_nav2()
                with lock:
                    scan_job["active"] = False
                    scan_job["use_auto"] = False
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                    mapview["plan_pts"] = []

        threading.Thread(target=_worker, daemon=True).start()

    def start_dock_tag_async(self, tid: int):
        def _worker():
            name = TAG_NAMES.get(tid, f"tag_{tid}")
            self._cancel_and_wait_job()
            with lock:
                if estop["on"]:
                    scan_job["status"] = "Blocked: E-STOP is ON — click Clear Stop first"
                    return
                if scan_job["active"] or map_ctl["busy"]:
                    self.get_logger().warning(f"dock_tag({tid}) skipped: active={scan_job['active']} busy={map_ctl['busy']}")
                    return
                # Once the marker drops below the camera, routing back to
                # staging would pull away from a box on a second click.
                if tid and self._box_stop is not None and odom["pose"] is not None:
                    stopped_id, stopped_pose, gap = self._box_stop
                    if (tid == stopped_id and math.dist(odom["pose"][:2], stopped_pose[:2]) < 0.015
                            and abs(math.remainder(odom["pose"][2] - stopped_pose[2], 2 * math.pi)) < 0.06):
                        scan_job["status"] = f"Holding at {name} (last estimated gap {gap*100:.1f} cm)"
                        return
                tag_mem = dict(perception["apriltags"][tid]) if tid in perception["apriltags"] else None
                live = perception["live_tags"].get(tid)
                live_fresh = bool(live and (time.monotonic() - live["t"]) < 1.5 and live["dist_m"] < 2.2)
                if tag_mem is None and not live_fresh:
                    scan_job["status"] = f"Cannot dock to {name}: not seen yet"
                    return
                if map_ctl["phase"] != "LOCKED" or not mapview["quality"].get("ready"):
                    scan_job["status"] = "Scan and lock a complete arena map first"
                    return
                scan_job["active"] = True
                scan_job["cancel"] = False
                scan_job["use_auto"] = False
                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                avoid_items = [(o["x"], o["y"]) for o in perception["objects"] if o["state"] == "confirmed"] if avoid_cfg["on"] else []

            def _aborted() -> bool:
                with lock:
                    return bool(scan_job["cancel"] or estop["on"])

            def _route_to_staging() -> bool:
                with lock:
                    p = mapview["pose"]
                    grid = mapview["grid"]
                    meta = mapview["meta"]
                if tag_mem is None or p is None or grid is None or meta is None:
                    return False
                # Small oblique tags give noisy normals. Prefer an observed
                # straight wall only when the station lies close to that wall.
                normal = _wall_outward_yaw(tag_mem["x"], tag_mem["y"], p[:2], grid, meta)
                if normal is not None:
                    tag_mem.update(nx=math.cos(normal), ny=math.sin(normal))
                stage = _pick_tag_staging(tag_mem, avoid_items, grid, meta, is_home=(tid == 0))
                if stage is None:
                    with lock:
                        scan_job["status"] = f"No clear approach to {name}"
                    return False
                if not self._follow_avoidance_path(stage, avoid_items, None, _aborted, name):
                    return False

                if _aborted():
                    return False
                mx, my = float(tag_mem["x"]), float(tag_mem["y"])
                t_aim_end = time.monotonic() + 7.0
                while time.monotonic() < t_aim_end and not _aborted():
                    with lock:
                        lv = perception["live_tags"].get(tid)
                        p = mapview["pose"]
                        if p is None:
                            break
                        target_yaw = math.atan2(my - p[1], mx - p[0])
                        yaw_err = math.atan2(math.sin(target_yaw - p[2]), math.cos(target_yaw - p[2]))
                        if lv and (time.monotonic() - lv["t"]) < 0.7 and abs(yaw_err) < 0.16:
                            break
                        if abs(yaw_err) < 0.10:
                            break
                        scan_job["vx"] = 0.0
                        scan_job["wz"] = 0.34 if yaw_err >= 0 else -0.34
                        scan_job["status"] = f"Aiming toward {name} ({math.degrees(yaw_err):+.0f}°)..."
                    time.sleep(0.05)
                with lock:
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                time.sleep(0.35)
                return not _aborted()

            try:
                # Check if already directly in front of tag (live camera first, then tag_mem corridor)
                with lock:
                    lv = perception["live_tags"].get(tid)
                    p = mapview["pose"]
                    grid = mapview["grid"]
                    meta = mapview["meta"]
                need_staging = True
                if lv and p is not None and (time.monotonic() - lv["t"]) < 0.35:
                    z_lv = float(lv["z_opt"])
                    bearing_lv = math.atan2(-float(lv["x_opt"]), max(z_lv, 1e-3))
                    angle = p[2] + bearing_lv
                    travel = max(0.0, math.hypot(z_lv, lv["x_opt"]) - BOX_FORWARD_M)
                    end = p[0] + travel * math.cos(angle), p[1] + travel * math.sin(angle)
                    if (
                        tid != 0 and z_lv < 2.2
                        and _straight_corridor_clear(p[:2], end, avoid_items, grid, meta)
                        and abs(bearing_lv) < math.radians(35.0)
                        and self._live_blocking_item(None, z_lv) is None
                    ):
                        need_staging = False
                if tid and need_staging and tag_mem is not None and p is not None and (
                        math.hypot(tag_mem["x"] - p[0], tag_mem["y"] - p[1]) < 0.43):
                    with lock:
                        scan_job["status"] = f"Holding near {name}: no clear visual approach"
                    return
                if need_staging and tag_mem is not None and p is not None:
                    mx, my = float(tag_mem["x"]), float(tag_mem["y"])
                    nx = float(tag_mem.get("nx", tag_mem["dock_x"] - mx))
                    ny = float(tag_mem.get("ny", tag_mem["dock_y"] - my))
                    nn = math.hypot(nx, ny)
                    nx, ny = (nx / nn, ny / nn) if nn > 1e-6 else (-1.0, 0.0)
                    vx_r, vy_r = p[0] - mx, p[1] - my
                    d_r = math.hypot(vx_r, vy_r)
                    cos_align = (vx_r * nx + vy_r * ny) / max(d_r, 1e-6)
                    corridor_ok = _straight_corridor_clear((p[0], p[1]), (mx + 0.25 * nx, my + 0.25 * ny), avoid_items, grid, meta)
                    if lv and (time.monotonic() - lv["t"]) < 0.7 and d_r < 1.30 and cos_align > math.cos(math.radians(35.0)) and corridor_ok:
                        need_staging = False

                if need_staging:
                    self._depart_clearance(avoid_items, _aborted)
                    if _aborted():
                        return
                    if not _route_to_staging():
                        return

                # Phase C: Live camera visual docking to tag (with reactive floor-item shield)
                # Low tags leave the image before the bumper reaches the box.
                # Track distinct aligned frames in the odometry frame.
                z_target = 0.44 if tid == 0 else BOX_FORWARD_M
                aligned = deque(maxlen=5)
                gap = None
                t_end = time.monotonic() + 25.0
                last_seen_t = time.monotonic()
                last_x_opt = 0.0
                last_z_opt = 9.9
                last_tag_odom = None
                close_hits = 0
                docked_ok = False
                detours_left = 2
                backed_up_once = False
                while time.monotonic() < t_end and not _aborted():
                    time.sleep(0.05)
                    now = time.monotonic()
                    with lock:
                        lv = perception["live_tags"].get(tid)
                        fs = odom["front_scan_m"]
                    if lv and (now - lv["t"]) < 0.35:
                        last_seen_t = now
                        x_opt, z_opt = lv["x_opt"], lv["z_opt"]
                        last_x_opt = x_opt
                        last_z_opt = z_opt
                        last_tag_odom = lv["odom_xy"]
                        if tid:
                            z_opt = lv["forward_m"]
                            last_z_opt = z_opt
                            if abs(x_opt) > 0.05 or last_tag_odom is None or z_opt > 0.45:
                                aligned.clear()
                            elif not aligned or lv["t"] > aligned[-1][0]:
                                aligned.append((lv["t"], z_opt, last_tag_odom))
                        blk = self._live_blocking_item(None, z_opt)
                        if blk is not None and detours_left == 0:
                            with lock:
                                scan_job["status"] = "Approach remains blocked"
                            return
                        if blk is not None:
                            aligned.clear()
                            detours_left -= 1
                            if all(math.hypot(blk[0] - ox, blk[1] - oy) > 0.20 for ox, oy in avoid_items):
                                avoid_items.append((blk[0], blk[1]))
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                            if not _route_to_staging():
                                return
                            last_seen_t = time.monotonic()
                            continue

                        if tid and (fs is None or fs <= 0.20):
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                                scan_job["status"] = "Forward scan blocked or unavailable"
                            return
                        if z_opt <= z_target or (not tid and fs is not None and fs <= 0.20 and z_opt < 0.30):
                            close_hits += 1
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                            if close_hits >= 2:
                                if tid:
                                    gap = z_opt - CAMERA_TO_BUMPER_M
                                docked_ok = True
                                break
                            continue
                        close_hits = 0
                        bearing = math.atan2(-x_opt, z_opt)
                        vx = 0.0 if abs(bearing) > 0.26 else min(0.15, max(0.06, 0.7 * (z_opt - z_target)))
                        if tid and z_opt < 0.40:
                            vx = min(vx, 0.065)
                        if abs(bearing) <= 0.04:
                            wz = 0.0
                        else:
                            wz = max(-0.40, min(0.40, 1.3 * bearing))
                            if vx == 0.0 and abs(wz) < 0.32:
                                wz = 0.32 if wz >= 0 else -0.32
                        with lock:
                            scan_job["vx"], scan_job["wz"] = vx, wz
                            scan_job["status"] = f"Visual docking {name} ({z_opt:.2f}m, {math.degrees(bearing):+.0f}°)"
                    else:
                        with lock:
                            p_cur = mapview["pose"]
                        d_tag = None
                        yaw_err_tag = None
                        signed_yaw_err = 0.0
                        if tag_mem is not None and p_cur is not None:
                            d_tag = math.hypot(tag_mem["x"] - p_cur[0], tag_mem["y"] - p_cur[1])
                            ty_t = math.atan2(tag_mem["y"] - p_cur[1], tag_mem["x"] - p_cur[0])
                            signed_yaw_err = math.atan2(math.sin(ty_t - p_cur[2]), math.cos(ty_t - p_cur[2]))
                            yaw_err_tag = abs(signed_yaw_err)

                        if tid != 0 and (last_z_opt < 0.44 or (d_tag is not None and d_tag < 0.42 and yaw_err_tag is not None and yaw_err_tag < 0.28)):
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                            # Let the chassis settle before subtracting travel
                            # since capture. Stop on sparse or inconsistent data.
                            time.sleep(0.30)
                            with lock:
                                cur = odom["pose"]
                            if _aborted():
                                return
                            if (cur is None or len(aligned) < 3 or now - aligned[-1][0] > 0.70
                                    or aligned[-1][0] - aligned[0][0] > 1.0):
                                with lock:
                                    scan_job["status"] = f"{name} lost without aligned range"
                                return
                            ranges = [z - math.dist(pos, cur[:2]) for _, z, pos in aligned]
                            forward = float(np.median(ranges))
                            rem = max(0.0, forward - BOX_FORWARD_M)
                            if max(ranges) - min(ranges) > 0.035 or rem > 0.22:
                                with lock:
                                    scan_job["status"] = f"{name} lost before reliable final approach"
                                return
                            if rem > 0.005:
                                self._drive_odom_distance(0.055, rem, rem / 0.055 + 1.2, _aborted,
                                                          f"Final creep to {name} ({rem*100:.1f} cm)...",
                                                          check_front_lidar=True)
                            time.sleep(0.30)
                            with lock:
                                gap = forward - CAMERA_TO_BUMPER_M - math.dist(cur[:2], odom["pose"][:2])
                            docked_ok = True
                            break
                        if tid == 0 and last_z_opt > 5.0 and d_tag is not None and d_tag < 0.48 and not backed_up_once:
                            backed_up_once = True
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                            self._drive_odom_distance(-0.12, 0.15, 2.0, _aborted, f"Backing up slightly to frame {name} tag...", check_rear_wall=True)
                            last_seen_t = time.monotonic()
                            continue
                        if (now - last_seen_t) > (3.5 if last_z_opt > 5.0 else 2.5):
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                                scan_job["status"] = f"{name} tag lost — stopped safely"
                            return
                        if last_z_opt > 5.0:
                            elapsed_search = now - last_seen_t
                            first_dir = 1.0 if signed_yaw_err >= 0 else -1.0
                            rec_wz = (0.30 * first_dir) if elapsed_search < 1.3 else (-0.30 * first_dir)
                        elif abs(last_x_opt) > 0.04:
                            elapsed_lost = now - last_seen_t
                            d0 = -0.26 if last_x_opt > 0 else 0.26
                            rec_wz = d0 if elapsed_lost < 0.8 else -d0
                        else:
                            rec_wz = 0.0
                        with lock:
                            scan_job["vx"], scan_job["wz"] = 0.0, rec_wz
                            scan_job["status"] = f"Recovering sight of {name} tag..."
                if not docked_ok and not _aborted():
                    with lock:
                        scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                        scan_job["status"] = f"Timed out docking to {name}"
                    return

                # Phase D (Home ID 0 only): 180° IMU-yaw spin + odom-measured reverse park
                if tid == 0 and not _aborted():
                    with lock:
                        scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                        scan_job["status"] = "Spinning 180° to park back-in at HOME..."
                    time.sleep(0.25)
                    with lock:
                        lv_h = perception["live_tags"].get(0)
                        home_z = lv_h["z_opt"] if (lv_h and (time.monotonic() - lv_h["t"]) < 0.8) else last_z_opt
                    turned = 0.0
                    t_prev = time.monotonic()
                    t_spin_end = t_prev + 10.0
                    with lock:
                        scan_job["vx"], scan_job["wz"] = 0.0, 0.36
                        y_prev = odom["imu_yaw"]
                    while turned < math.radians(177.0) and time.monotonic() < t_spin_end and not _aborted():
                        time.sleep(0.04)
                        now = time.monotonic()
                        dt = now - t_prev
                        t_prev = now
                        with lock:
                            y_now = odom["imu_yaw"]
                            if y_now is not None and y_prev is not None and (now - odom["imu_t"]) < 0.5:
                                dy = math.atan2(math.sin(y_now - y_prev), math.cos(y_now - y_prev))
                                turned += abs(dy)
                                y_prev = y_now
                            else:
                                y_prev = y_now
                                wz_meas = abs(odom["imu_wz"]) if (now - odom["imu_t"]) < 0.5 else 0.36
                                if wz_meas < 0.05:
                                    wz_meas = 0.36
                                turned += wz_meas * dt
                    with lock:
                        scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                    if _aborted() or turned < math.radians(177.0):
                        with lock:
                            scan_job["status"] = "Home turn interrupted"
                        return
                    if tag_mem is not None:
                        with lock:
                            p_h = mapview["pose"]
                            g_h = mapview["grid"]
                            m_h = mapview["meta"]
                        if p_h is not None and math.hypot(float(tag_mem["x"]) - p_h[0], float(tag_mem["y"]) - p_h[1]) < 0.85:
                            out_yaw = _wall_outward_yaw(float(tag_mem["x"]), float(tag_mem["y"]), (p_h[0], p_h[1]), g_h, m_h)
                            if out_yaw is None and "nx" in tag_mem and "ny" in tag_mem:
                                out_yaw = math.atan2(float(tag_mem["ny"]), float(tag_mem["nx"]))
                            if out_yaw is not None:
                                t_trim_end = time.monotonic() + 3.0
                                while time.monotonic() < t_trim_end and not _aborted():
                                    with lock:
                                        p_h = mapview["pose"]
                                        if p_h is None:
                                            break
                                        ye = math.atan2(math.sin(out_yaw - p_h[2]), math.cos(out_yaw - p_h[2]))
                                        if abs(ye) < 0.08 or abs(ye) > 0.65:
                                            break
                                        scan_job["vx"] = 0.0
                                        scan_job["wz"] = 0.32 if ye >= 0 else -0.32
                                    time.sleep(0.04)
                                with lock:
                                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                                if _aborted():
                                    return
                    time.sleep(0.35)
                    rev_dist = max(0.06, min(0.30, (home_z - 0.065) - 0.11)) if home_z < 2.0 else 0.16
                    actual = self._drive_odom_distance(-0.12, rev_dist, rev_dist / 0.12 + 1.2, _aborted, "Reversing gently into HOME spot...", check_rear_wall=True)
                    if actual + 0.02 < rev_dist:
                        with lock:
                            scan_job["status"] = "Home reverse interrupted"
                        return

                with lock:
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                    mapview["plan_pts"] = []
                    if estop["on"]:
                        scan_job["status"] = "Stopped by E-STOP"
                    elif scan_job["cancel"]:
                        scan_job["status"] = "Cancelled"
                    elif tid and gap is not None:
                        self._box_stop = (tid, odom["pose"], gap)
                        result = "Arrived at" if 0.05 <= gap <= 0.10 else "Stopped outside target gap at"
                        scan_job["status"] = f"{result} {name} (estimated bumper gap {gap*100:.1f} cm)"
                    else:
                        scan_job["status"] = f"Arrived at {name}!"
            finally:
                self.cancel_nav2()
                with lock:
                    scan_job["active"] = False
                    scan_job["use_auto"] = False
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                    mapview["plan_pts"] = []

        threading.Thread(target=_worker, daemon=True).start()

    def start_dock_item_async(self, cls_name: str, ix: float, iy: float, gap_m: float):
        def _worker():
            self._cancel_and_wait_job()
            with lock:
                if estop["on"]:
                    scan_job["status"] = "Blocked: E-STOP is ON — click Clear Stop first"
                    return
                if scan_job["active"] or map_ctl["busy"]:
                    self.get_logger().warning(f"dock_item({cls_name}) skipped: active={scan_job['active']} busy={map_ctl['busy']}")
                    return
                if map_ctl["phase"] != "LOCKED" or not mapview["quality"].get("ready"):
                    scan_job["status"] = "Scan and lock a complete arena map first"
                    return
                scan_job["active"] = True
                scan_job["cancel"] = False
                scan_job["use_auto"] = False
                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                avoid_all_items = [(o["x"], o["y"]) for o in perception["objects"] if o["state"] == "confirmed"] if avoid_cfg["on"] else []
                avoid_items = [
                    (o["x"], o["y"])
                    for o in perception["objects"]
                    if o["state"] == "confirmed" and math.hypot(o["x"] - ix, o["y"] - iy) > 0.24
                ] if avoid_cfg["on"] else []

            def _aborted() -> bool:
                with lock:
                    return bool(scan_job["cancel"] or estop["on"])

            def _match_target(live_yolo: list[dict], pose, now_t: float):
                cands = []
                fallback_cands = []
                for o in live_yolo:
                    if (now_t - o["t"]) >= 0.40:
                        continue
                    same_cls = (o["class"] == cls_name)
                    mx, my = o.get("mx"), o.get("my")
                    if mx is not None and my is not None:
                        d_map = math.hypot(mx - ix, my - iy)
                        if same_cls and d_map < 0.45:
                            cands.append((d_map, o))
                        elif (not same_cls) and d_map < 0.18:
                            fallback_cands.append((d_map, o))
                    elif pose is not None and same_cls:
                        d_rob = math.hypot(ix - pose[0], iy - pose[1])
                        ang_to = math.atan2(iy - pose[1], ix - pose[0])
                        ye = abs(math.atan2(math.sin(ang_to - pose[2]), math.cos(ang_to - pose[2])))
                        if d_rob < 0.72 and ye < 0.50:
                            cands.append((abs(o["u"] - 320.0) / 320.0, o))
                use = cands if cands else fallback_cands
                if not use:
                    return None
                use.sort(key=lambda pair: pair[0])
                return use[0][1]

            def _route_to_staging() -> bool:
                with lock:
                    p = mapview["pose"]
                    grid = mapview["grid"]
                    meta = mapview["meta"]
                if p is None or grid is None or meta is None:
                    return False
                stage = _pick_item_staging(ix, iy, (p[0], p[1]), avoid_items, grid, meta)
                if stage is None:
                    with lock:
                        scan_job["status"] = f"No clear approach to {cls_name}"
                    return False
                if not self._follow_avoidance_path(stage, list(avoid_all_items), (ix, iy), _aborted, cls_name):
                    return False

                if _aborted():
                    return False
                t_aim_end = time.monotonic() + 7.0
                while time.monotonic() < t_aim_end and not _aborted():
                    with lock:
                        p = mapview["pose"]
                        if p is None:
                            break
                        target_yaw = math.atan2(iy - p[1], ix - p[0])
                        yaw_err = math.atan2(math.sin(target_yaw - p[2]), math.cos(target_yaw - p[2]))
                        if abs(yaw_err) < 0.10:
                            break
                        scan_job["vx"] = 0.0
                        scan_job["wz"] = 0.34 if yaw_err >= 0 else -0.34
                        scan_job["status"] = f"Aiming toward {cls_name} ({math.degrees(yaw_err):+.0f}°)..."
                    time.sleep(0.05)
                with lock:
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                time.sleep(0.35)
                return not _aborted()

            try:
                with lock:
                    p = mapview["pose"]
                    grid = mapview["grid"]
                    meta = mapview["meta"]
                    live_match = _match_target(perception["live_yolo"], p, time.monotonic())
                need_staging = True
                if live_match is not None:
                    dm_lv = live_match.get("depth_m")
                    if (
                        abs(live_match["u"] - 320.0) < 210.0
                        and p is not None and _straight_corridor_clear(p[:2], (ix, iy), avoid_items, grid, meta)
                        and dm_lv is not None and dm_lv < 1.60
                        and self._live_blocking_item((ix, iy), dm_lv) is None
                    ):
                        need_staging = False
                if need_staging and p is not None and live_match is not None:
                    d_r = math.hypot(ix - p[0], iy - p[1])
                    if d_r < 1.20 and _straight_corridor_clear((p[0], p[1]), (ix, iy), avoid_items, grid, meta):
                        need_staging = False
                if need_staging:
                    self._depart_clearance(avoid_all_items, _aborted)
                    if _aborted():
                        return
                    if not _route_to_staging():
                        return

                # Phase C: Visual approach + reactive floor-item shield + exact odom-tracked 5-10cm creep
                t_end = time.monotonic() + 24.0
                last_seen_t = time.monotonic()
                last_valid_dm: float | None = None
                last_dm_oxy: tuple[float, float] | None = None
                last_y2: float = 0.0
                reached_close = False
                detours_left = 2
                while time.monotonic() < t_end and not _aborted():
                    time.sleep(0.05)
                    now = time.monotonic()
                    with lock:
                        p = mapview["pose"]
                        ox_c, oy_c = odom["x"], odom["y"]
                        best = _match_target(perception["live_yolo"], p, now)
                    if best is not None:
                        last_seen_t = now
                        dm = best["depth_m"]
                        last_y2 = float(best["y2"])
                        if dm is not None and 0.18 <= dm <= 2.5:
                            last_valid_dm = best["forward_m"]
                            last_dm_oxy = best["odom_xy"]
                        blk = self._live_blocking_item((ix, iy), dm)
                        if blk is not None and detours_left == 0:
                            with lock:
                                scan_job["status"] = "Approach remains blocked"
                            return
                        if blk is not None:
                            detours_left -= 1
                            if all(math.hypot(blk[0] - ox, blk[1] - oy) > 0.20 for ox, oy in avoid_items):
                                avoid_items.append((blk[0], blk[1]))
                                avoid_all_items.append((blk[0], blk[1]))
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                            if not _route_to_staging():
                                return
                            last_valid_dm = last_dm_oxy = None
                            last_y2 = 0.0
                            last_seen_t = time.monotonic()
                            continue

                        if (dm is not None and dm <= 0.44) or (dm is None and best["y2"] >= 445.0):
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                            reached_close = True
                            break
                        err_u = (320.0 - best["u"]) / 320.0
                        vx = 0.0 if abs(best["u"] - 320.0) > 105.0 else 0.14
                        if abs(best["u"] - 320.0) <= 18.0:
                            wz = 0.0
                        else:
                            wz = max(-0.38, min(0.38, 0.85 * err_u))
                            if vx == 0.0 and abs(wz) < 0.32:
                                wz = 0.32 if wz >= 0 else -0.32
                        with lock:
                            scan_job["vx"], scan_job["wz"] = vx, wz
                            d_str = f"{dm:.2f}m" if dm is not None else f"y2={best['y2']:.0f}"
                            scan_job["status"] = f"Visual approach {cls_name} ({d_str})..."
                    else:
                        # If item already slid close to the bottom edge of camera FOV, proceed to exact creep!
                        if (last_valid_dm is not None and last_valid_dm <= 0.62) or last_y2 >= 390.0:
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                            reached_close = True
                            break
                        if (now - last_seen_t) > 2.5:
                            with lock:
                                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                                scan_job["status"] = f"{cls_name} lost — stopped safely"
                            return
                        rec_wz = 0.0
                        if p is not None:
                            ty = math.atan2(iy - p[1], ix - p[0])
                            ye = math.atan2(math.sin(ty - p[2]), math.cos(ty - p[2]))
                            if abs(ye) > 0.08:
                                rec_wz = 0.32 if ye >= 0 else -0.32
                        with lock:
                            scan_job["vx"], scan_job["wz"] = 0.0, rec_wz
                            scan_job["status"] = f"Re-acquiring {cls_name}..."

                if not _aborted() and reached_close:
                    time.sleep(0.22)
                    with lock:
                        p = mapview["pose"]
                        ox_c, oy_c = odom["x"], odom["y"]
                        settled_best = _match_target(perception["live_yolo"], p, time.monotonic())
                        if settled_best is not None:
                            last_y2 = max(last_y2, float(settled_best["y2"]))
                            if settled_best["depth_m"] is not None and 0.18 <= settled_best["depth_m"] <= 0.70:
                                last_valid_dm = settled_best["forward_m"]
                                last_dm_oxy = settled_best["odom_xy"]
                    bumper_to_item: float | None = None
                    if last_valid_dm is not None and last_dm_oxy is not None and ox_c is not None and oy_c is not None:
                        moved_since = math.dist((ox_c, oy_c), last_dm_oxy)
                        bumper_to_item = max(0.0, last_valid_dm - 0.061 - moved_since)
                    if bumper_to_item is None or bumper_to_item - gap_m > 0.42:
                        with lock:
                            scan_job["status"] = f"No reliable final distance to {cls_name}"
                        return
                    rem = max(0.0, min(0.42, bumper_to_item - gap_m))
                    moved_c = 0.0
                    if rem > 0.015:
                        moved_c = self._drive_odom_distance(0.12, rem, rem / 0.12 + 1.5, _aborted, f"Final creep {rem*100:.0f}cm to {cls_name}...", check_front_lidar=True)
                    if moved_c + 0.015 < rem and not _aborted():
                        with lock:
                            scan_job["status"] = f"Stopped short of {cls_name}"
                        return
                    self.get_logger().info(
                        f"item_creep({cls_name}): dm_ref={last_valid_dm} y2={last_y2:.0f} bumper_d={bumper_to_item:.3f} gap={gap_m:.2f} rem={rem:.3f} moved={moved_c:.3f}"
                    )

                with lock:
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                    mapview["plan_pts"] = []
                    if estop["on"]:
                        scan_job["status"] = "Stopped by E-STOP"
                    elif scan_job["cancel"]:
                        scan_job["status"] = "Cancelled"
                    elif reached_close:
                        scan_job["status"] = f"Stopped in front of {cls_name}!"
                    else:
                        scan_job["status"] = f"Timed out approaching {cls_name}"
            finally:
                self.cancel_nav2()
                with lock:
                    scan_job["active"] = False
                    scan_job["use_auto"] = False
                    scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                    mapview["plan_pts"] = []

        threading.Thread(target=_worker, daemon=True).start()

    def _on_odom(self, msg: Odometry):
        now = time.monotonic()
        with lock:
            odom["x"] = float(msg.pose.pose.position.x)
            odom["y"] = float(msg.pose.pose.position.y)
            odom["pose"] = (odom["x"], odom["y"], _yaw_from_quat(msg.pose.pose.orientation))
            odom["vx"] = msg.twist.twist.linear.x
            odom["wz"] = msg.twist.twist.angular.z
            odom["max_vx"] = max(odom["max_vx"], abs(odom["vx"]))
            odom["t"] = now
            if abs(odom["vx"]) > 0.01 or abs(odom["wz"]) > 0.08:
                motion["last_moving_t"] = now

    def _on_imu(self, msg: Imu):
        with lock:
            odom["imu_wz"] = float(msg.angular_velocity.z)
            odom["imu_yaw"] = _yaw_from_quat(msg.orientation)
            odom["imu_t"] = time.monotonic()

    def _on_amcl_pose(self, msg: PoseWithCovarianceStamped):
        with lock:
            mapview["amcl_t"] = time.monotonic()

    def _on_auto(self, msg: Twist):
        now = time.monotonic()
        with lock:
            auto["vx"] = max(-VX_MAX, min(VX_MAX, msg.linear.x))
            auto["wz"] = max(-WZ_MAX, min(WZ_MAX, msg.angular.z))
            auto["t"] = now
            if abs(auto["vx"]) > 0.01 or abs(auto["wz"]) > 0.02:
                motion["last_moving_t"] = now

    def _on_info(self, msg: CameraInfo):
        self.cam_k = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def _on_depth(self, msg: Image):
        arr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        if msg.encoding == "16UC1" or arr.dtype == np.uint16:
            depth = arr.astype(np.float32) * 0.001
        else:
            depth = arr.astype(np.float32)

        self._depth.append((_stamp_ns(msg), msg.header.frame_id, depth))

    def _yolo_trt_worker(self):
        while rclpy.ok():
            item = None
            with self._trt_lock:
                item = self._trt_pending
                self._trt_pending = None
            if item is None:
                time.sleep(0.015)
                continue
            bgr, header = item
            try:
                ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not ok:
                    continue
                req = urllib.request.Request(
                    self.yolo_trt_url,
                    data=jpg.tobytes(),
                    headers={"Content-Type": "application/octet-stream"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=0.35) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                msg = types.SimpleNamespace(
                    header=header,
                    image_width=int(res.get("image_width", bgr.shape[1])),
                    image_height=int(res.get("image_height", bgr.shape[0])),
                    model=str(res.get("model", "yolo26n-seg-trt-fp16")),
                    inference_ms=float(res.get("inference_ms", 0.0)),
                    detections=[types.SimpleNamespace(**d) for d in res.get("detections", [])],
                )
                self._trt_last_ok_t = time.monotonic()
                with self._trt_lock:
                    self._detections.append(msg)
            except Exception as exc:
                self.get_logger().warning(f"YOLO request failed: {exc}", throttle_duration_sec=5.0)
                time.sleep(0.15)

    def _on_dets(self, msg: DetectionArray):
        if self.yolo_trt_url and (time.monotonic() - self._trt_last_ok_t) < 2.0:
            return
        with self._trt_lock:
            self._detections.append(msg)

    def _update_object_memory(self, msg, depth_arr, tf_mc, captured):
        # Update persistent deduplicated object memory ONLY when settled (prevents turn smear)
        if not _is_settled(captured) or self.cam_k is None or tf_mc is None:
            return
        tr = tf_mc.transform.translation
        q = tf_mc.transform.rotation
        R_mc = _quat_to_rot(q.x, q.y, q.z, q.w)
        t_mc = np.array([tr.x, tr.y, tr.z], dtype=np.float64)
        fx, fy = float(self.cam_k[0, 0]), float(self.cam_k[1, 1])
        cx, cy = float(self.cam_k[0, 2]), float(self.cam_k[1, 2])
        if fx <= 0 or fy <= 0:
            return
        w_img = float(msg.image_width or 640)
        h_img = float(msg.image_height or 480)
        now_wall = time.time()

        with lock:
            objs = perception["objects"]
            g_snap = mapview["grid"]
            m_snap = mapview["meta"]
            tag_pts = [(t["x"], t["y"]) for t in perception["apriltags"].values()]
            is_locked = map_ctl["phase"] == "LOCKED"
            # Expire unconfirmed blips after 5s; confirmed objects NEVER expire
            objs[:] = [o for o in objs if o["state"] == "confirmed" or (now_wall - o["last_t"]) < 5.0]
            for d in msg.detections:
                sc = float(d.score)
                min_conf = 0.40 if d.object_class == "small_block" else 0.46
                if sc < min_conf:
                    continue
                x1, y1, x2, y2 = float(d.x_min), float(d.y_min), float(d.x_max), float(d.y_max)
                u, v = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                distance = item_range((x1, y1, x2, y2), self.cam_k, depth_arr, w_img, h_img)
                if distance is None:
                    continue
                z = distance.optical_z
                # Reject oversized false positives (A4 paper sheets, cardboard panels, floor glare)
                w_m = (x2 - x1) * z / fx
                h_m = (y2 - y1) * z / fy
                if max(w_m, h_m) > 0.25 or (w_m * h_m) > 0.038:
                    continue
                p_cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)
                p_map = R_mc @ p_cam + t_mc
                # Must lie on the arena floor (rejects cardboard wall logos/tape and elevated items)
                if not (-0.09 <= float(p_map[2]) <= 0.13):
                    continue
                mx, my = float(p_map[0]), float(p_map[1])

                # Reject false positives on cardboard walls or plastic AprilTag boxes
                if any(math.hypot(mx - tx, my - ty) < 0.26 for tx, ty in tag_pts):
                    continue
                if self._cell_is_wall(mx, my, g_snap, m_snap, rad_m=0.20):
                    continue

                match = None
                best_d = 0.30
                for o in objs:
                    dist = math.hypot(mx - o["x"], my - o["y"])
                    # Same class merges within 30cm; cross-class merges within 13cm (prevents stacked duplicate markers)
                    thresh = 0.30 if o["class"] == d.object_class else 0.13
                    if dist < min(best_d, thresh):
                        best_d = dist
                        match = o
                req_obs = 5 if is_locked else 4
                if match is not None:
                    a = 0.25
                    match["x"] = round((1 - a) * match["x"] + a * mx, 3)
                    match["y"] = round((1 - a) * match["y"] + a * my, 3)
                    match["obs"] += 1
                    match["score"] = round(max(match["score"], sc), 2)
                    votes = match.setdefault("votes", {match["class"]: float(match["obs"] - 1) * 0.7})
                    votes[d.object_class] = round(votes.get(d.object_class, 0.0) + sc, 3)
                    match["class"] = max(votes.items(), key=lambda kv: kv[1])[0]
                    match["last_t"] = now_wall
                    min_confirm_score = 0.44 if match["class"] == "small_block" else (0.50 if is_locked else 0.46)
                    if match["obs"] >= req_obs and match["score"] >= min_confirm_score:
                        match["state"] = "confirmed"
                else:
                    oid = perception["next_obj_id"]
                    perception["next_obj_id"] += 1
                    objs.append({
                        "id": oid,
                        "class": d.object_class,
                        "state": "candidate",
                        "x": round(mx, 3),
                        "y": round(my, 3),
                        "obs": 1,
                        "score": round(sc, 2),
                        "votes": {d.object_class: round(sc, 3)},
                        "last_t": now_wall,
                    })

    def _on_map(self, msg: OccupancyGrid):
        w, h, res = msg.info.width, msg.info.height, msg.info.resolution
        ox, oy = msg.info.origin.position.x, msg.info.origin.position.y
        if not w or not h:
            return
        grid = np.array(msg.data, dtype=np.int8).reshape((h, w))
        # A rotating, forward-mounted scanner leaves a small unseen patch
        # under the chassis. Only mark the inscribed footprint at map capture.
        with lock:
            pose = mapview["pose"]
        if pose is not None:
            yy, xx = np.ogrid[:h, :w]
            inside = ((xx + 0.5) * res + ox - pose[0])**2 + ((yy + 0.5) * res + oy - pose[1])**2 < 0.10**2
            grid[inside & (grid < 0)] = 0
        quality = map_quality(grid, res)
        lut = bytes([160 if v < 0 else (245 if v < 50 else 25) for v in grid.ravel().tolist()])
        rows = b"".join(b"\x00" + lut[y * w:(y + 1) * w] for y in range(h - 1, -1, -1))
        png = _png_gray(w, h, rows)
        with lock:
            mapview["png"] = png
            mapview["grid"] = grid
            mapview["quality"] = quality
            mapview["meta"] = {"w": w, "h": h, "res": res, "ox": ox, "oy": oy}
            mapview["ver"] += 1

    def _on_scan(self, msg: LaserScan):
        now = time.monotonic()
        age = (self.get_clock().now().nanoseconds - _stamp_ns(msg)) * 1e-9
        if not -0.05 <= age <= 0.45:
            return
        ranges = np.asarray(msg.ranges)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
        valid = (ranges > msg.range_min) & (ranges < min(msg.range_max, 6.0))
        front = ranges[valid & (np.abs(angles) <= 0.35)]
        with lock:
            odom["front_scan_m"] = float(front.min()) if front.size else None
            if np.count_nonzero(valid) >= 30:
                self._last_scan_t = now
        frame = msg.header.frame_id or "laser"
        try:
            tf = self.tf_buffer.lookup_transform("map", frame, rclpy.time.Time.from_msg(msg.header.stamp))
        except Exception:
            return
        tr = tf.transform.translation
        R = _quat_to_rot(tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w)
        indices = np.flatnonzero(valid)[::3]
        xy = np.stack((np.cos(angles[indices]), np.sin(angles[indices]))) * ranges[indices]
        points = R[:2, :2] @ xy + np.array([[tr.x], [tr.y]])
        with lock:
            mapview["scan_pts"] = points.T.round(2).tolist()

    def _on_img(self, msg: Image):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        stamp = _stamp_ns(msg)
        age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
        if not -0.05 <= age <= 0.55:
            return
        with lock:
            odo_xy = (odom["x"], odom["y"]) if odom["x"] is not None else None
        self._rgb.append((stamp, time.monotonic() - age, msg.header, img, odo_xy))
        if self.yolo_trt_url:
            with self._trt_lock:
                self._trt_pending = (img.copy(), msg.header)

    def _process_frames(self):
        if not self._rgb:
            return
        stamp, captured, header, img, odo_xy = self._rgb[0]
        age = time.monotonic() - captured
        if age > 0.55:
            self._rgb.popleft()
            return
        frame_id = header.frame_id or "camera_color_optical_frame"
        with self._trt_lock:
            dets_msg = next((m for m in reversed(self._detections) if _stamp_ns(m) == stamp), None)
        pair = min((d for d in self._depth if d[1] == frame_id),
                   key=lambda d: abs(d[0] - stamp), default=None)
        skew = (pair[0] - stamp) * 1e-6 if pair is not None else None
        depth_arr = pair[2] if skew is not None and abs(skew) <= 45 else None
        if (depth_arr is None and age < 0.20) or (dets_msg is None and age < (0.18 if self.yolo_trt_url else 0.48)):
            return
        self._rgb.popleft()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self._aruco_det is not None:
            corners, ids, _ = self._aruco_det.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._aruco_dict, parameters=self._aruco_params)

        tf_map_cam = None
        try:
            tf_map_cam = self.tf_buffer.lookup_transform("map", frame_id, rclpy.time.Time.from_msg(header.stamp))
        except Exception:
            pass

        if dets_msg is not None:
            self._update_object_memory(dets_msg, depth_arr, tf_map_cam, captured)

        R_mc = None
        t_mc = None
        if tf_map_cam is not None:
            tr = tf_map_cam.transform.translation
            q = tf_map_cam.transform.rotation
            R_mc = _quat_to_rot(q.x, q.y, q.z, q.w)
            t_mc = np.array([tr.x, tr.y, tr.z], dtype=np.float64)

        visible_tags = []
        if ids is not None and self.cam_k is not None:
            for c, tid_arr in zip(corners, ids.flatten()):
                tid = int(tid_arr)
                pts = c.reshape(4, 2)
                try:
                    r_opt, t_opt = estimate_tag_pose_from_corners(pts, self.cam_k, self.tag_size_m)
                except Exception:
                    continue
                u_c, v_c = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                side_px = max(float(np.linalg.norm(pts[(k + 1) % 4] - pts[k])) for k in range(4))
                fx, fy = float(self.cam_k[0, 0]), float(self.cam_k[1, 1])
                cx, cy = float(self.cam_k[0, 2]), float(self.cam_k[1, 2])
                z_geom = fx * self.tag_size_m / max(side_px, 1.0)
                z_depth = None
                if depth_arr is not None:
                    dh, dw = depth_arr.shape[:2]
                    sx_d = dw / float(img.shape[1])
                    sy_d = dh / float(img.shape[0])
                    du, dv = int(round(u_c * sx_d)), int(round(v_c * sy_d))
                    rad = max(2, int(round(side_px * 0.25 * sx_d)))
                    y0, y1 = max(0, dv - rad), min(dh, dv + rad + 1)
                    x0, x1 = max(0, du - rad), min(dw, du + rad + 1)
                    if y1 > y0 and x1 > x0:
                        patch = depth_arr[y0:y1, x0:x1]
                        valid = patch[(patch > 0.30) & (patch < 4.5) & np.isfinite(patch)]
                        if valid.size > 0:
                            z_depth = float(np.median(valid))
                if z_depth is not None and abs(z_depth - z_geom) < max(0.035, 0.12 * z_geom):
                    z_use = z_depth
                elif t_opt[2] < 0.70 * z_geom or t_opt[2] > 1.65 * z_geom:
                    z_use = z_geom
                else:
                    z_use = float(t_opt[2])
                t_opt = np.array([(u_c - cx) * z_use / fx, (v_c - cy) * z_use / fy, z_use], dtype=np.float64)
                dist_m = float(np.linalg.norm(t_opt))
                if not (0.15 <= dist_m <= 4.5):
                    continue
                # Tag outward normal in optical frame (+Z of tag) pointing toward camera
                n_opt = r_opt[:, 2]
                if float(np.dot(n_opt, -t_opt)) < 0.0:
                    n_opt = -n_opt
                cos_face = float(np.dot(n_opt, -t_opt) / max(dist_m, 1e-6))

                map_xy = None
                dock_pose = None
                if R_mc is not None and t_mc is not None and _is_settled(captured):
                    p_map = R_mc @ t_opt + t_mc
                    n_map = R_mc @ n_opt
                    n_xy = math.hypot(n_map[0], n_map[1])
                    if n_xy > 1e-6:
                        nx, ny = float(n_map[0] / n_xy), float(n_map[1] / n_xy)
                    else:
                        nx, ny = -1.0, 0.0
                    mx, my = float(p_map[0]), float(p_map[1])
                    with lock:
                        g_snap = mapview["grid"]
                        m_snap = mapview["meta"]
                    if g_snap is not None and m_snap is not None:
                        gh, gw = g_snap.shape[:2]
                        gx_p, gy_p = _world_to_cell(mx + 0.35 * nx, my + 0.35 * ny, m_snap)
                        gx_m, gy_m = _world_to_cell(mx - 0.35 * nx, my - 0.35 * ny, m_snap)
                        p_occ = not (0 <= gx_p < gw and 0 <= gy_p < gh) or g_snap[gy_p, gx_p] >= 50
                        m_free = (0 <= gx_m < gw and 0 <= gy_m < gh) and (0 <= g_snap[gy_m, gx_m] < 50)
                        if p_occ and m_free:
                            nx, ny = -nx, -ny
                    map_xy = [round(mx, 3), round(my, 3)]

                    def _tag_dock_pose(tx_m: float, ty_m: float, tnx: float, tny: float) -> list[float]:
                        if tid == 0:
                            dx = tx_m + 0.38 * tnx
                            dy = ty_m + 0.38 * tny
                            dyaw = math.atan2(tny, tnx)
                        else:
                            dx = tx_m + 0.34 * tnx
                            dy = ty_m + 0.34 * tny
                            dyaw = math.atan2(-tny, -tnx)
                        return [round(dx, 3), round(dy, 3), round(dyaw, 3)]

                    dock_pose = _tag_dock_pose(mx, my, nx, ny)

                    if tid in TAG_NAMES:
                        with lock:
                            prev = perception["apriltags"].get(tid)
                            if prev is None:
                                cand = self._tag_cand.get(tid)
                                if cand is not None and math.hypot(mx - cand[0], my - cand[1]) < 0.20:
                                    cnt = cand[2] + 1
                                    cx_c = (cand[0] * cand[2] + mx) / cnt
                                    cy_c = (cand[1] * cand[2] + my) / cnt
                                    self._tag_cand[tid] = (cx_c, cy_c, cnt)
                                else:
                                    self._tag_cand[tid] = (mx, my, 1)
                                    cnt = 1
                                    cx_c, cy_c = mx, my
                                if cnt >= 3:
                                    c_dock = _tag_dock_pose(cx_c, cy_c, nx, ny)
                                    perception["apriltags"][tid] = {
                                        "id": tid,
                                        "name": TAG_NAMES[tid],
                                        "x": round(cx_c, 3),
                                        "y": round(cy_c, 3),
                                        "nx": round(nx, 4),
                                        "ny": round(ny, 4),
                                        "dock_x": c_dock[0],
                                        "dock_y": c_dock[1],
                                        "dock_yaw": c_dock[2],
                                        "dist_m": round(dist_m, 2),
                                        "seen_t": time.time(),
                                    }
                                    self._tag_cand.pop(tid, None)
                            elif math.hypot(mx - prev["x"], my - prev["y"]) > 0.25:
                                # Allow updating relocated/corrected tags even when LOCKED after 4 consistent settled frames
                                cand = self._tag_cand.get(tid)
                                if cand is not None and math.hypot(mx - cand[0], my - cand[1]) < 0.15:
                                    cnt = cand[2] + 1
                                    cx_c = (cand[0] * cand[2] + mx) / cnt
                                    cy_c = (cand[1] * cand[2] + my) / cnt
                                    self._tag_cand[tid] = (cx_c, cy_c, cnt)
                                else:
                                    self._tag_cand[tid] = (mx, my, 1)
                                    cnt = 1
                                    cx_c, cy_c = mx, my
                                if cnt >= 4:
                                    c_dock = _tag_dock_pose(cx_c, cy_c, nx, ny)
                                    perception["apriltags"][tid] = {
                                        "id": tid,
                                        "name": TAG_NAMES[tid],
                                        "x": round(cx_c, 3),
                                        "y": round(cy_c, 3),
                                        "nx": round(nx, 4),
                                        "ny": round(ny, 4),
                                        "dock_x": c_dock[0],
                                        "dock_y": c_dock[1],
                                        "dock_yaw": c_dock[2],
                                        "dist_m": round(dist_m, 2),
                                        "seen_t": time.time(),
                                    }
                                    self._tag_cand.pop(tid, None)
                            else:
                                self._tag_cand.pop(tid, None)
                                # Smooth EMA update for position AND outward normal
                                a = 0.25
                                sx = (1 - a) * prev["x"] + a * mx
                                sy = (1 - a) * prev["y"] + a * my
                                snx = (1 - a) * prev.get("nx", nx) + a * nx
                                sny = (1 - a) * prev.get("ny", ny) + a * ny
                                sn_norm = math.hypot(snx, sny)
                                if sn_norm > 1e-6:
                                    snx, sny = snx / sn_norm, sny / sn_norm
                                else:
                                    snx, sny = nx, ny
                                sm_dock = _tag_dock_pose(sx, sy, snx, sny)
                                perception["apriltags"][tid] = {
                                    "id": tid,
                                    "name": TAG_NAMES[tid],
                                    "x": round(sx, 3),
                                    "y": round(sy, 3),
                                    "nx": round(snx, 4),
                                    "ny": round(sny, 4),
                                    "dock_x": sm_dock[0],
                                    "dock_y": sm_dock[1],
                                    "dock_yaw": sm_dock[2],
                                    "dist_m": round(dist_m, 2),
                                    "seen_t": time.time(),
                                }

                forward = float(t_opt[2] * math.cos(0.038) + t_opt[1] * math.sin(0.038))
                visible_tags.append({"id": tid, "name": TAG_NAMES.get(tid, f"tag_{tid}"),
                                     "dist_m": round(dist_m, 2), "map_xy": map_xy,
                                     "bumper_m": round(forward - CAMERA_TO_BUMPER_M, 3)})
                with lock:
                    perception["live_tags"][tid] = {
                        "x_opt": float(t_opt[0]),
                        "z_opt": float(t_opt[2]),
                        "forward_m": forward,
                        "dist_m": dist_m,
                        "cos_face": cos_face,
                        "t": captured,
                        "odom_xy": odo_xy,
                    }
                cv2.polylines(img, [pts.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 2)
                lbl = f"TAG {tid}:{TAG_NAMES.get(tid, tid)} bumper {(forward - CAMERA_TO_BUMPER_M)*100:.0f}cm"
                cv2.putText(img, lbl, (max(5, int(pts[:, 0].min())), max(18, int(pts[:, 1].min()) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2)

        yolo_list = []
        h_img, w_img = img.shape[:2]
        front_depth = None
        center_det_depth = None
        if depth_arr is not None:
            dh, dw = depth_arr.shape[:2]
            cy0, cy1 = int(dh * 0.55), int(dh * 0.85)
            cx0, cx1 = int(dw * 0.42), int(dw * 0.58)
            patch = depth_arr[cy0:cy1, cx0:cx1]
            valid = patch[(patch > 0.20) & (patch < 4.0) & np.isfinite(patch)]
            if valid.size > 0:
                front_depth = round(float(np.median(valid)), 2)

        live_yolo = []
        if dets_msg is not None:
            for d in dets_msg.detections:
                col = CLASS_COLORS_BGR.get(d.object_class, (255, 255, 255))
                x1, y1, x2, y2 = int(d.x_min), int(d.y_min), int(d.x_max), int(d.y_max)
                u_det, v_det = (d.x_min + d.x_max) * 0.5, (d.y_min + d.y_max) * 0.5
                distance = item_range((d.x_min, d.y_min, d.x_max, d.y_max), self.cam_k, depth_arr, w_img, h_img)
                det_dist = distance.optical_z if distance else None
                source = distance.source if distance else "unavailable"
                if det_dist is not None and self.cam_k is not None and float(self.cam_k[0, 0]) > 0:
                    fx_chk, fy_chk = float(self.cam_k[0, 0]), float(self.cam_k[1, 1])
                    w_chk = (x2 - x1) * det_dist / fx_chk
                    h_chk = (y2 - y1) * det_dist / max(fy_chk, 1.0)
                    if max(w_chk, h_chk) > 0.28 or (w_chk * h_chk) > 0.045:
                        continue
                if det_dist is not None and abs(u_det - w_img * 0.5) < w_img * 0.18:
                    center_det_depth = det_dist if center_det_depth is None else min(center_det_depth, det_dist)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                lbl = f"{d.object_class} {d.score:.2f}" + (f" {det_dist:.2f}m {source}" if det_dist is not None else " ?")
                cv2.putText(img, lbl, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                yolo_list.append({"class": d.object_class, "score": round(float(d.score), 2), "depth_m": round(det_dist, 3) if distance else None, "source": source,
                                  "bumper_m": round(distance.forward - 0.061, 3) if distance else None})
                x_opt_det, mx_det, my_det = None, None, None
                if det_dist is not None and self.cam_k is not None:
                    fx_k, fy_k = float(self.cam_k[0, 0]), float(self.cam_k[1, 1])
                    cx_k, cy_k = float(self.cam_k[0, 2]), float(self.cam_k[1, 2])
                    if fx_k > 0 and fy_k > 0:
                        x_opt_det = (u_det - cx_k) * det_dist / fx_k
                        if R_mc is not None and t_mc is not None:
                            p_cam = np.array([x_opt_det, (v_det - cy_k) * det_dist / fy_k, det_dist], dtype=np.float64)
                            p_map = R_mc @ p_cam + t_mc
                            mx_det, my_det = float(p_map[0]), float(p_map[1])
                live_yolo.append({
                    "class": d.object_class,
                    "score": float(d.score),
                    "u": u_det,
                    "y2": float(y2),
                    "depth_m": det_dist,
                    "x_opt": x_opt_det,
                    "mx": mx_det,
                    "my": my_det,
                    "t": captured,
                    "odom_xy": odo_xy,
                    "forward_m": distance.forward if distance else None,
                })

        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            with lock:
                perception["frame_jpg"] = buf.tobytes()
                perception["frame_t"] = time.time()
                perception["visible_tags"] = visible_tags
                perception["yolo_dets"] = yolo_list
                perception["live_yolo"] = live_yolo
                perception["front_depth_m"] = front_depth
                perception["depth_skew_ms"] = round(skew, 1) if depth_arr is not None else None
                if item_approach["active"] and center_det_depth is not None and center_det_depth <= 0.34:
                    # Object directly in front of camera near depth blind zone (~18 cm ahead of bumper)
                    item_approach["active"] = False
                    auto["vx"], auto["wz"], auto["t"] = 0.0, 0.0, 0.0
                if dets_msg is not None:
                    perception["yolo_ms"] = round(float(dets_msg.inference_ms), 1)
                    perception["yolo_model"] = dets_msg.model

    def _pose_tick(self):
        try:
            try:
                tf = self.tf_buffer.lookup_transform("map", "base_link_imu", rclpy.time.Time())
            except Exception:
                tf = self.tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
            tr = tf.transform.translation
            yaw = _yaw_from_quat(tf.transform.rotation)
            p = (round(tr.x, 3), round(tr.y, 3), round(yaw, 3))
            with lock:
                mapview["pose"] = p
                mapview["pose_t"] = time.monotonic() - max(0, (self.get_clock().now().nanoseconds - _stamp_ns(tf)) * 1e-9)
                if not mapview["trail"] or math.hypot(p[0] - mapview["trail"][-1][0], p[1] - mapview["trail"][-1][1]) > 0.08:
                    mapview["trail"].append([p[0], p[1]])
                    if len(mapview["trail"]) > 500:
                        mapview["trail"] = mapview["trail"][-500:]
        except Exception:
            pass

    def _tick(self):
        now = time.monotonic()
        need_cancel_nav = False
        with lock:
            stopped = estop["on"]
            op_live = (now - cmd["t"] <= DEADMAN_S) and (abs(cmd["vx"]) > 1e-6 or abs(cmd["wz"]) > 1e-6)
            auto_live = (nav_allow_auto["on"] or scan_job["use_auto"]) and (now - auto["t"] <= DEADMAN_S) and (abs(auto["vx"]) > 1e-6 or abs(auto["wz"]) > 1e-6)
            if stopped:
                tvx, twz, who = 0.0, 0.0, "estop"
                if scan_job["active"]:
                    scan_job["cancel"] = True
                if nav_allow_auto["on"] or self._nav_goal_handle is not None:
                    need_cancel_nav = True
            elif op_live:
                tvx, twz, who = cmd["vx"], cmd["wz"], "operator"
                if scan_job["active"]:
                    scan_job["cancel"] = True
                if nav_allow_auto["on"] or self._nav_goal_handle is not None:
                    need_cancel_nav = True
            elif scan_job["active"] and (scan_job["cancel"] or now - odom["imu_t"] > 0.35
                    or now - self._last_scan_t > 0.55 or now - odom["t"] > 0.35
                    or (map_ctl["phase"] == "LOCKED" and now - mapview["pose_t"] > 0.5)):
                scan_job["cancel"] = True
                tvx, twz, who = 0.0, 0.0, "job_stopped"
            elif scan_job["active"] and not scan_job["use_auto"]:
                tvx, twz, who = scan_job["vx"], scan_job["wz"], "visual_dock"
                if tvx > 0 and (odom["front_scan_m"] is None or odom["front_scan_m"] < 0.17):
                    tvx, twz, who = 0.0, 0.0, "front_blocked"
                    scan_job["cancel"] = True
            elif auto_live:
                # If approaching a clicked item and already within standoff + 3 cm, stop cleanly
                if item_approach["active"] and mapview["pose"] is not None:
                    rx, ry, _ = mapview["pose"]
                    if math.hypot(item_approach["x"] - rx, item_approach["y"] - ry) <= item_approach["standoff"] + 0.03:
                        item_approach["active"] = False
                        tvx, twz, who = 0.0, 0.0, "item_arrived"
                    else:
                        tvx, twz, who = auto["vx"], auto["wz"], "auto"
                else:
                    tvx, twz, who = auto["vx"], auto["wz"], "auto"
            else:
                tvx, twz, who = 0.0, 0.0, "idle"
            src["now"] = who
            g = goal["pending"]
            goal["pending"] = None
            ip = init_pose["pending"]
            init_pose["pending"] = None

        if need_cancel_nav:
            self.cancel_nav2()
        if stopped != self.last_estop:
            self.pub_estop.publish(Bool(data=stopped))
            self.last_estop = stopped
        if stopped:
            self.cur = (0.0, 0.0)
        else:
            self.cur = (_step(self.cur[0], tvx, DV_STEP), _step(self.cur[1], twz, DW_STEP))

        tw = Twist()
        tw.linear.x, tw.angular.z = self.cur
        self.pub_cmd.publish(tw)

        if g is not None and not stopped:
            self.send_nav2_goal(g["x"], g["y"], g["yaw"])

        if ip is not None:
            pwc = PoseWithCovarianceStamped()
            pwc.header.frame_id = "map"
            pwc.header.stamp.sec = 0
            pwc.header.stamp.nanosec = 0
            pwc.pose.pose.position.x = ip["x"]
            pwc.pose.pose.position.y = ip["y"]
            pwc.pose.pose.orientation.z = math.sin(ip["yaw"] / 2.0)
            pwc.pose.pose.orientation.w = math.cos(ip["yaw"] / 2.0)
            vxy = ip.get("var_xy", 0.09)
            vyaw = ip.get("var_yaw", 0.12)
            cov = [0.0] * 36
            cov[0] = vxy
            cov[7] = vxy
            cov[35] = vyaw
            pwc.pose.covariance = cov
            self.pub_init.publish(pwc)


HTML = r"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Numbat Live Control + Perception</title>
<style>
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,sans-serif;background:#111318;color:#eee;margin:0;padding:12px}
.wrap{display:flex;flex-wrap:wrap;gap:12px;max-width:1380px;margin:0 auto}
.col{background:#1b1f27;border:1px solid #2b313d;border-radius:10px;padding:12px}
.left{flex:1.15 1 500px}.right{flex:1 1 440px}
h2{margin:0 0 8px;font-size:16px;color:#fff}
h3{margin:10px 0 6px;font-size:13px;color:#9fb0c7;text-transform:uppercase;letter-spacing:.4px}
img.view{width:100%;border-radius:6px;background:#000;display:block}
canvas{width:100%;border-radius:6px;background:#222;cursor:crosshair;display:block}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:8px 0}
button{padding:8px 12px;border-radius:6px;border:1px solid #3c4657;background:#2a3240;color:#fff;cursor:pointer;font-size:13px}
button:hover{background:#374255}
button.active{background:#2a6f97;border-color:#4fa3d1}
button.stop{background:#b91c1c;border-color:#ef4444;font-weight:700;padding:10px 18px}
button.go{background:#166534;border-color:#22c55e;padding:4px 9px;font-size:12px}
.pad{display:grid;grid-template-columns:repeat(3,66px);gap:6px;justify-content:center;margin:8px 0}
.pad button{height:48px;font-size:18px;font-weight:700}
.list{max-height:175px;overflow:auto;font-size:13px;background:#13161c;border-radius:6px;padding:6px 8px}
.item{display:flex;justify-content:space-between;align-items:center;padding:4px 0;border-bottom:1px solid #232833}
.item:last-child{border-bottom:none}
.pill{display:inline-block;padding:2px 7px;border-radius:99px;font-size:11px;font-weight:600;background:#2d3646}
.ok{color:#4ade80}.warn{color:#facc15}.err{color:#f87171}
.muted{color:#94a3b8;font-size:12px}
</style></head><body>
<div class=wrap>
  <div class="col left">
    <h2>Live Camera (YOLO26n-seg + AprilTag tag36h11)</h2>
    <img id=cam class=view src="/frame.jpg" alt="camera">
    <div class="row muted" id=cam_info>Loading camera...</div>
    <div class=row>
      <button class=stop onclick="post('/estop')">STOP (Space)</button>
      <button onclick="post('/reset')">Clear Stop</button>
      <button onclick="post('/clear_boxes')">Clear Box Tags</button>
      <button onclick="post('/clear_objects')">Clear Objects</button>
    </div>
    <div class=row>
      <div class=pad>
        <div></div><button onpointerdown="hold(0.16,0)" onpointerup="rel()" onpointerleave="rel()">▲</button><div></div>
        <button onpointerdown="hold(0,0.32)" onpointerup="rel()" onpointerleave="rel()">↺</button>
        <button onpointerdown="hold(-0.14,0)" onpointerup="rel()" onpointerleave="rel()">▼</button>
        <button onpointerdown="hold(0,-0.32)" onpointerup="rel()" onpointerleave="rel()">↻</button>
      </div>
      <div style="flex:1;min-width:200px">
        <div id=status class=muted>Status: ...</div>
        <div class=muted style="margin-top:4px">Arrow keys / WASD (0.32 rad/s smooth turn). Pause 0.5s to lock objects/tags. Space = E-STOP.</div>
      </div>
    </div>
  </div>

  <div class="col right">
    <h2>Arena Map + Objects + AprilTag Boxes</h2>
    <div class=row>
      <span id=phase_badge class=pill>PHASE 1: MAPPING</span>
      <button id=btn_scan style="background:#1d4ed8;border-color:#3b82f6;font-weight:700" onclick="toggleScan()">Scan Map (360°)</button>
      <label class=muted><input type=checkbox id=auto_lock checked> Auto-lock</label>
      <button id=btn_lock class=go style="padding:7px 12px;font-size:13px;font-weight:700" onclick="post('/lock_map')">Lock Map (Freeze)</button>
      <button onclick="post('/reset_slam')">New Fresh Map</button>
    </div>
    <div id=scan_status class=muted style="margin:2px 0 6px"></div>
    <div class=row>
      <button id=m_goal class=active onclick="setMode('goal')">Click = Map Goal</button>
      <button id=m_pose onclick="setMode('pose')">Set Pose (optional)</button>
      <label class=muted><input type=checkbox id=avoid_on checked onchange="post('/set_avoid',{on:this.checked})"> Avoid floor items</label>
      <label class=muted>Item gap:
        <select id=item_gap style="background:#2a3240;color:#fff;border:1px solid #3c4657;border-radius:4px;padding:4px">
          <option value="0.05">5 cm</option>
          <option value="0.07" selected>7 cm (5-10)</option>
          <option value="0.10">10 cm</option>
          <option value="0.15">15 cm</option>
        </select>
      </label>
    </div>
    <canvas id=map width=520 height=520></canvas>
    <div class=row muted>Blue arrow = Robot | Red = LiDAR | Green = Avoid path | Yellow = Tags | Orange rings = Item keep-out</div>

    <h3>Live AprilTag Boxes &amp; Home (Dynamic)</h3>
    <div id=boxes class=list><span class=muted>Rotate robot to scan tags ID 0..4...</span></div>

    <h3>YOLO Objects on Map</h3>
    <div id=objs class=list><span class=muted>No objects confirmed yet...</span></div>
  </div>
</div>

<script>
let mode = 'goal';
let mapImg = new Image(), mapLoaded = false, meta = null, lastMapVer = -1;
let dragStart = null, dragCur = null, driveTimer = null, curCmd = null;
let lastState = null, lastBoxesHtml = '', lastObjsHtml = '';

function setMode(m) {
  mode = m;
  document.getElementById('m_pose').className = m === 'pose' ? 'active' : '';
  document.getElementById('m_goal').className = m === 'goal' ? 'active' : '';
}
function post(url, body) {
  return fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body: body ? JSON.stringify(body) : '{}'});
}
function hold(vx, wz) {
  curCmd = {vx, wz};
  post('/cmd', curCmd);
  if (driveTimer) clearInterval(driveTimer);
  driveTimer = setInterval(() => { if (curCmd) post('/cmd', curCmd); }, 100);
}
function rel() {
  curCmd = null;
  if (driveTimer) { clearInterval(driveTimer); driveTimer = null; }
  post('/cmd', {vx:0, wz:0});
}
window.addEventListener('keydown', e => {
  if (e.repeat) return;
  if (e.code === 'Space') { e.preventDefault(); rel(); post('/estop'); return; }
  if (e.key === 'ArrowUp' || e.key === 'w') { e.preventDefault(); hold(0.16, 0); }
  else if (e.key === 'ArrowDown' || e.key === 's') { e.preventDefault(); hold(-0.14, 0); }
  else if (e.key === 'ArrowLeft' || e.key === 'a') { e.preventDefault(); hold(0, 0.32); }
  else if (e.key === 'ArrowRight' || e.key === 'd') { e.preventDefault(); hold(0, -0.32); }
});
window.addEventListener('keyup', e => {
  if (['ArrowUp','ArrowDown','ArrowLeft','ArrowRight','w','a','s','d'].includes(e.key)) rel();
});

function pxToWorld(px, py, cw, ch) {
  const mx = (px / cw) * meta.w;
  const my = meta.h - (py / ch) * meta.h;
  return [meta.ox + mx * meta.res, meta.oy + my * meta.res];
}
function worldToPx(wx, wy, cw, ch) {
  const mx = (wx - meta.ox) / meta.res;
  const my = meta.h - (wy - meta.oy) / meta.res;
  return [(mx / meta.w) * cw, (my / meta.h) * ch];
}

const cv = document.getElementById('map');
cv.addEventListener('pointerdown', e => {
  if (!meta) return;
  const r = cv.getBoundingClientRect();
  dragStart = [(e.clientX - r.left) * (cv.width / r.width), (e.clientY - r.top) * (cv.height / r.height)];
  dragCur = dragStart;
});
cv.addEventListener('pointermove', e => {
  if (!dragStart) return;
  const r = cv.getBoundingClientRect();
  dragCur = [(e.clientX - r.left) * (cv.width / r.width), (e.clientY - r.top) * (cv.height / r.height)];
  drawMap();
});
cv.addEventListener('pointerup', e => {
  if (!dragStart || !meta) return;
  const r = cv.getBoundingClientRect();
  const end = [(e.clientX - r.left) * (cv.width / r.width), (e.clientY - r.top) * (cv.height / r.height)];
  const [wx, wy] = pxToWorld(dragStart[0], dragStart[1], cv.width, cv.height);
  const dx = end[0] - dragStart[0], dy = -(end[1] - dragStart[1]);
  let yaw = 0.0;
  if (Math.hypot(dx, dy) > 8) yaw = Math.atan2(dy, dx);
  else if (lastState && lastState.pose) yaw = lastState.pose[2];
  if (mode === 'pose') {
    post('/initialpose', {x: wx, y: wy, yaw: yaw});
  } else {
    if (Math.hypot(dx, dy) <= 8 && lastState && lastState.pose) {
      yaw = Math.atan2(wy - lastState.pose[1], wx - lastState.pose[0]);
    }
    post('/goal', {x: wx, y: wy, yaw: yaw});
  }
  dragStart = null; dragCur = null;
});

function drawMap() {
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!mapLoaded || !meta) return;
  ctx.drawImage(mapImg, 0, 0, cv.width, cv.height);

  if (lastState) {
    // Live LiDAR scan points (red)
    ctx.fillStyle = '#ef4444';
    for (const pt of (lastState.scan_pts || [])) {
      const [px, py] = worldToPx(pt[0], pt[1], cv.width, cv.height);
      ctx.fillRect(px - 1.5, py - 1.5, 3, 3);
    }
    // Trail
    if (lastState.trail && lastState.trail.length > 1) {
      ctx.strokeStyle = 'rgba(59,130,246,0.5)'; ctx.lineWidth = 2;
      ctx.beginPath();
      lastState.trail.forEach((pt, i) => {
        const [px, py] = worldToPx(pt[0], pt[1], cv.width, cv.height);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    // Planned avoidance path (green)
    if (lastState.plan_pts && lastState.plan_pts.length > 0 && lastState.pose) {
      ctx.save();
      ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 2.5; ctx.setLineDash([6, 4]);
      ctx.beginPath();
      const [rx0, ry0] = worldToPx(lastState.pose[0], lastState.pose[1], cv.width, cv.height);
      ctx.moveTo(rx0, ry0);
      for (const pt of lastState.plan_pts) {
        const [px, py] = worldToPx(pt[0], pt[1], cv.width, cv.height);
        ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#4ade80';
      for (const pt of lastState.plan_pts) {
        const [px, py] = worldToPx(pt[0], pt[1], cv.width, cv.height);
        ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }
    // YOLO objects + keep-out circles
    const clsCol = {screwdriver:'#fb923c', eraser:'#e879f9', glue_stick:'#38bdf8', small_block:'#4ade80'};
    const avoidPx = (0.25 / meta.res) * (cv.width / meta.w);
    for (const tg of (lastState.targets || [])) {
      const [px, py] = worldToPx(tg.x, tg.y, cv.width, cv.height);
      if (lastState.avoid_on !== false) {
        ctx.save();
        ctx.strokeStyle = 'rgba(249,115,22,0.45)'; ctx.lineWidth = 1.2; ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.arc(px, py, avoidPx, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }
      ctx.fillStyle = clsCol[tg.class] || '#fff';
      ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5; ctx.stroke();
      ctx.fillStyle = '#111'; ctx.font = 'bold 11px sans-serif';
      ctx.fillText(tg.class, px + 8, py + 4);
    }
    // Dynamic AprilTag boxes + dock spots
    for (const b of (lastState.apriltags || [])) {
      const [px, py] = worldToPx(b.x, b.y, cv.width, cv.height);
      ctx.fillStyle = '#facc15'; ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5;
      ctx.fillRect(px - 6, py - 6, 12, 12); ctx.strokeRect(px - 6, py - 6, 12, 12);
      if (b.dock_x !== undefined) {
        const [dx, dy] = worldToPx(b.dock_x, b.dock_y, cv.width, cv.height);
        const [ax, ay] = worldToPx(b.dock_x + 0.16 * Math.cos(b.dock_yaw), b.dock_y + 0.16 * Math.sin(b.dock_yaw), cv.width, cv.height);
        ctx.strokeStyle = '#eab308'; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(dx, dy); ctx.lineTo(ax, ay); ctx.stroke();
        ctx.fillStyle = '#fef08a'; ctx.beginPath(); ctx.arc(dx, dy, 3.5, 0, Math.PI * 2); ctx.fill();
      }
      ctx.fillStyle = '#111'; ctx.font = 'bold 11px sans-serif';
      ctx.fillText(`TAG ${b.id}:${b.name}`, px + 8, py - 5);
    }
    // Robot pose
    if (lastState.pose) {
      const [rx, ry, ryaw] = lastState.pose;
      const [px, py] = worldToPx(rx, ry, cv.width, cv.height);
      const [ax, ay] = worldToPx(rx + 0.30 * Math.cos(ryaw), ry + 0.30 * Math.sin(ryaw), cv.width, cv.height);
      ctx.fillStyle = '#2563eb'; ctx.beginPath(); ctx.arc(px, py, 7, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(ax, ay); ctx.stroke();
    }
  }
  if (dragStart && dragCur) {
    ctx.strokeStyle = mode === 'pose' ? '#22c55e' : '#f97316'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(dragStart[0], dragStart[1]); ctx.lineTo(dragCur[0], dragCur[1]); ctx.stroke();
  }
}

function toggleScan() {
  if (lastState && lastState.scan_active) {
    post('/cancel_scan');
  } else {
    const al = document.getElementById('auto_lock').checked;
    post('/scan_map', {auto_lock: al});
  }
}

function sendGoal(x, y, yaw, label, extra) {
  const payload = Object.assign({x, y, yaw}, extra || {});
  post('/goal', payload).then(() => {
    document.getElementById('scan_status').textContent = `Sent map goal -> ${label} (${x.toFixed(2)}, ${y.toFixed(2)}, ${(yaw*57.3).toFixed(0)}°)`;
  });
}

function goItem(wx, wy, clsName) {
  const gap = parseFloat(document.getElementById('item_gap').value || '0.07');
  post('/dock_item', {class: clsName, x: wx, y: wy, gap_m: gap});
}

async function refreshState() {
  try {
    const r = await fetch('/state');
    const st = await r.json();
    lastState = st;
    if (st.map_meta && st.map_ver && st.map_ver !== lastMapVer) {
      meta = st.map_meta;
      lastMapVer = st.map_ver;
      mapImg.onload = () => { mapLoaded = true; drawMap(); };
      mapImg.src = '/map.png?v=' + st.map_ver;
    } else {
      drawMap();
    }
    const ptxt = st.pose ? `(${st.pose[0].toFixed(2)}, ${st.pose[1].toFixed(2)}, ${(st.pose[2]*57.3).toFixed(0)}°)` : 'unknown';
    const dtxt = st.front_depth_m !== null && st.front_depth_m !== undefined ? `${st.front_depth_m.toFixed(2)}m` : 'n/a';
    const lockBadge = st.settled ? '<span class=ok>STATIONARY</span>' : '<span class=warn>MOVING</span>';
    document.getElementById('status').innerHTML =
      `Source: <span class="${st.estop ? 'err' : 'ok'}">${st.estop ? 'E-STOP' : st.src}</span> | ${lockBadge} | Pose: ${ptxt} | v=${st.odom_vx.toFixed(2)} m/s | centre patch=${dtxt}`;
    const pb = document.getElementById('phase_badge');
    const bl = document.getElementById('btn_lock');
    if (st.map_phase === 'LOCKED') {
      pb.innerHTML = '<span class=ok>PHASE 2: STATIC MAP LOCKED</span>';
      bl.disabled = true; bl.style.opacity = '0.45';
    } else if (st.map_phase === 'LOCKING' || st.map_phase === 'RESETTING') {
      pb.innerHTML = `<span class=warn>${st.map_phase}...</span>`;
      bl.disabled = true; bl.style.opacity = '0.45';
    } else {
      pb.innerHTML = '<span class=warn>PHASE 1: MAPPING (rotate 360° &amp; pause on items)</span>';
      bl.disabled = false; bl.style.opacity = '1.0';
    }
    const q = st.map_quality;
    if (q && q.free_m2 !== undefined) {
      pb.innerHTML += ` · ${q.free_m2.toFixed(2)} m² free · walls ${q.wall_sectors}/24 sectors`;
      if (!q.ready) bl.disabled = true;
    }
    if (st.map_err) pb.innerHTML += ` <span class=err>${st.map_err}</span>`;
    const bs = document.getElementById('btn_scan');
    if (st.scan_active) {
      bs.textContent = 'Cancel Motion';
      bs.style.background = '#b45309'; bs.style.borderColor = '#f59e0b';
    } else {
      bs.textContent = 'Scan Map (360°)';
      bs.style.background = '#1d4ed8'; bs.style.borderColor = '#3b82f6';
    }
    if (st.scan_status) document.getElementById('scan_status').textContent = st.scan_status;
    const ranges = st.yolo_dets.map(d => d.bumper_m == null ? `${d.class} ?` :
      `${d.class} ${Math.round(100 * d.bumper_m)} cm (${d.source})`);
    document.getElementById('cam_info').textContent =
      `YOLO ${st.yolo_model || '?'} (${st.yolo_ms} ms) · ${st.visible_tags.length} tags` +
      (ranges.length ? ' | Forward from bumper · ' + ranges.join(' · ') : '');

    const bx = document.getElementById('boxes');
    let newBoxesHtml = '<span class=muted>No AprilTags seen yet — rotate robot toward boxes 1–4 or Home.</span>';
    if (st.apriltags && st.apriltags.length) {
      newBoxesHtml = st.apriltags.map(b => {
        const btnLabel = b.id === 0 ? 'Park at home (back-in)' : `Go to ${b.name} (8 cm)`;
        const live = st.visible_tags.find(t => t.id === b.id);
        const range = live?.bumper_m == null ? 'Last sighting ' + b.dist_m + ' m (camera)' :
          Math.round(live.bumper_m * 100) + ' cm from bumper';
        return `<div class=item><span><b>ID ${b.id} (${b.name})</b> @ (${b.x.toFixed(2)}, ${b.y.toFixed(2)}) <span class=muted>${range}</span></span>` +
        `<button class=go onclick="post('/dock_tag',{id:${b.id}})">${btnLabel}</button></div>`;
      }).join('');
    }
    if (newBoxesHtml !== lastBoxesHtml) {
      lastBoxesHtml = newBoxesHtml;
      bx.innerHTML = newBoxesHtml;
    }

    const ob = document.getElementById('objs');
    let newObjsHtml = '<span class=muted>Pause ~0.5s facing an object to lock it onto the map.</span>';
    if (st.targets && st.targets.length) {
      newObjsHtml = st.targets.map(t =>
        `<div class=item><span><b>${t.class}</b> <span class=pill>${t.state}</span> @ (${t.x.toFixed(2)}, ${t.y.toFixed(2)}) <span class=muted>obs=${t.obs}</span></span>` +
        `<span><button class=go onclick="goItem(${t.x},${t.y},'${t.class}')">Go to item</button> ` +
        `<button onclick="post('/delete_object',{id:${t.id}})" style="padding:3px 7px;font-size:11px">×</button></span></div>`
      ).join('');
    }
    if (newObjsHtml !== lastObjsHtml) {
      lastObjsHtml = newObjsHtml;
      ob.innerHTML = newObjsHtml;
    }
  } catch (e) {}
}

setInterval(refreshState, 350);
function refreshCam() {
  const im = document.getElementById('cam');
  const next = new Image();
  next.onload = () => { im.src = next.src; setTimeout(refreshCam, 120); };
  next.onerror = () => setTimeout(refreshCam, 400);
  next.src = '/frame.jpg?t=' + Date.now();
}
refreshCam();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", HTML.encode("utf-8"))
        elif path == "/frame.jpg":
            with lock:
                jpg = perception["frame_jpg"]
            if jpg is None:
                self._send(503, "text/plain", b"No frame yet")
            else:
                self._send(200, "image/jpeg", jpg)
        elif path == "/map.png":
            with lock:
                png = mapview["png"]
            if png is None:
                self._send(503, "text/plain", b"No map yet")
            else:
                self._send(200, "image/png", png)
        elif path == "/state":
            with lock:
                st = {
                    "src": src["now"],
                    "estop": estop["on"],
                    "scan_yaw_deg": float(os.getenv("NUMBAT_SCAN_YAW_DEG", "0")),
                    "scan_age_s": round(time.monotonic() - DASH_NODE._last_scan_t, 3),
                    "imu_age_s": round(time.monotonic() - odom["imu_t"], 3),
                    "pose_age_s": round(time.monotonic() - mapview["pose_t"], 3),
                    "front_scan_m": odom["front_scan_m"],
                    "odom_pose": odom["pose"],
                    "odom_age_s": round(time.monotonic() - odom["t"], 3),
                    "odom_vx": odom["vx"],
                    "odom_wz": odom["wz"],
                    "pose": mapview["pose"],
                    "trail": mapview["trail"],
                    "plan_pts": mapview["plan_pts"],
                    "scan_pts": mapview["scan_pts"],
                    "map_meta": mapview["meta"],
                    "map_ver": mapview["ver"],
                    "map_quality": mapview["quality"],
                    "map_phase": map_ctl["phase"],
                    "map_err": map_ctl["err"],
                    "scan_active": scan_job["active"],
                    "scan_status": scan_job["status"],
                    "avoid_on": avoid_cfg["on"],
                    "depth_skew_ms": perception["depth_skew_ms"],
                    "front_depth_m": perception["front_depth_m"],
                    "settled": _is_settled(),
                    "yolo_model": perception["yolo_model"],
                    "yolo_ms": perception["yolo_ms"],
                    "yolo_dets": perception["yolo_dets"],
                    "visible_tags": perception["visible_tags"],
                    "targets": [o for o in perception["objects"] if o["state"] == "confirmed"],
                    "apriltags": sorted(perception["apriltags"].values(), key=lambda x: x["id"]),
                }
            self._send(200, "application/json", json.dumps(st).encode("utf-8"))
        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        path = urlparse(self.path).path
        ln = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(ln) if ln > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            data = {}

        if path == "/cmd":
            vx = max(-VX_MAX, min(VX_MAX, float(data.get("vx", 0.0))))
            wz = max(-WZ_MAX, min(WZ_MAX, float(data.get("wz", 0.0))))
            now = time.monotonic()
            with lock:
                cmd["vx"], cmd["wz"], cmd["t"] = vx, wz, now
                if abs(vx) > 0.01 or abs(wz) > 0.02:
                    motion["last_moving_t"] = now
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/estop":
            DASH_NODE.cancel_nav2()
            with lock:
                estop["on"] = True
                cmd["vx"], cmd["wz"] = 0.0, 0.0
                if scan_job["active"]:
                    scan_job["cancel"] = True
                scan_job["use_auto"] = False
                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                mapview["plan_pts"] = []
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/reset":
            with lock:
                estop["on"] = False
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/clear_boxes":
            with lock:
                perception["apriltags"] = {}
                if DASH_NODE is not None:
                    DASH_NODE._tag_cand.clear()
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/clear_objects":
            with lock:
                perception["objects"] = []
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/delete_object":
            oid = int(data.get("id", -1))
            with lock:
                perception["objects"] = [o for o in perception["objects"] if o["id"] != oid]
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/set_avoid":
            with lock:
                avoid_cfg["on"] = bool(data.get("on", True))
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/lock_map":
            DASH_NODE.lock_map_async()
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/reset_slam":
            DASH_NODE.reset_slam_async()
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/scan_map":
            DASH_NODE.start_scan_async(bool(data.get("auto_lock", True)))
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/cancel_scan":
            DASH_NODE.cancel_nav2()
            with lock:
                if scan_job["active"]:
                    scan_job["cancel"] = True
                scan_job["use_auto"] = False
                scan_job["vx"], scan_job["wz"] = 0.0, 0.0
                mapview["plan_pts"] = []
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/dock_tag":
            DASH_NODE.start_dock_tag_async(int(data.get("id", 0)))
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/dock_item":
            DASH_NODE.start_dock_item_async(
                str(data.get("class", "")),
                float(data.get("x", 0.0)),
                float(data.get("y", 0.0)),
                float(data.get("gap_m", 0.07)),
            )
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/initialpose":
            with lock:
                init_pose["pending"] = {
                    "x": float(data["x"]), "y": float(data["y"]), "yaw": float(data.get("yaw", 0.0)),
                    "var_xy": 0.12, "var_yaw": 0.25,
                }
            self._send(200, "application/json", b'{"ok":true}')
        elif path == "/goal":
            gx, gy = float(data["x"]), float(data["y"])
            gyaw = float(data.get("yaw", 0.0))
            if not all(math.isfinite(v) for v in (gx, gy, gyaw)):
                self._send(400, "application/json", b'{"ok":false}')
                return
            DASH_NODE.start_goto_xy_async(gx, gy, gyaw)
            self._send(200, "application/json", b'{"ok":true}')
        else:
            self._send(404, "text/plain", b"Not found")


DASH_NODE = None


def main() -> int:
    global DASH_NODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--tag-size-m", type=float, default=TAG_SIZE_M)
    ap.add_argument("--slam-params", default=str(HERE / "slam_clean.yaml"))
    ap.add_argument("--frozen-loc", default=str(HERE / "frozen_loc.launch.py"))
    ap.add_argument("--log-dir", default="/home/agilex/friday-logs/live-dash")
    ap.add_argument("--yolo-trt-url", default="")
    ap.add_argument("--odom-topic", default="/odom_imu")
    args = ap.parse_args()

    rclpy.init()
    node = DashboardNode(args.tag_size_m, args.slam_params, args.frozen_loc, args.log_dir, args.yolo_trt_url, args.odom_topic)
    DASH_NODE = node
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    node.get_logger().info(f"numbat_live_dashboard listening on :{args.port} (tag_size={args.tag_size_m} m)")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._kill_map_proc()
        srv.shutdown()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
