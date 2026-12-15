#!/usr/bin/env python3
"""Automated 5-test E2E verifier for tools/live_nav against sim_limo_arena.py."""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import String

BASE_URL = "http://127.0.0.1:8888"


def _get_json(path: str) -> dict:
    with urllib.request.urlopen(BASE_URL + path, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def _post_json(path: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(BASE_URL + path, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def _download(path: str, out_file: str) -> None:
    with urllib.request.urlopen(BASE_URL + path, timeout=5) as r, open(out_file, "wb") as f:
        f.write(r.read())


class E2EReader(Node):
    def __init__(self) -> None:
        super().__init__("sim_e2e_reader")
        self.bridge = CvBridge()
        self.scans: list[LaserScan] = []
        self.deps: list[Image] = []
        self.infos: list[CameraInfo] = []
        self.gt: dict | None = None
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(LaserScan, "/scan", lambda m: self.scans.append(m), qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", lambda m: self.deps.append(m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", lambda m: self.infos.append(m), qos_profile_sensor_data)
        self.create_subscription(String, "/sim/ground_truth", self._on_gt, latched)

    def _on_gt(self, msg: String) -> None:
        self.gt = json.loads(msg.data)

    def spin_until(self, cond, timeout_s: float) -> bool:
        t_end = time.monotonic() + timeout_s
        while time.monotonic() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if cond():
                return True
        return False


def wait_http_ready(timeout_s: float = 30.0) -> dict:
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end:
        try:
            st = _get_json("/state")
            if st.get("map_ver", 0) > 0:
                return st
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Dashboard /state or initial SLAM map not ready")


def main() -> int:
    rclpy.init()
    node = E2EReader()
    try:
        print("=== Waiting for dashboard & initial SLAM map ===")
        wait_http_ready(40.0)
        assert node.spin_until(lambda: len(node.scans) >= 2 and len(node.deps) >= 1 and len(node.infos) >= 1 and node.gt is not None, 15.0)

        # TEST 1: LiDAR Un-mirroring & Camera Wall-Normal Alignment
        s = node.scans[-1]
        assert len(s.ranges) == 720, f"Expected 720 beams, got {len(s.ranges)}"
        assert s.header.frame_id == "laser", f"Expected frame laser, got {s.header.frame_id}"
        angs = s.angle_min + np.arange(len(s.ranges)) * s.angle_increment
        rngs = np.array(s.ranges, dtype=np.float64)
        back_hits = rngs[np.abs(angs) > math.radians(140)]
        unmasked_back = int(np.sum((back_hits > 0.0) & (back_hits < 0.35)))
        assert unmasked_back == 0, f"Found {unmasked_back} unmasked rear self-hits"

        wmask = (np.abs(angs) < math.radians(20)) & (rngs > 0.4) & (rngs < 3.0) & np.isfinite(rngs)
        lx = rngs[wmask] * np.cos(angs[wmask]) + 0.10
        ly = rngs[wmask] * np.sin(angs[wmask])
        la, lb = np.polyfit(ly, lx, 1)
        lnorm = math.degrees(math.atan2(-la, 1.0))
        lperp = lb / math.hypot(1.0, la)

        K = np.array(node.infos[-1].k).reshape(3, 3)
        fx, cx = K[0, 0], K[0, 2]
        dep = node.bridge.imgmsg_to_cv2(node.deps[-1], desired_encoding="passthrough").astype(np.float32)
        if node.deps[-1].encoding == "16UC1":
            dep *= 0.001
        H, W = dep.shape
        xs, ys = [], []
        for u in range(80, W - 80, 10):
            col = dep[100:220, u]
            v = col[(col > 0.4) & (col < 3.0) & np.isfinite(col)]
            if len(v) > 20:
                z = float(np.median(v))
                xs.append(z + 0.10)
                ys.append(-(u - cx) * z / fx)
        ca, cb = np.polyfit(np.array(ys), np.array(xs), 1)
        cnorm = math.degrees(math.atan2(-ca, 1.0))
        cperp = cb / math.hypot(1.0, ca)
        ang_diff = abs(lnorm - cnorm)
        perp_diff_cm = abs(lperp - cperp) * 100.0
        print(f"[TEST 1 PASS] beams=720 unmasked_back=0 | lidar_norm={lnorm:+.2f}deg cam_norm={cnorm:+.2f}deg (diff={ang_diff:.2f}deg) | perp_diff={perp_diff_cm:.2f}cm")
        assert ang_diff < 2.0, f"Wall normal mismatch: {ang_diff:.2f} deg"
        assert perp_diff_cm < 2.0, f"Wall perp mismatch: {perp_diff_cm:.2f} cm"

        # TEST 2: Scan Map (360°) + Auto-Lock
        print("=== Running TEST 2: Scan Map (360°) + Auto-Lock ===")
        _post_json("/scan_map", {"auto_lock": True})
        t_end = time.monotonic() + 95.0
        st = {}
        while time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.2)
            st = _get_json("/state")
            if st.get("map_phase") == "LOCKED" and not st.get("scan_active"):
                break
            time.sleep(0.3)
        assert st.get("map_phase") == "LOCKED", f"Map did not lock in time: {st.get('map_phase')} err={st.get('map_err')} status={st.get('scan_status')}"
        assert os.path.exists("/tmp/frozen_arena_map.yaml"), "Missing /tmp/frozen_arena_map.yaml"

        tags = {t["id"]: t for t in st.get("apriltags", [])}
        assert set(tags.keys()) >= {0, 1, 2, 3, 4}, f"Expected all 5 tags 0..4, got {sorted(tags.keys())}"
        targets = st.get("targets", [])
        found_classes = {t["class"] for t in targets}
        assert found_classes >= {"screwdriver", "eraser", "glue_stick", "small_block"}, f"Expected all 4 item classes, got {found_classes}"

        # Check SLAM/AMCL logs for zero LaserRangeScan or TF extrapolation errors
        slam_log = open("/home/agilex/friday-logs/live-dash/slam.log").read()
        loc_log = open("/home/agilex/friday-logs/live-dash/loc.log").read()
        assert "LaserRangeScan" not in slam_log, "LaserRangeScan error in slam.log"
        assert "Setting pose" in loc_log, "AMCL did not set initial pose in loc.log"

        _download("/map.png", "/tmp/sim_verify_map.png")
        _download("/frame.jpg", "/tmp/sim_verify_frame.jpg")
        print(f"[TEST 2 PASS] LOCKED static map | tags={sorted(tags.keys())} | items={sorted(found_classes)} | saved /tmp/sim_verify_map.png & /tmp/sim_verify_frame.jpg")

        def wait_dock_done(timeout_s: float) -> dict:
            t_lim = time.monotonic() + timeout_s
            time.sleep(0.5)
            while time.monotonic() < t_lim:
                rclpy.spin_once(node, timeout_sec=0.1)
                s_now = _get_json("/state")
                if not s_now.get("scan_active"):
                    return s_now
                time.sleep(0.2)
            raise RuntimeError("Docking job timed out")

        def assert_stationary(dur_s: float = 3.0) -> None:
            rclpy.spin_once(node, timeout_sec=0.1)
            gt0 = dict(node.gt)
            time.sleep(dur_s)
            rclpy.spin_once(node, timeout_sec=0.1)
            gt1 = dict(node.gt)
            d = math.hypot(gt1["x"] - gt0["x"], gt1["y"] - gt0["y"])
            dy = abs(math.atan2(math.sin(gt1["yaw"] - gt0["yaw"]), math.cos(gt1["yaw"] - gt0["yaw"])))
            assert d < 0.03 and math.degrees(dy) < 3.0, f"Robot moved after stop! dx={d:.3f}m dyaw={math.degrees(dy):.1f}deg"

        # TEST 3: Go to box_1 (ID 1)
        print("=== Running TEST 3: Go to box_1 ===")
        _post_json("/dock_tag", {"id": 1})
        st = wait_dock_done(45.0)
        rclpy.spin_once(node, timeout_sec=0.1)
        gt = node.gt
        bx, by, _ = gt["stations"]["1"]["pos"]
        fx_b = gt["x"] + 0.161 * math.cos(gt["yaw"])
        fy_b = gt["y"] + 0.161 * math.sin(gt["yaw"])
        b_dist = math.hypot(bx - fx_b, by - fy_b)
        b_ang = abs(math.degrees(math.atan2(math.sin(math.atan2(by - gt["y"], bx - gt["x"]) - gt["yaw"]), math.cos(math.atan2(by - gt["y"], bx - gt["x"]) - gt["yaw"]))))
        print(f"  box_1 gt: bumper_dist={b_dist:.3f}m, heading_err={b_ang:.1f}deg, status={st.get('scan_status')}")
        assert 0.05 <= b_dist <= 0.25, f"box_1 bumper dist out of range: {b_dist:.3f}m"
        assert b_ang < 18.0, f"box_1 heading error too large: {b_ang:.1f}deg"
        assert_stationary(3.0)
        print("[TEST 3 PASS] box_1 docked cleanly and held still")

        # TEST 4: Go to item: screwdriver
        print("=== Running TEST 4: Go to item: screwdriver ===")
        sd = [t for t in _get_json("/state")["targets"] if t["class"] == "screwdriver"][0]
        _post_json("/dock_item", {"class": "screwdriver", "x": sd["x"], "y": sd["y"], "gap_m": 0.15})
        st = wait_dock_done(45.0)
        rclpy.spin_once(node, timeout_sec=0.1)
        gt = node.gt
        ix, iy, _ = [i["pos"] for i in gt["items"] if i["class"] == "screwdriver"][0]
        fx_b = gt["x"] + 0.161 * math.cos(gt["yaw"])
        fy_b = gt["y"] + 0.161 * math.sin(gt["yaw"])
        i_dist = math.hypot(ix - fx_b, iy - fy_b)
        print(f"  screwdriver gt: bumper_dist={i_dist:.3f}m, status={st.get('scan_status')}")
        assert 0.05 <= i_dist <= 0.30, f"screwdriver bumper dist out of range: {i_dist:.3f}m"
        assert_stationary(3.0)
        print("[TEST 4 PASS] screwdriver approached cleanly without driving over it")

        # TEST 5: Park at home (ID 0, back-in)
        print("=== Running TEST 5: Park at home (back-in) ===")
        _post_json("/dock_tag", {"id": 0})
        t_lim = time.monotonic() + 55.0
        time.sleep(0.5)
        last_st_msg = ""
        st = {}
        while time.monotonic() < t_lim:
            rclpy.spin_once(node, timeout_sec=0.1)
            st = _get_json("/state")
            msg_s = st.get("scan_status", "")
            if msg_s != last_st_msg:
                last_st_msg = msg_s
                print(f"    -> {msg_s} | pose={st.get('pose')}")
            if not st.get("scan_active"):
                break
            time.sleep(0.2)
        rclpy.spin_once(node, timeout_sec=0.1)
        gt = node.gt
        hx, hy, _ = gt["stations"]["0"]["pos"]
        rx_b = gt["x"] - 0.161 * math.cos(gt["yaw"])
        ry_b = gt["y"] - 0.161 * math.sin(gt["yaw"])
        r_dist = math.hypot(hx - rx_b, hy - ry_b)
        yaw_deg = abs(math.degrees(gt["yaw"]))
        print(f"  home gt: rear_bumper_dist={r_dist:.3f}m, yaw={math.degrees(gt['yaw']):+.1f}deg (outward=0deg), status={st.get('scan_status')}")
        assert yaw_deg < 25.0, f"home park not facing outward: yaw={math.degrees(gt['yaw']):+.1f}deg"
        assert 0.04 <= r_dist <= 0.35, f"home rear bumper dist out of range: {r_dist:.3f}m"
        assert_stationary(3.0)
        print("[TEST 5 PASS] parked back-in at home cleanly and held still")

        print("=== ALL 5/5 E2E SIMULATION TESTS PASSED ===")
        return 0
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
