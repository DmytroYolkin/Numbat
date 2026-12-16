#!/usr/bin/env python3
"""Automated 9-test E2E stress suite for tools/live_nav against sim_limo_arena.py."""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request

import cv2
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


def _assert_no_collisions(gt: dict, label: str) -> None:
    wh = int(gt.get("wall_hits", 0))
    ih = gt.get("item_hits", [])
    assert wh == 0, f"[{label}] Wall collision detected! wall_hits={wh}, min_wall_m={gt.get('min_wall_m')}"
    assert all(h == 0 for h in ih), (
        f"[{label}] Floor-item collision detected! item_hits={ih}, min_clear_m={gt.get('item_min_clear_m')}"
    )


def _render_overview(map_png_path: str, st: dict, gt: dict, out_path: str) -> None:
    img = cv2.imread(map_png_path, cv2.IMREAD_COLOR)
    if img is None:
        return
    meta = st.get("map_meta") or {}
    w, h, res = int(meta.get("w", 1)), int(meta.get("h", 1)), float(meta.get("res", 0.025))
    ox, oy = float(meta.get("ox", 0.0)), float(meta.get("oy", 0.0))
    scale = 4
    vis = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    def w2p(wx: float, wy: float) -> tuple[int, int]:
        mx = (wx - ox) / res
        my = h - (wy - oy) / res
        return int(round(mx * scale)), int(round(my * scale))

    rad_px = int(round((0.27 / res) * scale))
    for it in gt.get("items", []):
        px, py = w2p(it["pos"][0], it["pos"][1])
        cv2.circle(vis, (px, py), rad_px, (0, 140, 255), 1)
        cv2.circle(vis, (px, py), 5, (0, 200, 255), -1)
        cv2.putText(vis, it["class"], (px + 7, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)

    for sid, st_info in gt.get("stations", {}).items():
        px, py = w2p(st_info["pos"][0], st_info["pos"][1])
        cv2.rectangle(vis, (px - 6, py - 6), (px + 6, py + 6), (0, 220, 255), -1)
        cv2.putText(vis, f"{sid}:{st_info['name']}", (px + 8, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)

    trail = st.get("trail") or []
    if len(trail) >= 2:
        pts = np.array([w2p(pt[0], pt[1]) for pt in trail], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], False, (255, 80, 30), 2)

    cv2.imwrite(out_path, vis)


def main() -> int:
    rclpy.init()
    node = E2EReader()
    try:
        print("=== Waiting for dashboard & initial SLAM map ===")
        wait_http_ready(40.0)
        assert node.spin_until(lambda: len(node.scans) >= 2 and len(node.deps) >= 1 and len(node.infos) >= 1 and node.gt is not None, 15.0)

        # TEST 1: LiDAR rotation & Camera Wall-Normal Alignment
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
        _, W = dep.shape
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

        # TEST 2: Scan Map (360°) + Auto-Lock (5 tags + all 6 items)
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

        quality = st["map_quality"]
        print("Frozen map", quality)
        assert quality["ready"] and 8.0 < quality["free_m2"] < 9.5 and quality["wall_sectors"] == 24
        tags = {t["id"]: t for t in st.get("apriltags", [])}
        assert set(tags.keys()) >= {0, 1, 2, 3, 4}, f"Expected all 5 tags 0..4, got {sorted(tags.keys())}"
        targets = st.get("targets", [])
        found_classes = {t["class"] for t in targets}
        assert found_classes >= {"screwdriver", "eraser", "glue_stick", "small_block"}, f"Expected all 4 item classes, got {found_classes}"
        assert len(targets) >= 6, f"Expected >= 6 distinct confirmed items, got {len(targets)}: {targets}"

        slam_log = open("/home/agilex/friday-logs/live-dash/slam.log").read()
        loc_log = open("/home/agilex/friday-logs/live-dash/loc.log").read()
        assert "LaserRangeScan" not in slam_log, "LaserRangeScan error in slam.log"
        assert "Setting pose" in loc_log, "AMCL did not set initial pose in loc.log"

        _download("/map.png", "/tmp/sim_verify_map.png")
        _download("/frame.jpg", "/tmp/sim_verify_frame.jpg")
        t_drain0 = time.monotonic() + 0.15
        while time.monotonic() < t_drain0:
            rclpy.spin_once(node, timeout_sec=0.01)
        _assert_no_collisions(node.gt, "TEST 2")
        print(f"[TEST 2 PASS] LOCKED static map | tags={sorted(tags.keys())} | items_count={len(targets)} | wall_hits=0 item_hits=0")

        def wait_dock_done(timeout_s: float) -> dict:
            t_lim = time.monotonic() + timeout_s
            time.sleep(0.4)
            while time.monotonic() < t_lim:
                rclpy.spin_once(node, timeout_sec=0.1)
                s_now = _get_json("/state")
                if not s_now.get("scan_active"):
                    return s_now
                time.sleep(0.2)
            raise RuntimeError("Docking job timed out")

        def fresh_gt() -> dict:
            t_drain = time.monotonic() + 0.15
            while time.monotonic() < t_drain:
                rclpy.spin_once(node, timeout_sec=0.01)
            return dict(node.gt)

        def assert_stationary(dur_s: float = 2.0) -> None:
            gt0 = fresh_gt()
            time.sleep(dur_s)
            gt1 = fresh_gt()
            d = math.hypot(gt1["x"] - gt0["x"], gt1["y"] - gt0["y"])
            dy = abs(math.atan2(math.sin(gt1["yaw"] - gt0["yaw"]), math.cos(gt1["yaw"] - gt0["yaw"])))
            assert d < 0.03 and math.degrees(dy) < 3.0, f"Robot moved after stop! dx={d:.3f}m dyaw={math.degrees(dy):.1f}deg"

        def _box_metrics(gt: dict, tid: int) -> tuple[float, float]:
            bx, by, _ = gt["stations"][str(tid)]["pos"]
            fx_b = gt["x"] + 0.161 * math.cos(gt["yaw"])
            fy_b = gt["y"] + 0.161 * math.sin(gt["yaw"])
            b_dist = math.hypot(bx - fx_b, by - fy_b)
            b_ang = abs(math.degrees(math.atan2(math.sin(math.atan2(by - gt["y"], bx - gt["x"]) - gt["yaw"]), math.cos(math.atan2(by - gt["y"], bx - gt["x"]) - gt["yaw"]))))
            return b_dist, b_ang

        # Relay zeroes the initial odometry pose. Compare detections and
        # command goals in that frame, never with simulator world coordinates.
        def world_to_map(x, y):
            dx, dy = x - 1.45, y - 1.50
            return dx * math.cos(0.20) + dy * math.sin(0.20), dy * math.cos(0.20) - dx * math.sin(0.20)

        def item_error(t, x, y):
            mx, my = world_to_map(x, y)
            return math.hypot(t["x"] - mx, t["y"] - my)

        for it in node.gt["items"]:
            err = min(item_error(t, *it["pos"][:2]) for t in targets if t["class"] == it["class"])
            assert err < 0.12, f"Bad item position: {it}, error={err}"

        # A direct 50 cm leg with independent simulator ground truth.
        # Aim just to the right of the first screwdriver's keep-out disk.
        start = fresh_gt()
        sx, sy, _ = _get_json("/state")["pose"]
        heading = -0.36
        _post_json("/goal", {"x": sx + 0.50 * math.cos(heading),
                             "y": sy + 0.50 * math.sin(heading), "yaw": heading})
        result = wait_dock_done(18.0)
        gt = fresh_gt()
        distance = math.hypot(gt["x"] - start["x"], gt["y"] - start["y"])
        print(f"50 cm direct goal: physical displacement={distance:.3f}m", result["scan_status"])
        _assert_no_collisions(gt, "50 cm")
        assert result["scan_status"] == "Arrived at map goal!"
        assert abs(distance - 0.50) <= 0.025

        # Verify the dashboard's actual click-to-goal path independently of
        # visual docking. Cross the eraser's direct line, then return to A.
        for x, y, yaw in [(1.48, 2.50, math.pi / 2), (1.45, 1.50, 0.20)]:
            mx, my = world_to_map(x, y)
            _post_json("/goal", {"x": mx, "y": my, "yaw": yaw - 0.20})
            result = wait_dock_done(50.0)
            gt = fresh_gt()
            _assert_no_collisions(gt, "map goal")
            error = math.hypot(gt["x"] - x, gt["y"] - y)
            heading = abs(math.remainder(gt["yaw"] - yaw, 2 * math.pi))
            print(f"Map goal ({x:.2f}, {y:.2f}) error={error:.3f}m yaw={math.degrees(heading):.1f}deg", result["scan_status"])
            assert result["scan_status"] == "Arrived at map goal!"
            assert error < 0.10 and heading < 0.20
        _post_json("/goal", {"x": 20.0, "y": 20.0})
        rejected = wait_dock_done(3)
        assert "outside known clear floor" in rejected["scan_status"]
        assert_stationary(0.5)

        # TEST 3: Go to box_1 with eraser #1 directly blocking straight path
        print("=== Running TEST 3: Go to box_1 (avoiding blocking eraser #1) ===")
        _post_json("/dock_tag", {"id": 1})
        st = wait_dock_done(55.0)
        gt = fresh_gt()
        _assert_no_collisions(gt, "TEST 3")
        b_dist, b_ang = _box_metrics(gt, 1)
        print(f"  box_1 gt: bumper_dist={b_dist:.3f}m, heading_err={b_ang:.1f}deg, min_item_clear={min(gt['item_min_clear_m']):.3f}m, status={st.get('scan_status')}")
        assert 0.05 <= b_dist <= 0.10, f"box_1 bumper dist out of range: {b_dist:.3f}m"
        assert b_ang < 15.0, f"box_1 heading error too large: {b_ang:.1f}deg"
        assert_stationary(3.0)
        print("[TEST 3 PASS] box_1 docked cleanly with 0 item/wall collisions")

        # TEST 4: Go to box_2 diagonal with eraser #2 blocking diagonal
        print("=== Running TEST 4: Go to box_2 (diagonal, avoiding eraser #2) ===")
        _post_json("/dock_tag", {"id": 2})
        st = wait_dock_done(55.0)
        gt = fresh_gt()
        _assert_no_collisions(gt, "TEST 4")
        b_dist, b_ang = _box_metrics(gt, 2)
        print(f"  box_2 gt: bumper_dist={b_dist:.3f}m, heading_err={b_ang:.1f}deg, min_item_clear={min(gt['item_min_clear_m']):.3f}m, status={st.get('scan_status')}")
        assert 0.05 <= b_dist <= 0.10, f"box_2 bumper dist out of range: {b_dist:.3f}m"
        assert b_ang < 15.0, f"box_2 heading error too large: {b_ang:.1f}deg"
        assert_stationary(2.0)
        _post_json("/dock_tag", {"id": 2})
        held = wait_dock_done(3.0)
        assert held["scan_status"].startswith("Holding at box_2"), held["scan_status"]
        assert_stationary(0.6)
        assert abs(_box_metrics(fresh_gt(), 2)[0] - b_dist) < 0.005
        print("[TEST 4 PASS] box_2 docked cleanly with 0 item/wall collisions")

        # TEST 5: Go to item: screwdriver #1 (2.15, 1.65) with gap_m=0.10
        print("=== Running TEST 5: Go to screwdriver #1 (gap_m=0.10) ===")
        sds = [t for t in _get_json("/state")["targets"] if t["class"] == "screwdriver"]
        sd1 = min(sds, key=lambda t: item_error(t, 2.15, 1.65))
        _post_json("/dock_item", {"class": "screwdriver", "x": sd1["x"], "y": sd1["y"], "gap_m": 0.10})
        st = wait_dock_done(55.0)
        gt = fresh_gt()
        _assert_no_collisions(gt, "TEST 5")
        fx_b = gt["x"] + 0.161 * math.cos(gt["yaw"])
        fy_b = gt["y"] + 0.161 * math.sin(gt["yaw"])
        i_dist = math.hypot(2.15 - fx_b, 1.65 - fy_b)
        print(f"  screwdriver #1 gt: bumper_dist={i_dist:.3f}m (target 0.10m), status={st.get('scan_status')}")
        assert 0.06 <= i_dist <= 0.16, f"screwdriver #1 gap_m=0.10 bumper dist out of range: {i_dist:.3f}m"
        assert_stationary(2.0)
        print("[TEST 5 PASS] screwdriver #1 stopped at ~10 cm cleanly")

        # TEST 6: Go to item: screwdriver #2 (0.85, 0.80) with gap_m=0.15 (duplicate class + departure backup)
        print("=== Running TEST 6: Go to screwdriver #2 (duplicate class, gap_m=0.15) ===")
        sds = [t for t in _get_json("/state")["targets"] if t["class"] == "screwdriver"]
        sd2 = min(sds, key=lambda t: item_error(t, 0.85, 0.80))
        _post_json("/dock_item", {"class": "screwdriver", "x": sd2["x"], "y": sd2["y"], "gap_m": 0.15})
        st = wait_dock_done(65.0)
        gt = fresh_gt()
        _assert_no_collisions(gt, "TEST 6")
        fx_b = gt["x"] + 0.161 * math.cos(gt["yaw"])
        fy_b = gt["y"] + 0.161 * math.sin(gt["yaw"])
        i_dist = math.hypot(0.85 - fx_b, 0.80 - fy_b)
        d_wrong = math.hypot(2.15 - fx_b, 1.65 - fy_b)
        print(f"  screwdriver #2 gt: bumper_dist={i_dist:.3f}m (target 0.15m), dist_to_sd1={d_wrong:.3f}m, status={st.get('scan_status')}")
        assert 0.09 <= i_dist <= 0.22, f"screwdriver #2 gap_m=0.15 bumper dist out of range: {i_dist:.3f}m"
        assert d_wrong > 0.60, f"Went to wrong screwdriver! d_wrong={d_wrong:.3f}m"
        assert_stationary(2.0)
        print("[TEST 6 PASS] screwdriver #2 disambiguated and approached cleanly")

        # TEST 7: Mid-dock E-STOP + Rejection + Clear Stop + Re-command box_4
        print("=== Running TEST 7: Mid-dock E-STOP + Rejection + Clear + Re-dock box_4 ===")
        _post_json("/dock_tag", {"id": 4})
        time.sleep(1.8)
        _post_json("/estop")
        time.sleep(0.4)
        st_es = _get_json("/state")
        assert st_es.get("estop") is True, "E-STOP did not latch"
        assert st_es.get("scan_active") is False, "scan_active stayed True after E-STOP"
        assert "Arrived" not in st_es.get("scan_status", ""), f"Bad status after E-STOP: {st_es.get('scan_status')}"
        assert_stationary(1.0)

        # Reject new command while E-STOP is ON
        _post_json("/dock_tag", {"id": 4})
        time.sleep(0.4)
        st_rej = _get_json("/state")
        assert st_rej.get("scan_active") is False, "Command accepted while E-STOP ON"
        assert "E-STOP" in st_rej.get("scan_status", ""), f"Expected E-STOP block status, got {st_rej.get('scan_status')}"
        assert_stationary(0.8)

        # Clear Stop & finish box_4
        _post_json("/reset")
        _post_json("/dock_tag", {"id": 4})
        st = wait_dock_done(55.0)
        gt = fresh_gt()
        _assert_no_collisions(gt, "TEST 7")
        b_dist, b_ang = _box_metrics(gt, 4)
        print(f"  box_4 gt: bumper_dist={b_dist:.3f}m, heading_err={b_ang:.1f}deg, status={st.get('scan_status')}")
        assert 0.05 <= b_dist <= 0.10, f"box_4 bumper dist out of range: {b_dist:.3f}m"
        assert b_ang < 15.0, f"box_4 heading error too large: {b_ang:.1f}deg"
        print("[TEST 7 PASS] E-STOP halt, command rejection, Clear Stop, and box_4 recovery passed")

        # TEST 8: Park at home (ID 0, back-in) with glue_stick blocking straight path
        print("=== Running TEST 8: Park at home (back-in, avoiding blocking glue_stick) ===")
        _post_json("/dock_tag", {"id": 0})
        st = wait_dock_done(65.0)
        gt = fresh_gt()
        _assert_no_collisions(gt, "TEST 8")
        hx, hy, _ = gt["stations"]["0"]["pos"]
        rx_b = gt["x"] - 0.161 * math.cos(gt["yaw"])
        ry_b = gt["y"] - 0.161 * math.sin(gt["yaw"])
        r_dist = math.hypot(hx - rx_b, hy - ry_b)
        yaw_deg = abs(math.degrees(gt["yaw"]))
        print(f"  home gt: rear_bumper_dist={r_dist:.3f}m, yaw={math.degrees(gt['yaw']):+.1f}deg (outward=0deg), status={st.get('scan_status')}")
        assert yaw_deg < 18.0, f"home park not facing outward: yaw={math.degrees(gt['yaw']):+.1f}deg"
        assert 0.06 <= r_dist <= 0.26, f"home rear bumper dist out of range: {r_dist:.3f}m"
        assert_stationary(3.0)
        print("[TEST 8 PASS] parked back-in at home cleanly with 0 collisions")

        # TEST 9: Departure from parked Home -> small_block (2.15, 0.70, gap_m=0.15)
        print("=== Running TEST 9: Depart Home -> small_block (gap_m=0.15) ===")
        sb = min([t for t in _get_json("/state")["targets"] if t["class"] == "small_block"], key=lambda t: item_error(t, 2.15, 0.70))
        _post_json("/dock_item", {"class": "small_block", "x": sb["x"], "y": sb["y"], "gap_m": 0.15})
        st = wait_dock_done(65.0)
        gt = fresh_gt()
        _assert_no_collisions(gt, "TEST 9")
        fx_b = gt["x"] + 0.161 * math.cos(gt["yaw"])
        fy_b = gt["y"] + 0.161 * math.sin(gt["yaw"])
        i_dist = math.hypot(2.15 - fx_b, 0.70 - fy_b)
        print(f"  small_block gt: bumper_dist={i_dist:.3f}m (target 0.15m), status={st.get('scan_status')}")
        assert 0.09 <= i_dist <= 0.22, f"small_block gap_m=0.15 bumper dist out of range: {i_dist:.3f}m"
        assert_stationary(2.0)

        st_final = _get_json("/state")
        _download("/map.png", "/tmp/sim_verify_map.png")
        _download("/frame.jpg", "/tmp/sim_verify_frame.jpg")
        _render_overview("/tmp/sim_verify_map.png", st_final, gt, "/tmp/sim_verify_overview.png")

        print("=== COLLISION & CLEARANCE SUMMARY ===")
        print(f"  wall_hits={gt['wall_hits']} | min_wall_m={gt['min_wall_m']:.3f}m")
        for idx, it in enumerate(gt["items"]):
            print(f"  item[{idx}] {it['class']:12s} @ ({it['pos'][0]:.2f}, {it['pos'][1]:.2f}): hits={gt['item_hits'][idx]} min_clear={gt['item_min_clear_m'][idx]:.3f}m")
        print("[TEST 9 PASS] Clean Home departure & small_block approach")
        print("=== ALL 9/9 E2E STRESS TESTS PASSED ===")
        return 0
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
