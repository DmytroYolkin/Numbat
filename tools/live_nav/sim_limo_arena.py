#!/usr/bin/env python3
"""Hardware-in-the-loop ROS 2 simulator for AgileX LIMO + 3x3m cardboard arena.

Reproduces:
- Uneven 3.00 x 3.025 m cardboard arena walls
- Counterclockwise, 180-deg rotated YDLidar (/limo/scan, 670 rays, rear arm self-hits)
- limo_base 0.1 deg/tick IMU yaw deadband in /odom vs un-deadbanded /imu.orientation
- Orbbec DaBai RGB + Depth + YOLO DetectionArray + OpenCV tag36h11 (50 mm) AprilTags
"""
from __future__ import annotations

import argparse
import json
import math
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from numbat_interfaces.msg import Detection, DetectionArray
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from std_msgs.msg import Header, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

WALL_SEGS = [
    ((0.0, 0.0), (3.00, 0.0)),       # south
    ((3.00, 0.0), (3.00, 2.995)),    # east
    ((3.00, 2.995), (0.0, 3.025)),   # north (tilted 3 cm)
    ((0.0, 3.025), (0.0, 0.0)),      # west
]
WALL_H = 0.42

STATIONS = {
    0: {"name": "home", "pos": (0.05, 1.50, 0.09), "normal": (1.0, 0.0, 0.0)},
    1: {"name": "box_1", "pos": (1.50, 2.94, 0.09), "normal": (0.0, -1.0, 0.0)},
    2: {"name": "box_2", "pos": (2.94, 2.10, 0.09), "normal": (-1.0, 0.0, 0.0)},
    3: {"name": "box_3", "pos": (2.94, 0.90, 0.09), "normal": (-1.0, 0.0, 0.0)},
    4: {"name": "box_4", "pos": (1.50, 0.06, 0.09), "normal": (0.0, 1.0, 0.0)},
}

ITEMS = [
    {"class": "eraser", "pos": (1.48, 2.08, 0.015), "bgr": (220, 0, 255), "r": 0.030},
    {"class": "glue_stick", "pos": (0.95, 1.50, 0.015), "bgr": (255, 140, 0), "r": 0.030},
    {"class": "screwdriver", "pos": (2.15, 1.65, 0.015), "bgr": (0, 120, 255), "r": 0.035},
    {"class": "screwdriver", "pos": (0.85, 0.80, 0.015), "bgr": (0, 120, 255), "r": 0.035},
    {"class": "small_block", "pos": (2.15, 0.70, 0.015), "bgr": (0, 200, 0), "r": 0.025},
    {"class": "eraser", "pos": (2.15, 2.35, 0.015), "bgr": (220, 0, 255), "r": 0.030},
]

CAM_W, CAM_H = 640, 480
FX, FY, CX, CY = 520.0, 520.0, 320.0, 240.0
TAG_SIZE_M = 0.050
TAG_BORDER_M = 0.0075


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return qx, qy, qz, qw


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(pitch: float) -> np.ndarray:
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _make_tag_texture(dictionary, tid: int, px_inner: int = 120) -> np.ndarray:
    """Create 8-bit BGR AprilTag texture with white quiet border (tag inner = 50mm, border = 7.5mm)."""
    if hasattr(cv2.aruco, "generateImageMarker"):
        inner = cv2.aruco.generateImageMarker(dictionary, tid, px_inner)
    else:
        inner = cv2.aruco.drawMarker(dictionary, tid, px_inner)
    border = int(round(px_inner * (TAG_BORDER_M / TAG_SIZE_M)))
    full = np.full((px_inner + 2 * border, px_inner + 2 * border), 255, dtype=np.uint8)
    full[border:border + px_inner, border:border + px_inner] = inner
    return cv2.cvtColor(full, cv2.COLOR_GRAY2BGR)


class SimLimoArena(Node):
    def __init__(self, use_deadband: bool = True) -> None:
        super().__init__("sim_limo_arena")
        self.use_deadband = use_deadband
        self.bridge = CvBridge()

        # True robot state in world
        self.x = 1.45
        self.y = 1.50
        self.yaw = 0.20

        # Odom state (with optional limo_driver 0.1 deg/tick IMU deadband)
        self.odom_x = self.x
        self.odom_y = self.y
        self.odom_yaw_deg = math.degrees(self.yaw)
        self.imu_last_deg = math.degrees(self.yaw)

        self.cmd_vx = 0.0
        self.cmd_wz = 0.0
        self.cmd_t = 0.0
        self.last_phys_t = time.monotonic()

        # Exact footprint collision & clearance telemetry
        self.wall_hits = 0
        self.min_wall_m = 9.9
        self.item_hits = [0] * len(ITEMS)
        self.item_min_clear = [9.9] * len(ITEMS)

        # Precompute camera ray directions in optical frame (normalized by Z=1)
        u_grid, v_grid = np.meshgrid(np.arange(CAM_W, dtype=np.float32), np.arange(CAM_H, dtype=np.float32))
        self.ray_opt = np.stack([(u_grid - CX) / FX, (v_grid - CY) / FY, np.ones_like(u_grid)], axis=-1)  # (H, W, 3)

        # Static transform camera_link -> camera_color_optical_frame
        self.R_cam_opt = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        self.t_cam_opt = np.array([0.0, -0.03, 0.0], dtype=np.float64)
        self.R_base_cam = _rot_y(-0.038)
        self.t_base_cam = np.array([0.10, 0.0, 0.174], dtype=np.float64)

        if hasattr(cv2.aruco, "getPredefinedDictionary"):
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        else:
            aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)
        self.tag_textures = {tid: _make_tag_texture(aruco_dict, tid) for tid in STATIONS}

        # Precompute laser raw angles (670 rays, -pi..pi)
        self.n_scan = 670
        self.raw_angles = np.linspace(-math.pi, math.pi, self.n_scan, endpoint=True)

        # Publishers & subscribers
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.tf_br = TransformBroadcaster(self)
        self.static_br = StaticTransformBroadcaster(self)

        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self.pub_imu = self.create_publisher(Imu, "/imu", qos_profile_sensor_data)
        self.pub_scan = self.create_publisher(LaserScan, "/limo/scan", qos_profile_sensor_data)
        self.pub_rgb = self.create_publisher(Image, "/camera/color/image_raw", qos_profile_sensor_data)
        self.pub_depth = self.create_publisher(Image, "/camera/depth/image_raw", qos_profile_sensor_data)
        self.pub_info = self.create_publisher(CameraInfo, "/camera/color/camera_info", qos_profile_sensor_data)
        self.pub_dets = self.create_publisher(DetectionArray, "/detections", qos_profile_sensor_data)
        self.pub_gt = self.create_publisher(String, "/sim/ground_truth", latched)

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)

        self._publish_static_tfs()
        self.create_timer(0.02, self._tick_physics)   # 50 Hz odom + TF
        self.create_timer(1.0 / 90.0, self._tick_imu) # 90 Hz IMU
        self.create_timer(1.0 / 6.0, self._tick_scan) # 6 Hz YDLidar
        self.create_timer(1.0 / 8.0, self._tick_cam)  # 8 Hz camera + YOLO
        self.create_timer(0.1, self._tick_gt)         # 10 Hz ground truth
        self.get_logger().info(f"sim_limo_arena ready (deadband={self.use_deadband})")

    def _publish_static_tfs(self):
        now = self.get_clock().now().to_msg()
        t1 = TransformStamped()
        t1.header.stamp = now
        t1.header.frame_id = "camera_link"
        t1.child_frame_id = "camera_color_optical_frame"
        t1.transform.translation.y = -0.03
        qx, qy, qz, qw = _quat_from_rpy(-math.pi / 2.0, 0.0, -math.pi / 2.0)
        t1.transform.rotation.x, t1.transform.rotation.y, t1.transform.rotation.z, t1.transform.rotation.w = qx, qy, qz, qw

        t2 = TransformStamped()
        t2.header.stamp = now
        t2.header.frame_id = "limo/base_link"
        t2.child_frame_id = "limo/laser_frame"
        t2.transform.translation.z = 0.02
        t2.transform.rotation.w = 1.0
        self.static_br.sendTransform([t1, t2])

    def _on_cmd(self, msg: Twist):
        self.cmd_vx = max(-0.35, min(0.35, float(msg.linear.x)))
        self.cmd_wz = max(-1.0, min(1.0, float(msg.angular.z)))
        self.cmd_t = time.monotonic()

    def _tick_physics(self):
        now_m = time.monotonic()
        dt = max(0.0, min(0.1, now_m - self.last_phys_t))
        self.last_phys_t = now_m

        if (now_m - self.cmd_t) > 0.4:
            vx, wz = 0.0, 0.0
        else:
            vx, wz = self.cmd_vx, self.cmd_wz

        self.yaw = math.atan2(math.sin(self.yaw + wz * dt), math.cos(self.yaw + wz * dt))
        nx = self.x + vx * math.cos(self.yaw) * dt
        ny = self.y + vx * math.sin(self.yaw) * dt

        # Check exact 4-corner chassis footprint vs uneven walls & all floor items
        cy_w, sy_w = math.cos(self.yaw), math.sin(self.yaw)
        w_min = 9.9
        hit_wall = False
        for lx_c, ly_c in ((0.161, 0.110), (0.161, -0.110), (-0.161, 0.110), (-0.161, -0.110)):
            wx_c = nx + lx_c * cy_w - ly_c * sy_w
            wy_c = ny + lx_c * sy_w + ly_c * cy_w
            for (x1, y1), (x2, y2) in WALL_SEGS:
                sx_e, sy_e = x2 - x1, y2 - y1
                l2 = sx_e * sx_e + sy_e * sy_e
                t_p = max(0.0, min(1.0, ((wx_c - x1) * sx_e + (wy_c - y1) * sy_e) / l2))
                d_w = math.hypot(wx_c - (x1 + t_p * sx_e), wy_c - (y1 + t_p * sy_e))
                if d_w < w_min:
                    w_min = d_w
                # Outward normal of CCW/CW? Check bounds against arena polygon
            if wx_c <= 0.01 or wx_c >= 2.99 or wy_c <= 0.01 or wy_c >= 2.995:
                hit_wall = True
        self.min_wall_m = min(self.min_wall_m, w_min)
        if hit_wall or w_min < 0.01:
            self.wall_hits += 1

        for idx, it in enumerate(ITEMS):
            dx_i = it["pos"][0] - nx
            dy_i = it["pos"][1] - ny
            lx_i = dx_i * cy_w + dy_i * sy_w
            ly_i = -dx_i * sy_w + dy_i * cy_w
            gx_i = max(abs(lx_i) - 0.161, 0.0)
            gy_i = max(abs(ly_i) - 0.110, 0.0)
            clr = math.hypot(gx_i, gy_i) - it["r"]
            if clr < self.item_min_clear[idx]:
                self.item_min_clear[idx] = clr
            if clr <= 0.0:
                self.item_hits[idx] += 1

        self.x = max(0.18, min(2.82, nx))
        self.y = max(0.18, min(2.82, ny))

        # Reproduce limo_driver.cpp 0.1 deg/tick IMU yaw deadband
        true_deg = math.degrees(self.yaw)
        delta_deg = (true_deg - self.imu_last_deg + 180.0) % 360.0 - 180.0
        if self.use_deadband and abs(delta_deg) < 0.1:
            delta_deg = 0.0
        else:
            self.imu_last_deg = true_deg
        self.odom_yaw_deg += delta_deg
        oyaw = math.radians(self.odom_yaw_deg)
        self.odom_x += vx * math.cos(oyaw) * dt
        self.odom_y += vx * math.sin(oyaw) * dt

        stamp = self.get_clock().now().to_msg()
        _, _, qz, qw = _quat_from_rpy(0.0, 0.0, oyaw)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "odom"
        tf_msg.child_frame_id = "base_link"
        tf_msg.transform.translation.x = self.odom_x
        tf_msg.transform.translation.y = self.odom_y
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self.tf_br.sendTransform(tf_msg)

        od = Odometry()
        od.header.stamp = stamp
        od.header.frame_id = "odom"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x = self.odom_x
        od.pose.pose.position.y = self.odom_y
        od.pose.pose.orientation.z = qz
        od.pose.pose.orientation.w = qw
        od.twist.twist.linear.x = vx
        od.twist.twist.angular.z = wz
        self.pub_odom.publish(od)

    def _tick_imu(self):
        im = Imu()
        im.header.stamp = self.get_clock().now().to_msg()
        im.header.frame_id = "imu_link"
        wz = self.cmd_wz if (time.monotonic() - self.cmd_t) <= 0.4 else 0.0
        _, _, qz, qw = _quat_from_rpy(0.0, 0.0, self.yaw)
        im.orientation.z = qz
        im.orientation.w = qw
        im.angular_velocity.z = wz
        im.linear_acceleration.z = 9.81
        self.pub_imu.publish(im)

    def _raycast_walls(self, ox: float, oy: float, dx: float, dy: float) -> float:
        best_t = 12.0
        for (x1, y1), (x2, y2) in WALL_SEGS:
            sx, sy = x2 - x1, y2 - y1
            denom = dx * sy - dy * sx
            if abs(denom) < 1e-9:
                continue
            rx, ry = x1 - ox, y1 - oy
            t = (rx * sy - ry * sx) / denom
            u = (rx * dy - ry * dx) / denom
            if t > 0.02 and 0.0 <= u <= 1.0 and t < best_t:
                best_t = t
        return best_t

    def _tick_scan(self):
        lx = self.x + 0.10 * math.cos(self.yaw)
        ly = self.y + 0.10 * math.sin(self.yaw)
        ranges = [0.0] * self.n_scan
        for i, th_raw in enumerate(self.raw_angles):
            # Simulate rear arm-mast self-hits around raw 0 deg (back of base_link)
            if abs(th_raw) <= 0.60:
                ranges[i] = 0.14
                continue
            # 180-deg rotated CCW YDLidar convention (ydlidar.yaml: reversion=true, inverted=true): theta_true_base = wrap(th_raw + pi)
            th_base = math.atan2(math.sin(th_raw + math.pi), math.cos(th_raw + math.pi))
            ang_w = self.yaw + th_base
            ranges[i] = float(self._raycast_walls(lx, ly, math.cos(ang_w), math.sin(ang_w)))

        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "limo/laser_frame"
        msg.angle_min = -math.pi
        msg.angle_max = math.pi
        msg.angle_increment = (2.0 * math.pi) / (self.n_scan - 1)
        msg.scan_time = 1.0 / 6.0
        msg.time_increment = msg.scan_time / self.n_scan
        msg.range_min = 0.10
        msg.range_max = 64.0
        msg.ranges = ranges
        self.pub_scan.publish(msg)

    def _cam_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        R_wb = _rot_z(self.yaw)
        t_wb = np.array([self.x, self.y, 0.0], dtype=np.float64)
        R_wc = R_wb @ self.R_base_cam
        t_wc = R_wb @ self.t_base_cam + t_wb
        R_wo = R_wc @ self.R_cam_opt
        t_wo = R_wc @ self.t_cam_opt + t_wc
        return R_wo, t_wo

    def _tick_cam(self):
        stamp = self.get_clock().now().to_msg()
        R_wo, t_wo = self._cam_world_pose()
        R_ow = R_wo.T

        # Vectorized ray directions in world frame: (H, W, 3)
        dirs_w = self.ray_opt @ R_wo.T  # (H, W, 3)
        ox, oy, oz = float(t_wo[0]), float(t_wo[1]), float(t_wo[2])

        # Intersect with floor plane z = 0
        dz = dirs_w[..., 2]
        t_floor = np.where(dz < -1e-4, -oz / np.where(dz < -1e-4, dz, -1.0), 99.0)
        best_t = np.where((t_floor > 0.05) & (t_floor < 15.0), t_floor, 99.0)
        is_wall = np.zeros((CAM_H, CAM_W), dtype=bool)

        # Intersect with 4 vertical cardboard walls (0 <= z <= WALL_H)
        dx = dirs_w[..., 0]
        dy = dirs_w[..., 1]
        for (x1, y1), (x2, y2) in WALL_SEGS:
            sx, sy = x2 - x1, y2 - y1
            denom = dx * sy - dy * sx
            valid_d = np.abs(denom) > 1e-6
            safe_d = np.where(valid_d, denom, 1.0)
            rx, ry = x1 - ox, y1 - oy
            t_w = (rx * sy - ry * sx) / safe_d
            u_w = (rx * dy - ry * dx) / safe_d
            z_w = oz + t_w * dz
            hit = valid_d & (t_w > 0.05) & (u_w >= 0.0) & (u_w <= 1.0) & (z_w >= 0.0) & (z_w <= WALL_H) & (t_w < best_t)
            best_t = np.where(hit, t_w, best_t)
            is_wall = is_wall | hit

        # Compute planar Z depth in optical frame (ray_opt[..., 2] == 1, so t == Z_opt!)
        z_opt = np.where(best_t < 15.0, best_t, 0.0)

        # Render BGR scene
        img = np.full((CAM_H, CAM_W, 3), (235, 235, 235), dtype=np.uint8)
        floor_mask = (~is_wall) & (z_opt > 0.0)
        img[floor_mask] = (205, 208, 205)
        img[is_wall] = (130, 165, 195)  # cardboard tan

        # Draw AprilTag boxes & perspective-warped tag36h11 markers
        for tid, st in STATIONS.items():
            px, py, pz = st["pos"]
            nx, ny, nz = st["normal"]
            p_tag = np.array([px, py, pz], dtype=np.float64)
            # Only render if facing camera
            if float(np.dot(t_wo - p_tag, np.array([nx, ny, nz]))) <= 0.02:
                continue
            p_opt = R_ow @ (p_tag - t_wo)
            if p_opt[2] <= 0.16 or p_opt[2] > 4.2:
                continue
            # Tag local axes in world: right_w = normal x +Z_world, up_w = +Z_world
            n_vec = np.array([nx, ny, 0.0], dtype=np.float64)
            up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            right_w = np.cross(up_w, n_vec)
            half = 0.5 * TAG_SIZE_M + TAG_BORDER_M
            corners_w = [
                p_tag - half * right_w + half * up_w,
                p_tag + half * right_w + half * up_w,
                p_tag + half * right_w - half * up_w,
                p_tag - half * right_w - half * up_w,
            ]
            pts2d = []
            ok_proj = True
            for cw in corners_w:
                co = R_ow @ (cw - t_wo)
                if co[2] <= 0.08:
                    ok_proj = False
                    break
                pts2d.append([FX * co[0] / co[2] + CX, FY * co[1] / co[2] + CY])
            if not ok_proj:
                continue
            dst_pts = np.array(pts2d, dtype=np.float32)
            tex = self.tag_textures[tid]
            th, tw = tex.shape[:2]
            src_pts = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
            H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(tex, H_mat, (CAM_W, CAM_H), flags=cv2.INTER_NEAREST)
            mask = np.zeros((CAM_H, CAM_W), dtype=np.uint8)
            cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
            img[mask > 0] = warped[mask > 0]

        # Draw floor items & publish DetectionArray
        det_arr = DetectionArray()
        det_arr.header = Header(stamp=stamp, frame_id="camera_color_optical_frame")
        det_arr.image_width = CAM_W
        det_arr.image_height = CAM_H
        det_arr.model = "sim-yolo26n-seg"
        det_arr.inference_ms = 12.0

        for it in ITEMS:
            p_it = np.array(it["pos"], dtype=np.float64)
            co = R_ow @ (p_it - t_wo)
            if co[2] <= 0.25 or co[2] > 3.2:
                continue
            u = FX * co[0] / co[2] + CX
            v = FY * co[1] / co[2] + CY
            rad_px = max(6.0, FX * it["r"] / co[2])
            x1, y1 = int(round(u - rad_px)), int(round(v - 0.7 * rad_px))
            x2, y2 = int(round(u + rad_px)), int(round(v + 0.7 * rad_px))
            if x2 <= 8 or x1 >= CAM_W - 8 or y2 <= 8 or y1 >= CAM_H - 8:
                continue
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(CAM_W, x2), min(CAM_H, y2)
            if cx2 - cx1 < 6 or cy2 - cy1 < 6:
                continue
            cv2.rectangle(img, (cx1, cy1), (cx2, cy2), it["bgr"], -1)
            z_op = float(co[2])
            z_op = float(co[2])
            z_opt[cy1:cy2, cx1:cx2] = np.minimum(z_opt[cy1:cy2, cx1:cx2], z_op)

            det = Detection()
            det.object_class = it["class"]
            det.score = 0.90
            det.x_min, det.y_min, det.x_max, det.y_max = float(cx1), float(cy1), float(cx2), float(cy2)
            mw, mh = max(1, cx2 - cx1), max(1, cy2 - cy1)
            mask_img = np.full((mh, mw), 255, dtype=np.uint8)
            det.mask = self.bridge.cv2_to_imgmsg(mask_img, encoding="mono8")
            det_arr.detections.append(det)

        # Depth blind zone (< 0.30 m -> 0 mm)
        depth_mm = np.where((z_opt >= 0.30) & (z_opt < 10.0), z_opt * 1000.0, 0.0).astype(np.uint16)

        info = CameraInfo()
        info.header = Header(stamp=stamp, frame_id="camera_color_optical_frame")
        info.width, info.height = CAM_W, CAM_H
        info.k = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
        info.p = [FX, 0.0, CX, 0.0, 0.0, FY, CY, 0.0, 0.0, 0.0, 1.0, 0.0]

        rgb_msg = self.bridge.cv2_to_imgmsg(img, encoding="bgr8")
        rgb_msg.header = info.header
        dep_msg = self.bridge.cv2_to_imgmsg(depth_mm, encoding="16UC1")
        dep_msg.header = info.header

        self.pub_info.publish(info)
        self.pub_rgb.publish(rgb_msg)
        self.pub_depth.publish(dep_msg)
        self.pub_dets.publish(det_arr)

    def _tick_gt(self):
        payload = {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "yaw": round(self.yaw, 4),
            "wall_hits": int(self.wall_hits),
            "min_wall_m": round(float(self.min_wall_m), 4),
            "item_hits": [int(h) for h in self.item_hits],
            "item_min_clear_m": [round(float(c), 4) for c in self.item_min_clear],
            "stations": {str(k): {"name": v["name"], "pos": v["pos"], "normal": v["normal"]} for k, v in STATIONS.items()},
            "items": [{"class": i["class"], "pos": i["pos"]} for i in ITEMS],
        }
        self.pub_gt.publish(String(data=json.dumps(payload)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-deadband", action="store_true", help="Disable limo_driver 0.1 deg/tick IMU deadband")
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = SimLimoArena(use_deadband=not args.no_deadband)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
