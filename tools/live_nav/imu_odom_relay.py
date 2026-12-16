#!/usr/bin/env python3
"""Fuse 76 Hz /imu orientation yaw with /odom linear.x into /odom_imu + TF.

Replaces robot_frames.launch.py so SLAM, AMCL, Nav2, and the dashboard use
drift-free IMU yaw instead of limo_base wheel-odometry yaw (which drops slow
turns due to skid-steer deadband).
"""

import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def _norm_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _quat_to_yaw(q) -> float | None:
    n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    if not math.isfinite(n2) or n2 < 1e-8:
        return None
    s = 1.0 / math.sqrt(n2)
    x, y, z, w = q.x * s, q.y * s, q.z * s, q.w * s
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _rpy_to_quat(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class ImuOdomRelay(Node):
    def __init__(self) -> None:
        super().__init__("imu_odom_relay")

        self.declare_parameter("laser_xyz_yaw", [0.10, 0.0, 0.16, 0.0])
        self.declare_parameter("camera_xyz_rpy", [0.10, 0.0, 0.174, 0.0, -0.038, 0.0])
        self.declare_parameter("rate_hz", 50.0)

        self._yaw0: float | None = None
        self._yaw: float = 0.0
        self._wz: float = 0.0
        self._vx: float = 0.0
        self._last_odom_wall: float = 0.0
        self._last_imu_wall = 0.0
        self._x: float = 0.0
        self._y: float = 0.0
        self._last_tick_wall: float = time.monotonic()

        self._tf_broadcaster = TransformBroadcaster(self)
        self._static_broadcaster = StaticTransformBroadcaster(self)
        self._publish_static_tfs()

        self._odom_pub = self.create_publisher(Odometry, "/odom_imu", 10)

        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.create_subscription(Imu, "/imu", self._on_imu, sensor_qos)
        self.create_subscription(Odometry, "/odom", self._on_odom, sensor_qos)

        rate_hz = float(self.get_parameter("rate_hz").value)
        self.create_timer(1.0 / max(rate_hz, 10.0), self._on_tick)
        self.get_logger().info(
            f"imu_odom_relay started at {rate_hz:.0f} Hz (odom_imu -> base_footprint_imu)"
        )

    def _publish_static_tfs(self) -> None:
        now = self.get_clock().now().to_msg()
        laser_p = [float(v) for v in self.get_parameter("laser_xyz_yaw").value]
        cam_p = [float(v) for v in self.get_parameter("camera_xyz_rpy").value]

        tfs = []

        t_base = TransformStamped()
        t_base.header.stamp = now
        t_base.header.frame_id = "base_footprint_imu"
        t_base.child_frame_id = "base_link_imu"
        t_base.transform.rotation.w = 1.0
        tfs.append(t_base)

        t_laser = TransformStamped()
        t_laser.header.stamp = now
        t_laser.header.frame_id = "base_link_imu"
        t_laser.child_frame_id = "laser"
        t_laser.transform.translation.x = laser_p[0]
        t_laser.transform.translation.y = laser_p[1]
        t_laser.transform.translation.z = laser_p[2]
        qx, qy, qz, qw = _rpy_to_quat(0.0, 0.0, laser_p[3])
        t_laser.transform.rotation.x = qx
        t_laser.transform.rotation.y = qy
        t_laser.transform.rotation.z = qz
        t_laser.transform.rotation.w = qw
        tfs.append(t_laser)

        t_cam = TransformStamped()
        t_cam.header.stamp = now
        t_cam.header.frame_id = "base_link_imu"
        t_cam.child_frame_id = "camera_link"
        t_cam.transform.translation.x = cam_p[0]
        t_cam.transform.translation.y = cam_p[1]
        t_cam.transform.translation.z = cam_p[2]
        qx, qy, qz, qw = _rpy_to_quat(cam_p[3], cam_p[4], cam_p[5])
        t_cam.transform.rotation.x = qx
        t_cam.transform.rotation.y = qy
        t_cam.transform.rotation.z = qz
        t_cam.transform.rotation.w = qw
        tfs.append(t_cam)

        self._static_broadcaster.sendTransform(tfs)

    def _on_imu(self, msg: Imu) -> None:
        raw_yaw = _quat_to_yaw(msg.orientation)
        if raw_yaw is not None:
            if self._yaw0 is None:
                self._yaw0 = raw_yaw
                self.get_logger().info(f"Initial IMU yaw locked at {math.degrees(raw_yaw):.2f} deg")
            self._last_imu_wall = time.monotonic()
            self._yaw = _norm_angle(raw_yaw - self._yaw0)
        self._wz = float(msg.angular_velocity.z)

    def _on_odom(self, msg: Odometry) -> None:
        self._vx = float(msg.twist.twist.linear.x)
        self._last_odom_wall = time.monotonic()

    def _on_tick(self) -> None:
        now_wall = time.monotonic()
        dt = max(0.0, min(0.2, now_wall - self._last_tick_wall))
        self._last_tick_wall = now_wall

        if now_wall - min(self._last_odom_wall, self._last_imu_wall) > 0.25:
            return
        vx = self._vx
        self._x += vx * math.cos(self._yaw) * dt
        self._y += vx * math.sin(self._yaw) * dt

        stamp = self.get_clock().now().to_msg()
        qz = math.sin(self._yaw * 0.5)
        qw = math.cos(self._yaw * 0.5)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "odom_imu"
        tf_msg.child_frame_id = "base_footprint_imu"
        tf_msg.transform.translation.x = self._x
        tf_msg.transform.translation.y = self._y
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self._tf_broadcaster.sendTransform(tf_msg)

        odom_msg = Odometry()
        odom_msg.header.stamp = stamp
        odom_msg.header.frame_id = "odom_imu"
        odom_msg.child_frame_id = "base_footprint_imu"
        odom_msg.pose.pose.position.x = self._x
        odom_msg.pose.pose.position.y = self._y
        odom_msg.pose.pose.orientation.z = qz
        odom_msg.pose.pose.orientation.w = qw
        odom_msg.twist.twist.linear.x = vx
        odom_msg.twist.twist.angular.z = self._wz
        self._odom_pub.publish(odom_msg)


def main() -> None:
    rclpy.init()
    node = ImuOdomRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
