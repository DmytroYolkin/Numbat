"""LaserScan relay for the LIMO lab image (#208): the YDLidar driver publishes /limo_cobot_3363/scan in frame
limo_cobot_3363/laser_frame (EC-06, #136); SLAM, AMCL and Nav2 read /scan in frame `laser` (DEC-004 tree).

  ros2 run numbat_nav scan_relay --ros-args -p input:=/limo_cobot_3363/scan
"""
from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


class ScanRelay(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("scan_relay", **kwargs)
        self.declare_parameter("input", "/limo_cobot_3363/scan")
        self.declare_parameter("output", "/scan")
        self.declare_parameter("frame_id", "laser")
        self.declare_parameter("fixed_size", 720)
        self.declare_parameter("self_mask_radius_m", 0.35)
        self.declare_parameter("self_mask_half_angle_rad", 1.1)
        self.frame = str(self.get_parameter("frame_id").value)
        self.fixed_size = int(self.get_parameter("fixed_size").value)
        self.self_mask_radius_m = float(self.get_parameter("self_mask_radius_m").value)
        self.self_mask_half_angle_rad = float(self.get_parameter("self_mask_half_angle_rad").value)
        self.count = 0
        self.pub = self.create_publisher(LaserScan, str(self.get_parameter("output").value), qos_profile_sensor_data)
        self.create_subscription(LaserScan, str(self.get_parameter("input").value), self._on_scan,
                                 qos_profile_sensor_data)
        self.get_logger().info(f"scan_relay: {self.get_parameter('input').value} -> "
                               f"{self.get_parameter('output').value} (frame {self.frame})")

    def _on_scan(self, msg: LaserScan) -> None:
        msg.header.frame_id = self.frame
        if self.fixed_size > 1 and len(msg.ranges) > 1:
            n = self.fixed_size
            m = len(msg.ranges)
            scale = (m - 1) / (n - 1)
            msg.ranges = [msg.ranges[round(i * scale)] for i in range(n)]
            if len(msg.intensities) == m:
                msg.intensities = [msg.intensities[round(i * scale)] for i in range(n)]
            else:
                msg.intensities = []
            msg.angle_increment = (msg.angle_max - msg.angle_min) / (n - 1)
            if msg.scan_time > 0.0:
                msg.time_increment = msg.scan_time / n
        if self.self_mask_radius_m > 0.0 and self.self_mask_half_angle_rad > 0.0:
            r_max = self.self_mask_radius_m
            a_max = self.self_mask_half_angle_rad
            a0, da = msg.angle_min, msg.angle_increment
            msg.ranges = [
                0.0 if (0.0 < r < r_max and abs(a0 + i * da) <= a_max) else r
                for i, r in enumerate(msg.ranges)
            ]
        self.pub.publish(msg)
        self.count += 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ScanRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
