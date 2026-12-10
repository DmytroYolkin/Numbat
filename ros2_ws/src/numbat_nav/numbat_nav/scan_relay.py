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
        self.frame = str(self.get_parameter("frame_id").value)
        self.count = 0
        self.pub = self.create_publisher(LaserScan, str(self.get_parameter("output").value), qos_profile_sensor_data)
        self.create_subscription(LaserScan, str(self.get_parameter("input").value), self._on_scan,
                                 qos_profile_sensor_data)
        self.get_logger().info(f"scan_relay: {self.get_parameter('input').value} -> "
                               f"{self.get_parameter('output').value} (frame {self.frame})")

    def _on_scan(self, msg: LaserScan) -> None:
        msg.header.frame_id = self.frame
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
