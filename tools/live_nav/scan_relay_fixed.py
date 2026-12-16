#!/usr/bin/env python3
"""Fixed LaserScan relay: rotates /limo/scan 180 deg to base_link (preserving CCW), resamples to 720 beams."""
from __future__ import annotations

import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

N_BEAMS = 720
OUT_MIN = -math.pi
OUT_MAX = math.pi
OUT_INC = (OUT_MAX - OUT_MIN) / (N_BEAMS - 1)


class ScanRelayFixed(Node):
    def __init__(self) -> None:
        super().__init__("scan_relay_fixed")
        self.pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/limo/scan", self._on_scan, qos_profile_sensor_data)
        self.get_logger().info("scan_relay_fixed: /limo/scan -> /scan (180deg rotated, CCW preserved, N=720)")

    def _on_scan(self, msg: LaserScan) -> None:
        m = len(msg.ranges)
        if m < 2 or msg.angle_increment == 0.0:
            return

        out = LaserScan()
        now_ns = self.get_clock().now().nanoseconds
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if (now_ns - stamp_ns) > 300_000_000:
            clamped_ns = max(0, now_ns - 120_000_000)
            out.header.stamp.sec = int(clamped_ns // 1_000_000_000)
            out.header.stamp.nanosec = int(clamped_ns % 1_000_000_000)
        else:
            out.header.stamp = msg.header.stamp
        out.header.frame_id = "laser"

        out.angle_min = OUT_MIN
        out.angle_max = OUT_MAX
        out.angle_increment = OUT_INC
        out.range_min = 0.12
        out.range_max = 12.0
        out.scan_time = msg.scan_time
        out.time_increment = (msg.scan_time / N_BEAMS) if msg.scan_time > 0.0 else 0.0

        ranges_in = msg.ranges
        a0 = msg.angle_min
        da = msg.angle_increment
        ranges_out = [0.0] * N_BEAMS

        for i in range(N_BEAMS):
            th_out = OUT_MIN + i * OUT_INC
            th_raw = math.atan2(math.sin(th_out + math.pi), math.cos(th_out + math.pi))
            j = int(round((th_raw - a0) / da)) % m
            r = float(ranges_in[j])
            if (
                (0.0 < r < 0.35 and abs(th_out) >= (math.pi - 1.15))
                or r < 0.14
                or not math.isfinite(r)
                or r > 12.0
            ):
                r = 0.0
            ranges_out[i] = r

        out.ranges = ranges_out
        out.intensities = []
        self.pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ScanRelayFixed()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
