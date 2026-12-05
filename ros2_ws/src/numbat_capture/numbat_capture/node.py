"""frame_capture: republish matching colour + depth + camera_info at most ``max_rate_hz`` (#111).

Inputs (SENSOR QoS, raw/serialized): camera/color/image_raw, camera/depth/image_raw,
camera/color/camera_info. Outputs (RELIABLE, same message bytes): capture/color/image_raw,
capture/depth/image_raw, capture/color/camera_info. Every output triple shares one stamp (the
colour stamp; camera_info is restamped if no info with exactly that stamp arrived).

Used by ``tools/bag_presets.sh perception --max-rate HZ`` (and ``tools/record_frames.sh``), which
records the capture/* topics instead of the full-rate camera topics.
"""
from __future__ import annotations

import time

import rclpy
import rclpy.executors
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from numbat_capture.core import NS_PER_S, PairThrottle

SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST, depth=5)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)

DEFAULTS = {
    "max_rate_hz": 1.0,
    "max_pair_skew_ms": 20.0,
    "require_depth": True,
    "color_topic": "camera/color/image_raw",
    "depth_topic": "camera/depth/image_raw",
    "info_topic": "camera/color/camera_info",
    "out_color_topic": "capture/color/image_raw",
    "out_depth_topic": "capture/depth/image_raw",
    "out_info_topic": "capture/color/camera_info",
    "stats_period_s": 30.0,
}


class FrameCapture(Node):
    def __init__(self, node_name: str = "frame_capture", **kwargs) -> None:
        super().__init__(node_name, **kwargs)
        for name, value in DEFAULTS.items():
            # Floats accept integers too: "-p max_rate_hz:=1" must not crash the node.
            dynamic = ParameterDescriptor(dynamic_typing=isinstance(value, float))
            self.declare_parameter(name, value, dynamic)
        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.throttle = PairThrottle(
            max_rate_hz=float(p("max_rate_hz")),
            max_skew_ns=int(float(p("max_pair_skew_ms")) * 1e6),
            require_depth=bool(p("require_depth")),
        )
        self.color_pub = self.create_publisher(Image, p("out_color_topic"), RELIABLE)
        self.depth_pub = self.create_publisher(Image, p("out_depth_topic"), RELIABLE)
        self.info_pub = self.create_publisher(CameraInfo, p("out_info_topic"), RELIABLE)
        self.create_subscription(Image, p("color_topic"), self._on_color, SENSOR, raw=True)
        self.create_subscription(Image, p("depth_topic"), self._on_depth, SENSOR, raw=True)
        self.create_subscription(CameraInfo, p("info_topic"), self._on_info, SENSOR, raw=True)
        self.max_skew_seen_ns = 0
        self._t0 = time.monotonic()
        if float(p("stats_period_s")) > 0:
            self.create_timer(float(p("stats_period_s")), self.log_stats)
        self.get_logger().info(
            f"frame_capture: {p('color_topic')} + {p('depth_topic')} -> {p('out_color_topic')} "
            f"at <= {self.throttle.max_rate_hz:g} Hz (pair skew <= {p('max_pair_skew_ms'):g} ms)")

    def _on_info(self, data: bytes) -> None:
        self.throttle.add_info(data)

    def _on_color(self, data: bytes) -> None:
        for pair in self.throttle.add_color(data):
            self._publish(pair)

    def _on_depth(self, data: bytes) -> None:
        for pair in self.throttle.add_depth(data):
            self._publish(pair)

    def _publish(self, pair) -> None:
        self.max_skew_seen_ns = max(self.max_skew_seen_ns, pair.skew_ns)
        # camera_info first, so a consumer that waits for the image already has the matching info.
        if pair.info is not None:
            self.info_pub.publish(pair.info)
        if pair.depth is not None:
            self.depth_pub.publish(pair.depth)
        self.color_pub.publish(pair.color)

    def stats(self) -> dict:
        c = dict(self.throttle.counts)
        elapsed = max(1e-9, time.monotonic() - self._t0)
        c["elapsed_s"] = round(elapsed, 1)
        c["out_hz"] = round(c["pairs_out"] / elapsed, 3)
        c["max_skew_ms"] = round(self.max_skew_seen_ns / 1e6, 3)
        return c

    def log_stats(self) -> None:
        self.get_logger().info("frame_capture stats: " + ", ".join(f"{k}={v}" for k, v in self.stats().items()))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FrameCapture()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.log_stats()
        node.destroy_node()
        rclpy.try_shutdown()


__all__ = ["FrameCapture", "NS_PER_S", "main"]


if __name__ == "__main__":
    main()
