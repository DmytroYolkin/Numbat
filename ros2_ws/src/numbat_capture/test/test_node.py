"""Frame capture rate limiting and synchronized output with synthetic camera stamps."""
from __future__ import annotations

import threading

from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from conftest import wait_for
from test_core import image, info, MS

RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)


def stamp_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def test_capture_throttles_mock_camera(ros):
    from numbat_capture.node import FrameCapture

    cap = ros.add(FrameCapture(parameter_overrides=[
        Parameter("max_rate_hz", value=2.0), Parameter("stats_period_s", value=0.0)]))

    lock = threading.Lock()
    got = {"color": [], "depth": [], "info": []}

    def keep(kind):
        def cb(msg):
            with lock:
                got[kind].append(stamp_ns(msg))
        return cb

    ros.node.create_subscription(Image, "capture/color/image_raw", keep("color"), RELIABLE)
    ros.node.create_subscription(Image, "capture/depth/image_raw", keep("depth"), RELIABLE)
    ros.node.create_subscription(CameraInfo, "capture/color/camera_info", keep("info"), RELIABLE)

    publishers = (cap.color_pub, cap.depth_pub, cap.info_pub)
    assert wait_for(lambda: all(pub.get_subscription_count() for pub in publishers), timeout=10.0)
    start = 10_000 * MS
    stamps = [start + i * 250 * MS for i in range(5)]
    for stamp in stamps:
        cap._on_info(info(stamp))
        cap._on_color(image(stamp, "c"))
        cap._on_depth(image(stamp, "d"))

    expected = stamps[::2]  # 4 Hz input, 2 Hz limit, including the exact boundary.
    assert wait_for(lambda: all(len(stream) >= len(expected) for stream in got.values()), timeout=10.0), got
    with lock:
        assert all(stream == expected for stream in got.values()), got
    stats = cap.stats()
    assert stats["color_in"] == len(stamps)
    assert stats["pairs_out"] == len(expected)
    assert stats["max_skew_ms"] == 0.0  # the mock stamps colour and depth identically


def test_integer_rate_parameter_accepted(ros):
    """bag_presets.sh passes "-p max_rate_hz:=1"; that arrives as an INTEGER parameter."""
    from numbat_capture.node import FrameCapture

    cap = ros.add(FrameCapture(node_name="frame_capture_int", parameter_overrides=[
        Parameter("max_rate_hz", value=1), Parameter("max_pair_skew_ms", value=15),
        Parameter("stats_period_s", value=0.0)]))
    assert cap.throttle.period_ns == 1_000_000_000
    assert cap.throttle.max_skew_ns == 15_000_000
