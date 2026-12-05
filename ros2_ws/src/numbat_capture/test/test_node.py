"""frame_capture against the mock camera at 30 Hz: <= 1 Hz output, colour/depth/info share stamps (#111)."""
from __future__ import annotations

import threading
import time

from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from conftest import wait_for

RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)


def stamp_ns(msg) -> int:
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def test_capture_throttles_mock_camera(ros):
    from numbat_capture.node import FrameCapture
    from numbat_mock.camera_replay import CameraReplay

    cam = ros.add(CameraReplay(parameter_overrides=[
        Parameter("rate_hz", value=30.0), Parameter("width", value=64), Parameter("height", value=40),
        Parameter("delay_ms", value=0.0)]))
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

    assert wait_for(lambda: len(got["color"]) >= 6, timeout=20.0), got
    time.sleep(0.3)  # let the last triple's other messages arrive
    with lock:
        colors, depths, infos = list(got["color"]), set(got["depth"]), set(got["info"])
    # The first triple may predate discovery of our subscribers (or the first camera_info): skip it.
    missing = [(s, s in depths, s in infos) for s in colors[1:-1] if s not in depths or s not in infos]
    assert not missing, (missing, colors, sorted(depths), sorted(infos))
    gaps = [b - a for a, b in zip(colors, colors[1:])]
    assert min(gaps) >= 500_000_000, gaps  # 2 Hz limit, by capture stamp
    stats = cap.stats()
    assert stats["color_in"] > 5 * stats["pairs_out"]  # the camera really ran faster than the limit
    assert stats["max_skew_ms"] == 0.0  # the mock stamps colour and depth identically
    assert cam.published > 0


def test_integer_rate_parameter_accepted(ros):
    """bag_presets.sh passes "-p max_rate_hz:=1"; that arrives as an INTEGER parameter."""
    from numbat_capture.node import FrameCapture

    cap = ros.add(FrameCapture(node_name="frame_capture_int", parameter_overrides=[
        Parameter("max_rate_hz", value=1), Parameter("max_pair_skew_ms", value=15),
        Parameter("stats_period_s", value=0.0)]))
    assert cap.throttle.period_ns == 1_000_000_000
    assert cap.throttle.max_skew_ns == 15_000_000
