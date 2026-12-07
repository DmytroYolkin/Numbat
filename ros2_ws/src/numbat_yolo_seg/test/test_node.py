"""ROS 2 integration tests for yolo_seg with numbat_mock CameraReplay (#41)."""
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pytest
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_srvs.srv import SetBool

from conftest import wait_for
from numbat_interfaces.msg import DetectionArray
from numbat_mock.camera_replay import CameraReplay, make_image
from numbat_yolo_seg.node import YoloSegNode

ROOT = Path(__file__).resolve().parents[4]
SENSOR = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)


def _setup_node(ros, *, rate_hz=10.0, delay_ms=0.0, replay_rate_hz=20.0, start_paused=False):
    seen = []
    cam_stamps = []
    ros.node.create_subscription(DetectionArray, "detections", seen.append, SENSOR)
    ros.node.create_subscription(Image, "camera/color/image_raw", lambda m: cam_stamps.append(m.header.stamp), SENSOR)
    node = ros.add(YoloSegNode(parameter_overrides=[
        Parameter("config_dir", value=str(ROOT / "config")),
        Parameter("backend", value="mock"),
        Parameter("rate_hz", value=float(rate_hz)),
        Parameter("start_paused", value=bool(start_paused)),
    ]))
    replay = ros.add(CameraReplay(parameter_overrides=[
        Parameter("rate_hz", value=float(replay_rate_hz)),
        Parameter("publish_depth", value=False),
        Parameter("delay_ms", value=float(delay_ms)),
    ]))
    pause_cli = ros.node.create_client(SetBool, "yolo_seg/set_paused")
    assert pause_cli.wait_for_service(timeout_sec=5.0)
    return node, replay, seen, cam_stamps, pause_cli


def test_replayed_images_publish_detections_with_capture_stamps(ros):
    node, _, seen, cam_stamps, _ = _setup_node(ros, rate_hz=10.0, replay_rate_hz=20.0)
    assert wait_for(lambda: len(seen) >= 3, timeout=5.0)
    assert len(node.latencies_ms) >= 3

    cam_set = {(s.sec, s.nanosec) for s in cam_stamps}
    for msg in seen:
        assert (msg.header.stamp.sec, msg.header.stamp.nanosec) in cam_set
        assert msg.image_width == 640 and msg.image_height == 400
        assert msg.model == "yolo11n-seg mock"
        assert msg.inference_ms >= 0.0
        assert len(msg.detections) >= 1
        d = msg.detections[0]
        assert d.object_class in node.class_names
        assert 0.0 <= d.x_min < d.x_max <= 640.0
        assert 0.0 <= d.y_min < d.y_max <= 400.0
        exp_w = int(math.ceil(d.x_max)) - int(math.floor(d.x_min))
        exp_h = int(math.ceil(d.y_max)) - int(math.floor(d.y_min))
        assert d.mask.encoding == "mono8"
        assert d.mask.width == exp_w and d.mask.height == exp_h


def test_delayed_images_logged_in_capture_to_detection_latency(ros):
    node, _, seen, _, _ = _setup_node(ros, rate_hz=10.0, delay_ms=250.0, replay_rate_hz=20.0)
    assert wait_for(lambda: len(seen) >= 2, timeout=5.0)
    assert all(lat >= 250.0 for lat in node.latencies_ms), node.latencies_ms


def test_pause_and_resume_stops_output_and_unloads_backend(ros):
    node, _, seen, cam_stamps, pause_cli = _setup_node(ros, rate_hz=10.0, replay_rate_hz=20.0)
    assert wait_for(lambda: len(seen) >= 2, timeout=5.0)

    res = ros.result(pause_cli.call_async(SetBool.Request(data=True)))
    assert res.success and res.message == "paused"
    assert node.paused is True
    assert node._backend.unload_calls == 1

    count_at_pause = len(seen)
    stamps_at_pause = len(cam_stamps)
    assert wait_for(lambda: len(cam_stamps) >= stamps_at_pause + 5, timeout=3.0)
    time.sleep(0.15)
    assert len(seen) == count_at_pause, "yolo_seg must publish 0 detections while paused"

    res = ros.result(pause_cli.call_async(SetBool.Request(data=False)))
    assert res.success and res.message == "resumed"
    assert node.paused is False
    assert wait_for(lambda: len(seen) >= count_at_pause + 2, timeout=5.0)


def test_rate_limit_caps_output_frequency(ros, monkeypatch):
    from numbat_yolo_seg import node as yolo_module

    seen = []
    ros.node.create_subscription(DetectionArray, "detections", seen.append, SENSOR)
    node = ros.add(YoloSegNode(parameter_overrides=[
        Parameter("config_dir", value=str(ROOT / "config")),
        Parameter("backend", value="mock"),
        Parameter("rate_hz", value=4.0),
    ]))
    assert wait_for(lambda: node.pub.get_subscription_count() > 0, timeout=10.0)

    ticks = iter((0.0, 0.125, 0.25, 0.375, 0.5))
    monkeypatch.setattr(yolo_module, "time", SimpleNamespace(
        monotonic=lambda: next(ticks), perf_counter=time.perf_counter,
    ))
    pixels = np.full((16, 16, 3), 170, dtype=np.uint8)
    for index in range(5):
        msg = make_image(pixels, "rgb8", "camera_color_optical_frame")
        msg.header.stamp.sec = index + 1
        node._on_image(msg)

    expected = [1, 3, 5]  # 8 Hz input, 4 Hz limit, including the exact boundary.
    assert len(node.latencies_ms) == len(expected)
    assert wait_for(lambda: len(seen) >= len(expected), timeout=10.0)
    assert [msg.header.stamp.sec for msg in seen] == expected


def test_bgr8_encoding_supported(ros):
    seen = []
    ros.node.create_subscription(DetectionArray, "detections", seen.append, SENSOR)
    ros.add(YoloSegNode(parameter_overrides=[
        Parameter("config_dir", value=str(ROOT / "config")),
        Parameter("backend", value="mock"),
    ]))
    pub = ros.node.create_publisher(Image, "camera/color/image_raw", SENSOR)
    arr = np.full((120, 160, 3), 170, dtype=np.uint8)
    arr[20:60, 30:90] = (40, 40, 40)
    msg = make_image(arr, "bgr8", "camera_color_optical_frame")
    msg.header.stamp = ros.node.get_clock().now().to_msg()
    pub.publish(msg)
    assert wait_for(lambda: len(seen) == 1, timeout=3.0)
    assert len(seen[0].detections) == 1
