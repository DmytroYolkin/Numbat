"""ROS 2 integration tests for yolo_seg with numbat_mock CameraReplay (#41)."""
import math
from pathlib import Path
import time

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
    rate_hz = 4.0
    gate_s = []  # node monotonic time of every inference the rate gate let through
    ensure_backend = YoloSegNode._ensure_backend

    def recording(self):
        gate_s.append(self._last_infer_mono)  # set by the gate in _on_image right before this call
        return ensure_backend(self)

    monkeypatch.setattr(YoloSegNode, "_ensure_backend", recording)
    t0 = time.monotonic()
    _, _, seen, cam_stamps, _ = _setup_node(ros, rate_hz=rate_hz, replay_rate_hz=30.0)
    # Liveness, with a timeout that a loaded CI runner cannot hit (#156): the replay may run far below 30 Hz.
    assert wait_for(lambda: len(cam_stamps) >= 15 and len(seen) >= 3, timeout=15.0)
    time.sleep(0.6)
    n_seen, n_cam, gates = len(seen), len(cam_stamps), list(gate_s)
    elapsed_s = time.monotonic() - t0
    # The cap itself, on the gate's own clock: CPU load can only make inferences sparser, never denser.
    gaps = [b - a for a, b in zip(gates, gates[1:])]
    assert len(gaps) >= 2 and min(gaps) >= 1.0 / rate_hz, gaps
    # End to end: no more detections than the cap allows in the whole test, and frames were dropped.
    assert 1 <= n_seen <= len(gates) <= int(elapsed_s * rate_hz) + 1, (n_seen, len(gates), elapsed_s)
    assert n_seen < n_cam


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
