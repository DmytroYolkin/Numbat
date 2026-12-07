import json
import threading
import time

import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image, JointState, Joy
from std_srvs.srv import Trigger

from numbat_interfaces.srv import StartRecording
from numbat_recording.node import RecordingArm, rgb_image


def wait(predicate, seconds=4):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def image():
    msg = Image()
    msg.height, msg.width, msg.encoding, msg.step = 3, 4, "rgb8", 12
    msg.data = bytes([10, 20, 30]) * 12
    return msg


@pytest.fixture
def recorder(tmp_path):
    config = tmp_path / "metadata.json"
    config.write_text(json.dumps(dict(instruction="Put mock block in box", class_id="mock", box_id="mock-box",
        specimen_id="MOCK", position_cell="mock-A1", session_id="mock", distractor=False)))
    rclpy.init()
    node = RecordingArm(parameter_overrides=[Parameter("recording_root", value=str(tmp_path / "raw")),
        Parameter("episode_config", value=str(config))])
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        yield node, tmp_path / "raw"
    finally:
        executor.shutdown(timeout_sec=3)
        thread.join(timeout=3)
        node.destroy_node()
        rclpy.try_shutdown()


def test_guarded_gamepad_dispatch_and_episode_controls(recorder):
    node, root = recorder
    assert node.driver.backend.is_mock
    node.driver.set_base_stopped(True)
    node._joy(Joy(axes=[0.1] * 6, buttons=[1, 0, 0, 0, 0, 1]))
    assert wait(lambda: node._future is not None and node._future.done())
    assert node._future.result().outcome == "success"
    target = node.driver.backend.commands[-1]
    assert node.session.target[1] == [*target[0], target[1]]
    for camera in ("base", "wrist"):
        node._image(camera, image())
    node._joy(Joy(axes=[0.0] * 7, buttons=[0, 1, 0, 0]))
    end = time.monotonic() + 0.6
    while time.monotonic() < end:
        for camera in ("base", "wrist"):
            node._image(camera, image())
        time.sleep(0.02)
    node._joy(Joy(axes=[0.0] * 7, buttons=[0, 0, 1, 0]))
    episodes = list(root.glob("episode-*/episode.json"))
    assert len(episodes) == 1
    report = json.loads(episodes[0].read_text())
    assert report["frames_recorded"] >= 3
    assert not report["motion_failures"]
    assert report["frames"][0]["action"] == [*target[0], target[1]]
    # Missing base-stopped interlock rejects the request and poisons an active episode.
    node._joy(Joy(axes=[0.0] * 7, buttons=[0, 0, 0, 0]))
    node._joy(Joy(axes=[0.0] * 7, buttons=[0, 1, 0, 0]))
    node.driver.set_base_stopped(False)
    before = len(node.driver.backend.commands)
    node._joy(Joy(axes=[0.1] * 6, buttons=[1, 0, 0, 0, 0, 0]))
    assert wait(lambda: node._future.done())
    assert wait(lambda: bool(node.session.failures))
    assert len(node.driver.backend.commands) == before
    node._joy(Joy(axes=[0.0] * 7, buttons=[0, 0, 0, 1]))
    assert node.session.pending is None
    assert episodes[0].exists()


def test_padded_bgr_converts_to_rgb():
    msg = Image(height=1, width=2, encoding="bgr8", step=8,
                data=bytes([30, 20, 10, 60, 50, 40, 0, 0]))
    assert rgb_image(msg) == (2, 1, bytes([10, 20, 30, 40, 50, 60]))


def test_services_label_mode_and_single_serial_read(tmp_path):
    rclpy.init()
    node = RecordingArm(parameter_overrides=[
        Parameter("recording_root", value=str(tmp_path / "raw")),
        Parameter("action_source", value="label"),
    ])
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        read_calls = 0
        orig_read = node.driver.backend.read

        def counted_read():
            nonlocal read_calls
            read_calls += 1
            return orig_read()

        node.driver.backend.read = counted_read
        before = read_calls
        node._publish()
        assert read_calls - before == 1

        meta = dict(instruction="Pick screwdriver", class_id="screwdriver", box_id="box-1",
                    specimen_id="SPEC-1", position_cell="r180_t0", session_id="s-01", distractor=False)
        req = StartRecording.Request(metadata_json=json.dumps(meta))
        res = node._srv_start(req, StartRecording.Response())
        assert res.success

        label_msg = JointState(position=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75])
        node._label(label_msg)
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            for camera in ("base", "wrist"):
                node._image(camera, image())
            time.sleep(0.02)

        stop_res = node._srv_stop(Trigger.Request(), Trigger.Response())
        assert stop_res.success
        summary = json.loads(stop_res.message)
        assert summary["frames_recorded"] >= 3
        ep = json.loads((tmp_path / "raw" / summary["path"].split("/")[-1] / "episode.json").read_text())
        assert ep["action_source"] == "label"
        assert ep["metadata"] == meta
        assert ep["frames"][0]["action"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75]

        assert node._srv_start(req, StartRecording.Response()).success
        assert node._srv_discard(Trigger.Request(), Trigger.Response()).success
        assert node.session.pending is None
    finally:
        executor.shutdown(timeout_sec=3)
        thread.join(timeout=3)
        node.destroy_node()
        rclpy.try_shutdown()
