"""Round trip on the mock robot (#55 acceptance): numbat_mock camera_replay as the wrist camera, MockArm
joint states + arm/carry_pose, dummy policy in its own process, vla_adapter in between."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from conftest import wait_for
from numbat_interfaces.action import Manipulate
from numbat_interfaces.msg import ActionChunk
from numbat_mock.arm import MockArm
from numbat_mock.camera_replay import CameraReplay
from numbat_vla_adapter.node import VlaAdapter

ROOT = Path(__file__).resolve().parents[4]
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)


@pytest.fixture
def stack(ros):
    started = []

    def make(delay_ms=0.0, chunks=3):
        d = tempfile.mkdtemp(prefix="vla")
        endpoint = f"unix://{d}/p.sock"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "vla" / "policy"), os.environ.get("PYTHONPATH", "")]))
        proc = subprocess.Popen([sys.executable, "-m", "numbat_vla_policy.server", "--endpoint", endpoint,
                                 "--dummy-chunks", str(chunks)], env=env, stdout=subprocess.DEVNULL)
        started.append(proc)
        assert wait_for(lambda: os.path.exists(f"{d}/p.sock"), 10.0)
        # MockArm serves its own scripted `manipulate`; move it aside so the adapter's server is the only one.
        ros.add(MockArm(cli_args=["--ros-args", "-r", "manipulate:=mock_arm/manipulate"]))
        ros.add(CameraReplay(parameter_overrides=[
            Parameter("rate_hz", value=30.0), Parameter("color_topic", value="wrist_camera/image_raw"),
            Parameter("publish_depth", value=False), Parameter("delay_ms", value=delay_ms)]))
        adapter = ros.add(VlaAdapter(parameter_overrides=[
            Parameter("endpoint", value=endpoint), Parameter("config_dir", value=str(ROOT / "config"))]))
        ros.node.create_publisher(Bool, "interlock/base_stopped", LATCHED).publish(Bool(data=True))
        chunks_seen = []
        ros.node.create_subscription(ActionChunk, "action_chunks", chunks_seen.append, RELIABLE)
        client = ActionClient(ros.node, Manipulate, "manipulate")
        assert client.wait_for_server(timeout_sec=5)
        assert wait_for(lambda: adapter._wrist is not None and adapter._joints is not None and adapter._base_stopped)
        return adapter, client, chunks_seen

    yield make
    for p in started:
        p.terminate()
        p.wait(5)


def run(ros, client, **kw):
    goal = Manipulate.Goal(goal_id=kw.pop("goal_id", "mock-1"), primitive=kw.pop("primitive", "pick"),
                           object_class=kw.pop("object_class", "screwdriver"), **kw)
    h = ros.result(client.send_goal_async(goal))
    assert h.accepted
    return ros.result(h.get_result_async(), 20.0).result


def test_round_trip_on_mock_robot(ros, stack):
    adapter, client, chunks = stack()
    res = run(ros, client)
    assert res.outcome == "success" and res.chunks_executed == 3
    assert wait_for(lambda: len(chunks) == 3)
    assert [c.sequence for c in chunks] == [1, 2, 3] and {c.goal_id for c in chunks} == {"mock-1"}
    # observation came from MockArm's home pose: the first target is one 0.02 rad step toward the dummy goal
    assert list(chunks[0].trajectory.points[0].positions) == pytest.approx([0.0, -0.02, 0.02, 0.02, 0.0, 0.0])
    assert len(adapter.timing) == 3 and all(0.0 <= t["image_age_ms"] < 400.0 for t in adapter.timing)


def test_image_age_is_logged_with_delayed_camera(ros, stack):
    # camera_replay delayed-images scenario: every frame is already 300 ms old when published
    adapter, client, _ = stack(delay_ms=300.0)
    res = run(ros, client, goal_id="mock-2")
    assert res.outcome == "success"
    ages = [t["image_age_ms"] for t in adapter.timing]
    assert ages and all(a >= 300.0 for a in ages), ages


def test_carry_pose_via_mock_arm(ros, stack):
    _, client, chunks = stack()
    res = run(ros, client, primitive="carry_pose", goal_id="mock-3")
    assert res.outcome == "success" and chunks == []


def test_look_pose_via_joint_targets(ros, stack):
    """#144: look_pose joints go to arm/joint_targets (gripper open); success once joint_states reach them."""
    adapter, client, chunks = stack()
    target = [0.35, -1.5, -1.8, 1.75, 0.0, -1.2]
    res = run(ros, client, primitive="look_pose", goal_id="mock-4", joint_positions=target, timeout_s=10.0)
    assert res.outcome == "success" and chunks == []
    pos = dict(zip(adapter._joints.name, adapter._joints.position))
    assert [pos[n] for n in adapter.joint_names] == pytest.approx(target, abs=0.03)
    assert pos["gripper"] == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("joints, reason", [([0.1, 0.2], "6 finite"), ([0.0, 0.0, 0.0, 0.0, 0.0, 4.0], "joint limits")])
def test_look_pose_bad_target_fails(ros, stack, joints, reason):
    _, client, _ = stack()
    res = run(ros, client, primitive="look_pose", goal_id="mock-5", joint_positions=joints, timeout_s=5.0)
    assert res.outcome == "failure" and reason in res.reason
