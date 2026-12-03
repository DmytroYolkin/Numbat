"""The whole mock stack via `ros2 launch` (one command), checked from outside like a real client."""
import os
import signal
import subprocess
import time

import pytest
from conftest import wait_for
from numbat_interfaces.action import Manipulate
from rclpy.action import ActionClient

EXPECTED_TOPICS = {"/odom", "/tf", "/tf_static", "/battery_state", "/joint_states", "/camera/color/image_raw",
                   "/camera/depth/image_raw", "/camera/color/camera_info", "/wrist_camera/image_raw",
                   "/control_heartbeat"}


@pytest.fixture
def launch_stack():
    procs = []

    def start(*args):
        p = subprocess.Popen(["ros2", "launch", "numbat_mock", "mock_robot.launch.py", *args],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                             env=os.environ.copy())
        procs.append(p)
        return p

    yield start
    for p in procs:
        os.killpg(p.pid, signal.SIGINT)
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def test_mock_stack_launches_with_scenario(ros, launch_stack):
    proc = launch_stack("scenario:=failed_pick")
    topics = lambda: {name for name, _ in ros.node.get_topic_names_and_types()}  # noqa: E731
    ok = wait_for(lambda: EXPECTED_TOPICS <= topics(), timeout=30)
    if not ok:
        os.killpg(proc.pid, signal.SIGINT)
        pytest.fail(f"missing topics {EXPECTED_TOPICS - topics()}\n{proc.communicate(timeout=10)[0][-3000:]}")

    # The scenario file reached the arm: first pick fails, second succeeds.
    client = ActionClient(ros.node, Manipulate, "manipulate")
    assert client.wait_for_server(timeout_sec=20)
    goal = Manipulate.Goal(goal_id="g1", primitive=Manipulate.Goal.PRIMITIVE_PICK, object_class="eraser",
                           instruction="pick up the eraser", target_id=1, timeout_s=10.0)
    outcomes = []
    for _ in range(2):
        handle = ros.result(client.send_goal_async(goal), 10)
        outcomes.append(ros.result(handle.get_result_async(), 15).result.outcome)
    assert outcomes == ["failure", "success"]
    assert proc.poll() is None, "launch exited early"
    time.sleep(0.1)
