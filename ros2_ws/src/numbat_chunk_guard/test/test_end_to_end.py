"""Whole VLA path on the mock arm (#56): dummy policy (own process) → vla_adapter → action_chunks →
arm_driver (mock backend) with the chunk-guard plugin → MockSerial. Coordinator and wrist camera are played
by the test."""
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool

from conftest import wait_for
from numbat_arm_driver.node import ArmNode
from numbat_interfaces.action import Manipulate
from numbat_interfaces.msg import TaskStatus

ROOT = Path(__file__).resolve().parents[4]
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)


def start_stack(ros, chunks):
    ns = f"e2e_{os.getpid()}_{random.randint(0, 999999)}"
    d = tempfile.mkdtemp(prefix="vla")
    endpoint = f"unix://{d}/p.sock"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "vla" / "policy"), os.environ.get("PYTHONPATH", "")]))
    proc = subprocess.Popen([sys.executable, "-m", "numbat_vla_policy.server", "--endpoint", endpoint,
                             "--dummy-chunks", str(chunks)], env=env, stdout=subprocess.DEVNULL)
    assert wait_for(lambda: os.path.exists(f"{d}/p.sock"), 10.0)
    arm = ros.add(ArmNode(namespace=ns, parameter_overrides=[
        Parameter("config_dir", value=str(ROOT / "config")),
        Parameter("chunk_guard_provider", value="numbat_chunk_guard.plugin:guard")]))
    # adapter in its own process too, as on the robot (one process per node keeps GIL stalls out of the arm)
    adapter = subprocess.Popen([sys.executable, "-m", "numbat_vla_adapter.node", "--ros-args", "-r", f"__ns:=/{ns}",
                                "-p", f"endpoint:={endpoint}", "-p", f"config_dir:={ROOT / 'config'}",
                                "-p", "observation_timeout_s:=10.0"],          # covers DDS discovery at start-up
                               env=dict(env, PYTHONPATH=os.pathsep.join([str(ROOT / "config"), env["PYTHONPATH"]])),
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c = ros.add(ros.rclpy.create_node(f"e2e_client_{random.randint(0, 999999)}", namespace=ns))
    lock = c.create_publisher(Bool, "interlock/base_stopped", LATCHED)
    lock.publish(Bool(data=True))
    pub = c.create_publisher(TaskStatus, "task_status", LATCHED)
    status = {"state": "running", "phase": 4}               # the coordinator republishes at >= 1 Hz

    def publish_status():
        pub.publish(TaskStatus(state=status["state"], phase=status["phase"]))

    publish_status()
    c.create_timer(1.0, publish_status)
    status["publish"] = publish_status
    cam = c.create_publisher(Image, "wrist_camera/image_raw", SENSOR)

    def frame():
        img = Image(height=48, width=64, encoding="rgb8", step=192, data=bytes(48 * 192))
        img.header.stamp = c.get_clock().now().to_msg()
        cam.publish(img)

    c.create_timer(1 / 15, frame)
    client = ActionClient(c, Manipulate, "manipulate")
    assert client.wait_for_server(timeout_sec=20)
    assert wait_for(lambda: arm.chunk_guard.core.task_state == "running")
    # the adapter process must have matched its inputs (arm + adapter on the interlock, adapter on the camera)
    assert wait_for(lambda: lock.get_subscription_count() >= 2 and cam.get_subscription_count() >= 1, 20.0)
    time.sleep(1.0)                                          # latched interlock + first frames delivered
    return [proc, adapter], arm, client, status


def stop(procs):
    for p in procs:
        p.terminate()
    for p in procs:
        p.wait(5)


def test_pick_executes_on_mock_arm_through_the_guards(ros):
    procs, arm, client, _ = start_stack(ros, chunks=3)
    try:
        h = ros.result(client.send_goal_async(Manipulate.Goal(goal_id="e2e-1", primitive="pick", object_class="eraser")))
        res = ros.result(h.get_result_async(), 20.0).result
        assert res.outcome == "success" and res.chunks_executed == 3, res.reason
        # Chunks reach the arm through the guards; async requests queue behind the running chunk. On a loaded
        # host a chunk can arrive with its image just over 500 ms old, or a point can miss its dispatch slot
        # (driver rule, #17): then that chunk is refused with the reason logged. Strict rejection coverage:
        # test_arm_integration.py (40 cases).
        assert wait_for(lambda: (arm._future is None or arm._future.done()) and not arm._chunk_queue
                        and (len(arm.driver.backend.commands) == 30 or arm.chunk_rejects), 10.0)
        assert len(arm.driver.backend.commands) >= 10, arm.chunk_rejects
        assert all(reason for _g, _s, reason in arm.chunk_rejects)
        assert arm.chunk_guard.core.active_goal == "e2e-1"      # kept after success: the last chunk may finish
    finally:
        stop(procs)


def test_pause_mid_pick_stops_the_arm_and_discards_chunks(ros):
    procs, arm, client, status = start_stack(ros, chunks=50)
    try:
        h = ros.result(client.send_goal_async(Manipulate.Goal(goal_id="e2e-2", primitive="pick", object_class="eraser")))
        assert wait_for(lambda: len(arm.driver.backend.commands) >= 12, 10.0)
        # Pause as the coordinator does it: TaskStatus "pausing" + cancel the manipulate goal
        status["state"] = "pausing"
        status["publish"]()
        ros.result(h.cancel_goal_async())
        assert ros.result(h.get_result_async(), 10.0).result.reason == "canceled"
        assert wait_for(lambda: arm._future is None or arm._future.done(), 5.0)
        n = len(arm.driver.backend.commands)
        assert wait_for(lambda: arm.chunk_guard.core.active_goal == "", 5.0)
        time.sleep(1.0)                                    # nothing moves any more
        assert len(arm.driver.backend.commands) == n and n < 50 * 10
        assert not arm._chunk_queue
        assert any("pausing" in c for c in arm.chunk_guard.core.clears)
    finally:
        stop(procs)
