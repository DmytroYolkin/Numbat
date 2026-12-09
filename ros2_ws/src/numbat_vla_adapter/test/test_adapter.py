"""vla_adapter against the dummy policy server over a real Unix socket (#55)."""
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger

from conftest import wait_for
from numbat_interfaces.action import Manipulate
from numbat_interfaces.msg import ActionChunk
from numbat_vla_adapter import node as adapter_node
from numbat_vla_adapter.node import VlaAdapter, denormalise, image_to_rgb
from numbat_vla_policy.dummy import DummyPolicy
from numbat_vla_policy.server import PolicyServer

CONFIG = str(Path(__file__).resolve().parents[4] / "config")
POLICY_PKG = str(Path(__file__).resolve().parents[4] / "vla" / "policy")
SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


class Rig:
    """Dummy policy server + adapter + fake wrist camera / joint states / interlock."""

    def __init__(self, ros, policy=None, base_stopped=True, start_server=True, image_wh=(64, 48),
                 server_cmd=None, **params):
        self.ros = ros
        self.dir = tempfile.mkdtemp(prefix="vla")
        self.endpoint = f"unix://{self.dir}/p.sock"
        self.policy = policy or DummyPolicy()
        self.server = PolicyServer(self.policy, self.endpoint)
        self.proc = None
        if server_cmd is not None:            # separate process, as on the robot (no shared GIL)
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([POLICY_PKG, os.environ.get("PYTHONPATH", "")]))
            self.proc = subprocess.Popen([sys.executable, "-m", "numbat_vla_policy.server", "--endpoint",
                                          self.endpoint, *server_cmd], env=env, stdout=subprocess.DEVNULL)
            assert wait_for(lambda: os.path.exists(self.endpoint[len("unix://"):]), 10.0)
        elif start_server:
            self.server.start()
        self.w, self.h = image_wh
        overrides = [Parameter("endpoint", value=self.endpoint), Parameter("config_dir", value=CONFIG),
                     Parameter("request_timeout_s", value=2.0)]
        overrides += [Parameter(k, value=v) for k, v in params.items()]
        self.adapter = ros.add(VlaAdapter(parameter_overrides=overrides))
        n = ros.node
        self.image_pub = n.create_publisher(Image, "wrist_camera/image_raw", SENSOR)
        self.joint_pub = n.create_publisher(JointState, "joint_states", SENSOR)
        self.lock_pub = n.create_publisher(Bool, "interlock/base_stopped", LATCHED)
        self.lock_pub.publish(Bool(data=base_stopped))
        self.chunks: list[ActionChunk] = []
        n.create_subscription(ActionChunk, "action_chunks", self.chunks.append, RELIABLE)
        self.image_stamps: list = []
        self.joints = [0.1, -0.2, 0.3, 0.0, 0.1, 0.0]
        self.timer = n.create_timer(0.033, self._publish)          # 30 FPS wrist camera
        self.client = ActionClient(n, Manipulate, "manipulate")
        assert self.client.wait_for_server(timeout_sec=5)
        assert wait_for(lambda: self.adapter._base_stopped == base_stopped and self.adapter._wrist is not None)

    def _publish(self):
        now = self.ros.node.get_clock().now().to_msg()
        img = Image(height=self.h, width=self.w, encoding="rgb8", step=self.w * 3, data=bytes(self.h * self.w * 3))
        img.header.stamp = now
        self.image_stamps.append(now)
        self.image_pub.publish(img)
        js = JointState(name=JOINTS + ["gripper"], position=self.joints + [1.0])
        js.header.stamp = now
        self.joint_pub.publish(js)

    def send(self, **kw):
        goal = Manipulate.Goal(goal_id=kw.pop("goal_id", "g-0001"), primitive=kw.pop("primitive", "pick"),
                               object_class=kw.pop("object_class", "eraser"), **kw)
        h = self.ros.result(self.client.send_goal_async(goal))
        assert h.accepted
        return h

    def run(self, timeout=15.0, **kw):
        h = self.send(**kw)
        return self.ros.result(h.get_result_async(), timeout).result

    def close(self):
        self.server.stop()
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(5)
        self.adapter.client.close()


@pytest.fixture
def rig(ros):
    rigs = []

    def make(**kw):
        rigs.append(Rig(ros, **kw))
        return rigs[-1]

    yield make
    for r in rigs:
        r.close()


def test_pick_publishes_timestamped_chunks_until_done(rig):
    r = rig()
    res = r.run()
    assert res.outcome == "success" and res.chunks_executed == 3
    assert wait_for(lambda: len(r.chunks) == 3)
    stamps = {(s.sec, s.nanosec) for s in r.image_stamps}
    for i, c in enumerate(r.chunks, 1):
        assert c.goal_id == "g-0001" and c.phase == 4 and c.sequence == i
        assert (c.image_stamp.sec, c.image_stamp.nanosec) in stamps     # capture stamp of a real frame
        assert list(c.trajectory.joint_names) == JOINTS
        assert len(c.trajectory.points) == len(c.gripper) == 10
        assert all(g == 0.0 for g in c.gripper)                          # dummy closes on pick
        t = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in c.trajectory.points]
        assert t == pytest.approx([0.05 * k for k in range(1, 11)])
        assert c.inference_ms >= 0.0
    first = r.chunks[0].trajectory.points[0].positions
    assert list(first) == pytest.approx([0.08, -0.22, 0.32, 0.02, 0.08, 0.0])  # one step toward the goal pose


def test_place_uses_config_instruction_and_opens(rig):
    r = rig()
    res = r.run(primitive="place", object_class="glue_stick", box=3)
    assert res.outcome == "success"
    assert r.policy.instruction == "put the glue stick in box 3"
    assert all(c.phase == 5 and all(g == 1.0 for g in c.gripper) for c in r.chunks)


def test_goal_instruction_overrides_config(rig):
    r = rig()
    r.run(instruction="pick up the red eraser")
    assert r.policy.instruction == "pick up the red eraser"


def test_next_chunk_is_requested_before_the_current_one_ends(rig, monkeypatch):
    # Async chunking: chunk k+1 is requested request_ahead_s (0.2 s) before chunk k (10 × 0.05 s) ends,
    # so inference overlaps execution instead of leaving a gap between chunks.
    r = rig(policy=DummyPolicy(episode_chunks=6))
    assert wait_for(lambda: r.adapter._observation() is not None)
    elapsed_ns = 0

    def advance(seconds):
        nonlocal elapsed_ns
        elapsed_ns += max(1, round(seconds * 1e9))

    request = r.adapter.client.request

    def request_with_inference_time(header, *args):
        response = request(header, *args)
        if header["type"] == "infer":
            advance(0.05)
        return response

    # Keep DDS and IPC real. Only adapter scheduling uses simulated time.
    monkeypatch.setattr(adapter_node, "time", SimpleNamespace(
        monotonic=lambda: elapsed_ns / 1e9,
        perf_counter=time.perf_counter,
        sleep=advance,
    ))
    monkeypatch.setattr(r.adapter.client, "request", request_with_inference_time)
    res = r.run()
    assert res.outcome == "success" and res.chunks_executed == 6
    leads = [t["lead_ms"] for t in r.adapter.timing]
    assert leads == pytest.approx([0.0, 200.0, 200.0, 200.0, 200.0, 200.0], abs=0.01)


def test_policy_outcome_uncertain_is_passed_through(rig):
    r = rig(policy=DummyPolicy(outcome="uncertain", episode_chunks=1))
    res = r.run()
    assert res.outcome == "uncertain" and res.chunks_executed == 1


def test_refuses_when_base_not_stopped(rig):
    r = rig(base_stopped=False)
    res = r.run()
    assert res.outcome == "failure" and "interlock" in res.reason
    assert r.chunks == []


def test_interlock_loss_ends_episode(rig):
    r = rig(policy=DummyPolicy(episode_chunks=20))
    h = r.send()
    assert wait_for(lambda: len(r.chunks) >= 1)
    r.lock_pub.publish(Bool(data=False))
    res = r.ros.result(h.get_result_async()).result
    assert res.outcome == "failure" and "interlock" in res.reason
    n = len(r.chunks)
    time.sleep(0.6)
    assert len(r.chunks) == n


def test_cancel_stops_requesting_chunks(rig):
    r = rig(policy=DummyPolicy(episode_chunks=50))
    h = r.send()
    assert wait_for(lambda: len(r.chunks) >= 2)
    r.ros.result(h.cancel_goal_async())
    wrapped = r.ros.result(h.get_result_async())
    assert wrapped.result.reason == "canceled"
    n = len(r.chunks)
    time.sleep(0.8)
    assert len(r.chunks) == n and n < 50


def test_policy_down_fails_cleanly(rig):
    r = rig(start_server=False)
    res = r.run()
    assert res.outcome == "failure" and "cannot connect" in res.reason


def test_policy_error_is_reported(rig):
    r = rig(policy=DummyPolicy(require_images=("wrist", "base")))   # adapter does not send a base image
    res = r.run()
    assert res.outcome == "failure" and "base image" in res.reason


def test_unknown_class_without_instruction_fails(rig):
    r = rig()
    res = r.run(object_class="spoon")
    assert res.outcome == "failure" and "spoon" in res.reason


def test_timeout(rig):
    r = rig(policy=DummyPolicy(episode_chunks=1000))
    res = r.run(timeout_s=1.0)
    assert res.outcome == "failure" and "timeout" in res.reason


def test_carry_pose_is_forwarded_to_arm_driver(rig, ros):
    calls = []

    def handler(_req, resp):
        calls.append(1)
        resp.success, resp.message = True, "in carry pose"
        return resp

    ros.node.create_service(Trigger, "arm/carry_pose", handler)
    r = rig()
    res = r.run(primitive="carry_pose")
    assert res.outcome == "success" and calls == [1] and r.chunks == []


def test_adapter_overhead_smoke(rig):
    """Adapter overhead = request round trip − policy inference (frame copy, serialisation, Unix socket).
    CI smoke check only; the reported p50/p99 come from reports/assets/55/bench_adapter.py, where adapter,
    policy and camera run as separate processes as on the robot."""
    r = rig(server_cmd=["--dummy-chunks", "30", "--dummy-chunk-size", "5", "--dummy-dt-s", "0.02"],
            image_wh=(320, 240), request_ahead_s=0.05)
    res = r.run(timeout=60.0)
    assert res.outcome == "success" and res.chunks_executed == 30
    over = sorted(t["overhead_ms"] for t in r.adapter.timing)
    print(f"adapter overhead over {len(over)} requests (320x240 RGB, in-process test): "
          f"p50 {over[len(over) // 2]:.2f} ms, max {over[-1]:.2f} ms")
    assert over[len(over) // 2] < 30.0


def test_image_conversion():
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    msg = Image(height=2, width=3, encoding="rgb8", step=12, data=np.pad(rgb.reshape(2, 9), ((0, 0), (0, 3))).tobytes())
    assert np.array_equal(image_to_rgb(msg), rgb)                       # row padding dropped
    msg.encoding = "bgr8"
    assert np.array_equal(image_to_rgb(msg), rgb[:, :, ::-1])
    msg.encoding = "mono8"
    with pytest.raises(ValueError):
        image_to_rgb(msg)


def test_denormalise():
    lim = np.radians([[-165, 165], [-90, 30]])
    out = denormalise(np.array([[-1.0, 1.0], [0.0, 0.0], [2.0, -3.0]]), lim)
    assert out == pytest.approx(np.radians([[-165, 30], [0, -30], [165, -90]]))


def active_goals(r):
    from std_msgs.msg import String
    seen = []
    r.ros.node.create_subscription(String, "vla/active_goal", lambda m: seen.append(m.data), LATCHED)
    return seen


def test_active_goal_published_for_chunk_guard(rig):
    """#56: the arm-side guard authorises only chunks of vla/active_goal."""
    r = rig()
    seen = active_goals(r)
    assert wait_for(lambda: seen == [""])                     # latched "none" at start-up
    assert r.run(goal_id="g-act-1").outcome == "success"
    assert wait_for(lambda: seen[-1] == "g-act-1")           # kept after success: the last chunk may finish
    assert r.run(goal_id="g-act-2", object_class="spoon").outcome == "failure"
    assert wait_for(lambda: seen[-1] == "")                  # failure: nothing of that goal may move the arm


def test_active_goal_cleared_on_cancel(rig):
    r = rig(policy=DummyPolicy(episode_chunks=50))
    seen = active_goals(r)
    h = r.send(goal_id="g-act-3")
    assert wait_for(lambda: seen and seen[-1] == "g-act-3")
    r.ros.result(h.cancel_goal_async())
    r.ros.result(h.get_result_async())
    assert wait_for(lambda: seen[-1] == "")
