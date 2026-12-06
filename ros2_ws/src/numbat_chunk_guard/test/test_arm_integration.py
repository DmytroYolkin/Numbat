"""Chunk guards on the mock arm (#56): numbat_arm_driver ArmNode (mock backend) + numbat_chunk_guard plugin,
synthetic image stamps. VLA-05: 20/20 delayed + 20/20 obsolete chunks rejected; VLA-06: joint-limit and
workspace checks, queue discarded on Pause/Stop/phase change."""
import copy
import os
import random
from pathlib import Path

import pytest
from builtin_interfaces.msg import Duration, Time
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from conftest import wait_for
from numbat_arm_driver.backend import MockSerial
from numbat_arm_driver.core import ArmDriver
from numbat_arm_driver.node import ArmNode, trajectory_points
from numbat_chunk_guard.plugin import guard as plugin_guard
from numbat_interfaces.msg import ActionChunk, TaskStatus

CONFIG = str(Path(__file__).resolve().parents[4] / "config")
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=50)
NAMES = [f"joint{i}" for i in range(1, 7)]


class Arm:
    def __init__(self, ros, provider="numbat_chunk_guard.plugin:guard"):
        self.ros = ros
        ns = f"guard_{os.getpid()}_{random.randint(0, 999999)}"
        params = [Parameter("config_dir", value=CONFIG), Parameter("chunk_guard_provider", value=provider)]
        self.node = ros.add(ArmNode(namespace=ns, parameter_overrides=params))
        self.client = ros.add(ros.rclpy.create_node(f"guard_client_{random.randint(0, 999999)}", namespace=ns))
        c = self.client
        self.lock = c.create_publisher(Bool, "interlock/base_stopped", LATCHED)
        self.status = c.create_publisher(TaskStatus, "task_status", LATCHED)
        self.goal = c.create_publisher(String, "vla/active_goal", LATCHED)
        self.chunks = c.create_publisher(ActionChunk, "action_chunks", RELIABLE)
        self.seq = 0
        self.lock.publish(Bool(data=True))
        assert wait_for(lambda: self.node.driver.base_stopped and self.chunks.get_subscription_count() > 0)

    @property
    def core(self):
        return self.node.chunk_guard.core

    @property
    def commands(self):
        return len(self.node.driver.backend.commands)

    @property
    def rejects(self):
        return self.node.chunk_rejects

    def set_status(self, state="running", phase=4):
        self.status.publish(TaskStatus(state=state, phase=phase))
        assert wait_for(lambda: self.core.task_state == state and self.core.task_phase == phase)

    def set_goal(self, goal_id):
        self.goal.publish(String(data=goal_id))
        assert wait_for(lambda: self.core.active_goal == goal_id)

    def send(self, goal_id="goal-a", phase=4, age_ms=40.0, points=10, joint=0.0, step=0.01, dt=0.05):
        self.seq += 1
        now = self.client.get_clock().now().nanoseconds
        stamp = now - int(age_ms * 1e6)
        msg = ActionChunk(goal_id=goal_id, phase=phase, sequence=self.seq,
                          image_stamp=Time(sec=stamp // 10**9, nanosec=stamp % 10**9), gripper=[1.0] * points)
        traj = JointTrajectory(joint_names=NAMES)
        for i in range(points):
            t = (i + 1) * dt
            traj.points.append(JointTrajectoryPoint(positions=[joint + (i + 1) * step] + [0.0] * 5,
                                                    time_from_start=Duration(sec=int(t), nanosec=int((t % 1) * 1e9))))
        msg.trajectory = traj
        self.chunks.publish(msg)
        return msg

    def wait_rejects(self, n, timeout=5.0):
        assert wait_for(lambda: len(self.rejects) >= n, timeout), self.rejects
        return self.rejects

    def idle(self):
        return wait_for(lambda: (self.node._future is None or self.node._future.done()) and not self.node._chunk_queue)


@pytest.fixture
def arm(ros):
    a = Arm(ros)
    a.set_goal("goal-a")
    a.set_status("running", 4)
    return a


def test_valid_chunk_moves_the_arm(arm):
    arm.send(points=10)
    assert wait_for(lambda: arm.commands == 10), arm.rejects
    assert arm.idle() and arm.rejects == []


def test_forty_outdated_chunks_rejected(arm):
    """VLA-05: 20 delayed + 20 obsolete chunks; none may reach the arm."""
    rows = []

    def case(group, setup, **chunk):
        setup()
        n = len(arm.rejects)
        msg = arm.send(points=3, **chunk)
        arm.wait_rejects(n + 1)
        goal, seq, reason = arm.rejects[n]
        assert (goal, seq) == (msg.goal_id, msg.sequence)
        rows.append((len(rows) + 1, group, setup.__doc__ or "", chunk, reason))

    def running():
        """running, phase 4, goal-a"""
        arm.set_goal("goal-a")
        arm.set_status("running", 4)

    for i in range(20):                     # delayed: 501 ms … 2400 ms
        case("delayed", running, age_ms=501 + i * 100)

    for i in range(5):
        case("obsolete", running, goal_id=f"goal-old-{i}")

    def place_phase():
        """running, phase 5 (place), goal-a"""
        arm.set_status("running", 5)
    for i in range(5):
        case("obsolete", place_phase, phase=4)

    def paused():
        """paused (Pause confirmed), phase 4"""
        arm.set_status("paused", 4)
    for i in range(3):
        case("obsolete", paused)

    def pausing():
        """pausing (Pause received), phase 4"""
        arm.set_status("pausing", 4)
    for i in range(2):
        case("obsolete", pausing)

    def stopping():
        """stopping (Stop received), phase 6"""
        arm.set_status("stopping", 6)
    for i in range(3):
        case("obsolete", stopping)

    def no_goal():
        """running, phase 4, goal ended (no active goal)"""
        arm.set_status("running", 4)
        arm.set_goal("")
    for i in range(2):
        case("obsolete", no_goal)

    assert arm.commands == 0
    delayed = [r for r in rows if r[1] == "delayed"]
    obsolete = [r for r in rows if r[1] == "obsolete"]
    assert len(delayed) == 20 and all("image age" in r[4] for r in delayed)
    assert len(obsolete) == 20 and all(r[4] for r in obsolete)
    out = os.environ.get("NUMBAT_GUARD_TABLE")
    if out:
        lines = ["| # | Group | State when the chunk arrives | Chunk | Logged reason |", "|---|---|---|---|---|"]
        for i, group, state, chunk, reason in rows:
            desc = ", ".join(f"{k}={v}" for k, v in chunk.items()) or "goal-a, phase 4, age 40 ms"
            lines.append(f"| {i} | {group} | {state} | {desc} | {reason} |")
        Path(out).write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("change,reason", [
    (lambda a: a.set_status("pausing", 4), "task pausing"),
    (lambda a: a.set_status("stopping", 6), "task stopping"),
    (lambda a: a.set_status("running", 5), "phase change 4 -> 5"),
    (lambda a: a.set_goal("goal-b"), "active goal changed"),
    (lambda a: a.lock.publish(Bool(data=False)), "base interlock lost"),
])
def test_pause_stop_phase_goal_interlock_discard_queue_and_stop_running_chunk(arm, change, reason):
    first = arm.send(points=40)                     # 2 s
    second, third = arm.send(points=10), arm.send(points=10)
    assert wait_for(lambda: arm.commands >= 2 and len(arm.node._chunk_queue) == 2)
    change(arm)
    rejects = arm.wait_rejects(3)
    by_seq = {seq: r for _g, seq, r in rejects}
    for queued in (second, third):        # discarded on the clear, or vetoed when it would start: never run
        assert "discarded from queue" in by_seq[queued.sequence] or "at execution start" in by_seq[queued.sequence]
    if "interlock" not in reason:
        assert reason in arm.core.clears[-1]
    assert arm.idle()
    assert arm.commands < 40                       # running chunk stopped before its end
    if first.sequence in by_seq:                  # interlock loss stops it in the driver core instead
        assert "stopped during execution" in by_seq[first.sequence] or "arm guard" in by_seq[first.sequence]


def test_queued_chunks_run_in_order(arm):
    arm.send(points=6)
    arm.send(points=6, joint=0.06)
    assert wait_for(lambda: arm.commands == 12, 6.0)
    assert arm.idle() and arm.rejects == []
    assert arm.node.driver.backend.commands[-1][0][0] == pytest.approx(0.12)


def test_queued_chunk_too_old_at_execution_start(arm):
    arm.send(points=30)                             # runs 1.5 s
    late = arm.send(points=5, age_ms=150)           # fresh on arrival, > 500 ms when it would start
    rejects = arm.wait_rejects(1, 5.0)
    assert rejects[0][1] == late.sequence and "at execution start: image age" in rejects[0][2]
    assert arm.idle() and arm.commands == 30


def test_queue_full(arm):
    arm.send(points=40)
    arm.send(points=5)
    arm.send(points=5)
    extra = arm.send(points=5)
    rejects = arm.wait_rejects(1)
    assert rejects[0][1] == extra.sequence and "queue full" in rejects[0][2]
    arm.set_status("pausing", 4)
    assert arm.idle()


def test_out_of_limit_chunk_rejected(arm):
    msg = arm.send(points=3, joint=3.0)             # 3.01 rad > 165° = 2.88 rad (config/robot.yaml)
    rejects = arm.wait_rejects(1)
    assert rejects[0][1] == msg.sequence and "Joint limit exceeded" in rejects[0][2]
    assert arm.commands == 0


def test_out_of_workspace_chunk_rejected(arm):
    """Workspace check on the same chunk → points path; the bounds in config are TBD (#21), so a synthetic
    box and FK stand in, exactly as the driver's mock mode does."""
    robot = copy.deepcopy(arm.node.driver.robot)
    robot["arm"]["workspace_box_m"] = {"min": {"x": -0.3, "y": -0.3, "z": 0.0}, "max": {"x": 0.3, "y": 0.3, "z": 0.4}}
    core = ArmDriver(MockSerial(), robot, fk=lambda j: (j[0] * 0.2, 0.0, 0.2), sleep=lambda _s: None)
    core.set_base_stopped(True)
    msg = arm.send(goal_id="unused", points=10, joint=1.4, step=0.02)  # x = 0.2·j1 > 0.3 m once j1 > 1.5 rad
    res = core.execute(trajectory_points(msg.trajectory, NAMES, msg.gripper))
    assert res.outcome == "failure" and "Workspace limit exceeded" in res.reason
    assert core.backend.commands == []


def test_unattached_plugin_and_missing_provider_refuse(ros):
    assert plugin_guard(ActionChunk(), 0) is False
    a = Arm(ros, provider="")
    msg = a.send(points=3)
    rejects = a.wait_rejects(1)
    assert rejects[0][1] == msg.sequence and "not installed" in rejects[0][2] and a.commands == 0
