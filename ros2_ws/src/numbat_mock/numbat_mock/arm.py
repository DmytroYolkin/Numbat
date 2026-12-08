"""Mock myCobot arm: /joint_states (6 joints + gripper), Manipulate action server, arm/carry_pose service,
arm/joint_targets (JointTrajectory, last point: 6 joints + normalised gripper, like the arm driver; used by the
vla_adapter for look_pose, #144). Manipulate also accepts look_pose (joint_positions, gripper open).

Scenario parameters (runtime-switchable):
  fail_picks            the first N pick goals fail (failed-pick scenario); then picks succeed
  pick_outcome          outcome after the failures: "success" | "failure" | "uncertain"
  place_outcome         "success" | "failure" | "uncertain"
  manipulate_duration_s time per primitive, s
  require_base_stopped  reject goals while /interlock/base_stopped is false (SAF-04)
"""
from __future__ import annotations

import math
import threading
import time

import rclpy
from numbat_interfaces.action import Manipulate
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from .common import LATCHED, RELIABLE, declare, param

DEFAULTS = {
    "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
    "gripper_joint": "gripper",
    "joint_state_rate_hz": 20.0,     # ≥ 10 Hz (EC-04)
    "manipulate_duration_s": 2.0,
    "fail_picks": 0,
    "pick_outcome": "success",
    "place_outcome": "success",
    "require_base_stopped": False,
    "chunk_period_s": 0.5,           # one simulated action chunk per period (feedback counter)
    # Mock poses (NOT measured; carry pose is TBD in config/robot.yaml)
    "home_pose_rad": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "carry_pose_rad": [0.0, 0.6, -1.2, 0.6, 0.0, 0.0],
    "pick_pose_rad": [0.0, -0.9, 0.9, 0.9, 0.0, 0.0],
    "place_pose_rad": [1.2, -0.4, 0.4, 0.6, 0.0, 0.0],
}
OUTCOMES = {"success": Manipulate.Result.OUTCOME_SUCCESS, "failure": Manipulate.Result.OUTCOME_FAILURE,
            "uncertain": Manipulate.Result.OUTCOME_UNCERTAIN}


class MockArm(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("mock_arm", **kwargs)
        declare(self, DEFAULTS)
        self._lock = threading.Lock()
        self.positions = list(param(self, "home_pose_rad"))
        self.gripper = 1.0           # 0 closed … 1 open
        self.holding = False
        self.base_stopped = True
        self.picks_seen = 0
        self.goals: list[tuple[str, list[float]]] = []   # (primitive, joint_positions) per goal, for tests
        self.pub = self.create_publisher(JointState, "joint_states", RELIABLE)
        self.create_subscription(Bool, "interlock/base_stopped", self._interlock, LATCHED)
        self.create_timer(1.0 / param(self, "joint_state_rate_hz"), self._publish)
        self.create_service(Trigger, "arm/carry_pose", self._carry_pose_srv)
        self.create_subscription(JointTrajectory, "arm/joint_targets", self._joint_targets, RELIABLE)
        self.action = ActionServer(self, Manipulate, "manipulate", execute_callback=self._execute,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=ReentrantCallbackGroup())
        self.get_logger().info("mock_arm ready: /joint_states, manipulate, arm/carry_pose")

    def _interlock(self, msg: Bool) -> None:
        self.base_stopped = msg.data

    def _publish(self) -> None:
        with self._lock:
            pos, grip = list(self.positions), self.gripper
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(param(self, "joint_names")) + [param(self, "gripper_joint")]
        msg.position = [float(p) for p in pos] + [float(grip)]
        self.pub.publish(msg)

    def _move(self, target: list[float], gripper: float, duration: float, goal_handle=None,
              feedback: Manipulate.Feedback | None = None) -> bool:
        """Linear joint interpolation; returns False if canceled."""
        with self._lock:
            start, g0 = list(self.positions), self.gripper
        t0 = time.monotonic()
        while True:
            f = min(1.0, (time.monotonic() - t0) / max(duration, 1e-3))
            with self._lock:
                self.positions = [a + f * (b - a) for a, b in zip(start, target)]
                self.gripper = g0 + f * (gripper - g0)
            if goal_handle is not None and goal_handle.is_cancel_requested:
                return False
            if f >= 1.0:
                return True
            time.sleep(0.02)

    def _joint_targets(self, msg: JointTrajectory) -> None:
        """Move to the last point (same joint names/order as the arm driver; rejected while the base moves)."""
        names = list(param(self, "joint_names")) + [param(self, "gripper_joint")]
        if list(msg.joint_names) != names or not msg.points or len(msg.points[-1].positions) != len(names):
            self.get_logger().error("joint target rejected: joint names/order or size do not match")
            return
        if param(self, "require_base_stopped") and not self.base_stopped:
            self.get_logger().error("joint target rejected: base not stopped (SAF-04 interlock)")
            return
        last = msg.points[-1]
        target, grip = [float(v) for v in last.positions[:6]], float(last.positions[6])
        duration = last.time_from_start.sec + last.time_from_start.nanosec * 1e-9
        threading.Thread(target=self._move, args=(target, grip, duration), daemon=True).start()

    def _carry_pose_srv(self, _req, res: Trigger.Response) -> Trigger.Response:
        self._move(list(param(self, "carry_pose_rad")), self.gripper, 0.5)
        res.success, res.message = True, "carry pose reached (mock)"
        return res

    def _execute(self, goal_handle):
        goal: Manipulate.Goal = goal_handle.request
        result = Manipulate.Result()
        self.goals.append((goal.primitive, [float(q) for q in goal.joint_positions]))
        t0 = time.monotonic()
        if param(self, "require_base_stopped") and not self.base_stopped:
            goal_handle.abort()
            result.outcome, result.reason = Manipulate.Result.OUTCOME_FAILURE, "base not stopped (SAF-04 interlock)"
            return result

        duration = param(self, "manipulate_duration_s")
        feedback = Manipulate.Feedback(stage="executing")
        if goal.primitive == Manipulate.Goal.PRIMITIVE_PICK:
            self.picks_seen += 1
            if self.picks_seen <= param(self, "fail_picks"):
                outcome, reason = "failure", f"mock: object not lifted (failed pick {self.picks_seen}/{param(self, 'fail_picks')})"
            else:
                outcome, reason = param(self, "pick_outcome"), "mock pick"
            target, grip = list(param(self, "pick_pose_rad")), 0.0
        elif goal.primitive == Manipulate.Goal.PRIMITIVE_PLACE:
            outcome, reason = param(self, "place_outcome"), f"mock place in box {goal.box}"
            target, grip = list(param(self, "place_pose_rad")), 1.0
        elif goal.primitive == Manipulate.Goal.PRIMITIVE_CARRY_POSE:
            outcome, reason = "success", "mock carry pose"
            target, grip = list(param(self, "carry_pose_rad")), self.gripper
        elif goal.primitive == Manipulate.Goal.PRIMITIVE_LOOK_POSE:
            if len(goal.joint_positions) != 6:
                goal_handle.abort()
                result.outcome = Manipulate.Result.OUTCOME_FAILURE
                result.reason = f"look_pose needs 6 joint_positions, got {len(goal.joint_positions)}"
                return result
            outcome, reason = "success", "mock look pose"
            target, grip = [float(q) for q in goal.joint_positions], 1.0
        else:
            goal_handle.abort()
            result.outcome, result.reason = Manipulate.Result.OUTCOME_FAILURE, f"unknown primitive {goal.primitive!r}"
            return result

        # Simulated execution with feedback; one "chunk" per chunk_period_s
        n_chunks = max(1, math.ceil(duration / param(self, "chunk_period_s")))
        for i in range(n_chunks):
            ok = self._move(target, grip, duration / n_chunks, goal_handle)
            feedback.chunks_executed = i + 1
            feedback.elapsed_s = time.monotonic() - t0
            feedback.last_image_age_ms = 0.0
            goal_handle.publish_feedback(feedback)
            if not ok:
                goal_handle.canceled()
                result.outcome, result.reason = Manipulate.Result.OUTCOME_FAILURE, "canceled"
                result.chunks_executed = i + 1
                return result

        if goal.primitive == Manipulate.Goal.PRIMITIVE_PICK:
            self.holding = outcome == "success"
            if not self.holding:  # failed pick: open gripper again
                self._move(target, 1.0, 0.2)
        elif goal.primitive == Manipulate.Goal.PRIMITIVE_PLACE and outcome == "success":
            self.holding = False
        result.outcome = OUTCOMES.get(outcome, Manipulate.Result.OUTCOME_FAILURE)
        result.reason = reason
        result.duration_s = time.monotonic() - t0
        result.chunks_executed = n_chunks
        if result.outcome == Manipulate.Result.OUTCOME_SUCCESS:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        return result


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MockArm()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
