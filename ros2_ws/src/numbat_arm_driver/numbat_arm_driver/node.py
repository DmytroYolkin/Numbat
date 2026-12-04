"""ROS owner of the arm; default backend is synthetic and disconnected from hardware."""
from concurrent.futures import ThreadPoolExecutor
import copy
import importlib
import math
import os
from pathlib import Path
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory
from numbat_interfaces.action import Manipulate
from numbat_interfaces.msg import ActionChunk

from .backend import MockSerial, PymycobotSerial
from .core import ArmDriver, GuardError, Point, Result, finite, jog_points


def plugin(name):
    module, function = name.split(":", 1)
    result = getattr(importlib.import_module(module), function)
    if not callable(result):
        raise ValueError("Plugin must be callable")
    return result


def trajectory_points(trajectory, names, grippers=None):
    expected = names if grippers is not None else names + ["gripper"]
    if list(trajectory.joint_names) != expected:
        raise GuardError("Trajectory joint names/order do not match driver")
    if grippers is not None and len(grippers) != len(trajectory.points):
        raise GuardError("One gripper target required per trajectory point")
    result = []
    for i, point in enumerate(trajectory.points):
        if len(point.positions) != len(expected) or point.velocities or point.accelerations or point.effort:
            raise GuardError("Only complete position targets are supported")
        stamp = point.time_from_start
        if stamp.sec < 0 or not 0 <= stamp.nanosec < 1_000_000_000:
            raise GuardError("Invalid trajectory duration")
        result.append(Point(stamp.sec + stamp.nanosec / 1e9, tuple(point.positions[:6]),
                            grippers[i] if grippers is not None else point.positions[6]))
    return result


class ArmNode(Node):
    def __init__(self, **kwargs):
        super().__init__("arm_driver", **kwargs)
        defaults = {"backend": "mock", "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
                    "joint_state_rate_hz": 20.0, "speed": 10, "timeout_s": 10.0,
                    "enable_hardware_motion": False, "fk_provider": "", "chunk_guard_provider": "",
                    "gripper_open_value": -1, "gripper_closed_value": -1,
                    "deadman_button": 0, "joy_axes": [0, 1, 2, 3, 4, 5], "jog_step_rad": 0.02}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        from numbat_config import load_file
        path = self.value("config_dir") or str(Path(__file__).resolve().parents[4] / "config")
        robot = copy.deepcopy(load_file("robot", path))
        rate = self.value("joint_state_rate_hz")
        if not finite([rate]) or rate < robot["arm"]["min_joint_state_rate_hz"] or rate > 100:
            raise ValueError("Joint-state rate must meet configured minimum and be <=100 Hz")
        backend_name = self.value("backend")
        if backend_name == "mock":
            backend = MockSerial()
            # Explicitly synthetic fixture bounds/FK. Never applied to hardware.
            robot["arm"]["workspace_box_m"] = {"min": dict(x=-1.0, y=-1.0, z=-1.0), "max": dict(x=1.0, y=1.0, z=1.0)}
            fk = lambda joints: (joints[0] * 0.1, joints[1] * 0.1, 0.2 + joints[2] * 0.05)
        elif backend_name == "hardware":
            if not self.value("enable_hardware_motion") or not self.value("fk_provider"):
                raise ValueError("Hardware requires explicit enable and a calibrated FK provider")
            # Check every required configuration value before opening a serial port.
            box = robot["arm"]["workspace_box_m"]
            if any(not finite([box[b][a]]) for b in ("min", "max") for a in ("x", "y", "z")):
                raise ValueError("Measured workspace bounds required before hardware connection")
            fk = plugin(self.value("fk_provider"))
            backend = PymycobotSerial(robot["arm"]["serial"]["port"], robot["arm"]["serial"]["baud"],
                gripper_open_value=self.value("gripper_open_value"), gripper_closed_value=self.value("gripper_closed_value"))
        else:
            raise ValueError("backend must be mock or hardware")
        self.driver = ArmDriver(backend, robot, fk=fk)
        self.chunk_guard = plugin(self.value("chunk_guard_provider")) if self.value("chunk_guard_provider") else None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arm-motion")
        self._future = None
        self._submission_lock = threading.Lock()
        self._sequences = {}
        self.callbacks = ReentrantCallbackGroup()
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.states = self.create_publisher(JointState, "joint_states", reliable)
        self.interlock = self.create_subscription(Bool, "interlock/base_stopped", lambda msg: self.driver.set_base_stopped(msg.data), latched, callback_group=self.callbacks)
        self.targets = self.create_subscription(JointTrajectory, "arm/joint_targets", self._targets, reliable, callback_group=self.callbacks)
        self.chunks = self.create_subscription(ActionChunk, "action_chunks", self._chunk, reliable, callback_group=self.callbacks)
        self.joy = self.create_subscription(Joy, "arm/joy", self._joy, reliable, callback_group=self.callbacks)
        self.timer = self.create_timer(1 / rate, self._publish, callback_group=self.callbacks)
        self.carry = self.create_service(Trigger, "arm/carry_pose", self._carry, callback_group=self.callbacks)
        self.action = ActionServer(self, Manipulate, "arm/manipulate", self._manipulate,
            cancel_callback=self._cancel_goal, callback_group=self.callbacks)
        self.get_logger().info(f"arm_driver: {backend_name}; {rate} Hz requested; motion requires base-stopped interlock")

    def value(self, name):
        return self.get_parameter(name).value

    def _publish(self):
        try:
            angles, gripper = self.driver.read_state()
            message = JointState()
            message.header.stamp = self.get_clock().now().to_msg()
            message.name = self.driver.names + ["gripper"]
            message.position = angles + [gripper]
            self.states.publish(message)
        except Exception as error:
            self.driver.fault = f"Feedback failure: {error}"
            self.driver.cancel()
            self.get_logger().error(self.driver.fault)

    def _submit(self, points, extra_guard=None, timeout_s=None):
        with self._submission_lock:
            if self._future is not None and not self._future.done():
                raise GuardError("Arm is busy; motion is not queued behind another request")
            self._future = self._pool.submit(self.driver.execute, points, speed=self.value("speed"),
                timeout_s=self.value("timeout_s") if timeout_s is None else timeout_s, extra_guard=extra_guard,
                cancellation_generation=self.driver.cancellation_generation)
            self._future.add_done_callback(lambda future: self.get_logger().info(
                "Motion cancelled before worker start" if future.cancelled() else str(future.result())))
            return self._future

    def _targets(self, message):
        try:
            self._submit(trajectory_points(message, self.driver.names))
        except Exception as error:
            self.get_logger().error(f"Joint target rejected: {error}")

    def _joy(self, message):
        try:
            button, axes = self.value("deadman_button"), self.value("joy_axes")
            if button < 0 or len(axes) != 6 or any(i < 0 for i in axes):
                raise GuardError("Invalid gamepad mapping")
            active = button < len(message.buttons) and message.buttons[button] == 1
            if not active:
                self.driver.cancel()
                return
            if any(i >= len(message.axes) for i in axes):
                raise GuardError("Gamepad does not provide configured axes")
            points = jog_points(self.driver, [message.axes[i] for i in axes], deadman=True, step_rad=self.value("jog_step_rad"))
            self._submit(points)
        except Exception as error:
            self.get_logger().error(f"Jog rejected: {error}")

    def _chunk(self, message):
        try:
            if self.chunk_guard is None:
                raise GuardError("VLA chunk guard provider (#56) not installed; refusing chunk")
            if not message.goal_id or message.phase not in (4, 5) or message.sequence <= self._sequences.get(message.goal_id, -1):
                raise GuardError("Invalid phase/goal or repeated/out-of-order sequence")
            def guard():
                stamp = message.image_stamp.sec * 1_000_000_000 + message.image_stamp.nanosec
                now = self.get_clock().now().nanoseconds
                age_ms = (now - stamp) / 1e6
                return 0 <= age_ms <= self.driver.robot["timing"]["image_age_reject_ms"] and self.chunk_guard(message, now) is True
            if not guard():
                raise GuardError("Image age or external VLA guard rejected chunk")
            self._submit(trajectory_points(message.trajectory, self.driver.names, message.gripper), extra_guard=guard)
            self._sequences[message.goal_id] = message.sequence
        except Exception as error:
            self.get_logger().error(f"Action chunk rejected: {error}")

    def _carry_result(self, timeout_s=None):
        future = None
        try:
            timeout_s = self.value("timeout_s") if timeout_s is None else timeout_s
            if not finite([timeout_s]) or timeout_s <= 0:
                raise GuardError("A positive timeout is required")
            future = self._submit(self.driver.carry_points(), timeout_s=timeout_s)
            return future.result(timeout=timeout_s + 1)
        except Exception as error:
            if future is not None:
                future.cancel()
                self.driver.cancel()
            return Result("failure", str(error), 0.0, 0)

    def _carry(self, request, response):
        result = self._carry_result()
        response.success, response.message = result.outcome == "success", result.reason
        return response

    def _cancel_goal(self, goal):
        self.driver.cancel()
        with self._submission_lock:
            if self._future is not None:
                self._future.cancel()
        return CancelResponse.ACCEPT

    def _manipulate(self, goal):
        if goal.request.primitive == "carry_pose":
            result = self._carry_result(goal.request.timeout_s)
        else:
            result = Result("uncertain", "Pick/place policy and object verification belong to vla_adapter; driver does not invent an outcome", 0.0, 0)
        response = Manipulate.Result(outcome=result.outcome, reason=result.reason, duration_s=float(result.duration_s),
                                     chunks_executed=int(result.points_executed > 0), chunks_rejected=int(result.outcome == "failure"))
        if goal.is_cancel_requested:
            goal.canceled()
        elif result.outcome == "failure":
            goal.abort()
        else:
            goal.succeed()
        return response

    def destroy_node(self):
        self.driver.cancel()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self.action.destroy()
        with self.driver.lock:
            self.driver.backend.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArmNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
