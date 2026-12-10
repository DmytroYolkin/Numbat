"""ROS owner of the arm; default backend is synthetic and disconnected from hardware."""
from collections import deque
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
    STREAM_TARGETS_DEFAULT = False   # recording_arm turns it on (#217)

    def __init__(self, **kwargs):
        super().__init__("arm_driver", **kwargs)
        defaults = {"backend": "mock", "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
                    "joint_state_rate_hz": 20.0, "speed": 10, "timeout_s": 10.0,
                    "enable_hardware_motion": False, "fk_provider": "", "chunk_guard_provider": "",
                    "chunk_queue_depth": 2,
                    "gripper_open_value": -1, "gripper_closed_value": -1,
                    "deadman_button": 0, "joy_axes": [0, 1, 2, 3, 4, 5], "jog_step_rad": 0.02,
                    "stream_targets": self.STREAM_TARGETS_DEFAULT, "supersede_wait_s": 0.5}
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
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arm-motion")
        self._future = None
        self._future_streamed = False
        self._submission_lock = threading.RLock()
        self._sequences = {}
        # VLA chunks that arrive while a chunk runs wait here (FIFO, bounded); the guard re-checks each one
        # when it starts. Pause/Stop/phase change/goal change/interlock loss discards them (#56, VLA-06).
        self._chunk_queue = deque()
        self.chunk_rejects = []          # (goal_id, sequence, reason) for every rejected or discarded chunk
        self.callbacks = ReentrantCallbackGroup()
        provider = plugin(self.value("chunk_guard_provider")) if self.value("chunk_guard_provider") else None
        attach = getattr(provider, "attach", None)
        self.chunk_guard = attach(self) if callable(attach) else provider
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.states = self.create_publisher(JointState, "joint_states", reliable)
        self.interlock = self.create_subscription(Bool, "interlock/base_stopped", self._interlock, latched, callback_group=self.callbacks)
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

    def _interlock(self, message):
        if message.data is not True:          # discard first, so the cancelled motion cannot start a queued chunk
            self.clear_chunk_queue("base interlock lost")
        self.driver.set_base_stopped(message.data)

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

    def _submit(self, points, extra_guard=None, timeout_s=None, streamed=False):
        with self._submission_lock:
            if streamed and self._future is not None and not self._future.done() and self._future_streamed:
                # #217: the newest streamed target wins; the one in flight ends at its next wait ("superseded")
                self.driver.supersede()
                try:
                    self._future.result(timeout=self.value("supersede_wait_s"))
                except Exception:
                    pass
            if self._future is not None and not self._future.done():
                raise GuardError("Arm is busy; motion is not queued behind another request")
            self._future_streamed = streamed
            self._future = self._pool.submit(self.driver.execute, points, speed=self.value("speed"),
                timeout_s=self.value("timeout_s") if timeout_s is None else timeout_s, extra_guard=extra_guard,
                cancellation_generation=self.driver.cancellation_generation)
            self._future.add_done_callback(self._log_result)
            return self._future

    def _log_result(self, future):
        if future.cancelled():
            self.get_logger().info("Motion cancelled before worker start")
            return
        result = future.result()
        # 10 Hz streams: log only what went wrong; a log line per target costs the arm process real time (#217)
        if result.outcome == "superseded" or (self._future_streamed and result.outcome == "success"):
            return
        self.get_logger().info(str(result))

    def _targets(self, message):
        try:
            points = trajectory_points(message, self.driver.names)
            if not self.value("stream_targets"):
                return self._submit(points)
            # Streaming (#217, 10 Hz expert / jog): a single target is sent as soon as the control rate allows
            # (time 0, paced by control_loop_hz) instead of waiting its time_from_start, and it replaces the
            # streamed target in flight. Guards, interlock and feedback checks are the same as for any motion.
            if len(points) == 1:
                points = [Point(0.0, points[0].positions_rad, points[0].gripper)]
            self._submit(points, streamed=True)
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

    def _reject_chunk(self, message, reason):
        self.chunk_rejects.append((message.goal_id, message.sequence, reason))
        self.get_logger().error(f"Action chunk rejected: {message.goal_id[:8] or '-'}#{message.sequence}: {reason}")

    def _chunk_veto(self, message, at_start=True):
        """None if the chunk may move the arm now, else the reason.
        at_start (arrival, start of execution): image age (VLA-04) + the full #56 guard.
        During execution (before each point): the guard's authorisation only (goal, phase, task state), so a
        chunk that started with a fresh image is not cut off when that image ages past the limit mid-chunk."""
        now = self.get_clock().now().nanoseconds
        guard = self.chunk_guard
        if at_start:
            stamp = message.image_stamp.sec * 1_000_000_000 + message.image_stamp.nanosec
            age_ms = (now - stamp) / 1e6
            limit = self.driver.robot["timing"]["image_age_reject_ms"]
            if not 0 <= age_ms <= limit:
                return f"image age {age_ms:.0f} ms outside 0..{limit} ms"
        else:
            guard = getattr(guard, "authorised", guard)
        if guard(message, now) is not True:
            return getattr(self.chunk_guard, "last_reason", "") or "VLA chunk guard rejected chunk"
        return None

    def _chunk(self, message):
        try:
            if self.chunk_guard is None:
                raise GuardError("VLA chunk guard provider (#56) not installed; refusing chunk")
            if not message.goal_id or message.phase not in (4, 5) or message.sequence <= self._sequences.get(message.goal_id, -1):
                raise GuardError("Invalid phase/goal or repeated/out-of-order sequence")
            veto = self._chunk_veto(message)
            if veto:
                raise GuardError(veto)
            points = trajectory_points(message.trajectory, self.driver.names, message.gripper)
            with self._submission_lock:
                if (self._future is not None and not self._future.done()) or self._chunk_queue:
                    if len(self._chunk_queue) >= self.value("chunk_queue_depth"):
                        raise GuardError(f"chunk queue full ({self.value('chunk_queue_depth')})")
                    self._sequences[message.goal_id] = message.sequence
                    self._chunk_queue.append((message, points))
                    return
                self._sequences[message.goal_id] = message.sequence
                self._start_chunk(message, points)
        except Exception as error:
            self._reject_chunk(message, str(error))

    def _start_chunk(self, message, points):
        stopped = []

        def still_authorised():                  # re-checked before every dispatched point
            veto = self._chunk_veto(message, at_start=False)
            if veto:
                stopped.append(veto)
                self._reject_chunk(message, f"stopped during execution: {veto}")
            return veto is None

        def done(future):
            result = None if future.cancelled() else future.result()
            if result is not None and result.outcome == "failure" and not stopped:
                # joint limit / workspace / interlock / timeout from the driver core (#17)
                self._reject_chunk(message, f"arm guard: {result.reason}")
            self._next_chunk()

        self._submit(points, extra_guard=still_authorised).add_done_callback(done)

    def _next_chunk(self):
        while True:
            with self._submission_lock:
                if not self._chunk_queue or (self._future is not None and not self._future.done()):
                    return
                message, points = self._chunk_queue.popleft()
                veto = self._chunk_veto(message)          # VLA-04: image age at execution start
                if veto is None:
                    try:
                        self._start_chunk(message, points)
                        return
                    except Exception as error:
                        veto = str(error)
            self._reject_chunk(message, f"at execution start: {veto}")

    def clear_chunk_queue(self, reason):
        with self._submission_lock:
            dropped = list(self._chunk_queue)
            self._chunk_queue.clear()
        for message, _ in dropped:
            self._reject_chunk(message, f"discarded from queue: {reason}")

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
