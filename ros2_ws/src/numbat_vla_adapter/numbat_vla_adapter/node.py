"""vla_adapter node (ROS env): `manipulate` action server ↔ vla_policy process over local IPC (SYS-03, #55).

Per pick/place goal:
  observation = latest wrist image (+ base image if use_base_image) with capture stamps, /joint_states (6 joints
  + gripper), instruction (goal, else config/objects.yaml) → policy → ActionChunk on action_chunks:
  goal_id, phase (4 pick / 5 place), image_stamp = OLDEST image used, sequence, inference_ms, trajectory
  (6 joints, rad; de-normalised from robot.yaml joint limits if the policy says units = normalized), gripper.
  The next request is sent while the current chunk still runs, as soon as its remaining time drops below
  request_ahead_s (async chunking). The episode ends when the policy reports done (after that chunk's
  duration), on cancel (Pause/Stop/phase change), timeout, interlock loss or a policy error.
carry_pose goals are forwarded to the arm driver's arm/carry_pose service.
look_pose goals (#144) carry 6 joint targets from the coordinator: they go to the arm driver as one
JointTrajectory on arm/joint_targets (gripper open), so the driver's guards apply, and the goal succeeds when
/joint_states is within look_pose_tolerance_rad of the target (base stopped throughout).

Image age (capture → inference request) is logged per inference; the chunk guards on the arm side (#56)
reject chunks whose image is too old at execution start.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration as DurationMsg
from builtin_interfaces.msg import Time as TimeMsg
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from numbat_interfaces.action import Manipulate
from numbat_interfaces.msg import ActionChunk

SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST, depth=5)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
REPO = Path(__file__).resolve().parents[4]
PHASE_PICK, PHASE_PLACE = 4, 5

DEFAULTS = {
    "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
    "endpoint": "unix:///tmp/numbat_vla.sock",
    "request_timeout_s": 10.0,
    "wrist_topic": "wrist_camera/image_raw",
    "base_topic": "camera/color/image_raw",
    "use_base_image": False,
    "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
    "gripper_joint": "gripper",
    "request_ahead_s": 0.2,          # ask for the next chunk when the current one has less than this left
    "observation_timeout_s": 2.0,    # wait this long for a first wrist image + joint state
    "default_timeout_s": 60.0,
    "look_pose_duration_s": 2.0,     # time_from_start of the look-pose target (arm driver interpolates)
    "look_pose_tolerance_rad": 0.03, # every joint within this of the target = look pose reached
}


def _import(name: str, subdir: str):
    try:
        return __import__(name)
    except ImportError:
        sys.path.insert(0, str(REPO / subdir))
        return __import__(name)


def image_to_rgb(msg: Image) -> np.ndarray:
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"unsupported image encoding {msg.encoding!r} (rgb8/bgr8)")
    arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    arr = arr.reshape(msg.height, msg.width, 3)
    return arr[:, :, ::-1].copy() if msg.encoding == "bgr8" else arr


def ns(t: TimeMsg) -> int:
    return t.sec * 1_000_000_000 + t.nanosec


def to_time(n: int) -> TimeMsg:
    return TimeMsg(sec=n // 1_000_000_000, nanosec=n % 1_000_000_000)


def denormalise(values: np.ndarray, limits_rad: np.ndarray) -> np.ndarray:
    """[-1, 1] → [min, max] per joint."""
    lo, hi = limits_rad[:, 0], limits_rad[:, 1]
    return lo + (np.clip(values, -1.0, 1.0) + 1.0) * 0.5 * (hi - lo)


class VlaAdapter(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("vla_adapter", **kwargs)
        for k, v in DEFAULTS.items():
            self.declare_parameter(k, v)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.ipc = _import("numbat_vla_policy.ipc", "vla/policy").ipc
        cfg = _import("numbat_config", "config").load_config(p("config_dir") or str(REPO / "config"))
        self.instructions = {c["name"]: (c["pick_instruction"], c["place_instruction"]) for c in cfg.classes}
        self.limits = np.radians([[j["min"], j["max"]] for j in cfg.robot["arm"]["joint_limits_deg"]])
        self.joint_names = list(p("joint_names"))
        self._lock = threading.Lock()
        # Images are kept SERIALIZED and deserialized only for the frame an inference uses: converting
        # every 30 FPS frame into a Python message holds the GIL and starved the IPC thread (p99 > 400 ms
        # overhead before this change, see reports/55-...).
        self._wrist: bytes | None = None
        self._base: bytes | None = None
        self._joints: JointState | None = None
        self._base_stopped = False
        self._busy = threading.Lock()                 # one goal at a time (one arm)
        self.client = self.ipc.Client(p("endpoint"), p("request_timeout_s"))
        self.timing: list[dict] = []                   # per inference: sequence, lead_ms, image_age_ms, rtt_ms, inference_ms, overhead_ms
        cb = ReentrantCallbackGroup()
        self.create_subscription(Image, p("wrist_topic"), lambda m: self._store("_wrist", m), SENSOR,
                                 callback_group=cb, raw=True)
        if p("use_base_image"):
            self.create_subscription(Image, p("base_topic"), lambda m: self._store("_base", m), SENSOR,
                                     callback_group=cb, raw=True)
        self.create_subscription(JointState, "joint_states", lambda m: self._store("_joints", m), SENSOR, callback_group=cb)
        self.create_subscription(Bool, "interlock/base_stopped", self._on_interlock, LATCHED, callback_group=cb)
        self.chunk_pub = self.create_publisher(ActionChunk, "action_chunks", RELIABLE)
        # Authority for the arm-side chunk guard (#56): goal_id of the running pick/place, "" = none.
        self.active_goal_pub = self.create_publisher(String, "vla/active_goal", LATCHED)
        self.active_goal_pub.publish(String(data=""))
        self.carry = self.create_client(Trigger, "arm/carry_pose", callback_group=cb)
        self.joint_target_pub = self.create_publisher(JointTrajectory, "arm/joint_targets", RELIABLE)
        self.server = ActionServer(self, Manipulate, "manipulate", execute_callback=self._execute,
                                   goal_callback=self._on_goal, cancel_callback=lambda _g: CancelResponse.ACCEPT,
                                   callback_group=cb)

    # ---------------------------------------------------------------- inputs
    def _store(self, attr: str, msg) -> None:
        with self._lock:
            setattr(self, attr, msg)

    def _on_interlock(self, msg: Bool) -> None:
        self._base_stopped = msg.data

    def _on_goal(self, goal: Manipulate.Goal) -> GoalResponse:
        if goal.primitive not in (Manipulate.Goal.PRIMITIVE_PICK, Manipulate.Goal.PRIMITIVE_PLACE,
                                  Manipulate.Goal.PRIMITIVE_CARRY_POSE, Manipulate.Goal.PRIMITIVE_LOOK_POSE):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _observation(self) -> tuple[dict, dict, int] | None:
        with self._lock:
            wrist, base, js = self._wrist, self._base, self._joints
        if wrist is None or js is None or (self.get_parameter("use_base_image").value and base is None):
            return None
        pos = dict(zip(js.name, js.position))
        if any(n not in pos for n in self.joint_names):
            raise ValueError(f"joint_states lacks {[n for n in self.joint_names if n not in pos]}")
        wrist = deserialize_message(wrist, Image)
        images = {"wrist": image_to_rgb(wrist)}
        stamps = {"wrist": ns(wrist.header.stamp)}
        if base is not None and self.get_parameter("use_base_image").value:
            base = deserialize_message(base, Image)
            images["base"] = image_to_rgb(base)
            stamps["base"] = ns(base.header.stamp)
        header = {"joints": [float(pos[n]) for n in self.joint_names],
                  "gripper": float(pos.get(self.get_parameter("gripper_joint").value, float("nan"))),
                  "image_stamps_ns": stamps}
        return header, images, min(stamps.values())

    # ---------------------------------------------------------------- execution
    def _result(self, gh, outcome: str, reason: str, t0: float, executed: int, status: str = "succeed"):
        res = Manipulate.Result(outcome=outcome, reason=reason, duration_s=time.monotonic() - t0,
                                chunks_executed=executed, chunks_rejected=0)
        getattr(gh, status)()
        if outcome != Manipulate.Result.OUTCOME_SUCCESS:
            self.get_logger().warn(f"manipulate {gh.request.primitive} {gh.request.goal_id[:8]}: {outcome} ({reason})")
        return res

    def _execute(self, gh):
        g: Manipulate.Goal = gh.request
        t0 = time.monotonic()
        if not self._busy.acquire(blocking=False):
            return self._result(gh, "failure", "another manipulate goal is running", t0, 0, "abort")
        try:
            if g.primitive == Manipulate.Goal.PRIMITIVE_CARRY_POSE:
                return self._carry_pose(gh, t0)
            if g.primitive == Manipulate.Goal.PRIMITIVE_LOOK_POSE:
                return self._look_pose(gh, t0)
            result = self._episode(gh, t0)
            if result.outcome != Manipulate.Result.OUTCOME_SUCCESS:
                # Cancel/failure: no chunk of this goal may move the arm any more. After success the goal
                # stays active until the next one, so the arm can finish the last chunk.
                self.active_goal_pub.publish(String(data=""))
            return result
        finally:
            self._busy.release()

    def _carry_pose(self, gh, t0):
        if not self.carry.wait_for_service(timeout_sec=2.0):
            return self._result(gh, "failure", "arm/carry_pose not available", t0, 0, "abort")
        done = threading.Event()
        fut = self.carry.call_async(Trigger.Request())
        fut.add_done_callback(lambda _f: done.set())
        if not done.wait(30.0):
            return self._result(gh, "failure", "carry pose timeout", t0, 0, "abort")
        r = fut.result()
        return self._result(gh, "success" if r.success else "failure", r.message, t0, 0,
                            "succeed" if r.success else "abort")

    def _look_pose(self, gh, t0):
        """Scripted move to the coordinator's look-pose joints through arm/joint_targets (#144)."""
        g: Manipulate.Goal = gh.request
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        target = [float(q) for q in g.joint_positions]
        if len(target) != len(self.joint_names) or not all(math.isfinite(q) for q in target):
            return self._result(gh, "failure", f"look_pose needs {len(self.joint_names)} finite joint_positions, "
                                               f"got {len(target)}", t0, 0, "abort")
        if any(not lo <= q <= hi for q, (lo, hi) in zip(target, self.limits)):
            return self._result(gh, "failure", "look_pose target outside the joint limits", t0, 0, "abort")
        if not self._base_stopped:
            return self._result(gh, "failure", "base not stopped (SAF-04 interlock)", t0, 0, "abort")
        self.active_goal_pub.publish(String(data=""))       # no VLA chunk may move the arm meanwhile
        traj = JointTrajectory(joint_names=self.joint_names + [p("gripper_joint")])
        secs = float(p("look_pose_duration_s"))
        pt = JointTrajectoryPoint(positions=target + [1.0])  # normalised gripper: 1 = open
        pt.time_from_start = DurationMsg(sec=int(secs), nanosec=int((secs - int(secs)) * 1e9))
        traj.points = [pt]
        self.joint_target_pub.publish(traj)
        timeout = float(g.timeout_s) if g.timeout_s > 0 else float(p("default_timeout_s"))
        tol = float(p("look_pose_tolerance_rad"))
        while True:
            if gh.is_cancel_requested:
                return self._result(gh, "failure", "canceled", t0, 0, "canceled")
            if not self._base_stopped:
                return self._result(gh, "failure", "base interlock lost (SAF-04)", t0, 0, "abort")
            with self._lock:
                js = self._joints
            if js is not None:
                pos = dict(zip(js.name, js.position))
                if all(n in pos for n in self.joint_names) and                         max(abs(pos[n] - q) for n, q in zip(self.joint_names, target)) <= tol:
                    return self._result(gh, "success", "look pose reached", t0, 1)
            if time.monotonic() - t0 > timeout:
                return self._result(gh, "failure", f"look pose not reached within {timeout:.0f} s", t0, 0, "abort")
            time.sleep(0.02)

    def _episode(self, gh, t0):
        g: Manipulate.Goal = gh.request
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        phase = PHASE_PICK if g.primitive == Manipulate.Goal.PRIMITIVE_PICK else PHASE_PLACE
        instruction = g.instruction
        if not instruction:
            if g.object_class not in self.instructions:
                return self._result(gh, "failure", f"no instruction and unknown class {g.object_class!r}", t0, 0, "abort")
            instruction = self.instructions[g.object_class][0 if phase == PHASE_PICK else 1]
        timeout = g.timeout_s if g.timeout_s > 0 else p("default_timeout_s")
        if not self._base_stopped:
            return self._result(gh, "failure", "base not stopped (SAF-04 interlock)", t0, 0, "abort")
        self.active_goal_pub.publish(String(data=g.goal_id))
        try:
            info, _ = self.client.request({"type": "info"})
            self.client.request({"type": "reset", "goal_id": g.goal_id, "instruction": instruction})
        except self.ipc.IPCError as exc:
            return self._result(gh, "failure", str(exc), t0, 0, "abort")

        deadline_obs = time.monotonic() + p("observation_timeout_s")
        seq, chunk_end, executed = 0, time.monotonic(), 0
        feedback = Manipulate.Feedback(stage="observing")
        while True:
            if gh.is_cancel_requested:
                return self._result(gh, "failure", "canceled", t0, executed, "canceled")
            now = time.monotonic()
            if now - t0 > timeout:
                return self._result(gh, "failure", f"timeout after {timeout:.0f} s", t0, executed, "abort")
            if not self._base_stopped:
                return self._result(gh, "failure", "base interlock lost (SAF-04)", t0, executed, "abort")
            if chunk_end - now > p("request_ahead_s"):
                time.sleep(min(0.01, chunk_end - now - p("request_ahead_s")))
                continue
            try:
                obs = self._observation()
            except ValueError as exc:
                return self._result(gh, "failure", str(exc), t0, executed, "abort")
            if obs is None:
                if time.monotonic() > deadline_obs:
                    return self._result(gh, "failure", "no wrist image / joint state", t0, executed, "abort")
                time.sleep(0.01)
                continue
            header, images, oldest_ns = obs
            lead_s = chunk_end - time.monotonic()        # > 0: requested while the previous chunk still runs
            req_ns = self.get_clock().now().nanoseconds
            age_ms = (req_ns - oldest_ns) / 1e6
            t_req = time.perf_counter()
            try:
                reply, _ = self.client.request({"type": "infer", "goal_id": g.goal_id, "phase": phase,
                                                "instruction": instruction, **header}, images)
            except self.ipc.IPCError as exc:
                return self._result(gh, "failure", str(exc), t0, executed, "abort")
            rtt_ms = (time.perf_counter() - t_req) * 1000.0
            if gh.is_cancel_requested:          # Pause/Stop arrived during inference: never publish this chunk
                return self._result(gh, "failure", "canceled", t0, executed, "canceled")
            if not self._base_stopped:          # Interlock dropped during inference: never publish this chunk
                return self._result(gh, "failure", "base interlock lost (SAF-04)", t0, executed, "abort")
            seq += 1
            try:
                chunk = self._chunk(g.goal_id, phase, oldest_ns, seq, reply)
            except (KeyError, TypeError, ValueError) as exc:
                return self._result(gh, "failure", f"bad policy chunk: {exc}", t0, executed, "abort")
            self.chunk_pub.publish(chunk)
            executed += 1
            n, dt = len(reply["positions"]), float(reply["dt_s"])
            chunk_end = max(chunk_end, time.monotonic()) + n * dt
            self.timing.append({"sequence": seq, "lead_ms": lead_s * 1000.0, "image_age_ms": age_ms, "rtt_ms": rtt_ms, "inference_ms": reply["inference_ms"],
                                "overhead_ms": rtt_ms - reply["inference_ms"]})
            self.get_logger().info(f"inference {g.goal_id[:8]}#{seq}: image age {age_ms:.0f} ms, policy "
                                   f"{reply['inference_ms']:.1f} ms, adapter overhead {rtt_ms - reply['inference_ms']:.1f} ms")
            feedback.stage, feedback.chunks_executed = "executing", executed
            feedback.last_image_age_ms, feedback.elapsed_s = float(age_ms), time.monotonic() - t0
            gh.publish_feedback(feedback)
            if reply.get("done"):
                while time.monotonic() < chunk_end:   # let the last chunk play out
                    if gh.is_cancel_requested:
                        return self._result(gh, "failure", "canceled", t0, executed, "canceled")
                    time.sleep(0.01)
                outcome = reply.get("outcome") or "uncertain"
                return self._result(gh, outcome, reply.get("reason", ""), t0, executed,
                                    "succeed" if outcome == "success" else "abort")

    def _chunk(self, goal_id: str, phase: int, image_ns: int, seq: int, reply: dict) -> ActionChunk:
        pos = np.asarray(reply["positions"], dtype=float)
        if pos.ndim != 2 or pos.shape[1] != len(self.joint_names) or len(reply["gripper"]) != len(pos):
            raise ValueError(f"policy chunk shape {pos.shape} / gripper {len(reply['gripper'])} invalid")
        if reply.get("units") == "normalized":
            pos = denormalise(pos, self.limits)
        msg = ActionChunk(goal_id=goal_id, phase=phase, image_stamp=to_time(image_ns), sequence=seq,
                          inference_ms=float(reply["inference_ms"]),
                          gripper=[float(x) for x in reply["gripper"]])
        msg.header.stamp = self.get_clock().now().to_msg()
        traj = JointTrajectory(joint_names=self.joint_names)
        dt = float(reply["dt_s"])
        for i, row in enumerate(pos):
            t = (i + 1) * dt
            sec = int(math.floor(t))
            traj.points.append(JointTrajectoryPoint(positions=[float(v) for v in row],
                                                    time_from_start=DurationMsg(sec=sec, nanosec=int((t - sec) * 1e9))))
        msg.trajectory = traj
        return msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VlaAdapter()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.client.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
