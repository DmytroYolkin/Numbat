"""coordinator node: runs the task state machine (core.py) against the ROS interfaces of docs/topics.md.

Subscribes  task_command (RELIABLE), control_heartbeat (SENSOR), targets (LATCHED), battery_state (SENSOR),
            amcl_pose (LATCHED), odom (base stopped?), camera/color/camera_info (camera check)
Publishes   task_status (LATCHED, on change + status_rate_hz), task_report (LATCHED),
            interlock/base_stopped (LATCHED)
Clients     navigate_to_pose, align_station, manipulate (actions); next_lookout, approach_pose,
            target_memory/update, target_memory/reset, yolo_seg/set_paused, arm/carry_pose (services)

Look pose (#144): a ``manipulate`` op with primitive ``look_pose`` carries the target's map point; this node
turns it into joints with numbat_kinematics.look (robot pose from TF map → base_footprint, mount, IK, look
height from config/robot.yaml) and sends them in ``Manipulate.Goal.joint_positions``.

Everything runs in one single-threaded executor: callbacks and future completions never overlap, so the
core needs no locks.
"""
from __future__ import annotations

import math
import os
import sys
import uuid
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Quaternion
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, CameraInfo
from std_msgs.msg import Bool, Header
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from numbat_interfaces.action import AlignStation, Manipulate
from numbat_interfaces.msg import TargetArray, TaskCommand, TaskReport, TaskStatus
from numbat_interfaces.srv import ApproachPose, NextLookout, UpdateTarget

from . import core
from .core import CANCELED, FAILED, OK, UNCERTAIN, Op, Result

SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST, depth=5)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
REPO_CONFIG = Path(__file__).resolve().parents[4] / "config"

DEFAULTS = {
    "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
    "map_frame": "map",
    "robot_frame": "base_footprint",
    "status_rate_hz": 1.0,
    "watchdog_period_s": 0.2,
    "odom_topic": "odom",
    "stopped_speed_mps": 0.02,       # |v| below → base stopped (CTL-04 confirmation)
    "stopped_yaw_rate_radps": 0.05,
    "require_localization": True,    # phase 1: confident AMCL pose
    "localize_timeout_s": 10.0,
    "require_camera": True,          # Continue: fresh camera frame
    "camera_info_topic": "camera/color/camera_info",
    "camera_max_age_s": 1.0,
    "service_timeout_s": 5.0,
    "predock_distance_m": 0.40,
    "lookout_dwell_s": 1.0,
    "manipulate_timeout_s": 60.0,
    "look_pose_timeout_s": 15.0,
    "align_timeout_s": 30.0,
    "max_nav_failures": 3,
    "place_retries": 1,
}


def import_numbat_config():
    try:
        import numbat_config
    except ImportError:
        sys.path.insert(0, str(REPO_CONFIG))
        import numbat_config
    return numbat_config


def to_time(t: float) -> TimeMsg:
    sec = int(math.floor(t))
    return TimeMsg(sec=sec, nanosec=int((t - sec) * 1e9))


def load_settings(config_dir: str, p) -> tuple[core.Settings, float, float]:
    """core.Settings + (max position std, max yaw std) from config; ConfigError names any needed TBD."""
    nc = import_numbat_config()
    cfg = nc.load_config(config_dir or None)
    classes = {c["name"]: {"box": c["box"], "pick_instruction": c["pick_instruction"],
                           "place_instruction": c["place_instruction"]} for c in cfg.classes}
    stations = {}
    for st in cfg.arena["stations"]:
        pose = cfg.require("arena", "stations", cfg.arena["stations"].index(st), "docking_pose")
        stations[st["name"]] = (float(pose["x_m"]), float(pose["y_m"]), math.radians(float(pose["yaw_deg"])))
    nav, timing = cfg.robot["navigation"], cfg.robot["timing"]
    s = core.Settings(classes=classes, stations=stations, max_repark=int(nav["max_repark_attempts"]),
                      contact_loss_s=float(timing["contact_loss_pause_s"]),
                      predock_distance_m=p("predock_distance_m"), lookout_dwell_s=p("lookout_dwell_s"),
                      manipulate_timeout_s=p("manipulate_timeout_s"), look_pose_timeout_s=p("look_pose_timeout_s"),
                      align_timeout_s=p("align_timeout_s"),
                      max_nav_failures=p("max_nav_failures"), place_retries=p("place_retries"))
    tol = nav["localization_tolerance"]
    return s, float(tol["position_m"]), float(tol["yaw_deg"])


def load_look_planner(config_dir: str):
    """(LookPlanner, "") or (None, why): a TBD calibration only fails the look pose, not the whole node."""
    nc = import_numbat_config()
    from numbat_kinematics.look import LookPlanner
    try:
        return LookPlanner.from_robot_config(nc.load_file("robot", config_dir or None)), ""
    except ValueError as exc:   # CalibrationMissing is a ValueError
        return None, str(exc)


class CoordinatorNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("coordinator", **kwargs)
        for k, v in DEFAULTS.items():
            self.declare_parameter(k, v)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        settings, self.max_pos_std, self.max_yaw_std_deg = load_settings(p("config_dir") or str(REPO_CONFIG), p)
        self.look, self.look_error = load_look_planner(p("config_dir") or str(REPO_CONFIG))
        if self.look is None:
            self.get_logger().warn(f"look pose unavailable, every pick attempt will fail: {self.look_error}")
        self.battery = (float("nan"), float("nan"))
        self.amcl: PoseWithCovarianceStamped | None = None
        self.camera_stamp = -1e9
        self._handles: dict[int, object] = {}       # op token → goal handle (for cancel)
        self._cancel_requested: set[int] = set()
        self._warned: set[str] = set()
        self.tf = Buffer()
        self._tf_listener = TransformListener(self.tf, self)

        self.status_pub = self.create_publisher(TaskStatus, "task_status", LATCHED)
        self.report_pub = self.create_publisher(TaskReport, "task_report", LATCHED)
        self.interlock_pub = self.create_publisher(Bool, "interlock/base_stopped", LATCHED)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.align = ActionClient(self, AlignStation, "align_station")
        self.manip = ActionClient(self, Manipulate, "manipulate")
        self.srv = {"next_lookout": self.create_client(NextLookout, "next_lookout"),
                    "approach_pose": self.create_client(ApproachPose, "approach_pose"),
                    "target_update": self.create_client(UpdateTarget, "target_memory/update"),
                    "target_reset": self.create_client(Trigger, "target_memory/reset"),
                    "yolo_paused": self.create_client(SetBool, "yolo_seg/set_paused"),
                    "carry_pose": self.create_client(Trigger, "arm/carry_pose")}

        self.core = core.Coordinator(settings, now=self._now, execute=self._execute, cancel=self._cancel,
                                     publish=lambda c: self._publish_status(), report=self._publish_report,
                                     set_interlock=self._set_interlock, robot_xy=self._robot_xy)

        self.create_subscription(TaskCommand, "task_command", self._on_command, RELIABLE)
        self.create_subscription(Header, "control_heartbeat", lambda _m: self.core.on_heartbeat(), SENSOR)
        self.create_subscription(TargetArray, "targets", self._on_targets, LATCHED)
        self.create_subscription(BatteryState, "battery_state", self._on_battery, SENSOR)
        self.create_subscription(PoseWithCovarianceStamped, "amcl_pose", self._on_amcl, LATCHED)
        self.create_subscription(Odometry, p("odom_topic"), self._on_odom, SENSOR)
        self.create_subscription(CameraInfo, p("camera_info_topic"), self._on_camera, SENSOR)
        self.create_timer(p("watchdog_period_s"), self.core.tick)
        self.create_timer(1.0 / p("status_rate_hz"), self._publish_status)
        self._publish_status()

    # ---------------------------------------------------------------- helpers
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _warn_once(self, key: str, text: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.get_logger().warn(text)

    def _robot_xy(self):
        pose = self._robot_pose()
        return None if pose is None else pose[:2]

    def _robot_pose(self):
        """(x, y, yaw) of the robot in the map frame, or None without TF."""
        try:
            t = self.tf.lookup_transform(self.get_parameter("map_frame").value,
                                         self.get_parameter("robot_frame").value, Time())
        except TransformException:
            return None
        q = t.transform.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return t.transform.translation.x, t.transform.translation.y, yaw

    def look_pose_joints(self, x: float, y: float) -> list[float]:
        """Look-pose joints (rad) above the map point (x, y) from the current robot pose. Raises with a reason."""
        if self.look is None:
            raise RuntimeError(f"look pose unavailable: {self.look_error}")
        pose = self._robot_pose()
        if pose is None:
            raise RuntimeError("look pose: no transform map → base_footprint")
        return list(self.look.for_map_point(pose, (x, y)).joints_rad)

    def _done(self, op: Op, result: Result) -> None:
        self._handles.pop(op.token, None)
        self._cancel_requested.discard(op.token)
        self.core.on_result(op.token, result)

    # ---------------------------------------------------------------- inputs
    def _on_command(self, msg: TaskCommand) -> None:
        reply = self.core.on_command({"command_id": msg.command_id, "task_id": msg.task_id, "action": msg.action,
                                      "object_class": msg.object_class})
        self.get_logger().info(f"command {msg.action} {msg.object_class} ({msg.command_id[:8]}): {reply} "
                               f"- {self.core.last_message}")

    def _on_targets(self, msg: TargetArray) -> None:
        self.core.on_targets([core.TargetInfo(t.id, t.object_class, t.state, t.pose.pose.position.x,
                                              t.pose.pose.position.y, t.attempts) for t in msg.targets])

    def _on_battery(self, msg: BatteryState) -> None:
        pct = msg.percentage * 100.0 if 0.0 <= msg.percentage <= 1.0 else msg.percentage
        self.battery = (msg.voltage, pct)

    def _on_amcl(self, msg: PoseWithCovarianceStamped) -> None:
        self.amcl = msg

    def _on_odom(self, msg: Odometry) -> None:
        v = math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)
        stopped = v < self.get_parameter("stopped_speed_mps").value and \
            abs(msg.twist.twist.angular.z) < self.get_parameter("stopped_yaw_rate_radps").value
        if stopped != self.core.base_stopped:
            self.core.on_base_stopped(stopped)

    def _on_camera(self, _msg: CameraInfo) -> None:
        self.camera_stamp = self._now()

    # ---------------------------------------------------------------- outputs
    def _set_interlock(self, stopped: bool) -> None:
        self.interlock_pub.publish(Bool(data=stopped))

    def _publish_status(self) -> None:
        s = self.core.status()
        msg = TaskStatus(task_id=s["task_id"], state=s["state"], paused=s["paused"], phase=s["phase"],
                         action=s["action"], object_class=s["object_class"], objects_per_box=s["objects_per_box"],
                         objects_found=s["objects_found"], objects_unresolved=s["objects_unresolved"],
                         retries=s["retries"], battery_voltage=float(self.battery[0]),
                         battery_percentage=float(self.battery[1]), last_error=s["last_error"],
                         last_command_id=s["last_command_id"], last_command_reply=s["last_command_reply"],
                         last_command_message=s["last_command_message"])
        msg.header.stamp = self.get_clock().now().to_msg()
        self.status_pub.publish(msg)

    def _publish_report(self, r: dict) -> None:
        msg = TaskReport(task_id=r["task_id"], action=r["action"], object_class=r["object_class"],
                         completed=r["completed"], stopped_by_user=r["stopped_by_user"],
                         start_time=to_time(r["start"]), end_time=to_time(r["end"]), duration_s=float(r["duration_s"]),
                         objects_per_box=r["objects_per_box"], objects_unresolved=r["objects_unresolved"],
                         interventions=r["interventions"], failure_causes=r["failure_causes"],
                         failure_counts=r["failure_counts"])
        msg.header.stamp = self.get_clock().now().to_msg()
        self.report_pub.publish(msg)
        self.get_logger().info(f"task report {r['task_id']}: completed={r['completed']} boxes={r['objects_per_box']}")

    # ---------------------------------------------------------------- operations
    def _execute(self, op: Op) -> None:
        handler = getattr(self, f"_op_{op.kind}", None)
        if handler is None:
            self._done(op, Result(FAILED, f"no executor for {op.kind}"))
            return
        try:
            handler(op)
        except Exception as exc:  # noqa: BLE001 — any executor error becomes a failed operation
            self.get_logger().error(f"{op.kind} failed: {exc}")
            self._done(op, Result(FAILED, str(exc)))

    def _cancel(self, op: Op) -> None:
        self._cancel_requested.add(op.token)
        h = self._handles.get(op.token)
        if h is not None:
            h.cancel_goal_async()
        # a goal not accepted yet is cancelled as soon as its handle arrives (_send_goal)

    def _send_goal(self, op: Op, client: ActionClient, goal, convert) -> None:
        if not client.server_is_ready():
            self._done(op, Result(FAILED, f"action server {client._action_name} not available"))
            return

        def on_handle(fut):
            h = fut.result()
            if not h.accepted:
                self._done(op, Result(FAILED, "goal rejected"))
                return
            self._handles[op.token] = h
            if op.token in self._cancel_requested:
                h.cancel_goal_async()
            h.get_result_async().add_done_callback(lambda f: self._on_goal_result(op, f.result(), convert))

        client.send_goal_async(goal).add_done_callback(on_handle)

    def _on_goal_result(self, op: Op, wrapped, convert) -> None:
        if wrapped.status == GoalStatus.STATUS_CANCELED or op.token in self._cancel_requested:
            self._done(op, Result(CANCELED, "cancelled"))
        else:
            self._done(op, convert(wrapped.status, wrapped.result))

    def _pose_msg(self, x: float, y: float, yaw: float) -> PoseStamped:
        ps = PoseStamped()
        ps.header.frame_id = self.get_parameter("map_frame").value
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation = Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))
        return ps

    def _op_drive(self, op: Op) -> None:
        goal = NavigateToPose.Goal()
        goal.pose = self._pose_msg(*op.args["pose"])
        self._send_goal(op, self.nav, goal, lambda st, _r: Result(OK) if st == GoalStatus.STATUS_SUCCEEDED
                        else Result(FAILED, f"navigation status {st}"))

    def _op_align(self, op: Op) -> None:
        goal = AlignStation.Goal(station=op.args["station"], timeout_s=float(op.args["timeout_s"]))
        self._send_goal(op, self.align, goal, lambda _st, r: Result(OK if r.success else FAILED, r.reason,
                                                                   {"position_error_m": r.position_error_m,
                                                                    "yaw_error_deg": r.yaw_error_deg}))

    def _op_manipulate(self, op: Op) -> None:
        a = op.args
        goal = Manipulate.Goal(goal_id=str(uuid.uuid4()), primitive=a["primitive"], instruction=a["instruction"],
                               object_class=a["object_class"], target_id=int(a["target_id"]), box=int(a["box"]),
                               timeout_s=float(a["timeout_s"]))
        if a["primitive"] == Manipulate.Goal.PRIMITIVE_LOOK_POSE:
            goal.joint_positions = [float(q) for q in self.look_pose_joints(a["x"], a["y"])]
        outcome = {Manipulate.Result.OUTCOME_SUCCESS: OK, Manipulate.Result.OUTCOME_UNCERTAIN: UNCERTAIN}
        self._send_goal(op, self.manip, goal, lambda _st, r: Result(outcome.get(r.outcome, FAILED), r.reason))

    def _call(self, op: Op, name: str, request, convert) -> None:
        client = self.srv[name]
        if not client.service_is_ready():
            self._done(op, Result(FAILED, f"service {client.srv_name} not available"))
            return
        fut = client.call_async(request)
        timer = None

        def timeout():
            timer.cancel()
            if not fut.done():
                fut.cancel()
                self._done(op, Result(FAILED, f"service {client.srv_name} timed out"))

        timer = self.create_timer(self.get_parameter("service_timeout_s").value, timeout)

        def on_done(f):
            timer.cancel()
            self.destroy_timer(timer)
            if f.cancelled():
                return
            self._done(op, convert(f.result()))

        fut.add_done_callback(on_done)

    def _op_next_lookout(self, op: Op) -> None:
        def conv(r):
            q = r.pose.pose.orientation
            return Result(OK, data={"has_lookout": r.has_lookout, "coverage": r.coverage_ratio,
                                    "pose": (r.pose.pose.position.x, r.pose.pose.position.y,
                                             2 * math.atan2(q.z, q.w))})
        self._call(op, "next_lookout", NextLookout.Request(object_classes=op.args["classes"],
                                                           reset_coverage=op.args["reset"]), conv)

    def _op_approach_pose(self, op: Op) -> None:
        def conv(r):
            if not r.success:
                return Result(FAILED, r.reason)
            q = r.pose.pose.orientation
            return Result(OK, data={"pose": (r.pose.pose.position.x, r.pose.pose.position.y, 2 * math.atan2(q.z, q.w))})
        self._call(op, "approach_pose", ApproachPose.Request(target_id=op.args["target_id"],
                                                             attempt=op.args["attempt"]), conv)

    def _op_target_update(self, op: Op) -> None:
        a = op.args
        self._call(op, "target_update", UpdateTarget.Request(target_id=a["target_id"], state=a["state"],
                                                             increment_attempts=a["increment"]),
                   lambda r: Result(OK if r.success else FAILED, r.reason))

    def _op_target_reset(self, op: Op) -> None:
        self._call(op, "target_reset", Trigger.Request(), lambda r: Result(OK if r.success else FAILED, r.message))

    def _op_carry_pose(self, op: Op) -> None:
        self._call(op, "carry_pose", Trigger.Request(), lambda r: Result(OK if r.success else FAILED, r.message))

    def _op_yolo_paused(self, op: Op) -> None:
        if not self.srv["yolo_paused"].service_is_ready():
            self._warn_once("yolo", "yolo_seg/set_paused not available: nothing to pause")
            self._done(op, Result(OK, "yolo_seg not running"))
            return
        self._call(op, "yolo_paused", SetBool.Request(data=op.args["paused"]),
                   lambda r: Result(OK if r.success else FAILED, r.message))

    def _op_wait(self, op: Op) -> None:
        def fire():
            timer.cancel()
            self.destroy_timer(timer)
            self._done(op, Result(OK))
        timer = self.create_timer(max(op.args["seconds"], 0.001), fire)

    def _localized(self) -> tuple[bool, str]:
        if not self.get_parameter("require_localization").value:
            return True, ""
        if self.amcl is None:
            return False, "no amcl_pose"
        c = self.amcl.pose.covariance
        pos_std = math.sqrt(max(c[0], c[7], 0.0))
        yaw_std = math.degrees(math.sqrt(max(c[35], 0.0)))
        if pos_std > self.max_pos_std or yaw_std > self.max_yaw_std_deg:
            return False, f"pose std {pos_std * 100:.1f} cm / {yaw_std:.1f}° above {self.max_pos_std * 100:.0f} cm / {self.max_yaw_std_deg:.0f}°"
        return True, ""

    def _op_localize(self, op: Op) -> None:
        deadline = self._now() + self.get_parameter("localize_timeout_s").value

        def check():
            ok, why = self._localized()
            if ok or self._now() > deadline:
                timer.cancel()
                self.destroy_timer(timer)
                self._done(op, Result(OK) if ok else Result(FAILED, why))
        timer = self.create_timer(0.1, check)

    def _op_camera_check(self, op: Op) -> None:
        if not self.get_parameter("require_camera").value:
            self._done(op, Result(OK))
            return
        age = self._now() - self.camera_stamp
        ok = age <= self.get_parameter("camera_max_age_s").value
        self._done(op, Result(OK) if ok else Result(FAILED, f"no camera frame for {age:.1f} s"))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CoordinatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
