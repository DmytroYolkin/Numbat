"""ROS 2 AprilTag station docking action server node (#30, NAV-12)."""
from __future__ import annotations

import math
import threading
import time
from typing import Any

from apriltag_msgs.msg import AprilTagDetectionArray
from geometry_msgs.msg import Twist
from numbat_interfaces.action import AlignStation
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer, TransformException, TransformListener

from numbat_station_align.core import (
    DockingController,
    StationAlignConfig,
    estimate_tag_pose_from_corners,
    load_station_align_config,
    optical_to_dock_error,
    wrap_pi,
)


SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)
CMD_QOS = QoSProfile(
    reliability=ReliabilityPolicy.RELIABLE,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
)


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


class StationAlignNode(Node):
    """Dock on a station AprilTag via AlignStation action; publishes /cmd_vel_smoothed ONLY while active."""

    def __init__(self, *, config_dir: str | None = None) -> None:
        super().__init__("station_align")

        self.declare_parameter("config_dir", "" if config_dir is None else config_dir)
        self.declare_parameter("require_configured_stations", True)
        self.declare_parameter("cmd_vel_topic", "/cmd_vel_smoothed")
        self.declare_parameter("detections_topic", "/tag_detections")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("base_frame", "base_footprint")
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("target_distance_m", 0.40)
        self.declare_parameter("camera_x_in_base_m", 0.15)
        self.declare_parameter("camera_y_in_base_m", 0.0)
        self.declare_parameter("tag_stale_s", 0.45)

        cfg_param = str(self.get_parameter("config_dir").value).strip() or None
        req_stations = bool(self.get_parameter("require_configured_stations").value)
        self.cfg: StationAlignConfig = load_station_align_config(cfg_param, require_stations=req_stations)

        self._cmd_topic = str(self.get_parameter("cmd_vel_topic").value)
        self._det_topic = str(self.get_parameter("detections_topic").value)
        self._info_topic = str(self.get_parameter("camera_info_topic").value)
        self._base_frame = str(self.get_parameter("base_frame").value)
        self._rate_hz = float(self.get_parameter("control_rate_hz").value)
        self._target_dist_m = float(self.get_parameter("target_distance_m").value)
        self._cam_xy = (
            float(self.get_parameter("camera_x_in_base_m").value),
            float(self.get_parameter("camera_y_in_base_m").value),
        )
        self._tag_stale_s = float(self.get_parameter("tag_stale_s").value)

        self._cb_group = ReentrantCallbackGroup()
        self._lock = threading.Lock()
        self._active_goal = False
        self._camera_k: np.ndarray | None = None
        self._latest_detections: dict[int, tuple[float, list[tuple[float, float]]]] = {}

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._cmd_pub = self.create_publisher(Twist, self._cmd_topic, CMD_QOS)
        self.create_subscription(
            CameraInfo,
            self._info_topic,
            self._on_camera_info,
            SENSOR_QOS,
            callback_group=self._cb_group,
        )
        self.create_subscription(
            AprilTagDetectionArray,
            self._det_topic,
            self._on_detections,
            SENSOR_QOS,
            callback_group=self._cb_group,
        )

        self._action_server = ActionServer(
            self,
            AlignStation,
            "align_station",
            execute_callback=self._execute_goal,
            goal_callback=self._on_goal,
            cancel_callback=self._on_cancel,
            callback_group=self._cb_group,
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if len(msg.k) == 9 and any(msg.k):
            with self._lock:
                self._camera_k = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def _on_detections(self, msg: AprilTagDetectionArray) -> None:
        now = time.monotonic()
        with self._lock:
            for det in msg.detections:
                if len(det.corners) == 4:
                    corners = [(float(c.x), float(c.y)) for c in det.corners]
                    self._latest_detections[int(det.id)] = (now, corners)

    def _on_goal(self, goal_request: AlignStation.Goal) -> GoalResponse:
        if goal_request.station not in self.cfg.stations:
            self.get_logger().warning(f"Rejecting unknown/unconfigured station {goal_request.station!r}")
            return GoalResponse.REJECT
        with self._lock:
            if self._active_goal:
                self.get_logger().warning("Rejecting align_station goal: another goal is active")
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _on_cancel(self, _goal_handle: Any) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _lookup_tag_error(self, station_name: str) -> tuple[float, float, float] | None:
        spec = self.cfg.stations[station_name]
        # 1. Prefer fresh AprilTag detection + CameraInfo homography
        with self._lock:
            det = self._latest_detections.get(spec.tag_id)
            cam_k = None if self._camera_k is None else self._camera_k.copy()

        if det is not None and cam_k is not None:
            ts, corners = det
            if time.monotonic() - ts <= self._tag_stale_s and self.cfg.tag_size_m > 0:
                try:
                    r_opt, t_opt = estimate_tag_pose_from_corners(corners, cam_k, self.cfg.tag_size_m)
                    return optical_to_dock_error(
                        t_opt,
                        r_opt,
                        target_dist_m=self._target_dist_m,
                        cam_in_base_xy=self._cam_xy,
                    )
                except ValueError:
                    pass

        # 2. Fallback: TF2 lookup base_footprint -> station docking frame (or tag frame)
        for target_frame in (spec.frame, f"{self.cfg.tag_family}:{spec.tag_id}"):
            if not target_frame:
                continue
            try:
                tf = self._tf_buffer.lookup_transform(self._base_frame, target_frame, rclpy.time.Time())
                tr = tf.transform.translation
                rot = tf.transform.rotation
                yaw = wrap_pi(_quat_to_yaw(rot.x, rot.y, rot.z, rot.w))
                return float(tr.x), float(tr.y), yaw
            except TransformException:
                continue

        return None

    def _publish_stop(self) -> None:
        self._cmd_pub.publish(Twist())

    def _execute_goal(self, goal_handle: Any) -> AlignStation.Result:
        station = goal_handle.request.station
        timeout_s = float(goal_handle.request.timeout_s) if goal_handle.request.timeout_s > 0 else 15.0

        controller = DockingController(
            max_linear_speed_mps=self.cfg.max_linear_speed_mps,
            max_angular_speed_radps=self.cfg.max_angular_speed_radps,
            position_tolerance_m=self.cfg.position_tolerance_m,
            yaw_tolerance_deg=self.cfg.yaw_tolerance_deg,
        )

        with self._lock:
            self._active_goal = True

        dt = 1.0 / max(self._rate_hz, 4.0)
        t_start = time.monotonic()
        last_pos_err = float("inf")
        last_yaw_err_deg = 180.0
        result = AlignStation.Result()

        try:
            while rclpy.ok():
                elapsed = time.monotonic() - t_start
                if goal_handle.is_cancel_requested:
                    self._publish_stop()
                    goal_handle.canceled()
                    result.success = False
                    result.reason = "canceled"
                    result.position_error_m = float(last_pos_err)
                    result.yaw_error_deg = float(last_yaw_err_deg)
                    result.duration_s = float(elapsed)
                    return result

                if elapsed >= timeout_s:
                    self._publish_stop()
                    goal_handle.abort()
                    result.success = False
                    result.reason = f"timeout after {elapsed:.2f}s"
                    result.position_error_m = float(last_pos_err)
                    result.yaw_error_deg = float(last_yaw_err_deg)
                    result.duration_s = float(elapsed)
                    return result

                err = self._lookup_tag_error(station)
                fb = AlignStation.Feedback()
                if err is None:
                    self._publish_stop()
                    fb.distance_m = float(last_pos_err) if math.isfinite(last_pos_err) else -1.0
                    fb.tag_visible = False
                    goal_handle.publish_feedback(fb)
                else:
                    dx, dy, dyaw = err
                    step = controller.step(dx, dy, dyaw)
                    last_pos_err = step.position_error_m
                    last_yaw_err_deg = step.yaw_error_deg

                    tw = Twist()
                    tw.linear.x = float(step.linear_x_mps)
                    tw.angular.z = float(step.angular_z_radps)
                    self._cmd_pub.publish(tw)

                    fb.distance_m = float(step.position_error_m)
                    fb.tag_visible = True
                    goal_handle.publish_feedback(fb)

                    if step.converged:
                        self._publish_stop()
                        goal_handle.succeed()
                        result.success = True
                        result.reason = "converged"
                        result.position_error_m = float(step.position_error_m)
                        result.yaw_error_deg = float(abs(step.yaw_error_deg))
                        result.duration_s = float(time.monotonic() - t_start)
                        return result

                time.sleep(dt)

            self._publish_stop()
            goal_handle.abort()
            result.success = False
            result.reason = "ros shutdown"
            result.duration_s = float(time.monotonic() - t_start)
            return result
        finally:
            with self._lock:
                self._active_goal = False


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = StationAlignNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
