"""Mock LIMO base + localisation + Nav2: /odom, TF map → odom → base_footprint → base_link (+ sensor
frames), /battery_state, and a NavigateToPose server that drives the robot to the goal.
It also follows /cmd_vel (teleop, capture drive, #203/#205) while no goal runs; publish_map_to_odom:=false
leaves map → odom to slam_toolbox or AMCL.

Scenario parameters (runtime-switchable):
  nav_outcome       "succeed" | "abort"   (navigation abort scenario)
  nav_abort_after_s time until an abort, s
  nav_speed_mps     driving speed (0.3 = SAF-01 cap); nav_extra_delay_s added to every goal
"""
from __future__ import annotations

import math
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import BatteryState
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .common import RELIABLE, SENSOR, declare, param, quat_to_yaw, wrap_angle, yaw_to_quat

DEFAULTS = {
    "rate_hz": 30.0,
    "start_x": 0.5,
    "start_y": 0.5,
    "start_yaw": 0.0,
    "map_to_odom_x": 0.0,          # static AMCL correction of the mock
    "map_to_odom_y": 0.0,
    "map_to_odom_yaw": 0.0,
    "nav_outcome": "succeed",
    "nav_abort_after_s": 1.0,
    "nav_speed_mps": 0.3,
    "nav_min_duration_s": 0.2,
    "nav_extra_delay_s": 0.0,
    "publish_map_to_odom": True,   # false when slam_toolbox / AMCL owns map → odom (#203)
    "cmd_vel_timeout_s": 0.5,      # /cmd_vel older than this → stop (like the lab /cmd_vel timeout)
    "max_angular_rps": 1.0,
    "battery_voltage": 12.0,
    "battery_percentage": 80.0,
    "battery_drain_pct_per_min": 0.5,
    # Mock geometry (NOT measured): static frames under base_link
    "base_link_z": 0.1,
    "camera_x": 0.12,
    "camera_z": 0.2,
    "laser_z": 0.15,
}


class MockBase(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("mock_base", **kwargs)
        declare(self, DEFAULTS)
        self._lock = threading.Lock()
        self.x, self.y, self.yaw = param(self, "start_x"), param(self, "start_y"), param(self, "start_yaw")
        self.v = self.w = 0.0
        self._t0 = time.monotonic()
        self._goal_active = False
        self._cmd = (0.0, 0.0, -math.inf)   # v, w, monotonic receive time
        self._last_tick = time.monotonic()

        self.odom_pub = self.create_publisher(Odometry, "odom", RELIABLE)
        self.battery_pub = self.create_publisher(BatteryState, "battery_state", SENSOR)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_static()
        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, RELIABLE)
        self.create_timer(1.0 / param(self, "rate_hz"), self._tick)
        self.create_timer(1.0, self._battery)
        self.nav = ActionServer(self, NavigateToPose, "navigate_to_pose", execute_callback=self._navigate,
                                goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
                                callback_group=ReentrantCallbackGroup())
        self.get_logger().info("mock_base ready: /odom, /tf, /battery_state, navigate_to_pose")

    # ------------------------------------------------------------------ state publishing
    def pose_map(self) -> tuple[float, float, float]:
        """Robot pose in map = map→odom ∘ odom→base_footprint."""
        ox, oy, oyaw = (param(self, n) for n in ("map_to_odom_x", "map_to_odom_y", "map_to_odom_yaw"))
        with self._lock:
            x, y, yaw = self.x, self.y, self.yaw
        c, s = math.cos(oyaw), math.sin(oyaw)
        return ox + c * x - s * y, oy + s * x + c * y, wrap_angle(oyaw + yaw)

    def _tf(self, parent: str, child: str, x: float, y: float, z: float, yaw: float, stamp) -> TransformStamped:
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
        t.transform.rotation = yaw_to_quat(yaw)
        return t

    def _publish_static(self) -> None:
        now = self.get_clock().now().to_msg()
        self.static_tf.sendTransform([
            self._tf("base_footprint", "base_link", 0.0, 0.0, param(self, "base_link_z"), 0.0, now),
            self._tf("base_link", "laser", 0.0, 0.0, param(self, "laser_z"), 0.0, now),
            self._tf("base_link", "camera_link", param(self, "camera_x"), 0.0, param(self, "camera_z"), 0.0, now),
            self._tf("base_link", "imu", 0.0, 0.0, 0.0, 0.0, now),
        ])

    def _on_cmd_vel(self, msg: Twist) -> None:
        vmax, wmax = param(self, "nav_speed_mps"), param(self, "max_angular_rps")
        v = max(-vmax, min(vmax, msg.linear.x))
        w = max(-wmax, min(wmax, msg.angular.z))
        self._cmd = (v, w, time.monotonic())

    def _integrate_cmd_vel(self) -> None:
        """Unicycle step from the latest /cmd_vel while no NavigateToPose goal moves the robot."""
        t = time.monotonic()
        dt, self._last_tick = t - self._last_tick, t
        v, w, t_cmd = self._cmd
        if self._goal_active:
            return
        with self._lock:
            if t - t_cmd > param(self, "cmd_vel_timeout_s"):
                if t_cmd > -math.inf:
                    self.v = self.w = 0.0
                return
            self.yaw = wrap_angle(self.yaw + w * dt)
            self.x += v * dt * math.cos(self.yaw)
            self.y += v * dt * math.sin(self.yaw)
            self.v, self.w = v, w

    def _tick(self) -> None:
        self._integrate_cmd_vel()
        now = self.get_clock().now().to_msg()
        with self._lock:
            x, y, yaw, v, w = self.x, self.y, self.yaw, self.v, self.w
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = now, "odom", "base_footprint"
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation = yaw_to_quat(yaw)
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = v, w
        self.odom_pub.publish(odom)
        tfs = [self._tf("odom", "base_footprint", x, y, 0.0, yaw, now)]
        if param(self, "publish_map_to_odom"):
            tfs.insert(0, self._tf("map", "odom", param(self, "map_to_odom_x"), param(self, "map_to_odom_y"), 0.0,
                                   param(self, "map_to_odom_yaw"), now))
        self.tf.sendTransform(tfs)

    def _battery(self) -> None:
        minutes = (time.monotonic() - self._t0) / 60
        pct = max(0.0, param(self, "battery_percentage") - param(self, "battery_drain_pct_per_min") * minutes)
        msg = BatteryState(voltage=float(param(self, "battery_voltage")), percentage=pct / 100.0, present=True,
                           power_supply_status=BatteryState.POWER_SUPPLY_STATUS_DISCHARGING)
        msg.header.stamp = self.get_clock().now().to_msg()
        self.battery_pub.publish(msg)

    # ------------------------------------------------------------------ navigation
    def _on_goal(self, goal) -> GoalResponse:
        if goal.pose.header.frame_id not in ("map", ""):
            self.get_logger().warn(f"goal frame {goal.pose.header.frame_id!r} rejected: mock accepts map only")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _odom_from_map(self, mx: float, my: float, myaw: float) -> tuple[float, float, float]:
        ox, oy, oyaw = (param(self, n) for n in ("map_to_odom_x", "map_to_odom_y", "map_to_odom_yaw"))
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        dx, dy = mx - ox, my - oy
        return c * dx - s * dy, s * dx + c * dy, wrap_angle(myaw - oyaw)

    def _navigate(self, goal_handle):
        self._goal_active = True
        try:
            return self._drive_to_goal(goal_handle)
        finally:
            self._goal_active = False

    def _drive_to_goal(self, goal_handle):
        goal: PoseStamped = goal_handle.request.pose
        gx, gy, gyaw = self._odom_from_map(goal.pose.position.x, goal.pose.position.y, quat_to_yaw(goal.pose.orientation))
        with self._lock:
            sx, sy, syaw = self.x, self.y, self.yaw
        dist = math.hypot(gx - sx, gy - sy)
        duration = max(param(self, "nav_min_duration_s"), dist / max(1e-3, param(self, "nav_speed_mps")))
        duration += param(self, "nav_extra_delay_s")
        outcome = param(self, "nav_outcome")
        abort_at = param(self, "nav_abort_after_s") if outcome == "abort" else math.inf
        t0 = time.monotonic()
        result = NavigateToPose.Result()
        feedback = NavigateToPose.Feedback()
        period = 1.0 / param(self, "rate_hz")
        while True:
            elapsed = time.monotonic() - t0
            if goal_handle.is_cancel_requested:
                self._stop()
                goal_handle.canceled()
                result.error_msg = "canceled"
                return result
            if elapsed >= abort_at:
                self._stop()
                goal_handle.abort()
                result.error_code, result.error_msg = 1, f"mock abort after {elapsed:.2f} s (scenario nav_outcome=abort)"
                return result
            f = min(1.0, elapsed / duration)
            with self._lock:
                self.x, self.y = sx + f * (gx - sx), sy + f * (gy - sy)
                self.yaw = wrap_angle(syaw + f * wrap_angle(gyaw - syaw))
                self.v = dist / duration if f < 1.0 else 0.0
            mx, my, myaw = self.pose_map()
            feedback.current_pose.header.frame_id = "map"
            feedback.current_pose.header.stamp = self.get_clock().now().to_msg()
            feedback.current_pose.pose.position.x, feedback.current_pose.pose.position.y = mx, my
            feedback.current_pose.pose.orientation = yaw_to_quat(myaw)
            feedback.distance_remaining = float((1.0 - f) * dist)
            feedback.navigation_time.sec = int(elapsed)
            goal_handle.publish_feedback(feedback)
            if f >= 1.0:
                break
            time.sleep(period)
        self._stop()
        goal_handle.succeed()
        return result

    def _stop(self) -> None:
        with self._lock:
            self.v = self.w = 0.0


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MockBase()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
