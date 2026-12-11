#!/usr/bin/env python3
"""Scripted pick expert with self-reset for DEC-018 / #140 (gate G2).

Runs a 10 Hz closed-loop controller (read joints -> FK -> <= 10 mm Cartesian step ->
IK -> publish clean label on ``recording/action_label`` -> apply optional DART noise to
the executed command only -> ``arm/joint_targets``).

Pure Python + NumPy so mock runs and unit tests work without ROS 2. ROS 2 imports are
strictly lazy inside ``RosArmTransport``.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Protocol, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (_REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if _extra.exists() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from numbat_config import ConfigError, is_tbd, load_config  # noqa: E402
from numbat_kinematics.core import ArmKinematics, Mount  # noqa: E402
from numbat_kinematics.feasibility import check_trajectory_collision_free, class_grasp_heights_m  # noqa: E402
from numbat_kinematics.ik import TopDownIK, Unreachable, wrap_pi  # noqa: E402
from numbat_kinematics.look import LookPlanner, LookPoseConfig  # noqa: E402

try:
    from .session_runner import FeasibleZone, ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule
except ImportError:
    from session_runner import FeasibleZone, ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule  # type: ignore[no-redef]


def _floor_shift(z_m: float) -> np.ndarray:
    """``arm_base`` -> arm frame (same axes, origin moved down to the floor), as in ``numbat_kinematics``."""
    m = np.eye(4, dtype=float)
    m[2, 3] = -float(z_m)
    return m


GRASP_KEYS = ("pre_grasp_offset_m", "open_value", "close_value", "holding_threshold", "yaw_symmetry_deg", "handle_offset_m")


class CollisionRisk(RuntimeError):
    """A planned arm move fails ``check_trajectory_collision_free`` (#139 keep-outs); nothing was sent."""


@dataclass(frozen=True)
class GraspParams:
    """Per-class grasp parameters from ``config/robot.yaml`` ``arm.grasp_by_class`` (DEC-010)."""

    grasp_height_m: float
    pre_grasp_offset_m: float
    open_value: float
    close_value: float
    holding_threshold: float
    yaw_symmetry_deg: float
    handle_offset_m: float = 0.0
    calibration_source: str = "robot.yaml"


def grasp_params_from_config(
    class_id: str,
    config_dir: Path | None = None,
    *,
    overrides: dict[str, float] | None = None,
) -> GraspParams:
    """Grasp parameters for ``class_id`` from ``robot.yaml`` ``arm.grasp_by_class`` (#140, DEC-010).

    They live in robot.yaml, not objects.yaml, so the frozen object spec (DEC-019) is untouched (as DEC-017 did for
    detection ranges).

    The grasp height is the one the #139 feasibility map was computed for (``class_grasp_heights_m``), so the
    expert never grasps at a height the pick zone was not checked for. ``overrides`` replaces values that are
    still TBD (mock runs only); a TBD value without an override raises ``ConfigError`` instead of being guessed.
    """
    cfg = load_config(config_dir or (_REPO_ROOT / "config"))
    cfg.object_class(class_id)   # unknown class -> KeyError
    by_class = cfg.robot["arm"].get("grasp_by_class") or {}
    grasp_cfg = by_class.get(class_id)
    if not isinstance(grasp_cfg, dict):
        raise ConfigError([f"robot.yaml: arm.grasp_by_class has no entry for {class_id!r} (#140)"])
    overrides = dict(overrides or {})
    values: dict[str, float] = {}
    missing: list[str] = []
    used_overrides: list[str] = []
    for key in GRASP_KEYS:
        raw = grasp_cfg[key]
        if is_tbd(raw):
            if key in overrides:
                values[key] = float(overrides[key])
                used_overrides.append(key)
            else:
                missing.append(f"robot.yaml: arm.grasp_by_class.{class_id}.{key}")
        else:
            values[key] = float(raw)
    if missing:
        raise ConfigError([f"Value needed but still TBD (measure in #21 / EC-02): {', '.join(missing)}"])
    source = "robot.yaml: arm.grasp_by_class" + (f" + overrides for TBD: {', '.join(used_overrides)}" if used_overrides else "")
    return GraspParams(
        grasp_height_m=class_grasp_heights_m(cfg.objects)[class_id],
        pre_grasp_offset_m=values["pre_grasp_offset_m"],
        open_value=values["open_value"],
        close_value=values["close_value"],
        holding_threshold=values["holding_threshold"],
        yaw_symmetry_deg=values["yaw_symmetry_deg"],
        handle_offset_m=values["handle_offset_m"],
        calibration_source=source,
    )


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon check (inclusive of boundary)."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        # On segment check
        dx, dy = xj - xi, yj - yi
        if abs(dx * (y - yi) - dy * (x - xi)) <= 1e-9:
            if min(xi, xj) - 1e-9 <= x <= max(xi, xj) + 1e-9 and min(yi, yj) - 1e-9 <= y <= max(yi, yj) + 1e-9:
                return True
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def load_pick_zone_polygon(robot_cfg: dict[str, Any]) -> tuple[tuple[float, float], ...] | None:
    """Read ``arm.pick_zone_polygon_m`` from ``robot.yaml`` if configured (None while TBD)."""
    poly = robot_cfg["arm"].get("pick_zone_polygon_m")
    if poly is None or poly == "TBD":
        return None
    return tuple((float(p[0]), float(p[1])) for p in poly)


def base_footprint_to_arm_xy(bx: float, by: float, mount: Mount | None) -> tuple[float, float]:
    """Convert a floor ``(x, y)`` in ``base_footprint`` to the arm frame."""
    if mount is None:
        return float(bx), float(by)
    mx = float(bx) - mount.x_m
    my = float(by) - mount.y_m
    cm, sm = math.cos(mount.yaw_rad), math.sin(mount.yaw_rad)
    return cm * mx + sm * my, -sm * mx + cm * my


def arm_to_base_footprint_xy(ax: float, ay: float, mount: Mount | None) -> tuple[float, float]:
    """Convert a floor ``(x, y)`` in the arm frame to ``base_footprint``."""
    if mount is None:
        return float(ax), float(ay)
    cm, sm = math.cos(mount.yaw_rad), math.sin(mount.yaw_rad)
    return mount.x_m + cm * float(ax) - sm * float(ay), mount.y_m + sm * float(ax) + cm * float(ay)


def load_pick_zones(robot_cfg: dict[str, Any], *, arc: bool = True) -> list[tuple[tuple[tuple[float, float], ...], np.ndarray]]:
    """Pick zones as ``[(polygon_bf, staging_bf_xyz), ...]``.

    ``arm.pick_zone_arc_m`` (if set and ``arc``): the arc in front of the bumper, one entry per piece on each side of
    the Orbbec camera, each with its own staging pose (the way in and out of that piece from above). Otherwise the
    single verified ``pick_zone_polygon_m`` with ``staging_tcp_m`` (#139).
    """
    arm = robot_cfg["arm"]
    verified = require_pick_zone_polygon(robot_cfg)          # fail closed: no #139 zone = no arc either
    pieces = arm.get("pick_zone_arc_m") if arc else None
    if pieces and pieces != "TBD":
        return [(tuple((float(p[0]), float(p[1])) for p in z["polygon_m"]),
                 np.array([float(z["staging_tcp_m"][k]) for k in ("x", "y", "z")], dtype=float)) for z in pieces]
    st = arm["staging_tcp_m"]
    return [(verified, np.array([float(st[k]) for k in ("x", "y", "z")], dtype=float))]


def require_pick_zone_polygon(robot_cfg: dict[str, Any]) -> tuple[tuple[float, float], ...]:
    """``arm.pick_zone_polygon_m`` (#139); raises ``ConfigError`` while it is TBD, so nothing moves outside it."""
    poly = load_pick_zone_polygon(robot_cfg)
    if poly is None or len(poly) < 3:
        raise ConfigError(["Value needed but still TBD: robot.yaml: arm.pick_zone_polygon_m (#139)"])
    return poly


def schedule_zone_from_polygon(
    polygon_bf: Sequence[Sequence[float]], mount: Mount | None, *, grid_m: float = 0.002
) -> tuple[FeasibleZone, Callable[[float, float], bool]]:
    """Polar bounds (arm frame) around ``polygon_bf`` plus a ``contains(r_mm, theta_deg)`` test for ``generate_schedule``.

    The schedule samples (r, theta) in the arm frame; the polygon is in ``base_footprint``. The bounds come from the
    polygon interior on a ``grid_m`` grid, so sampling wastes few draws; ``contains`` makes every pose exact.
    """
    nested = bool(polygon_bf) and isinstance(polygon_bf[0][0], (list, tuple))
    polys = [tuple((float(p[0]), float(p[1])) for p in poly) for poly in (polygon_bf if nested else [polygon_bf])]
    rs: list[float] = []
    ts: list[float] = []
    for poly in polys:
        xs = np.arange(min(p[0] for p in poly), max(p[0] for p in poly) + 1e-9, grid_m)
        ys = np.arange(min(p[1] for p in poly), max(p[1] for p in poly) + 1e-9, grid_m)
        for bx in xs:
            for by in ys:
                if point_in_polygon(float(bx), float(by), poly):
                    ax, ay = base_footprint_to_arm_xy(float(bx), float(by), mount)
                    rs.append(math.hypot(ax, ay) * 1000.0)
                    ts.append(math.degrees(math.atan2(ay, ax)))
    if not rs:
        raise ValueError("pick_zone_polygon_m has no interior points on the sampling grid")
    zone = FeasibleZone(
        r_min_mm=round(min(rs), 1), r_max_mm=round(max(rs), 1),
        theta_min_deg=round(min(ts), 1), theta_max_deg=round(max(ts), 1),
    )

    def contains(r_mm: float, theta_deg: float) -> bool:
        ax = r_mm / 1000.0 * math.cos(math.radians(theta_deg))
        ay = r_mm / 1000.0 * math.sin(math.radians(theta_deg))
        bx, by = arm_to_base_footprint_xy(ax, ay, mount)
        return any(point_in_polygon(bx, by, poly) for poly in polys)

    return zone, contains


def select_polygon_regions(polygon_bf: Sequence[Sequence[float]], n_regions: int = 9) -> list[tuple[float, float]]:
    """Select ``n_regions`` well-spaced interior points inside ``polygon_bf`` (base_footprint)."""
    xs = [float(p[0]) for p in polygon_bf]
    ys = [float(p[1]) for p in polygon_bf]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    candidates: list[tuple[float, float]] = []
    steps = 25
    for ix in range(1, steps):
        x = min_x + (max_x - min_x) * (ix / steps)
        for iy in range(1, steps):
            y = min_y + (max_y - min_y) * (iy / steps)
            if point_in_polygon(x, y, polygon_bf):
                candidates.append((round(x, 4), round(y, 4)))
    if len(candidates) < n_regions:
        raise ValueError(f"Polygon contains only {len(candidates)} interior sample points, need >= {n_regions}")

    cx = sum(p[0] for p in candidates) / len(candidates)
    cy = sum(p[1] for p in candidates) / len(candidates)
    selected = [min(candidates, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)]
    while len(selected) < n_regions:
        nxt = max(candidates, key=lambda p: min((p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2 for s in selected))
        selected.append(nxt)
    return selected


@dataclass(frozen=True)
class PickControllerConfig:
    """Closed-loop 10 Hz scripted pick controller settings (#140)."""

    rate_hz: float = 10.0
    max_step_m: float = 0.010
    max_yaw_step_rad: float = math.radians(15.0)
    pos_tol_m: float = 0.004
    yaw_tol_rad: float = math.radians(3.0)
    lift_height_m: float = 0.055
    min_lift_m: float = 0.050
    hold_s: float = 3.0
    recovery_shift_range_m: tuple[float, float] = (0.030, 0.060)
    dart_xy_range_m: tuple[float, float] = (0.010, 0.020)
    dart_yaw_range_deg: tuple[float, float] = (5.0, 10.0)
    dart_duration_s: tuple[float, float] = (0.5, 1.0)
    max_waypoint_ticks: int = 80
    max_joint_step_deg: float = 5.0   # joint-space moves (carry <-> staging) per tick = #139 collision-check step


@dataclass(frozen=True)
class DartPush:
    """Single lateral/yaw perturbation window applied to the executed command only."""

    start_s: float
    end_s: float
    dx_m: float
    dy_m: float
    dyaw_rad: float


class DartNoiseSchedule:
    """Generates 1–2 bounded DART pushes (10–20 mm or 5–10 deg, 0.5–1.0 s)."""

    def __init__(self, pushes: Sequence[DartPush] = ()) -> None:
        self.pushes = tuple(pushes)

    @classmethod
    def sample(cls, seed: int, cfg: PickControllerConfig) -> "DartNoiseSchedule":
        rng = random.Random(seed)
        n_pushes = rng.choice((1, 2))
        pushes: list[DartPush] = []
        t_cursor = 0.4
        for _ in range(n_pushes):
            dur = rng.uniform(*cfg.dart_duration_s)
            mag_xy = rng.uniform(*cfg.dart_xy_range_m)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            dyaw = math.radians(rng.choice((-1.0, 1.0)) * rng.uniform(*cfg.dart_yaw_range_deg))
            pushes.append(DartPush(
                start_s=t_cursor,
                end_s=t_cursor + dur,
                dx_m=mag_xy * math.cos(ang),
                dy_m=mag_xy * math.sin(ang),
                dyaw_rad=dyaw,
            ))
            t_cursor += dur + rng.uniform(0.4, 0.8)
        return cls(pushes)

    def offset_at(self, elapsed_s: float) -> tuple[float, float, float]:
        dx = dy = dyaw = 0.0
        for p in self.pushes:
            if p.start_s <= elapsed_s <= p.end_s:
                dx += p.dx_m
                dy += p.dy_m
                dyaw += p.dyaw_rad
        return dx, dy, dyaw


class ArmTransport(Protocol):
    """Hardware or mock transport beneath ``ScriptedPickExpert``."""

    def read_joints(self) -> tuple[tuple[float, ...], float]: ...
    def send_joint_target(self, joints_rad: Sequence[float], gripper: float) -> None: ...
    def publish_action_label(self, joints_rad: Sequence[float], gripper: float) -> None: ...
    def start_recording(self, metadata: dict[str, Any]) -> None: ...
    def stop_recording(self) -> dict[str, Any]: ...
    def discard_recording(self) -> None: ...
    def sleep_tick(self, dt_s: float) -> None: ...


class MockArmTransport:
    """In-memory mock arm transport for robot-free CI and offline validation."""

    def __init__(
        self,
        initial_joints_rad: Sequence[float],
        initial_gripper: float = 0.9,
        *,
        simulate_empty_grasp: bool = False,
        simulate_low_lift: bool = False,
    ) -> None:
        self.joints_rad = [float(v) for v in initial_joints_rad]
        self.gripper = float(initial_gripper)
        self.simulate_empty_grasp = simulate_empty_grasp
        self.simulate_low_lift = simulate_low_lift
        self.executed_commands: list[tuple[tuple[float, ...], float]] = []
        self.published_labels: list[tuple[tuple[float, ...], float]] = []
        self.recording_active = False
        self.active_metadata: dict[str, Any] = {}
        self.saved_episodes: list[dict[str, Any]] = []
        self.discarded_episodes: int = 0
        self.sim_time_s: float = 0.0

    def read_joints(self) -> tuple[tuple[float, ...], float]:
        return tuple(self.joints_rad), self.gripper

    def send_joint_target(self, joints_rad: Sequence[float], gripper: float) -> None:
        cmd = [float(v) for v in joints_rad]
        if self.simulate_low_lift and self.gripper < 0.6 and gripper < 0.6:
            cmd = list(self.joints_rad)
        self.joints_rad = cmd
        if self.simulate_empty_grasp and gripper < 0.6:
            self.gripper = 0.05
        else:
            self.gripper = float(gripper)
        self.executed_commands.append((tuple(self.joints_rad), self.gripper))

    def publish_action_label(self, joints_rad: Sequence[float], gripper: float) -> None:
        self.published_labels.append((tuple(float(v) for v in joints_rad), float(gripper)))

    def start_recording(self, metadata: dict[str, Any]) -> None:
        self.recording_active = True
        self.active_metadata = dict(metadata)

    def stop_recording(self) -> dict[str, Any]:
        self.recording_active = False
        ep = {**self.active_metadata, "frames": len(self.published_labels)}
        self.saved_episodes.append(ep)
        return ep

    def discard_recording(self) -> None:
        self.recording_active = False
        self.discarded_episodes += 1

    def sleep_tick(self, dt_s: float) -> None:
        self.sim_time_s += float(dt_s)


GRIPPER_TOL = 0.03          # |reading - command| that counts as reached (0..1 scale)
GRIPPER_STALL_S = 0.3       # closing onto an object: fingers still for this long ...
GRIPPER_STALL_BAND = 0.01   # ... within this band = stopped on the object


class RosArmTransport:
    """Lazy-imported ROS 2 transport talking to ``arm_driver`` and ``recording_arm``."""

    def __init__(self, node: Any = None, rate_hz: float = 10.0, *, wait_for_motion: bool = True,
                 reach_tol_rad: float = 0.0157, motion_timeout_s: float = 1.5) -> None:
        import rclpy  # noqa: PLC0415
        from numbat_interfaces.srv import StartRecording  # noqa: PLC0415
        from sensor_msgs.msg import JointState  # noqa: PLC0415
        from std_srvs.srv import Trigger  # noqa: PLC0415
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: PLC0415

        self._rclpy = rclpy
        self._JointState = JointState
        self._JointTrajectory = JointTrajectory
        self._JointTrajectoryPoint = JointTrajectoryPoint
        self._dt_s = 1.0 / rate_hz
        # arm_driver runs one guarded motion at a time and rejects a target that arrives while it is busy (#17).
        # Fire-and-forget 10 Hz targets were mostly rejected in the #206 mock dry run, so the carry -> staging path
        # never finished. Wait until the arm reports the target within 0.9 deg (inside the driver's own 1 deg
        # completion check, so the driver is free again) or the timeout; sleep_tick() then only tops the tick up
        # to 1 / rate_hz.
        self._wait_for_motion = wait_for_motion
        self._reach_tol_rad = reach_tol_rad
        self._motion_timeout_s = motion_timeout_s
        self._tick_start = time.monotonic()
        self.motion_timeouts = 0
        self.motion_retries = 0

        if node is None:
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node("numbat_pick_expert")
        self._node = node
        self._latest_state: tuple[tuple[float, ...], float] | None = None
        self._grip_hist: list[tuple[float, float]] = []      # (monotonic s, gripper) of the last ~0.5 s
        self._state_sub = node.create_subscription(JointState, "joint_states", self._on_joint_state, 10)
        self._target_pub = node.create_publisher(JointTrajectory, "arm/joint_targets", 10)
        self._label_pub = node.create_publisher(JointState, "recording/action_label", 10)
        self._start_cli = node.create_client(StartRecording, "recording/start")
        self._stop_cli = node.create_client(Trigger, "recording/stop")
        self._discard_cli = node.create_client(Trigger, "recording/discard")

    def _on_joint_state(self, msg: Any) -> None:
        if len(msg.position) >= 7:
            self._latest_state = (tuple(float(v) for v in msg.position[:6]), float(msg.position[6]))
            now = time.monotonic()
            self._grip_hist.append((now, float(msg.position[6])))
            self._grip_hist = [h for h in self._grip_hist if now - h[0] <= 0.5]

    def gripper_settled(self, commanded: float, measured: float) -> bool:
        """Gripper done: at the command, or closing onto an object (command below the reading) and stopped there.

        A held object never lets the fingers reach ``close_value``; without this every tick with the object in the
        gripper would wait for the whole motion timeout.
        """
        if abs(measured - commanded) <= GRIPPER_TOL:
            return True
        if commanded >= measured:
            return False
        now = time.monotonic()
        recent = [g for t, g in self._grip_hist if now - t <= GRIPPER_STALL_S]
        span = (self._grip_hist[-1][0] - self._grip_hist[0][0]) if self._grip_hist else 0.0
        return span >= GRIPPER_STALL_S and len(recent) >= 2 and max(recent) - min(recent) <= GRIPPER_STALL_BAND

    def read_joints(self) -> tuple[tuple[float, ...], float]:
        deadline = time.monotonic() + 2.0
        while self._latest_state is None and time.monotonic() < deadline:
            self._rclpy.spin_once(self._node, timeout_sec=0.02)
        if self._latest_state is None:
            raise TimeoutError("Timed out waiting for /joint_states")
        return self._latest_state

    def send_joint_target(self, joints_rad: Sequence[float], gripper: float) -> None:
        msg = self._JointTrajectory()
        msg.joint_names = [f"joint{i + 1}" for i in range(6)] + ["gripper"]
        pt = self._JointTrajectoryPoint()
        pt.positions = [float(v) for v in joints_rad] + [float(gripper)]
        pt.time_from_start.nanosec = int(self._dt_s * 1e9)
        msg.points = [pt]
        self._tick_start = time.monotonic()
        target = [float(v) for v in joints_rad]
        for attempt in range(3 if self._wait_for_motion else 1):
            if attempt:
                self.motion_retries += 1       # busy / late-burst rejection under load: send the same target again
            self._target_pub.publish(msg)
            if not self._wait_for_motion:
                return
            deadline = time.monotonic() + self._motion_timeout_s
            while time.monotonic() < deadline:
                self._rclpy.spin_once(self._node, timeout_sec=0.005)
                state = self._latest_state
                if state and all(abs(a - b) <= self._reach_tol_rad for a, b in zip(state[0], target)) \
                        and self.gripper_settled(float(gripper), state[1]):
                    return
        self.motion_timeouts += 1     # still not there: the closed loop re-plans from the measured state

    def publish_action_label(self, joints_rad: Sequence[float], gripper: float) -> None:
        msg = self._JointState()
        msg.name = [f"joint{i + 1}" for i in range(6)] + ["gripper"]
        msg.position = [float(v) for v in joints_rad] + [float(gripper)]
        self._label_pub.publish(msg)

    def start_recording(self, metadata: dict[str, Any]) -> None:
        from numbat_interfaces.srv import StartRecording  # noqa: PLC0415

        if not self._start_cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("recording/start service not available (is recording_arm running?)")
        # The recorder's frame grid starts with the episode; with action_source=label every frame needs a label,
        # and the expert's first label comes one tick later. Seed it with "hold the current pose" (#206 dry run:
        # otherwise the first frames drop as no_action_label and the exporter rejects the episode).
        joints, grip = self.read_joints()
        self.publish_action_label(joints, grip)
        self.sleep_tick(0.05)
        req = StartRecording.Request()
        req.metadata_json = json.dumps(metadata)   # field name of StartRecording.srv (#206 dry run)
        fut = self._start_cli.call_async(req)
        self._rclpy.spin_until_future_complete(self._node, fut, timeout_sec=2.0)
        res = fut.result()
        if res is None or not res.success:
            raise RuntimeError(f"recording/start failed: {res.message if res else 'no reply in 2 s'}")

    def stop_recording(self) -> dict[str, Any]:
        from std_srvs.srv import Trigger  # noqa: PLC0415

        deadline = time.monotonic() + 12.0   # > arm_driver timeout_s (10 s): the last motion always ends by then
        while True:   # the recorder refuses to stop while the last guarded motion is still confirming
            fut = self._stop_cli.call_async(Trigger.Request())
            # commit writes episode.json and renames the folder; under load the reply took > 2 s in the dry run
            self._rclpy.spin_until_future_complete(self._node, fut, timeout_sec=10.0)
            res = fut.result()
            if res is None or res.success or "current motion" not in res.message or time.monotonic() > deadline:
                break
            self.sleep_tick(0.05)
        if res is None or not res.success:   # an episode left open blocks every later start: fail loudly
            raise RuntimeError(f"recording/stop failed: {res.message if res else 'no reply in 10 s'}")
        return {"success": True, "message": str(res.message)}

    def discard_recording(self) -> None:
        from std_srvs.srv import Trigger  # noqa: PLC0415

        fut = self._discard_cli.call_async(Trigger.Request())
        self._rclpy.spin_until_future_complete(self._node, fut, timeout_sec=2.0)

    def sleep_tick(self, dt_s: float) -> None:
        end = max(time.monotonic(), self._tick_start + dt_s) if self._wait_for_motion else time.monotonic() + dt_s
        while time.monotonic() < end:
            self._rclpy.spin_once(self._node, timeout_sec=0.01)


class ScriptedPickExpert:
    """10 Hz closed-loop scripted pick expert with self-reset (`SessionRunner` ``ArmBackend``)."""

    def __init__(
        self,
        kin: ArmKinematics,
        ik: TopDownIK,
        transport: ArmTransport,
        *,
        config_dir: Path | None = None,
        ctrl_cfg: PickControllerConfig | None = None,
        look_planner: LookPlanner | None = None,
        polygon_bf: Sequence[Sequence[float]] | None = None,
        grasp_overrides: dict[str, float] | None = None,
        arc: bool = True,
    ) -> None:
        self.kin = kin
        self.ik = ik
        self.transport = transport
        self.config_dir = config_dir or (_REPO_ROOT / "config")
        self.cfg = ctrl_cfg or PickControllerConfig()
        self.dt_s = 1.0 / self.cfg.rate_hz
        cfg = load_config(self.config_dir)
        self.look_planner = look_planner or LookPlanner(ik, LookPoseConfig.from_robot_config(cfg.robot))
        # Fail closed: no pick zone (#139) or no staging pose = no motion at all.
        staging = cfg.require("robot", "arm", "staging_tcp_m")
        if polygon_bf:
            self.zones = [(tuple((float(p[0]), float(p[1])) for p in polygon_bf),
                           np.array([float(staging["x"]), float(staging["y"]), float(staging["z"])], dtype=float))]
        else:
            self.zones = load_pick_zones(cfg.robot, arc=arc)
        self.polygon_bf, self.staging_bf = self.zones[0]
        self._zone_idx: int | None = None        # zone of the current episode target (DART / recovery stay in it)
        self.carry_pose_rad = tuple(math.radians(float(d)) for d in cfg.require("robot", "arm", "carry_pose_deg"))
        self.grasp_overrides = dict(grasp_overrides or {})
        self.last_cycle_durations_s: list[float] = []
        self.last_look: dict[str, Any] = {}
        self.dart_stats = {"ticks": 0, "halved": 0, "dropped": 0}   # pushes limited by the zone / keep-outs

    @classmethod
    def from_config(
        cls,
        transport: ArmTransport,
        *,
        config_dir: Path | None = None,
        ctrl_cfg: PickControllerConfig | None = None,
        polygon_bf: Sequence[Sequence[float]] | None = None,
        grasp_overrides: dict[str, float] | None = None,
        arc: bool = True,
    ) -> "ScriptedPickExpert":
        cfg_dir = config_dir or (_REPO_ROOT / "config")
        cfg = load_config(cfg_dir)
        kin = ArmKinematics.from_robot_config(cfg.robot)
        ik = TopDownIK.from_robot_config(cfg.robot)
        return cls(
            kin,
            ik,
            transport,
            config_dir=cfg_dir,
            ctrl_cfg=ctrl_cfg,
            look_planner=LookPlanner(ik, LookPoseConfig.from_robot_config(cfg.robot)),
            polygon_bf=polygon_bf,
            grasp_overrides=grasp_overrides,
            arc=arc,
        )

    def zone_of(self, bx: float, by: float) -> int | None:
        """Index of the pick zone (arc piece) that contains the floor point ``(bx, by)`` in base_footprint, or None."""
        for i, (poly, _) in enumerate(self.zones):
            if point_in_polygon(bx, by, poly):
                return i
        return None

    def _in_target_zone(self, bx: float, by: float) -> bool:
        z = self.zone_of(bx, by)
        return z is not None and (self._zone_idx is None or z == self._zone_idx)

    def _tcp_zone(self, joints_rad: Sequence[float]) -> int | None:
        p = self.kin.tcp_in_base_footprint(joints_rad)[:3, 3]
        return self.zone_of(float(p[0]), float(p[1]))

    def _fk_pose(self, joints_rad: Sequence[float]) -> tuple[np.ndarray, float]:
        m = self.kin.tcp_in_arm_frame(joints_rad)
        pos = m[:3, 3].copy()
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
        return pos, yaw

    def _grasp(self, class_id: str) -> GraspParams:
        return grasp_params_from_config(class_id, self.config_dir, overrides=self.grasp_overrides)

    def _guard(self, from_rad: Sequence[float], to_rad: Sequence[float]) -> None:
        """Raise ``CollisionRisk`` unless the joint move passes the #139 keep-outs (Orbbec, LIMO body, wrist camera)."""
        ok, why = check_trajectory_collision_free(
            self.ik, [list(from_rad), list(to_rad)], step_deg=self.cfg.max_joint_step_deg
        )
        if not ok:
            raise CollisionRisk(why)

    def tcp_in_pick_zone(self, joints_rad: Sequence[float]) -> bool:
        """True when the TCP is above ``pick_zone_polygon_m`` (xy in ``base_footprint``)."""
        return self._tcp_zone(joints_rad) is not None

    def _move_joint_path(self, target_rad: Sequence[float], gripper: float) -> None:
        """Joint-space move, checked as a whole before the first command, then <= max_joint_step_deg per tick."""
        cur, _ = self.transport.read_joints()
        self._guard(cur, target_rad)
        step = math.radians(self.cfg.max_joint_step_deg)
        n = max(1, math.ceil(max(abs(float(a) - float(b)) for a, b in zip(target_rad, cur)) / step))
        for k in range(1, n + 1):
            q = [float(b) + (float(a) - float(b)) * k / n for a, b in zip(target_rad, cur)]
            self.transport.send_joint_target(q, gripper)
            self.transport.sleep_tick(self.dt_s)

    def move_to_staging(self, gripper: float, zone: int | None = None) -> None:
        """Go to the staging pose of ``zone`` (default: the zone the TCP is in, else the first) in joint space,
        gripper down: the only way into or out of a pick zone (#139); between arc pieces always through two stagings."""
        cur, _ = self.transport.read_joints()
        if zone is None:
            zone = self._tcp_zone(cur) or 0
        floor_to_arm = np.linalg.inv(self.kin.mount.matrix() @ _floor_shift(self.kin.mount.z_m))
        p = floor_to_arm @ np.append(self.zones[zone][1], 1.0)
        bearing = math.atan2(float(p[1]), float(p[0]))
        sol = self.ik.solve(float(p[0]), float(p[1]), float(p[2]), bearing, seed_rad=cur)
        self._move_joint_path(sol.joints_rad, gripper)

    def park(self, gripper: float = 0.0) -> None:
        """Leave the pick zone: its staging, then ``carry_pose_deg`` (arm in carry pose while driving)."""
        self.move_to_staging(gripper)
        self._move_joint_path(self.carry_pose_rad, gripper)

    def step_toward_waypoint(
        self,
        target_xyz: np.ndarray,
        target_yaw_rad: float,
        gripper: float,
        *,
        dart_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        publish_label: bool = True,
    ) -> tuple[bool, float, float]:
        """Execute one 10 Hz tick: FK -> clamp step <= 10 mm -> IK -> label -> noisy exec."""
        cur_joints, _ = self.transport.read_joints()
        cur_xyz, cur_yaw = self._fk_pose(cur_joints)

        delta = target_xyz - cur_xyz
        dist = float(np.linalg.norm(delta))
        if dist > self.cfg.max_step_m:
            next_xyz = cur_xyz + delta * (self.cfg.max_step_m / dist)
        else:
            next_xyz = target_xyz.copy()

        yaw_diff = wrap_pi(target_yaw_rad - cur_yaw)
        if abs(yaw_diff) > self.cfg.max_yaw_step_rad:
            next_yaw = wrap_pi(cur_yaw + math.copysign(self.cfg.max_yaw_step_rad, yaw_diff))
        else:
            next_yaw = target_yaw_rad

        clean_sol = self.ik.solve(
            float(next_xyz[0]), float(next_xyz[1]), float(next_xyz[2]), next_yaw, seed_rad=cur_joints
        )
        if publish_label:
            self.transport.publish_action_label(clean_sol.joints_rad, gripper)

        exec_joints = self._dart_joints(next_xyz, next_yaw, cur_joints, dart_offset)
        if exec_joints is None:
            self._guard(cur_joints, clean_sol.joints_rad)   # raises CollisionRisk: nothing is sent
            exec_joints = clean_sol.joints_rad
        self.transport.send_joint_target(exec_joints, gripper)
        self.transport.sleep_tick(self.dt_s)
        return (dist <= self.cfg.pos_tol_m and abs(yaw_diff) <= self.cfg.yaw_tol_rad), dist, abs(yaw_diff)

    def _dart_joints(
        self,
        next_xyz: np.ndarray,
        next_yaw: float,
        cur_joints: Sequence[float],
        dart_offset: tuple[float, float, float],
    ) -> Sequence[float] | None:
        """Executed joints with the DART push, kept inside the pick zone and the #139 keep-outs.

        The zone (#139) is small, so a full 10-20 mm push near its edge can leave it and bring the elbow into the
        Orbbec keep-out. The push is halved once, then dropped (``None`` -> the clean step). Labels never change.
        """
        dx, dy, dyaw = dart_offset
        pushed = dx != 0.0 or dy != 0.0 or dyaw != 0.0
        if pushed:
            self.dart_stats["ticks"] += 1
        for scale in (1.0, 0.5):
            if not pushed:
                break
            px, py = float(next_xyz[0] + scale * dx), float(next_xyz[1] + scale * dy)
            if not self._in_target_zone(*arm_to_base_footprint_xy(px, py, self.kin.mount)):
                continue
            try:
                sol = self.ik.solve(px, py, float(next_xyz[2]), wrap_pi(next_yaw + scale * dyaw), seed_rad=cur_joints)
                self._guard(cur_joints, sol.joints_rad)
            except (Unreachable, CollisionRisk):
                continue
            if scale < 1.0:
                self.dart_stats["halved"] += 1
            return sol.joints_rad
        if pushed:
            self.dart_stats["dropped"] += 1
        return None

    def _move_to_waypoint(
        self,
        target_xyz: np.ndarray,
        target_yaw_rad: float,
        gripper: float,
        *,
        publish_label: bool,
        dart: DartNoiseSchedule | None = None,
        t0_s: float = 0.0,
    ) -> float:
        elapsed = t0_s
        for _ in range(self.cfg.max_waypoint_ticks):
            offset = dart.offset_at(elapsed) if dart is not None else (0.0, 0.0, 0.0)
            reached, _, _ = self.step_toward_waypoint(
                target_xyz, target_yaw_rad, gripper, dart_offset=offset, publish_label=publish_label
            )
            elapsed += self.dt_s
            if reached:
                break
        return elapsed

    def _episode_target(self, ep: ScheduledEpisode) -> tuple[float, float, float]:
        r_m = ep.r_mm / 1000.0
        theta_rad = math.radians(ep.theta_deg)
        x_m = r_m * math.cos(theta_rad)
        y_m = r_m * math.sin(theta_rad)
        bx, by = arm_to_base_footprint_xy(x_m, y_m, self.kin.mount)
        if self.zone_of(bx, by) is None:
            raise ValueError(
                f"Episode {ep.episode_index} target ({bx:.3f}, {by:.3f}) m in base_footprint is outside the pick zone"
            )
        yaw_rad = math.radians(ep.gripper_yaw_deg)
        return x_m, y_m, yaw_rad

    def reset_for_episode(self, ep: ScheduledEpisode) -> None:
        """Self-reset (not recorded): put down at ``(r, θ, yaw)`` and move to a safe ``LookPlanner`` pose."""
        params = self._grasp(ep.class_id)
        tx, ty, tyaw = self._episode_target(ep)
        target_zone = self.zone_of(*arm_to_base_footprint_xy(tx, ty, self.kin.mount))

        cur_j, _ = self.transport.read_joints()
        cur_zone = self._tcp_zone(cur_j)
        if cur_zone != target_zone:
            # never low across the Orbbec camera: up through this piece's staging, across, down through the target's
            if cur_zone is not None:
                self.move_to_staging(params.close_value, cur_zone)
            self.move_to_staging(params.close_value, target_zone)   # also the session start from carry_pose_deg
        self._zone_idx = target_zone

        pre_place = np.array([tx, ty, params.grasp_height_m + params.pre_grasp_offset_m], dtype=float)
        place = np.array([tx, ty, params.grasp_height_m], dtype=float)

        self._move_to_waypoint(pre_place, tyaw, params.close_value, publish_label=False)
        self._move_to_waypoint(place, tyaw, params.close_value, publish_label=False)
        cur_j, _ = self.transport.read_joints()
        self.transport.send_joint_target(cur_j, params.open_value)
        self.transport.sleep_tick(self.dt_s)

        shift_m, shift_ang = 0.0, 0.0
        if ep.recovery:
            rng = random.Random(ep.episode_index * 97 + 13)
            shift_m = rng.uniform(*self.cfg.recovery_shift_range_m)
            shift_ang = math.radians(ep.theta_deg) + rng.choice((-math.pi / 2.0, math.pi / 2.0))

        cur_j, _ = self.transport.read_joints()
        look_sol, used = self._safe_look_pose(tx, ty, ep.look_pose_error_deg, shift_m, shift_ang, cur_j)
        self.last_look = used
        look_xyz, look_yaw = self._fk_pose(look_sol.joints_rad)
        self._move_to_waypoint(look_xyz, look_yaw, params.open_value, publish_label=False)

    def _safe_look_pose(
        self, tx: float, ty: float, aim_err_deg: float, shift_m: float, shift_ang: float, cur_j: Sequence[float]
    ) -> tuple[Any, dict[str, Any]]:
        """Look pose with the scheduled aim error / recovery shift, or the nearest variant that is safe (#139).

        Near the edge of the small #139 zone a 12-14 deg aim error or a 30-60 mm shift can put the wrist camera over
        the LIMO bumper. Order: as scheduled -> mirrored -> half -> none. The used values go into the episode metadata.
        """
        candidates = [
            (aim_err_deg, shift_m, shift_ang),
            (-aim_err_deg, shift_m, shift_ang + math.pi),
            (aim_err_deg / 2.0, shift_m / 2.0, shift_ang),
            (-aim_err_deg / 2.0, shift_m / 2.0, shift_ang + math.pi),
            (0.0, 0.0, 0.0),
        ]
        reasons: list[str] = []
        for err_deg, sh, ang in candidates:
            lx, ly = tx + sh * math.cos(ang), ty + sh * math.sin(ang)
            try:
                sol = self.look_planner.for_arm_point(lx, ly, aim_error_rad=math.radians(err_deg), seed_rad=cur_j)
            except Unreachable as exc:
                reasons.append(f"err {err_deg:+.1f} deg, shift {sh * 1000:.0f} mm: unreachable ({exc})")
                continue
            ok, why = check_trajectory_collision_free(
                self.ik, [list(cur_j), list(sol.joints_rad)], step_deg=self.cfg.max_joint_step_deg
            )
            if ok:
                # the move is executed as 10 mm Cartesian steps, not as this joint interpolation: check those too
                ok, why = self._cartesian_path_ok(cur_j, *self._fk_pose(sol.joints_rad))
            if ok:
                adjusted = abs(err_deg - aim_err_deg) > 1e-9 or abs(sh - shift_m) > 1e-9
                return sol, {
                    "look_pose_error_deg": round(err_deg, 2),
                    "recovery_shift_mm": round(sh * 1000.0, 1),
                    "look_pose_adjusted": adjusted,
                }
            reasons.append(f"err {err_deg:+.1f} deg, shift {sh * 1000:.0f} mm: {why}")
        raise CollisionRisk("No safe look pose: " + "; ".join(reasons))

    def _cartesian_path_ok(self, cur_j: Sequence[float], target_xyz: np.ndarray, target_yaw: float) -> tuple[bool, str]:
        """Dry run of ``_move_to_waypoint`` (same steps, same IK seeds) through the #139 checks; nothing is sent."""
        q = list(cur_j)
        path = [list(q)]
        for _ in range(self.cfg.max_waypoint_ticks):
            xyz, yaw = self._fk_pose(q)
            delta = np.asarray(target_xyz, dtype=float) - xyz
            dist = float(np.linalg.norm(delta))
            nxt = xyz + delta * (self.cfg.max_step_m / dist) if dist > self.cfg.max_step_m else np.asarray(target_xyz, float)
            dyaw = wrap_pi(target_yaw - yaw)
            nyaw = wrap_pi(yaw + math.copysign(self.cfg.max_yaw_step_rad, dyaw)) \
                if abs(dyaw) > self.cfg.max_yaw_step_rad else target_yaw
            try:
                q = list(self.ik.solve(float(nxt[0]), float(nxt[1]), float(nxt[2]), nyaw, seed_rad=q).joints_rad)
            except Unreachable as exc:
                return False, f"Cartesian path unreachable ({exc})"
            path.append(list(q))
            if dist <= self.cfg.pos_tol_m and abs(dyaw) <= self.cfg.yaw_tol_rad:
                break
        return check_trajectory_collision_free(self.ik, path, step_deg=self.cfg.max_joint_step_deg)

    def episode_metadata_updates(self) -> dict[str, Any]:
        """Look-pose values actually used in the last reset; ``SessionRunner`` merges them into the episode metadata."""
        return dict(self.last_look)

    def start_recording(self, metadata: dict[str, Any]) -> None:
        self.transport.start_recording(metadata)

    def stop_recording(self) -> dict[str, Any]:
        return self.transport.stop_recording()

    def discard_recording(self) -> None:
        self.transport.discard_recording()

    def execute_expert(self, ep: ScheduledEpisode) -> tuple[bool, str]:
        """Recorded pick cycle: pre-grasp -> descend -> close -> lift >= 5 cm -> hold 3 s."""
        params = self._grasp(ep.class_id)
        tx, ty, tyaw = self._episode_target(ep)
        dart = DartNoiseSchedule.sample(ep.episode_index + 1000, self.cfg) if ep.noise else None

        pre_grasp = np.array([tx, ty, params.grasp_height_m + params.pre_grasp_offset_m], dtype=float)
        grasp = np.array([tx, ty, params.grasp_height_m], dtype=float)
        lift = np.array([tx, ty, params.grasp_height_m + self.cfg.lift_height_m], dtype=float)

        elapsed = 0.0
        elapsed = self._move_to_waypoint(pre_grasp, tyaw, params.open_value, publish_label=True, dart=dart, t0_s=elapsed)
        elapsed = self._move_to_waypoint(grasp, tyaw, params.open_value, publish_label=True, dart=dart, t0_s=elapsed)

        cur_j, _ = self.transport.read_joints()
        self.transport.publish_action_label(cur_j, params.close_value)
        self.transport.send_joint_target(cur_j, params.close_value)
        self.transport.sleep_tick(self.dt_s)
        elapsed += self.dt_s

        _, grip_after_close = self.transport.read_joints()
        if grip_after_close <= params.holding_threshold:
            return False, f"empty grasp: gripper {grip_after_close:.3f} <= threshold {params.holding_threshold:.3f}"

        elapsed = self._move_to_waypoint(lift, tyaw, params.close_value, publish_label=True, dart=None, t0_s=elapsed)

        hold_ticks = max(1, int(round(self.cfg.hold_s * self.cfg.rate_hz)))
        for _ in range(hold_ticks):
            self.step_toward_waypoint(lift, tyaw, params.close_value, publish_label=True)
            cur_j, grip = self.transport.read_joints()
            cur_xyz, _ = self._fk_pose(cur_j)
            lift_m = float(cur_xyz[2]) - params.grasp_height_m
            if grip <= params.holding_threshold:
                return False, f"dropped during hold: gripper {grip:.3f} <= threshold {params.holding_threshold:.3f}"
            if lift_m < self.cfg.min_lift_m - 1e-4:
                return False, f"lift below 5 cm: {lift_m * 1000:.1f} mm < {self.cfg.min_lift_m * 1000:.1f} mm"
            elapsed += self.dt_s

        self.last_cycle_durations_s.append(round(elapsed, 2))
        return True, "ok"


def wilson_ci(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if trials <= 0:
        return 0.0, 0.0
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * trials)) / trials)
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_g2_results(outcomes: Sequence[dict[str, Any]], *, is_mock: bool = False) -> dict[str, Any]:
    """Compute overall, per-class, and per-region Wilson 95% CI and cycle-time p50 (#140 G2)."""
    total = len(outcomes)
    passed = sum(1 for o in outcomes if o["success"])
    lo, hi = wilson_ci(passed, total)
    overall_rate = passed / total if total else 0.0

    def _bucket(key: str) -> tuple[dict[str, Any], float]:
        groups: dict[str, dict[str, int]] = {}
        for o in outcomes:
            k = str(o[key])
            slot = groups.setdefault(k, {"trials": 0, "successes": 0})
            slot["trials"] += 1
            if o["success"]:
                slot["successes"] += 1
        stats: dict[str, Any] = {}
        min_rate = 1.0
        for k, s in sorted(groups.items()):
            r = s["successes"] / s["trials"]
            r_lo, r_hi = wilson_ci(s["successes"], s["trials"])
            min_rate = min(min_rate, r)
            stats[k] = {
                "trials": s["trials"],
                "successes": s["successes"],
                "rate": round(r, 4),
                "wilson_95_ci": [round(r_lo, 4), round(r_hi, 4)],
            }
        return stats, min_rate

    region_stats, min_region_rate = _bucket("region")
    class_stats, min_class_rate = _bucket("class_id")
    durations = sorted(float(o["cycle_s"]) for o in outcomes if "cycle_s" in o)
    p50_s = durations[len(durations) // 2] if durations else 0.0
    criteria_key = "mock_criteria_met" if is_mock else "g2_criteria_met"
    return {
        "total_trials": total,
        "successes": passed,
        "overall_rate": round(overall_rate, 4),
        "wilson_95_ci": [round(lo, 4), round(hi, 4)],
        "min_region_rate": round(min_region_rate, 4),
        "min_class_rate": round(min_class_rate, 4),
        criteria_key: (overall_rate >= 0.95 and min_region_rate >= 0.90),
        "cycle_time_p50_s": round(p50_s, 2),
        "classes": class_stats,
        "regions": region_stats,
    }


# Mock-only stand-ins for grasp values that are still TBD in robot.yaml (EC-02, #21). They match MockArmTransport
# (gripper < 0.6 = closed, empty grasp -> 0.05) and are NOT robot values: the robot run refuses while they are TBD.
MOCK_GRASP_OVERRIDES: dict[str, float] = {"close_value": 0.35, "holding_threshold": 0.15, "handle_offset_m": 0.0}


def run_mock_g2(out_dir: Path, config_dir: Path | None = None) -> dict[str, Any]:
    """Mock sweep: 9 regions x 4 yaws x 3 tries per class (324 trials), from carry pose via staging, plus a
    ``SessionRunner`` smoke whose schedule samples only inside ``pick_zone_polygon_m``. Every command is collision
    checked. A mock pass shows the controller logic works; it is not G2 (G2 runs on the robot)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = config_dir or (_REPO_ROOT / "config")
    cfg = load_config(cfg_dir)
    kin = ArmKinematics.from_robot_config(cfg.robot)
    ik = TopDownIK.from_robot_config(cfg.robot)
    look_planner = LookPlanner(ik, LookPoseConfig.from_robot_config(cfg.robot))

    polygon_bf = require_pick_zone_polygon(cfg.robot)
    regions_bf = select_polygon_regions(polygon_bf, n_regions=9)
    regions_arm = [base_footprint_to_arm_xy(bx, by, kin.mount) for bx, by in regions_bf]

    carry = [math.radians(float(d)) for d in cfg.require("robot", "arm", "carry_pose_deg")]
    transport = MockArmTransport(carry, initial_gripper=0.9)   # starts in carry pose -> the staging path is used
    expert = ScriptedPickExpert(
        kin, ik, transport, config_dir=cfg_dir, look_planner=look_planner, grasp_overrides=MOCK_GRASP_OVERRIDES
    )

    yaws_deg = (-60.0, -20.0, 25.0, 70.0)
    classes = ("screwdriver", "eraser", "glue_stick")
    tries_per_yaw = 3

    outcomes: list[dict[str, Any]] = []
    look_adjusted = 0
    idx = 0
    for cls in classes:
        for r_idx, (ax, ay) in enumerate(regions_arm):
            region = f"R{r_idx + 1}"
            r_mm = math.hypot(ax, ay) * 1000.0
            theta_deg = math.degrees(math.atan2(ay, ax))
            for y_deg in yaws_deg:
                for _ in range(tries_per_yaw):
                    ep = ScheduledEpisode(
                        episode_index=idx,
                        block_index=idx // 18,
                        class_id=cls,
                        box_id="box 1",
                        instruction=f"pick up {cls}",
                        specimen_id=f"{cls}_01",
                        split="train",
                        task_type="pick",
                        r_mm=r_mm,
                        theta_deg=theta_deg,
                        obj_yaw_deg=y_deg,
                        gripper_yaw_deg=y_deg,
                        position_cell=region,
                        is_edge=(r_idx != 0),
                        look_pose_error_deg=12.0 if (idx % 7 == 0) else 0.0,
                        recovery=(idx % 8 == 0),
                        noise=(idx % 4 == 0),
                        distractor=False,
                        distractor_class="",
                        distractor_zone="",
                        base_offset={"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0},
                    )
                    expert.reset_for_episode(ep)
                    look_adjusted += int(expert.last_look.get("look_pose_adjusted", False))
                    t_start = transport.sim_time_s
                    ok, reason = expert.execute_expert(ep)
                    cycle_s = transport.sim_time_s - t_start
                    outcomes.append({
                        "episode_index": idx,
                        "region": region,
                        "class_id": cls,
                        "success": ok,
                        "reason": reason,
                        "cycle_s": round(cycle_s, 2),
                    })
                    idx += 1

    expert.park()
    parked_ok = bool(np.allclose(transport.read_joints()[0], carry, atol=1e-9))

    # End-to-end SessionRunner smoke: the schedule samples poses only inside pick_zone_polygon_m.
    zone, contains = schedule_zone_from_polygon(polygon_bf, kin.mount)
    sess_cfg = SessionConfig(session_id="mock-g2-smoke", split="train", seed=42)
    sched = generate_schedule(sess_cfg, episodes_per_class=2, classes=classes, zone=zone, contains=contains)
    runner_transport = MockArmTransport(carry, initial_gripper=0.9)
    runner_expert = ScriptedPickExpert(
        kin, ik, runner_transport, config_dir=cfg_dir, look_planner=look_planner, grasp_overrides=MOCK_GRASP_OVERRIDES
    )

    class _AutoPrompter:
        def on_start_session(self, *_a): pass
        def on_specimen_swap(self, *_a): pass
        def on_base_offset(self, *_a): pass
        def on_prepare_episode(self, *_a): return True
        def on_failure(self, *_a): return "skip"

    runner_summary = SessionRunner(sess_cfg, runner_expert, _AutoPrompter()).run(sched)

    g2_summary = {
        "mode": "mock_sweep",
        "polygon_source": "config/robot.yaml: arm.pick_zone_polygon_m (#139)",
        "staging_tcp_m": [float(v) for v in expert.staging_bf],
        "grasp_params_source": expert._grasp(classes[0]).calibration_source + " (mock transport values, not robot values)",
        "collision_check": "every command: numbat_kinematics.feasibility.check_trajectory_collision_free (#139)",
        "look_pose_scheduled_with_error_or_shift": sum(
            1 for i in range(len(outcomes)) if i % 7 == 0 or i % 8 == 0
        ),
        "look_pose_adjusted_episodes": look_adjusted,
        "dart_push_ticks": dict(expert.dart_stats),
        "parked_in_carry_pose": parked_ok,
        "look_pose_height_m": look_planner.config.tcp_height_m,
        "regions_base_footprint_m": [[bx, by] for bx, by in regions_bf],
        "mock_eval": evaluate_g2_results(outcomes, is_mock=True),
        "session_runner_smoke": {
            "completed": runner_summary["completed"],
            "successes": sum(1 for e in runner_summary["episodes"] if e["success"]),
            "saved_episodes": len(runner_transport.saved_episodes),
            "published_labels": len(runner_transport.published_labels),
            "schedule_zone_arm_polar": {
                "r_mm": [zone.r_min_mm, zone.r_max_mm],
                "theta_deg": [zone.theta_min_deg, zone.theta_max_deg],
            },
            "poses_inside_polygon": sum(1 for e in sched if contains(e.r_mm, e.theta_deg)),
            "poses_total": len(sched),
        },
    }
    (out_dir / "mock_g2_summary.json").write_text(json.dumps(g2_summary, indent=2), encoding="utf-8")
    return g2_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scripted pick expert with self-reset (#140)")
    parser.add_argument("--mock-g2", action="store_true", help="Run 324-episode mock sweep (108/class) + SessionRunner smoke")
    parser.add_argument("--config-dir", type=Path, default=_REPO_ROOT / "config")
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "reports" / "assets" / "140")
    args = parser.parse_args(argv)
    if args.mock_g2:
        print(json.dumps(run_mock_g2(args.out, args.config_dir), indent=2))
        return 0
    parser.error("Use --mock-g2 for offline validation")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
