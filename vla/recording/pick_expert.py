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
from typing import Any, Protocol, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _extra in (_REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if _extra.exists() and str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from numbat_config import load_config  # noqa: E402
from numbat_kinematics.core import ArmKinematics, Mount  # noqa: E402
from numbat_kinematics.ik import TopDownIK, Unreachable, wrap_pi  # noqa: E402
from numbat_kinematics.look import LookPlanner, LookPoseConfig  # noqa: E402

try:
    from .session_runner import FeasibleZone, ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule
except ImportError:
    from session_runner import FeasibleZone, ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule  # type: ignore[no-redef]


# Safe all-class all-yaw polygon in base_footprint (20 mm bumper clearance, #139 / PR #200).
# Used in mock G2 runs when config/robot.yaml still has arm.pick_zone_polygon_m: TBD.
DEFAULT_SAFE_POLYGON_BF: tuple[tuple[float, float], ...] = (
    (0.191, -0.157),
    (0.201, -0.147),
    (0.240, -0.078),
    (0.250, -0.044),
    (0.254, 0.020),
    (0.245, 0.069),
    (0.220, 0.127),
    (0.191, 0.167),
)


@dataclass(frozen=True)
class GraspParams:
    """Per-class grasp parameters derived from ``config/objects.yaml`` and ``config/robot.yaml``."""

    grasp_height_m: float
    pre_grasp_offset_m: float
    open_value: float
    close_value: float
    holding_threshold: float
    yaw_symmetry_deg: float
    handle_offset_m: float = 0.0
    calibration_source: str = "objects.yaml"


def _infer_vertical_mm(size_mm: dict[str, Any]) -> float:
    if "height" in size_mm and "min" in size_mm["height"]:
        return float(size_mm["height"]["min"])
    if "diameter" in size_mm and "min" in size_mm["diameter"]:
        return float(size_mm["diameter"]["min"])
    if "longest_side" in size_mm and "max" in size_mm["longest_side"]:
        return float(size_mm["longest_side"]["max"]) * 0.75
    if "handle_width" in size_mm and "min" in size_mm["handle_width"]:
        return float(size_mm["handle_width"]["min"])
    raise ValueError(f"Cannot infer vertical grasp dimension from size_mm: {size_mm}")


def _infer_width_mm(size_mm: dict[str, Any]) -> float:
    for key in ("width", "handle_width", "diameter"):
        if key in size_mm and isinstance(size_mm[key], dict):
            if "max" in size_mm[key]:
                return float(size_mm[key]["max"])
            if "min" in size_mm[key]:
                return float(size_mm[key]["min"])
    if "longest_side" in size_mm and "max" in size_mm["longest_side"]:
        return float(size_mm["longest_side"]["max"]) * 0.75
    return 25.0


def grasp_params_from_config(
    class_id: str,
    config_dir: Path | None = None,
    *,
    min_height_m: float = 0.006,
    close_override: float | None = None,
    holding_override: float | None = None,
) -> GraspParams:
    """Derive grasp parameters from ``config/objects.yaml`` + ``config/robot.yaml`` (#139 / DEC-010)."""
    cfg = load_config(config_dir or (_REPO_ROOT / "config"))
    obj_cfg = cfg.object_class(class_id)
    size_mm = obj_cfg["size_mm"]
    grasp_cfg = obj_cfg.get("grasp") if isinstance(obj_cfg.get("grasp"), dict) else {}

    if "grasp_height_m" in grasp_cfg and grasp_cfg["grasp_height_m"] != "TBD":
        grasp_height_m = float(grasp_cfg["grasp_height_m"])
    else:
        grasp_height_m = max(min_height_m, round((_infer_vertical_mm(size_mm) * 0.5) / 1000.0, 4))

    max_open_mm = cfg.robot["arm"].get("gripper_max_opening_mm")
    max_open_val = float(max_open_mm) if isinstance(max_open_mm, (int, float)) else 42.0
    width_mm = _infer_width_mm(size_mm)
    open_value = round(max(0.35, min(0.98, (width_mm + 10.0) / max_open_val)), 3)

    default_sym = 360.0 if class_id == "screwdriver" else (90.0 if class_id == "small_block" else 180.0)
    yaw_sym = float(grasp_cfg["yaw_symmetry_deg"]) if ("yaw_symmetry_deg" in grasp_cfg and grasp_cfg["yaw_symmetry_deg"] != "TBD") else default_sym

    has_close = "close_value" in grasp_cfg and grasp_cfg["close_value"] != "TBD"
    has_hold = "holding_threshold" in grasp_cfg and grasp_cfg["holding_threshold"] != "TBD"
    close_value = float(grasp_cfg["close_value"]) if has_close else (float(close_override) if close_override is not None else 0.35)
    holding_threshold = float(grasp_cfg["holding_threshold"]) if has_hold else (float(holding_override) if holding_override is not None else 0.15)
    pre_grasp_offset_m = float(grasp_cfg["pre_grasp_offset_m"]) if ("pre_grasp_offset_m" in grasp_cfg and grasp_cfg["pre_grasp_offset_m"] != "TBD") else 0.065
    handle_offset_m = float(grasp_cfg["handle_offset_m"]) if ("handle_offset_m" in grasp_cfg and grasp_cfg["handle_offset_m"] != "TBD") else 0.0

    source = "objects.yaml" if (has_close and has_hold) else "objects.yaml+tbd_close_fallback"
    return GraspParams(
        grasp_height_m=grasp_height_m,
        pre_grasp_offset_m=pre_grasp_offset_m,
        open_value=open_value,
        close_value=close_value,
        holding_threshold=holding_threshold,
        yaw_symmetry_deg=yaw_sym,
        handle_offset_m=handle_offset_m,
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


class RosArmTransport:
    """Lazy-imported ROS 2 transport talking to ``arm_driver`` and ``recording_arm``."""

    def __init__(self, node: Any = None, rate_hz: float = 10.0) -> None:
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

        if node is None:
            if not rclpy.ok():
                rclpy.init()
            node = rclpy.create_node("numbat_pick_expert")
        self._node = node
        self._latest_state: tuple[tuple[float, ...], float] | None = None
        self._state_sub = node.create_subscription(JointState, "joint_states", self._on_joint_state, 10)
        self._target_pub = node.create_publisher(JointTrajectory, "arm/joint_targets", 10)
        self._label_pub = node.create_publisher(JointState, "recording/action_label", 10)
        self._start_cli = node.create_client(StartRecording, "recording/start")
        self._stop_cli = node.create_client(Trigger, "recording/stop")
        self._discard_cli = node.create_client(Trigger, "recording/discard")

    def _on_joint_state(self, msg: Any) -> None:
        if len(msg.position) >= 7:
            self._latest_state = (tuple(float(v) for v in msg.position[:6]), float(msg.position[6]))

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
        self._target_pub.publish(msg)

    def publish_action_label(self, joints_rad: Sequence[float], gripper: float) -> None:
        msg = self._JointState()
        msg.name = [f"joint{i + 1}" for i in range(6)] + ["gripper"]
        msg.position = [float(v) for v in joints_rad] + [float(gripper)]
        self._label_pub.publish(msg)

    def start_recording(self, metadata: dict[str, Any]) -> None:
        from numbat_interfaces.srv import StartRecording  # noqa: PLC0415

        req = StartRecording.Request()
        req.episode_json = json.dumps(metadata)
        fut = self._start_cli.call_async(req)
        self._rclpy.spin_until_future_complete(self._node, fut, timeout_sec=2.0)

    def stop_recording(self) -> dict[str, Any]:
        from std_srvs.srv import Trigger  # noqa: PLC0415

        fut = self._stop_cli.call_async(Trigger.Request())
        self._rclpy.spin_until_future_complete(self._node, fut, timeout_sec=2.0)
        res = fut.result()
        return {"success": bool(res.success), "message": str(res.message)} if res else {}

    def discard_recording(self) -> None:
        from std_srvs.srv import Trigger  # noqa: PLC0415

        fut = self._discard_cli.call_async(Trigger.Request())
        self._rclpy.spin_until_future_complete(self._node, fut, timeout_sec=2.0)

    def sleep_tick(self, dt_s: float) -> None:
        end = time.monotonic() + dt_s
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
    ) -> None:
        self.kin = kin
        self.ik = ik
        self.transport = transport
        self.config_dir = config_dir or (_REPO_ROOT / "config")
        self.cfg = ctrl_cfg or PickControllerConfig()
        self.dt_s = 1.0 / self.cfg.rate_hz
        cfg = load_config(self.config_dir)
        self.look_planner = look_planner or LookPlanner(ik, LookPoseConfig.from_robot_config(cfg.robot))
        self.polygon_bf = tuple((float(p[0]), float(p[1])) for p in polygon_bf) if polygon_bf else load_pick_zone_polygon(cfg.robot)
        self.last_cycle_durations_s: list[float] = []

    @classmethod
    def from_config(
        cls,
        transport: ArmTransport,
        *,
        config_dir: Path | None = None,
        ctrl_cfg: PickControllerConfig | None = None,
        polygon_bf: Sequence[Sequence[float]] | None = None,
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
        )

    def _fk_pose(self, joints_rad: Sequence[float]) -> tuple[np.ndarray, float]:
        m = self.kin.tcp_in_arm_frame(joints_rad)
        pos = m[:3, 3].copy()
        yaw = math.atan2(float(m[1, 0]), float(m[0, 0]))
        return pos, yaw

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

        exec_joints = clean_sol.joints_rad
        dx, dy, dyaw = dart_offset
        if dx != 0.0 or dy != 0.0 or dyaw != 0.0:
            try:
                noisy_sol = self.ik.solve(
                    float(next_xyz[0] + dx),
                    float(next_xyz[1] + dy),
                    float(next_xyz[2]),
                    wrap_pi(next_yaw + dyaw),
                    seed_rad=cur_joints,
                )
                exec_joints = noisy_sol.joints_rad
            except Unreachable:
                exec_joints = clean_sol.joints_rad

        self.transport.send_joint_target(exec_joints, gripper)
        self.transport.sleep_tick(self.dt_s)
        return (dist <= self.cfg.pos_tol_m and abs(yaw_diff) <= self.cfg.yaw_tol_rad), dist, abs(yaw_diff)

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
        if self.polygon_bf is not None:
            bx, by = arm_to_base_footprint_xy(x_m, y_m, self.kin.mount)
            if not point_in_polygon(bx, by, self.polygon_bf):
                raise ValueError(
                    f"Episode {ep.episode_index} target ({bx:.3f}, {by:.3f}) m in base_footprint is outside pick_zone_polygon_m"
                )
        yaw_rad = math.radians(ep.gripper_yaw_deg)
        return x_m, y_m, yaw_rad

    def reset_for_episode(self, ep: ScheduledEpisode) -> None:
        """Self-reset (not recorded): put down at ``(r, θ, yaw)`` and move to ``LookPlanner`` pose."""
        params = grasp_params_from_config(ep.class_id, self.config_dir)
        tx, ty, tyaw = self._episode_target(ep)

        pre_place = np.array([tx, ty, params.grasp_height_m + params.pre_grasp_offset_m], dtype=float)
        place = np.array([tx, ty, params.grasp_height_m], dtype=float)

        self._move_to_waypoint(pre_place, tyaw, params.close_value, publish_label=False)
        self._move_to_waypoint(place, tyaw, params.close_value, publish_label=False)
        cur_j, _ = self.transport.read_joints()
        self.transport.send_joint_target(cur_j, params.open_value)
        self.transport.sleep_tick(self.dt_s)

        lx, ly = tx, ty
        if ep.recovery:
            rng = random.Random(ep.episode_index * 97 + 13)
            shift = rng.uniform(*self.cfg.recovery_shift_range_m)
            ang = math.radians(ep.theta_deg) + rng.choice((-math.pi / 2.0, math.pi / 2.0))
            lx += shift * math.cos(ang)
            ly += shift * math.sin(ang)

        cur_j, _ = self.transport.read_joints()
        aim_err = math.radians(ep.look_pose_error_deg)
        try:
            look_sol = self.look_planner.for_arm_point(lx, ly, aim_error_rad=aim_err, seed_rad=cur_j)
        except Unreachable:
            look_sol = self.look_planner.for_arm_point(tx, ty, aim_error_rad=aim_err, seed_rad=cur_j)

        look_xyz, look_yaw = self._fk_pose(look_sol.joints_rad)
        self._move_to_waypoint(look_xyz, look_yaw, params.open_value, publish_label=False)

    def start_recording(self, metadata: dict[str, Any]) -> None:
        self.transport.start_recording(metadata)

    def stop_recording(self) -> dict[str, Any]:
        return self.transport.stop_recording()

    def discard_recording(self) -> None:
        self.transport.discard_recording()

    def execute_expert(self, ep: ScheduledEpisode) -> tuple[bool, str]:
        """Recorded pick cycle: pre-grasp -> descend -> close -> lift >= 5 cm -> hold 3 s."""
        params = grasp_params_from_config(ep.class_id, self.config_dir)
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


def run_mock_g2(out_dir: Path, config_dir: Path | None = None) -> dict[str, Any]:
    """Run mock sweep across 9 polygon regions x 4 yaws x 3 tries per class (324 trials total)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = config_dir or (_REPO_ROOT / "config")
    cfg = load_config(cfg_dir)
    kin = ArmKinematics.from_robot_config(cfg.robot)
    ik = TopDownIK.from_robot_config(cfg.robot)
    look_planner = LookPlanner(ik, LookPoseConfig.from_robot_config(cfg.robot))

    polygon_bf = load_pick_zone_polygon(cfg.robot) or DEFAULT_SAFE_POLYGON_BF
    regions_bf = select_polygon_regions(polygon_bf, n_regions=9)
    regions_arm = [base_footprint_to_arm_xy(bx, by, kin.mount) for bx, by in regions_bf]

    cx, cy = regions_arm[0]
    start_sol = look_planner.for_arm_point(cx, cy)
    transport = MockArmTransport(start_sol.joints_rad, initial_gripper=0.9)
    expert = ScriptedPickExpert(kin, ik, transport, config_dir=cfg_dir, look_planner=look_planner, polygon_bf=polygon_bf)

    yaws_deg = (-60.0, -20.0, 25.0, 70.0)
    classes = ("screwdriver", "eraser", "glue_stick")
    tries_per_yaw = 3

    outcomes: list[dict[str, Any]] = []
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

    # End-to-end SessionRunner smoke using a feasible zone inside the safe polygon.
    min_r = min(math.hypot(ax, ay) * 1000.0 for ax, ay in regions_arm)
    max_r = max(math.hypot(ax, ay) * 1000.0 for ax, ay in regions_arm)
    sess_cfg = SessionConfig(session_id="mock-g2-smoke", split="train", seed=42)
    sched = generate_schedule(
        sess_cfg,
        episodes_per_class=2,
        classes=classes,
        zone=FeasibleZone(r_min_mm=round(min_r, 1), r_max_mm=round(max_r, 1), theta_min_deg=-25.0, theta_max_deg=25.0),
    )
    runner_transport = MockArmTransport(start_sol.joints_rad, initial_gripper=0.9)
    runner_expert = ScriptedPickExpert(kin, ik, runner_transport, config_dir=cfg_dir, look_planner=look_planner)

    class _AutoPrompter:
        def on_start_session(self, *_a): pass
        def on_specimen_swap(self, *_a): pass
        def on_base_offset(self, *_a): pass
        def on_prepare_episode(self, *_a): return True
        def on_failure(self, *_a): return "skip"

    runner_summary = SessionRunner(sess_cfg, runner_expert, _AutoPrompter()).run(sched)

    g2_summary = {
        "mode": "mock_sweep",
        "polygon_source": "config/robot.yaml" if load_pick_zone_polygon(cfg.robot) else "DEFAULT_SAFE_POLYGON_BF (#139)",
        "look_pose_height_m": look_planner.config.tcp_height_m,
        "regions_base_footprint_m": [[bx, by] for bx, by in regions_bf],
        "mock_eval": evaluate_g2_results(outcomes, is_mock=True),
        "session_runner_smoke": {
            "completed": runner_summary["completed"],
            "successes": sum(1 for e in runner_summary["episodes"] if e["success"]),
            "saved_episodes": len(runner_transport.saved_episodes),
            "published_labels": len(runner_transport.published_labels),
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
