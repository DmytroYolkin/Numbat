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
from dataclasses import asdict, dataclass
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
from numbat_kinematics.core import ArmKinematics  # noqa: E402
from numbat_kinematics.ik import TopDownIK, Unreachable, wrap_half_pi, wrap_pi  # noqa: E402

try:
    from .session_runner import FeasibleZone, ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule
except ImportError:
    from session_runner import FeasibleZone, ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule  # type: ignore[no-redef]


# Proposal per-class grasp parameters until #21 / #140 physical measurements finalize config/objects.yaml.
_PROPOSAL_GRASP: dict[str, dict[str, Any]] = {
    "screwdriver": {
        "grasp_height_m": 0.008,
        "pre_grasp_offset_m": 0.065,
        "open_value": 0.85,
        "close_value": 0.45,
        "holding_threshold": 0.20,
        "yaw_symmetry_deg": 360.0,
        "handle_offset_m": 0.035,
    },
    "eraser": {
        "grasp_height_m": 0.007,
        "pre_grasp_offset_m": 0.065,
        "open_value": 0.90,
        "close_value": 0.25,
        "holding_threshold": 0.15,
        "yaw_symmetry_deg": 180.0,
        "handle_offset_m": 0.0,
    },
    "glue_stick": {
        "grasp_height_m": 0.010,
        "pre_grasp_offset_m": 0.065,
        "open_value": 0.90,
        "close_value": 0.40,
        "holding_threshold": 0.20,
        "yaw_symmetry_deg": 180.0,
        "handle_offset_m": 0.0,
    },
    "small_block": {
        "grasp_height_m": 0.012,
        "pre_grasp_offset_m": 0.065,
        "open_value": 0.92,
        "close_value": 0.55,
        "holding_threshold": 0.25,
        "yaw_symmetry_deg": 90.0,
        "handle_offset_m": 0.0,
    },
}


@dataclass(frozen=True)
class GraspParams:
    """Per-class grasp parameters from config/objects.yaml (proposals until #21 finalized)."""

    grasp_height_m: float
    pre_grasp_offset_m: float
    open_value: float
    close_value: float
    holding_threshold: float
    yaw_symmetry_deg: float
    handle_offset_m: float = 0.0


def default_grasp_params(class_id: str, config_dir: Path | None = None) -> GraspParams:
    """Resolve grasp parameters for ``class_id`` (validates class against ``config/objects.yaml``)."""
    cfg = load_config(config_dir or (_REPO_ROOT / "config"))
    obj_cfg = cfg.object_class(class_id)
    raw = dict(_PROPOSAL_GRASP.get(class_id, _PROPOSAL_GRASP["eraser"]))
    # Respect any future grasp fields added directly to config/objects.yaml.
    grasp_cfg = obj_cfg.get("grasp")
    if isinstance(grasp_cfg, dict):
        for key in raw:
            if key in grasp_cfg and grasp_cfg[key] != "TBD":
                raw[key] = float(grasp_cfg[key])
    return GraspParams(**raw)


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
    look_height_m: float = 0.160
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
    """In-memory mock arm transport for robot-free CI and G2 validation."""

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
        if self.simulate_low_lift:
            # Cap J2/J3 slightly or dampen vertical lift by leaving joints unchanged after closing
            if self.gripper < 0.6 and gripper < 0.6:
                cmd = list(self.joints_rad)
        self.joints_rad = cmd
        if self.simulate_empty_grasp and gripper < 0.6:
            self.gripper = 0.05  # gripper closes all the way to empty threshold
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
    ) -> None:
        self.kin = kin
        self.ik = ik
        self.transport = transport
        self.config_dir = config_dir or (_REPO_ROOT / "config")
        self.cfg = ctrl_cfg or PickControllerConfig()
        self.dt_s = 1.0 / self.cfg.rate_hz
        self.last_cycle_durations_s: list[float] = []

    @classmethod
    def from_config(
        cls,
        transport: ArmTransport,
        *,
        config_dir: Path | None = None,
        ctrl_cfg: PickControllerConfig | None = None,
    ) -> "ScriptedPickExpert":
        cfg_dir = config_dir or (_REPO_ROOT / "config")
        cfg = load_config(cfg_dir)
        kin = ArmKinematics.from_robot_config(cfg.robot)
        ik = TopDownIK.from_robot_config(cfg.robot)
        return cls(kin, ik, transport, config_dir=cfg_dir, ctrl_cfg=ctrl_cfg)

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

    def _episode_target(self, ep: ScheduledEpisode, params: GraspParams) -> tuple[float, float, float]:
        r_m = ep.r_mm / 1000.0
        theta_rad = math.radians(ep.theta_deg)
        x_m = r_m * math.cos(theta_rad)
        y_m = r_m * math.sin(theta_rad)
        yaw_rad = math.radians(ep.gripper_yaw_deg)
        return x_m, y_m, yaw_rad

    def reset_for_episode(self, ep: ScheduledEpisode) -> None:
        """Self-reset (not recorded): put down at ``(r, θ, yaw)`` and move to look pose."""
        params = default_grasp_params(ep.class_id, self.config_dir)
        tx, ty, tyaw = self._episode_target(ep, params)

        pre_place = np.array([tx, ty, params.grasp_height_m + params.pre_grasp_offset_m], dtype=float)
        place = np.array([tx, ty, params.grasp_height_m], dtype=float)

        # Put down while holding, then open gripper cleanly.
        self._move_to_waypoint(pre_place, tyaw, params.close_value, publish_label=False)
        self._move_to_waypoint(place, tyaw, params.close_value, publish_label=False)
        cur_j, _ = self.transport.read_joints()
        self.transport.send_joint_target(cur_j, params.open_value)
        self.transport.sleep_tick(self.dt_s)

        # Move to look pose aimed at theta + deliberate look_pose_error_deg (+ recovery shift if flagged).
        r_m = ep.r_mm / 1000.0
        look_theta = math.radians(ep.theta_deg + ep.look_pose_error_deg)
        lx = r_m * math.cos(look_theta)
        ly = r_m * math.sin(look_theta)
        if ep.recovery:
            rng = random.Random(ep.episode_index * 97 + 13)
            shift = rng.uniform(*self.cfg.recovery_shift_range_m)
            ang = look_theta + rng.choice((-math.pi / 2.0, math.pi / 2.0))
            lx += shift * math.cos(ang)
            ly += shift * math.sin(ang)

        look_xyz = np.array([lx, ly, self.cfg.look_height_m], dtype=float)
        try:
            self._move_to_waypoint(look_xyz, tyaw, params.open_value, publish_label=False)
        except Unreachable:
            # Clamp back inside nominal pre-grasp if recovery shift stepped near workspace edge.
            self._move_to_waypoint(pre_place, tyaw, params.open_value, publish_label=False)

    def start_recording(self, metadata: dict[str, Any]) -> None:
        self.transport.start_recording(metadata)

    def stop_recording(self) -> dict[str, Any]:
        return self.transport.stop_recording()

    def discard_recording(self) -> None:
        self.transport.discard_recording()

    def execute_expert(self, ep: ScheduledEpisode) -> tuple[bool, str]:
        """Recorded pick cycle: pre-grasp -> descend -> close -> lift >= 5 cm -> hold 3 s."""
        params = default_grasp_params(ep.class_id, self.config_dir)
        tx, ty, tyaw = self._episode_target(ep, params)
        dart = DartNoiseSchedule.sample(ep.episode_index + 1000, self.cfg) if ep.noise else None

        pre_grasp = np.array([tx, ty, params.grasp_height_m + params.pre_grasp_offset_m], dtype=float)
        grasp = np.array([tx, ty, params.grasp_height_m], dtype=float)
        lift = np.array([tx, ty, params.grasp_height_m + self.cfg.lift_height_m], dtype=float)

        elapsed = 0.0
        elapsed = self._move_to_waypoint(pre_grasp, tyaw, params.open_value, publish_label=True, dart=dart, t0_s=elapsed)
        elapsed = self._move_to_waypoint(grasp, tyaw, params.open_value, publish_label=True, dart=dart, t0_s=elapsed)

        # Close gripper and verify object retention before lifting.
        cur_j, _ = self.transport.read_joints()
        self.transport.publish_action_label(cur_j, params.close_value)
        self.transport.send_joint_target(cur_j, params.close_value)
        self.transport.sleep_tick(self.dt_s)
        elapsed += self.dt_s

        _, grip_after_close = self.transport.read_joints()
        if grip_after_close <= params.holding_threshold:
            return False, f"empty grasp: gripper {grip_after_close:.3f} <= threshold {params.holding_threshold:.3f}"

        elapsed = self._move_to_waypoint(lift, tyaw, params.close_value, publish_label=True, publish_label_override=None) if False else self._move_to_waypoint(lift, tyaw, params.close_value, publish_label=True, dart=None, t0_s=elapsed)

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


def evaluate_g2_results(outcomes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall & per-region success, Wilson 95% CI, and cycle-time p50 (#140 G2)."""
    total = len(outcomes)
    passed = sum(1 for o in outcomes if o["success"])
    lo, hi = wilson_ci(passed, total)
    overall_rate = passed / total if total else 0.0

    by_region: dict[str, dict[str, Any]] = {}
    for o in outcomes:
        reg = str(o["region"])
        slot = by_region.setdefault(reg, {"trials": 0, "successes": 0})
        slot["trials"] += 1
        if o["success"]:
            slot["successes"] += 1

    region_stats: dict[str, Any] = {}
    min_region_rate = 1.0
    for reg, s in sorted(by_region.items()):
        r_rate = s["successes"] / s["trials"]
        r_lo, r_hi = wilson_ci(s["successes"], s["trials"])
        min_region_rate = min(min_region_rate, r_rate)
        region_stats[reg] = {
            "trials": s["trials"],
            "successes": s["successes"],
            "rate": round(r_rate, 4),
            "wilson_95_ci": [round(r_lo, 4), round(r_hi, 4)],
        }

    durations = sorted(float(o["cycle_s"]) for o in outcomes if "cycle_s" in o)
    p50_s = durations[len(durations) // 2] if durations else 0.0
    return {
        "total_trials": total,
        "successes": passed,
        "overall_rate": round(overall_rate, 4),
        "wilson_95_ci": [round(lo, 4), round(hi, 4)],
        "min_region_rate": round(min_region_rate, 4),
        "g2_proposal_pass": (overall_rate >= 0.95 and min_region_rate >= 0.90),
        "cycle_time_p50_s": round(p50_s, 2),
        "regions": region_stats,
    }


def run_mock_g2(out_dir: Path, config_dir: Path | None = None) -> dict[str, Any]:
    """Run mock G2 sweep across 9 regions x 4 yaws x 3 core classes (108 episodes)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = config_dir or (_REPO_ROOT / "config")
    cfg = load_config(cfg_dir)
    kin = ArmKinematics.from_robot_config(cfg.robot)
    ik = TopDownIK.from_robot_config(cfg.robot)

    start_sol = ik.solve_polar(0.18, 0.0, 0.14, 0.0)
    transport = MockArmTransport(start_sol.joints_rad, initial_gripper=0.9)
    expert = ScriptedPickExpert(kin, ik, transport, config_dir=cfg_dir)

    # 9 regions (3 radii x 3 bearings) x 4 yaws x 3 core classes = 108 episodes
    radii_mm = (155.0, 185.0, 215.0)
    thetas_deg = (-30.0, 0.0, 30.0)
    yaws_deg = (-60.0, -20.0, 25.0, 70.0)
    classes = ("screwdriver", "eraser", "glue_stick")

    outcomes: list[dict[str, Any]] = []
    idx = 0
    for r_idx, r_mm in enumerate(radii_mm):
        for t_idx, theta_deg in enumerate(thetas_deg):
            region = f"r{r_idx}_t{t_idx}"
            for y_deg in yaws_deg:
                for cls in classes:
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
                        is_edge=(r_idx != 1 or t_idx != 1),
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

    # Also verify end-to-end integration with SessionRunner (6 episodes)
    sess_cfg = SessionConfig(session_id="mock-g2-smoke", split="train", seed=42)
    sched = generate_schedule(sess_cfg, episodes_per_class=2, classes=("screwdriver", "eraser", "glue_stick"), zone=FeasibleZone())
    runner_transport = MockArmTransport(start_sol.joints_rad, initial_gripper=0.9)
    runner_expert = ScriptedPickExpert(kin, ik, runner_transport, config_dir=cfg_dir)

    class _AutoPrompter:
        def on_start_session(self, *_a): pass
        def on_specimen_swap(self, *_a): pass
        def on_base_offset(self, *_a): pass
        def on_prepare_episode(self, *_a): return True
        def on_failure(self, *_a): return "skip"

    runner_summary = SessionRunner(sess_cfg, runner_expert, _AutoPrompter()).run(sched)

    g2_summary = {
        "mode": "mock_g2",
        "g2": evaluate_g2_results(outcomes),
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
    parser.add_argument("--mock-g2", action="store_true", help="Run 108-episode mock G2 validation + SessionRunner smoke")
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
