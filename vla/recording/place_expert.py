#!/usr/bin/env python3
"""Scripted place expert (#141, simplified; DEC-018 §7): put the held object into the box from the docked pose.

Instead of the printed cradle, a person puts the object into the open gripper before the episode (not recorded,
hands out of view before the recording starts). The recorded episode is:

    carry pose (object held) -> above a sampled release point -> lower -> open -> hold -> retreat up

Same 10 Hz closed loop, clean labels and #139 collision checks as the pick expert (``ScriptedPickExpert``). The
release point is sampled inside the box opening (margin from the walls) and only accepted when it is reachable and
every move to it is collision free. Box pose in ``base_footprint`` after docking: ``robot.yaml arm.place``
(measured on the robot; TBD = refuse to move). Box size and height: ``arena.yaml``.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import shutil
from typing import Any, Callable, Sequence

import numpy as np

try:
    from .pick_expert import (
        _REPO_ROOT, CollisionRisk, PickControllerConfig, ScriptedPickExpert, _floor_shift, arm_to_base_footprint_xy,
    )
    from .session_runner import ScheduledEpisode
except ImportError:
    from pick_expert import (  # type: ignore[no-redef]
        _REPO_ROOT, CollisionRisk, PickControllerConfig, ScriptedPickExpert, _floor_shift, arm_to_base_footprint_xy,
    )
    from session_runner import ScheduledEpisode  # type: ignore[no-redef]

from numbat_config import ConfigError, is_tbd, load_config  # noqa: E402
from numbat_kinematics.core import ArmKinematics  # noqa: E402
from numbat_kinematics.feasibility import check_trajectory_collision_free  # noqa: E402
from numbat_kinematics.ik import TopDownIK, Unreachable, wrap_pi  # noqa: E402
from numbat_kinematics.look import LookPlanner, LookPoseConfig  # noqa: E402

PLACE_KEYS = ("release_margin_m", "release_above_rim_m", "transit_above_rim_m", "gripper_yaw_jitter_deg",
              "hold_open_s", "handover_settle_s")

# Mock-only box pose (in front of the bumper, 195 mm side across the robot). NOT a robot value: measure on the robot.
MOCK_PLACE_OVERRIDES: dict[str, float] = {"box_center_x_m": 0.255, "box_center_y_m": 0.0, "box_yaw_deg": 90.0}


@dataclass(frozen=True)
class PlaceConfig:
    """Box geometry in ``base_footprint`` and place motion settings (#141)."""

    box_center_bf: tuple[float, float]
    box_yaw_rad: float
    box_length_m: float
    box_width_m: float
    box_height_m: float
    release_margin_m: float
    release_above_rim_m: float
    transit_above_rim_m: float
    gripper_yaw_jitter_deg: float
    hold_open_s: float
    handover_settle_s: float
    source: str = "robot.yaml arm.place + arena.yaml"

    def box_to_bf(self, u: float, v: float) -> tuple[float, float]:
        """Box frame (u along the length, v along the width, origin at the centre) -> base_footprint xy."""
        c, s = math.cos(self.box_yaw_rad), math.sin(self.box_yaw_rad)
        return self.box_center_bf[0] + c * u - s * v, self.box_center_bf[1] + s * u + c * v

    def bf_to_box(self, x: float, y: float) -> tuple[float, float]:
        c, s = math.cos(self.box_yaw_rad), math.sin(self.box_yaw_rad)
        dx, dy = x - self.box_center_bf[0], y - self.box_center_bf[1]
        return c * dx + s * dy, -s * dx + c * dy

    def inside_footprint(self, x: float, y: float, grow_m: float = 0.0) -> bool:
        u, v = self.bf_to_box(x, y)
        return abs(u) <= self.box_length_m / 2 + grow_m and abs(v) <= self.box_width_m / 2 + grow_m


def place_config_from_config(config_dir: Path | None = None, *, overrides: dict[str, float] | None = None) -> PlaceConfig:
    """``PlaceConfig`` from the config files; TBD values need an override (mock only) or raise ``ConfigError``."""
    cfg = load_config(config_dir or (_REPO_ROOT / "config"))
    place = cfg.robot["arm"].get("place")
    if not isinstance(place, dict):
        raise ConfigError(["robot.yaml: arm.place missing (#141)"])
    overrides = dict(overrides or {})
    missing: list[str] = []

    def value(raw: Any, key: str, path: str) -> float:
        if not is_tbd(raw):
            return float(raw)
        if key in overrides:
            return float(overrides[key])
        missing.append(path)
        return float("nan")

    cx = value(place["box_center_m"]["x"], "box_center_x_m", "robot.yaml: arm.place.box_center_m.x")
    cy = value(place["box_center_m"]["y"], "box_center_y_m", "robot.yaml: arm.place.box_center_m.y")
    yaw = value(place["box_yaw_deg"], "box_yaw_deg", "robot.yaml: arm.place.box_yaw_deg")
    rest = {k: value(place[k], k, f"robot.yaml: arm.place.{k}") for k in PLACE_KEYS}
    size = cfg.arena.get("box_size_m") or {}
    length = value(size.get("length", "TBD"), "box_length_m", "arena.yaml: box_size_m.length")
    width = value(size.get("width", "TBD"), "box_width_m", "arena.yaml: box_size_m.width")
    height = value(cfg.arena["box_height_m"], "box_height_m", "arena.yaml: box_height_m")
    if "box_height_m" in overrides and not is_tbd(cfg.arena["box_height_m"]):
        height = float(overrides["box_height_m"])          # tests: other box heights
    if missing:
        raise ConfigError([f"Value needed but still TBD (measure after docking at the box, #141): {', '.join(missing)}"])
    used = sorted(k for k in overrides if k.startswith("box_"))
    return PlaceConfig(
        box_center_bf=(cx, cy), box_yaw_rad=math.radians(yaw), box_length_m=length, box_width_m=width,
        box_height_m=height, source="robot.yaml arm.place + arena.yaml" + (f" + overrides {used}" if used else ""),
        **rest,
    )


class ScriptedPlaceExpert(ScriptedPickExpert):
    """10 Hz scripted place expert (``SessionRunner`` ``ArmBackend``); reuses the pick expert's controller."""

    def __init__(
        self,
        kin: ArmKinematics,
        ik: TopDownIK,
        transport: Any,
        *,
        place_cfg: PlaceConfig,
        handover: Callable[[ScheduledEpisode], None] | None = None,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(kin, ik, transport, **kwargs)
        self.place = place_cfg
        self.handover = handover
        self.seed = int(seed)
        self.last_place: dict[str, Any] = {}
        self._plan: dict[str, Any] | None = None
        self._open_value = 0.9

    @classmethod
    def from_config(  # type: ignore[override]
        cls,
        transport: Any,
        *,
        config_dir: Path | None = None,
        ctrl_cfg: PickControllerConfig | None = None,
        grasp_overrides: dict[str, float] | None = None,
        place_overrides: dict[str, float] | None = None,
        handover: Callable[[ScheduledEpisode], None] | None = None,
        seed: int = 42,
    ) -> "ScriptedPlaceExpert":
        cfg_dir = config_dir or (_REPO_ROOT / "config")
        cfg = load_config(cfg_dir)
        ik = TopDownIK.from_robot_config(cfg.robot)
        return cls(
            ArmKinematics.from_robot_config(cfg.robot), ik, transport,
            place_cfg=place_config_from_config(cfg_dir, overrides=place_overrides), handover=handover, seed=seed,
            config_dir=cfg_dir, ctrl_cfg=ctrl_cfg, look_planner=LookPlanner(ik, LookPoseConfig.from_robot_config(cfg.robot)),
            grasp_overrides=grasp_overrides,
        )

    # --- geometry ---------------------------------------------------------------------------------------------

    def _bf_to_arm(self, x: float, y: float, z: float) -> np.ndarray:
        floor_to_arm = np.linalg.inv(self.kin.mount.matrix() @ _floor_shift(self.kin.mount.z_m))
        return (floor_to_arm @ np.array([x, y, z, 1.0]))[:3]

    def _hang_m(self, class_id: str) -> float:
        """How far the held object reaches below the TCP (top-down grasp at the class grasp height)."""
        return self._grasp(class_id).grasp_height_m

    def _tcp_heights(self, class_id: str) -> tuple[float, float]:
        rim, hang = self.place.box_height_m, self._hang_m(class_id)
        return rim + hang + self.place.release_above_rim_m, rim + hang + self.place.transit_above_rim_m

    def _box_clear(self, path: Sequence[Sequence[float]], class_id: str) -> tuple[bool, str]:
        """The held object stays above the rim wherever the TCP is over the box (+2 cm) along a joint path."""
        rim, hang = self.place.box_height_m, self._hang_m(class_id)
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, math.ceil(max(abs(x - y) for x, y in zip(a, b)) / math.radians(2.0)))
            for k in range(n + 1):
                q = [y + (x - y) * k / n for x, y in zip(b, a)]
                p = self.kin.tcp_in_base_footprint(q)[:3, 3]
                if self.place.inside_footprint(float(p[0]), float(p[1]), 0.02) and float(p[2]) - hang < rim + 0.01:
                    return False, f"object would hit the box: TCP z {float(p[2]):.3f} m over the box"
        return True, "ok"

    def _plan_release(self, ep: ScheduledEpisode, start_rad: Sequence[float]) -> dict[str, Any]:
        """Seeded release point inside the box opening that is reachable and collision free, else the next draw."""
        rng = random.Random(self.seed * 100_003 + ep.episode_index)
        z_rel, z_tr = self._tcp_heights(ep.class_id)
        half_u = self.place.box_length_m / 2 - self.place.release_margin_m
        half_v = self.place.box_width_m / 2 - self.place.release_margin_m
        if half_u <= 0 or half_v <= 0:
            raise ValueError("release_margin_m leaves no room inside the box")
        reasons: list[str] = []
        for attempt in range(200):
            u, v = (0.0, 0.0) if attempt == 199 else (rng.uniform(-half_u, half_u), rng.uniform(-half_v, half_v))
            bx, by = self.place.box_to_bf(u, v)
            rel, tr = self._bf_to_arm(bx, by, z_rel), self._bf_to_arm(bx, by, z_tr)
            yaw = wrap_pi(math.atan2(float(rel[1]), float(rel[0]))
                          + math.radians(rng.uniform(-1.0, 1.0) * self.place.gripper_yaw_jitter_deg))
            try:
                q_tr = self.ik.solve(*map(float, tr), yaw, seed_rad=start_rad).joints_rad
                q_rel = self.ik.solve(*map(float, rel), yaw, seed_rad=q_tr).joints_rad
            except Unreachable as exc:
                reasons.append(f"unreachable ({exc})")
                continue
            path = [list(start_rad), list(q_tr), list(q_rel)]
            ok, why = check_trajectory_collision_free(self.ik, path, step_deg=self.cfg.max_joint_step_deg)
            if ok:
                ok, why = self._box_clear(path[:2], ep.class_id)
            if not ok:
                reasons.append(why)
                continue
            return {"transit_xyz": tr, "release_xyz": rel, "yaw": yaw, "transit_q": q_tr,
                    "release_bf_m": [round(bx, 4), round(by, 4)], "release_box_m": [round(u, 4), round(v, 4)],
                    "release_tcp_z_m": round(z_rel, 4), "draws": attempt + 1}
        raise CollisionRisk("No reachable, collision-free release point in the box: " + "; ".join(sorted(set(reasons))[:5]))

    # --- SessionRunner backend ------------------------------------------------------------------------------------

    def reset_for_episode(self, ep: ScheduledEpisode) -> None:
        """Not recorded: carry pose with the gripper open, handover, close, hands out of view; plan the release."""
        params = self._grasp(ep.class_id)
        self._open_value = params.open_value
        cur, grip = self.transport.read_joints()
        if not np.allclose(cur, self.carry_pose_rad, atol=math.radians(1.0)) or grip < params.open_value - 0.05:
            self._move_joint_path(self.carry_pose_rad, params.open_value)
        if self.handover is not None:
            self.handover(ep)
        self.transport.send_joint_target(self.carry_pose_rad, params.close_value)
        for _ in range(max(1, round(self.place.handover_settle_s * self.cfg.rate_hz))):
            self.transport.sleep_tick(self.dt_s)
        self._plan = self._plan_release(ep, self.carry_pose_rad)
        u, v = self._plan["release_box_m"]
        rel = self._plan["release_xyz"]
        self.last_place = {
            "r_mm": round(math.hypot(float(rel[0]), float(rel[1])) * 1000.0, 2),
            "theta_deg": round(math.degrees(math.atan2(float(rel[1]), float(rel[0]))), 2),
            "gripper_yaw_deg": round(math.degrees(self._plan["yaw"]), 2),
            "position_cell": f"box_u{u * 100:+.0f}_v{v * 100:+.0f}cm",
            "release_bf_m": self._plan["release_bf_m"], "release_box_m": self._plan["release_box_m"],
            "release_tcp_z_m": self._plan["release_tcp_z_m"],
            "box_height_m": self.place.box_height_m, "box_center_bf_m": list(self.place.box_center_bf),
            "box_yaw_deg": round(math.degrees(self.place.box_yaw_rad), 2), "place_config_source": self.place.source,
            "noise": False, "recovery": False, "look_pose_error_deg": 0.0,
        }

    def episode_metadata_updates(self) -> dict[str, Any]:
        return dict(self.last_place)

    def _labeled_joint_path(self, target_rad: Sequence[float], gripper: float) -> None:
        """Recorded joint-space move: checked as a whole, then <= max_joint_step_deg per tick, label = command."""
        cur, _ = self.transport.read_joints()
        self._guard(cur, target_rad)
        step = math.radians(self.cfg.max_joint_step_deg)
        n = max(1, math.ceil(max(abs(float(a) - float(b)) for a, b in zip(target_rad, cur)) / step))
        for k in range(1, n + 1):
            q = [float(b) + (float(a) - float(b)) * k / n for a, b in zip(target_rad, cur)]
            self.transport.publish_action_label(q, gripper)
            self.transport.send_joint_target(q, gripper)
            self.transport.sleep_tick(self.dt_s)

    def execute_expert(self, ep: ScheduledEpisode) -> tuple[bool, str]:
        """Recorded place: carry -> above the release point -> lower -> open, hold -> retreat up."""
        params = self._grasp(ep.class_id)
        plan, self._plan = self._plan, None
        if plan is None:
            raise RuntimeError("reset_for_episode() must plan the release point first")
        _, grip = self.transport.read_joints()
        if grip <= params.holding_threshold:
            return False, f"nothing in the gripper: {grip:.3f} <= threshold {params.holding_threshold:.3f}"
        elapsed = 0.0
        t0 = getattr(self.transport, "sim_time_s", None)

        self._labeled_joint_path(plan["transit_q"], params.close_value)
        self._move_to_waypoint(plan["transit_xyz"], plan["yaw"], params.close_value, publish_label=True)
        self._move_to_waypoint(plan["release_xyz"], plan["yaw"], params.close_value, publish_label=True)
        cur, _ = self.transport.read_joints()
        pos, _ = self._fk_pose(cur)
        err = float(np.linalg.norm(pos - plan["release_xyz"]))
        if err > 3 * self.cfg.pos_tol_m:
            return False, f"release point not reached: {err * 1000:.1f} mm off"
        _, grip = self.transport.read_joints()
        if grip <= params.holding_threshold:
            return False, f"object lost before the release: gripper {grip:.3f}"

        for _ in range(max(1, round(self.place.hold_open_s * self.cfg.rate_hz))):
            self.transport.publish_action_label(cur, params.open_value)
            self.transport.send_joint_target(cur, params.open_value)
            self.transport.sleep_tick(self.dt_s)
        _, grip = self.transport.read_joints()
        if grip < params.open_value - 0.05:
            return False, f"gripper did not open: {grip:.3f} < {params.open_value - 0.05:.3f}"
        self._move_to_waypoint(plan["transit_xyz"], plan["yaw"], params.open_value, publish_label=True)
        if t0 is not None:
            elapsed = self.transport.sim_time_s - t0
        self.last_cycle_durations_s.append(round(elapsed, 2))
        return True, "ok"

    def park(self, gripper: float | None = None) -> None:
        """Back to the carry pose (gripper open unless given): the place zone is not the pick zone, no staging."""
        self._move_joint_path(self.carry_pose_rad, self._open_value if gripper is None else gripper)

    @staticmethod
    def reject_saved(report: dict[str, Any]) -> str | None:
        """Move a committed episode the operator rejected into ``<raw_root>/rejected/`` (export ignores it)."""
        try:
            path = Path(json.loads(report.get("message", "{}")).get("path", ""))
        except (TypeError, ValueError):
            return None
        if not path.name.startswith("episode-") or not path.is_dir():
            return None
        dest = path.parent / "rejected" / path.name
        dest.parent.mkdir(exist_ok=True)
        shutil.move(str(path), str(dest))
        return str(dest)
