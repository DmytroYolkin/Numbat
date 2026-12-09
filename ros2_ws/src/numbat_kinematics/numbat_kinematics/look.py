"""Look pose before a pick (#144; DEC-018, docs/vla-scripted-collection.md §4 step 2, §9).

Gripper straight down, TCP ``arm.look_pose.tcp_height_m`` above the target's estimated floor
point, J1 aimed at the target's bearing, gripper open. The scripted expert (#140) and the
coordinator (#144) both call ``LookPlanner``, so a recorded pick and a deployed pick start from the
same joints for the same target. The expert adds its deliberate aiming error with
``aim_error_rad``; the coordinator uses none.

Pure Python + NumPy (SYS-03), no ROS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .core import CalibrationMissing, Mount, TBD
from .ik import IKSolution, TopDownIK


@dataclass(frozen=True)
class LookPoseConfig:
    tcp_height_m: float      # TCP above the floor
    gripper_yaw_rad: float   # gripper yaw relative to the target bearing (0 = fingers' x axis along the bearing)

    @classmethod
    def from_robot_config(cls, robot: dict) -> "LookPoseConfig":
        look = robot["arm"].get("look_pose")
        if look is None:
            raise ValueError("config/robot.yaml: arm.look_pose is missing (#144)")
        values = {}
        for key in ("tcp_height_m", "gripper_yaw_deg"):
            v = look[key]
            if isinstance(v, str) and v == TBD:
                raise CalibrationMissing(f"config/robot.yaml: arm.look_pose.{key} is TBD")
            values[key] = float(v)
        return cls(values["tcp_height_m"], math.radians(values["gripper_yaw_deg"]))


def map_to_arm_frame(mount: Mount, robot_pose_map: Sequence[float], point_map: Sequence[float]) -> tuple[float, float]:
    """A floor point in ``map`` → (x, y) in the arm frame, given the robot pose (x, y, yaw) in ``map``.

    ``map → base_footprint`` is the robot pose; ``base_footprint → arm_base`` is the measured mount
    (#134); the arm frame has the ``arm_base`` axes (its origin only moves down to the floor).
    """
    rx, ry, ryaw = (float(v) for v in robot_pose_map)
    dx, dy = float(point_map[0]) - rx, float(point_map[1]) - ry
    c, s = math.cos(ryaw), math.sin(ryaw)
    bx, by = c * dx + s * dy, -s * dx + c * dy                    # in base_footprint
    mx, my = bx - mount.x_m, by - mount.y_m
    cm, sm = math.cos(mount.yaw_rad), math.sin(mount.yaw_rad)
    return cm * mx + sm * my, -sm * mx + cm * my                  # in arm_base / arm frame


class LookPlanner:
    """Look-pose joints from ``config/robot.yaml`` (IK limits, mount, look height)."""

    def __init__(self, ik: TopDownIK, config: LookPoseConfig):
        self.ik = ik
        self.config = config

    @classmethod
    def from_robot_config(cls, robot: dict) -> "LookPlanner":
        return cls(TopDownIK.from_robot_config(robot), LookPoseConfig.from_robot_config(robot))

    def for_arm_point(self, x_m: float, y_m: float, aim_error_rad: float = 0.0,
                      seed_rad: Sequence[float] | None = None) -> IKSolution:
        """Look pose above (x, y) in the arm frame. Raises ``Unreachable`` (with reasons) if there is none."""
        r = math.hypot(x_m, y_m)
        theta = math.atan2(y_m, x_m) + aim_error_rad
        return self.ik.solve_polar(r, theta, self.config.tcp_height_m, theta + self.config.gripper_yaw_rad, seed_rad)

    def for_map_point(self, robot_pose_map: Sequence[float], point_map: Sequence[float],
                      aim_error_rad: float = 0.0, seed_rad: Sequence[float] | None = None) -> IKSolution:
        x, y = map_to_arm_frame(self.ik.kin.mount, robot_pose_map, point_map)
        return self.for_arm_point(x, y, aim_error_rad, seed_rad)
