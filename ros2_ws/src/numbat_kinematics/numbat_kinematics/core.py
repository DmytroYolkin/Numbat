"""Forward kinematics of the myCobot 280 M5 on the LIMO (#134).

Frames (DEC-004, docs/vla-scripted-collection.md §3):
- ``arm_base``: the DH base frame, on the J1 axis at the arm's mounting face. This is the frame
  of the firmware's ``get_coords()`` (to be confirmed by gate G1).
- ``base_footprint``: floor point under the robot, x forward, y left, z up.
- arm frame of the scripted expert: ``arm_base`` axes, origin moved down to the floor (z = 0 at
  the floor), so r and theta are measured around the J1 axis.

Units: joints in radians, lengths in metres unless a name says ``_mm``. Pure Python + NumPy, no ROS
and no ML libraries (SYS-03), so the arm driver, the expert and offline tools can import it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

TBD = "TBD"


class CalibrationMissing(ValueError):
    """A value needed for this transform is still "TBD" in config/robot.yaml."""


@dataclass(frozen=True)
class DHRow:
    d_m: float
    a_m: float
    alpha_rad: float
    theta_offset_rad: float

    def matrix(self, q: float) -> np.ndarray:
        t = q + self.theta_offset_rad
        ct, st = math.cos(t), math.sin(t)
        ca, sa = math.cos(self.alpha_rad), math.sin(self.alpha_rad)
        return np.array([[ct, -st * ca, st * sa, self.a_m * ct],
                         [st, ct * ca, -ct * sa, self.a_m * st],
                         [0.0, sa, ca, self.d_m],
                         [0.0, 0.0, 0.0, 1.0]])


@dataclass(frozen=True)
class Mount:
    """``base_footprint -> arm_base``: translation (m) and yaw about z (rad)."""
    x_m: float
    y_m: float
    z_m: float
    yaw_rad: float

    def matrix(self) -> np.ndarray:
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        return np.array([[c, -s, 0.0, self.x_m], [s, c, 0.0, self.y_m], [0.0, 0.0, 1.0, self.z_m], [0.0, 0.0, 0.0, 1.0]])


def _number(value, where: str) -> float:
    if isinstance(value, str) and value == TBD:
        raise CalibrationMissing(f"config/robot.yaml: {where} is TBD (measure it in #21 before using this transform)")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"config/robot.yaml: {where} must be a finite number, got {value!r}")
    return float(value)


class ArmKinematics:
    """FK chain ``base_footprint -> arm_base -> flange -> tcp`` built from ``config/robot.yaml``."""

    def __init__(self, dh: Sequence[DHRow], mount: Mount | None, tcp_length_m: float | None):
        if not dh:
            raise ValueError("At least one DH row is required")
        self.dh = tuple(dh)
        self.mount = mount
        self.tcp_length_m = tcp_length_m

    @classmethod
    def from_robot_config(cls, robot: dict) -> "ArmKinematics":
        """Read ``arm.kinematics``. Mount and TCP may stay TBD; methods that need them raise."""
        kin = robot["arm"].get("kinematics")
        if kin is None:
            raise ValueError("config/robot.yaml: arm.kinematics is missing")
        rows = []
        for i, row in enumerate(kin["dh"]):
            rows.append(DHRow(_number(row["d_mm"], f"arm.kinematics.dh[{i}].d_mm") / 1000.0,
                              _number(row["a_mm"], f"arm.kinematics.dh[{i}].a_mm") / 1000.0,
                              math.radians(_number(row["alpha_deg"], f"arm.kinematics.dh[{i}].alpha_deg")),
                              math.radians(_number(row["theta_offset_deg"], f"arm.kinematics.dh[{i}].theta_offset_deg"))))
        m = kin["mount"]
        try:
            mount = Mount(_number(m["x_m"], "arm.kinematics.mount.x_m"), _number(m["y_m"], "arm.kinematics.mount.y_m"),
                          _number(m["z_m"], "arm.kinematics.mount.z_m"),
                          math.radians(_number(m["yaw_deg"], "arm.kinematics.mount.yaw_deg")))
        except CalibrationMissing:
            mount = None
        try:
            tcp = _number(kin["tcp_length_m"], "arm.kinematics.tcp_length_m")
        except CalibrationMissing:
            tcp = None
        return cls(rows, mount, tcp)

    # --- chains -------------------------------------------------------------------------------
    def _check(self, joints_rad: Sequence[float]) -> list[float]:
        q = [float(v) for v in joints_rad]
        if len(q) != len(self.dh):
            raise ValueError(f"Expected {len(self.dh)} joint angles, got {len(q)}")
        if not all(math.isfinite(v) for v in q):
            raise ValueError("Joint angles must be finite")
        return q

    def flange_in_arm_base(self, joints_rad: Sequence[float]) -> np.ndarray:
        """4x4 pose of the J6 flange in ``arm_base`` (m). Comparable with ``get_coords()`` (mm)."""
        m = np.eye(4)
        for row, q in zip(self.dh, self._check(joints_rad)):
            m = m @ row.matrix(q)
        return m

    def tcp_in_arm_base(self, joints_rad: Sequence[float]) -> np.ndarray:
        if self.tcp_length_m is None:
            raise CalibrationMissing("config/robot.yaml: arm.kinematics.tcp_length_m is TBD (measure it in #21)")
        tool = np.eye(4)
        tool[2, 3] = self.tcp_length_m
        return self.flange_in_arm_base(joints_rad) @ tool

    def arm_base_in_base_footprint(self) -> np.ndarray:
        if self.mount is None:
            raise CalibrationMissing("config/robot.yaml: arm.kinematics.mount is TBD (measure it in #21)")
        return self.mount.matrix()

    def tcp_in_base_footprint(self, joints_rad: Sequence[float]) -> np.ndarray:
        return self.arm_base_in_base_footprint() @ self.tcp_in_arm_base(joints_rad)

    def tcp_in_arm_frame(self, joints_rad: Sequence[float]) -> np.ndarray:
        """TCP in the scripted expert's arm frame: ``arm_base`` axes, origin on the floor under J1."""
        if self.mount is None:
            raise CalibrationMissing("config/robot.yaml: arm.kinematics.mount.z_m is TBD (measure it in #21)")
        m = self.tcp_in_arm_base(joints_rad).copy()
        m[2, 3] += self.mount.z_m
        return m

    # --- helpers ------------------------------------------------------------------------------
    def flange_coords_mm(self, joints_rad: Sequence[float]) -> tuple[float, float, float]:
        """Flange position in ``arm_base`` in mm, the position part of ``get_coords()``."""
        p = self.flange_in_arm_base(joints_rad)[:3, 3] * 1000.0
        return float(p[0]), float(p[1]), float(p[2])


def polar(x_m: float, y_m: float) -> tuple[float, float]:
    """(r, theta) around the J1 axis in the arm frame: r in m, theta in rad (0 = arm-frame x, left positive)."""
    return math.hypot(x_m, y_m), math.atan2(y_m, x_m)


def yaw_of(matrix: np.ndarray) -> float:
    """Yaw (rad) of a frame's x axis projected on the floor plane."""
    return math.atan2(matrix[1, 0], matrix[0, 0])
