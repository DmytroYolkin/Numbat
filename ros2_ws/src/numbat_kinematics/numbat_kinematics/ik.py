"""Top-down grasp inverse kinematics of the myCobot 280 M5 in the arm frame (#138).

The scripted expert (#140, DEC-018) asks for joint targets that put the grasp point (TCP) at
``(x, y, z)`` in the arm frame with the gripper pointing straight down and turned to a given yaw.
This module answers in closed form, checks every answer with the FK of ``core`` and rejects
anything outside the joint limits, near a singularity or with the flange too low. It never
returns a clipped or "closest" pose: an unreachable target raises ``Unreachable`` with reasons.

Geometry (standard DH of ``config/robot.yaml``, the UR-type chain of the myCobot 280):
J2, J3, J4 are parallel and horizontal. With the tool vertical, J6 is vertical, the J5 link
(``d5``) is horizontal in the arm plane and the J4 offset (``d4``) is horizontal across it. So:

1. J5 origin = TCP + (tcp_length + d6) up.
2. J1 turns the arm plane until the J5 origin sits ``d4`` beside it: ``R sin(θ1 − ψ) = d4``
   (two answers: reach forward, or reach backward over the base).
3. J4 origin = J5 origin − d5 along the plane, then J2/J3 solve a planar two-link problem
   (two answers: elbow up or down).
4. θ2 + θ3 + θ4 = ±90° keeps the J5 link horizontal; θ5 = ±90° keeps the tool vertical.
5. θ6 turns the flange x axis to the requested yaw.

Gripper yaw: the parallel gripper is symmetric, so yaw and yaw + 180° are the same grasp. The
module keeps one of them: the one whose yaw *relative to the target's bearing* lies in
[−90°, +90°). Relative, not absolute, so J6 stays in one continuous range over the whole zone
(the absolute choice would wrap J6 through ±180° inside the zone). The flange x axis is the
reference; which axis the fingers close along is checked on the robot (#140).

Units: metres and radians. Pure Python + NumPy (SYS-03), no ROS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .core import ArmKinematics, CalibrationMissing, DHRow

HALF_PI = math.pi / 2.0
# Closed form + FK check: anything above this means a bug, not a hard target.
FK_CHECK_TOL_M = 1e-6
FK_CHECK_TOL_RAD = 1e-6

# Defaults when config/robot.yaml has no arm.kinematics.ik block (proposals, #138).
DEFAULT_MIN_FLANGE_HEIGHT_M = 0.12
DEFAULT_SHOULDER_MARGIN_M = 0.02
DEFAULT_ELBOW_MARGIN_DEG = 5.0


class Unreachable(ValueError):
    """No joint solution satisfies the limits for this target. ``reasons`` says why per branch."""

    def __init__(self, message: str, reasons: Sequence[str] = ()):
        self.reasons = tuple(reasons)
        detail = "; ".join(self.reasons)
        super().__init__(f"{message}: {detail}" if detail else message)


def wrap_pi(a: float) -> float:
    """Angle in (−π, π]."""
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


def wrap_half_pi(a: float) -> float:
    """Angle modulo π, in [−π/2, π/2): the symmetric-gripper yaw."""
    return math.fmod(math.fmod(a + HALF_PI, math.pi) + math.pi, math.pi) - HALF_PI


@dataclass(frozen=True)
class IKLimits:
    """Validity limits for an IK answer (joint limits from ``arm.joint_limits_deg``)."""
    joint_min_rad: tuple[float, ...]
    joint_max_rad: tuple[float, ...]
    min_flange_height_m: float = DEFAULT_MIN_FLANGE_HEIGHT_M   # flange above the floor (arm frame)
    shoulder_margin_m: float = DEFAULT_SHOULDER_MARGIN_M       # J5 origin away from the J1 axis plane
    elbow_margin_rad: float = math.radians(DEFAULT_ELBOW_MARGIN_DEG)  # elbow not straight / folded
    # arm.workspace_box_m (VLA-06, base_footprint): ((x, y, z) min, (x, y, z) max); None while TBD.
    # The arm driver rejects a TCP outside it, so the IK refuses such targets first, with the reason.
    workspace_box_m: tuple | None = None

    @classmethod
    def from_robot_config(cls, robot: dict) -> "IKLimits":
        arm = robot["arm"]
        limits = arm["joint_limits_deg"]
        ik = (arm.get("kinematics") or {}).get("ik") or {}
        box = arm.get("workspace_box_m") or {}
        try:
            lo = tuple(float(box["min"][a]) for a in "xyz")
            hi = tuple(float(box["max"][a]) for a in "xyz")
            workspace = (lo, hi)
        except (KeyError, TypeError, ValueError):   # TBD or missing: the driver refuses hardware anyway
            workspace = None
        return cls(tuple(math.radians(j["min"]) for j in limits), tuple(math.radians(j["max"]) for j in limits),
                   float(ik.get("min_flange_height_m", DEFAULT_MIN_FLANGE_HEIGHT_M)),
                   float(ik.get("shoulder_margin_m", DEFAULT_SHOULDER_MARGIN_M)),
                   math.radians(float(ik.get("elbow_margin_deg", DEFAULT_ELBOW_MARGIN_DEG))), workspace)


@dataclass(frozen=True)
class IKSolution:
    joints_rad: tuple[float, ...]
    branch: str                    # e.g. "front/elbow-up/wrist+"
    gripper_yaw_rad: float         # yaw relative to the target bearing, in [−π/2, π/2)
    yaw_rad: float                 # the same grasp as an absolute yaw in the arm frame
    flange_height_m: float         # flange above the floor
    shoulder_clearance_m: float    # |radial distance| of the J5 origin in the arm plane
    elbow_sin: float               # |sin θ3|: 0 = straight or folded elbow
    elbow_height_m: float = field(default=0.0, compare=False)  # J3 axis above the floor (ranking)

    @property
    def joints_deg(self) -> tuple[float, ...]:
        return tuple(math.degrees(q) for q in self.joints_rad)


class TopDownIK:
    """Closed-form top-down grasp IK on an ``ArmKinematics`` chain."""

    def __init__(self, kin: ArmKinematics, limits: IKLimits):
        _check_structure(kin.dh)
        if kin.mount is None:
            raise CalibrationMissing("config/robot.yaml: arm.kinematics.mount is TBD (the arm frame needs mount.z_m, #21)")
        if kin.tcp_length_m is None:
            raise CalibrationMissing("config/robot.yaml: arm.kinematics.tcp_length_m is TBD (measure it in #21)")
        if len(limits.joint_min_rad) != len(kin.dh) or len(limits.joint_max_rad) != len(kin.dh):
            raise ValueError("Joint limits and DH table have different lengths")
        self.kin = kin
        self.limits = limits
        dh = kin.dh
        self._d1, self._a2, self._a3 = dh[0].d_m, dh[1].a_m, dh[2].a_m
        self._d4, self._d5, self._d6 = dh[3].d_m, dh[4].d_m, dh[5].d_m
        self._offsets = tuple(row.theta_offset_rad for row in dh)
        self._floor_z_ab = -kin.mount.z_m          # floor height in arm_base
        self._wrist_up_m = kin.tcp_length_m + self._d6

    @classmethod
    def from_robot_config(cls, robot: dict) -> "TopDownIK":
        return cls(ArmKinematics.from_robot_config(robot), IKLimits.from_robot_config(robot))

    # --- public API -------------------------------------------------------------------------------
    def solve(self, x_m: float, y_m: float, z_m: float, yaw_rad: float,
              seed_rad: Sequence[float] | None = None) -> IKSolution:
        """Best valid solution for a TCP target in the arm frame (floor origin under J1).

        With ``seed_rad`` (e.g. the current joints) the solution closest to it is returned, so the
        expert's small Cartesian steps never jump between branches. Without a seed: reach forward,
        elbow up, then the smallest joint motion from zero.
        """
        valid, rejected = self.candidates(x_m, y_m, z_m, yaw_rad)
        if not valid:
            raise Unreachable(f"No top-down grasp at x={x_m:.4f} y={y_m:.4f} z={z_m:.4f} m "
                              f"yaw={math.degrees(yaw_rad):.1f} deg", rejected)
        if seed_rad is not None:
            seed = [float(v) for v in seed_rad]
            if len(seed) != len(self.kin.dh):
                raise ValueError(f"Seed needs {len(self.kin.dh)} joint angles, got {len(seed)}")
            return min(valid, key=lambda s: sum(wrap_pi(q - q0) ** 2 for q, q0 in zip(s.joints_rad, seed)))
        return min(valid, key=lambda s: (not s.branch.startswith("front"), -s.elbow_height_m,
                                         sum(q * q for q in s.joints_rad)))

    def solve_polar(self, r_m: float, theta_rad: float, z_m: float, yaw_rad: float,
                    seed_rad: Sequence[float] | None = None) -> IKSolution:
        """Same as ``solve`` with (r, θ) around the J1 axis (docs/vla-scripted-collection.md §3)."""
        return self.solve(r_m * math.cos(theta_rad), r_m * math.sin(theta_rad), z_m, yaw_rad, seed_rad)

    def candidates(self, x_m: float, y_m: float, z_m: float, yaw_rad: float) -> tuple[list[IKSolution], list[str]]:
        """All valid solutions, and one reason per rejected branch."""
        for name, v in (("x_m", x_m), ("y_m", y_m), ("z_m", z_m), ("yaw_rad", yaw_rad)):
            if isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError(f"{name} must be a finite number, got {v!r}")
        box = self.limits.workspace_box_m
        if box is not None:
            p = self.kin.mount.matrix() @ np.array([x_m, y_m, z_m + self._floor_z_ab, 1.0])   # → base_footprint
            if not all(lo - 1e-9 <= v <= hi + 1e-9 for v, lo, hi in zip(p[:3], box[0], box[1])):
                return [], [f"TCP ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m in base_footprint is outside "
                            f"arm.workspace_box_m {box[0]}..{box[1]} (VLA-06)"]
        bearing = math.atan2(y_m, x_m)
        gripper_yaw = wrap_half_pi(yaw_rad - bearing)
        yaw_abs = wrap_pi(bearing + gripper_yaw)
        want_x = np.array([math.cos(yaw_abs), math.sin(yaw_abs), 0.0])

        # 1. J5 origin in arm_base
        wx, wy, wz = x_m, y_m, z_m + self._floor_z_ab + self._wrist_up_m
        big_r = math.hypot(wx, wy)
        if big_r < abs(self._d4) + 1e-12:
            return [], [f"target {big_r * 1000:.1f} mm from the J1 axis, inside the {abs(self._d4) * 1000:.1f} mm J4 offset"]
        psi = math.atan2(wy, wx)
        phi = math.asin(self._d4 / big_r)

        valid: list[IKSolution] = []
        rejected: list[str] = []
        for shoulder, theta1 in (("front", psi + phi), ("back", psi + math.pi - phi)):
            radial = wx * math.cos(theta1) + wy * math.sin(theta1)
            for wrist in (1, -1):
                px = radial - wrist * self._d5
                pz = wz - self._d1
                cos3 = (px * px + pz * pz - self._a2 ** 2 - self._a3 ** 2) / (2.0 * self._a2 * self._a3)
                if abs(cos3) > 1.0:
                    rejected.append(f"{shoulder}/wrist{'+' if wrist > 0 else '-'}: out of reach "
                                    f"({math.hypot(px, pz) * 1000:.1f} mm from J2, links reach "
                                    f"{abs(abs(self._a2) - abs(self._a3)) * 1000:.1f}-{(abs(self._a2) + abs(self._a3)) * 1000:.1f} mm)")
                    continue
                pair = []
                for elbow_sign in (1, -1):
                    theta3 = elbow_sign * math.acos(min(1.0, max(-1.0, cos3)))
                    theta2 = math.atan2(pz, px) - math.atan2(self._a3 * math.sin(theta3), self._a2 + self._a3 * math.cos(theta3))
                    pair.append((self._d1 + self._a2 * math.sin(theta2), theta2, theta3))
                pair.sort(key=lambda p: -p[0])  # higher elbow (J3 axis) first = "elbow-up"
                for elbow_name, (elbow_z, theta2, theta3) in zip(("up", "down"), pair):
                    theta4 = wrist * HALF_PI - theta2 - theta3
                    theta5 = wrist * HALF_PI
                    thetas = [theta1, theta2, theta3, theta4, theta5, 0.0]
                    label = f"{shoulder}/elbow-{elbow_name}/wrist{'+' if wrist > 0 else '-'}"
                    # 5. θ6 from the frame-5 axes: x6 = cos θ6 · x5 + sin θ6 · y5
                    t05 = np.eye(4)
                    for row, th in zip(self.kin.dh[:5], thetas[:5]):
                        t05 = t05 @ _dh_theta(row, th)
                    thetas[5] = math.atan2(float(want_x @ t05[:3, 1]), float(want_x @ t05[:3, 0]))
                    joints = tuple(wrap_pi(th - off) for th, off in zip(thetas, self._offsets))
                    sol = IKSolution(joints, label, gripper_yaw, yaw_abs,
                                     flange_height_m=wz - self._d6 - self._floor_z_ab,
                                     shoulder_clearance_m=abs(radial), elbow_sin=abs(math.sin(theta3)),
                                     elbow_height_m=elbow_z - self._floor_z_ab)
                    why = self._reject_reason(sol)
                    if why:
                        rejected.append(f"{label}: {why}")
                        continue
                    self._fk_check(sol, (x_m, y_m, z_m), yaw_abs)
                    valid.append(sol)
        return valid, rejected

    # --- checks -----------------------------------------------------------------------------------
    def _reject_reason(self, s: IKSolution) -> str | None:
        lim = self.limits
        for i, (q, lo, hi) in enumerate(zip(s.joints_rad, lim.joint_min_rad, lim.joint_max_rad)):
            if not lo - 1e-12 <= q <= hi + 1e-12:
                return f"J{i + 1} = {math.degrees(q):.1f} deg outside [{math.degrees(lo):.0f}, {math.degrees(hi):.0f}]"
        if s.flange_height_m < lim.min_flange_height_m:
            return f"flange {s.flange_height_m * 1000:.1f} mm above the floor, minimum {lim.min_flange_height_m * 1000:.0f} mm"
        if s.shoulder_clearance_m < lim.shoulder_margin_m:
            return (f"shoulder singularity: J5 origin {s.shoulder_clearance_m * 1000:.1f} mm from the J1 plane, "
                    f"minimum {lim.shoulder_margin_m * 1000:.0f} mm")
        if s.elbow_sin < math.sin(lim.elbow_margin_rad):
            return (f"elbow singularity: elbow {math.degrees(math.asin(min(1.0, s.elbow_sin))):.1f} deg from straight/folded, "
                    f"minimum {math.degrees(lim.elbow_margin_rad):.0f} deg")
        return None

    def _fk_check(self, s: IKSolution, target: Iterable[float], yaw_abs: float) -> None:
        m = self.kin.tcp_in_arm_frame(s.joints_rad)
        pos_err = float(np.linalg.norm(m[:3, 3] - np.array(list(target), dtype=float)))
        tilt = _tilt(m)
        yaw_err = abs(wrap_pi(math.atan2(m[1, 0], m[0, 0]) - yaw_abs))
        if pos_err > FK_CHECK_TOL_M or tilt > FK_CHECK_TOL_RAD or yaw_err > FK_CHECK_TOL_RAD:
            raise RuntimeError(f"IK/FK mismatch ({s.branch}): {pos_err * 1000:.4f} mm, tilt {math.degrees(tilt):.4f} deg, "
                               f"yaw {math.degrees(yaw_err):.4f} deg; the DH table does not match the closed form")


def errors(kin: ArmKinematics, s: IKSolution, x_m: float, y_m: float, z_m: float) -> tuple[float, float, float]:
    """(position error m, yaw error rad mod π, tool tilt from vertical rad) of FK(IK(target))."""
    m = kin.tcp_in_arm_frame(s.joints_rad)
    pos = float(np.linalg.norm(m[:3, 3] - np.array([x_m, y_m, z_m])))
    yaw = abs(wrap_half_pi(math.atan2(m[1, 0], m[0, 0]) - s.yaw_rad))
    return pos, yaw, _tilt(m)


def _tilt(m: np.ndarray) -> float:
    """Angle (rad) between the tool z axis and straight down (atan2: exact near zero, unlike acos)."""
    return math.atan2(math.hypot(float(m[0, 2]), float(m[1, 2])), -float(m[2, 2]))


def _dh_theta(row: DHRow, theta: float) -> np.ndarray:
    """DH matrix for an absolute DH angle θ (= joint + theta_offset)."""
    return row.matrix(theta - row.theta_offset_rad)


def _check_structure(dh: Sequence[DHRow]) -> None:
    """The closed form needs the UR-type chain of the myCobot 280 (alpha 90/0/0/90/−90/0, d2 = d3 = 0, a = 0 except a2, a3)."""
    if len(dh) != 6:
        raise ValueError(f"Top-down IK needs a 6-joint DH table, got {len(dh)} rows")
    want_alpha = (90.0, 0.0, 0.0, 90.0, -90.0, 0.0)
    for i, (row, a) in enumerate(zip(dh, want_alpha)):
        if abs(math.degrees(row.alpha_rad) - a) > 1e-9:
            raise ValueError(f"DH row {i + 1}: alpha {math.degrees(row.alpha_rad):.3f} deg, the closed form needs {a:.0f}")
    if any(abs(dh[i].a_m) > 1e-12 for i in (0, 3, 4, 5)) or any(abs(dh[i].d_m) > 1e-12 for i in (1, 2)):
        raise ValueError("DH table: the closed form needs a1 = a4 = a5 = a6 = 0 and d2 = d3 = 0")
    if abs(dh[1].a_m) < 1e-9 or abs(dh[2].a_m) < 1e-9:
        raise ValueError("DH table: a2 and a3 must be non-zero")
