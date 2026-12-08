"""Pure-Python AprilTag pose recovery and differential-drive docking controller (#30, NAV-12)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numbat_config import ConfigError, is_tbd, load_config


def wrap_pi(angle_rad: float) -> float:
    """Wrap angle to (-pi, pi]."""
    a = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if a <= -math.pi else a


@dataclass(frozen=True)
class StationSpec:
    """Configured docking station from config/arena.yaml."""

    name: str
    frame: str
    tag_id: int
    docking_pose_x_m: float
    docking_pose_y_m: float
    docking_pose_yaw_deg: float


@dataclass(frozen=True)
class StationAlignConfig:
    """Validated parameters for station_align from config/ (DEC-010)."""

    tag_family: str
    tag_size_m: float
    max_linear_speed_mps: float
    max_angular_speed_radps: float
    cmd_vel_timeout_s: float
    position_tolerance_m: float
    yaw_tolerance_deg: float
    stations: dict[str, StationSpec]


def load_station_align_config(
    config_dir: Path | str | None = None,
    *,
    require_stations: bool = True,
) -> StationAlignConfig:
    """Load station_align settings from config/arena.yaml and config/robot.yaml."""
    cfg = load_config(config_dir)
    arena = cfg.arena
    robot = cfg.robot

    apriltag = arena["apriltag"]
    if require_stations and (is_tbd(apriltag["family"]) or is_tbd(apriltag["size_m"])):
        raise ConfigError(["arena.yaml: apriltag.family and apriltag.size_m must not be TBD"])

    tag_family = "" if is_tbd(apriltag["family"]) else str(apriltag["family"])
    tag_size_m = 0.0 if is_tbd(apriltag["size_m"]) else float(apriltag["size_m"])

    max_v = float(robot["base"]["max_linear_speed_mps"])
    max_w_cfg = robot["base"]["max_angular_speed_radps"]
    # Conservative default if robot.yaml max_angular_speed_radps is still TBD; never exceed lab layer 1.5
    max_w = 0.8 if is_tbd(max_w_cfg) else min(float(max_w_cfg), float(robot["base"]["lab_safety_layer"]["max_angular_speed_radps"]))
    cmd_timeout = float(robot["base"]["lab_safety_layer"]["cmd_vel_timeout_s"])

    dock_tol = robot["navigation"]["docking_tolerance"]
    pos_tol = float(dock_tol["position_m"])
    yaw_tol = float(dock_tol["yaw_deg"])

    stations: dict[str, StationSpec] = {}
    for st in arena["stations"]:
        name = str(st["name"])
        dp = st["docking_pose"]
        if any(is_tbd(v) for v in (st["tag_id"], dp["x_m"], dp["y_m"], dp["yaw_deg"])):
            if require_stations:
                raise ConfigError([f"arena.yaml: station {name!r} has TBD tag_id or docking_pose"])
            continue
        stations[name] = StationSpec(
            name=name,
            frame=str(st["frame"]),
            tag_id=int(st["tag_id"]),
            docking_pose_x_m=float(dp["x_m"]),
            docking_pose_y_m=float(dp["y_m"]),
            docking_pose_yaw_deg=float(dp["yaw_deg"]),
        )

    return StationAlignConfig(
        tag_family=tag_family,
        tag_size_m=tag_size_m,
        max_linear_speed_mps=max_v,
        max_angular_speed_radps=max_w,
        cmd_vel_timeout_s=cmd_timeout,
        position_tolerance_m=pos_tol,
        yaw_tolerance_deg=yaw_tol,
        stations=stations,
    )


def estimate_tag_pose_from_corners(
    corners_px: Sequence[Sequence[float]],
    camera_k: Sequence[float] | np.ndarray,
    tag_size_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover (R_cam_tag, t_cam_tag) in camera optical frame from 4 tag corners and intrinsics.

    corners_px: 4 (u, v) pixel coordinates ordered around the tag perimeter:
      (-s/2, -s/2), (+s/2, -s/2), (+s/2, +s/2), (-s/2, +s/2)
    camera_k: 3x3 or length-9 row-major camera intrinsics matrix K.
    Returns (R, t) where p_cam = R @ p_tag + t, t[2] > 0, det(R) = +1.
    """
    if len(corners_px) != 4:
        raise ValueError(f"Expected 4 tag corners, got {len(corners_px)}")
    if tag_size_m <= 0:
        raise ValueError(f"tag_size_m must be positive, got {tag_size_m}")

    k = np.asarray(camera_k, dtype=np.float64).reshape(3, 3)
    k_inv = np.linalg.inv(k)

    half = tag_size_m / 2.0
    obj_xy = np.array(
        [[-half, -half], [half, -half], [half, half], [-half, half]],
        dtype=np.float64,
    )
    img_pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    ones = np.ones((4, 1), dtype=np.float64)
    norm_pts = (k_inv @ np.hstack([img_pts, ones]).T).T  # (4, 3), z=1

    # Solve DLT: norm_pts[i] ~ H @ [X_i, Y_i, 1]^T
    rows = []
    for (X, Y), (xn, yn, _) in zip(obj_xy, norm_pts):
        rows.append([-X, -Y, -1.0, 0.0, 0.0, 0.0, xn * X, xn * Y, xn])
        rows.append([0.0, 0.0, 0.0, -X, -Y, -1.0, yn * X, yn * Y, yn])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=np.float64))
    h = vt[-1].reshape(3, 3)

    h1 = h[:, 0]
    h2 = h[:, 1]
    h3 = h[:, 2]
    scale = (np.linalg.norm(h1) + np.linalg.norm(h2)) / 2.0
    if scale < 1e-12:
        raise ValueError("Degenerate homography from tag corners")

    if h3[2] < 0:
        scale = -scale
    r1 = h1 / scale
    r2 = h2 / scale
    t = h3 / scale
    r3 = np.cross(r1, r2)

    r_raw = np.column_stack([r1, r2, r3])
    u, _, vt_r = np.linalg.svd(r_raw)
    d = np.sign(np.linalg.det(u @ vt_r)) or 1.0
    r = u @ np.diag([1.0, 1.0, d]) @ vt_r
    return r, t


def optical_to_dock_error(
    t_opt: Sequence[float] | np.ndarray,
    r_opt: np.ndarray,
    *,
    target_dist_m: float = 0.40,
    cam_in_base_xy: tuple[float, float] = (0.15, 0.0),
) -> tuple[float, float, float]:
    """Convert camera-optical tag pose (R, t) into docking target error (dx, dy, dyaw_rad) in base_footprint.

    At the docking pose, the robot is `target_dist_m` in front of the tag along the tag's outward
    normal and faces directly into the tag, so (dx, dy, dyaw_rad) == (0, 0, 0).
    """
    t = np.asarray(t_opt, dtype=np.float64).reshape(3)
    # Optical -> base_footprint: +x_base = +z_opt, +y_base = -x_opt
    x_tag = cam_in_base_xy[0] + float(t[2])
    y_tag = cam_in_base_xy[1] - float(t[0])

    # Tag Z axis in optical frame; ensure it points outward from tag toward robot (nx <= 0 when facing camera)
    n_opt = np.asarray(r_opt, dtype=np.float64).reshape(3, 3)[:, 2]
    nx_base = float(n_opt[2])
    ny_base = -float(n_opt[0])
    # Vector from tag to camera is roughly (-t[2], +t[0]); outward normal must align with it
    if nx_base * (-float(t[2])) + ny_base * float(t[0]) < 0.0:
        nx_base = -nx_base
        ny_base = -ny_base

    norm = math.hypot(nx_base, ny_base)
    if norm < 1e-9:
        nx_base, ny_base = -1.0, 0.0
    else:
        nx_base /= norm
        ny_base /= norm

    dx = x_tag + target_dist_m * nx_base
    dy = y_tag + target_dist_m * ny_base
    dyaw = math.atan2(-ny_base, -nx_base)
    return dx, dy, wrap_pi(dyaw)


@dataclass
class DockingStep:
    """Output of one DockingController control tick."""

    linear_x_mps: float
    angular_z_radps: float
    position_error_m: float
    yaw_error_deg: float
    converged: bool


class DockingController:
    """Differential-drive docking controller for NAV-12 (<= 0.02 m, <= 3 deg, |v| <= 0.3 m/s)."""

    def __init__(
        self,
        *,
        max_linear_speed_mps: float = 0.3,
        max_angular_speed_radps: float = 0.8,
        position_tolerance_m: float = 0.02,
        yaw_tolerance_deg: float = 3.0,
        settle_ticks: int = 3,
    ) -> None:
        self.max_v = min(float(max_linear_speed_mps), 0.3)
        self.max_w = float(max_angular_speed_radps)
        self.pos_tol = float(position_tolerance_m)
        self.yaw_tol_deg = float(yaw_tolerance_deg)
        self.settle_ticks = max(1, int(settle_ticks))
        self._settled_count = 0
        self._backing_up = False

    def reset(self) -> None:
        self._settled_count = 0
        self._backing_up = False

    def step(self, dx: float, dy: float, dyaw_rad: float) -> DockingStep:
        """Compute bounded (v_x, omega_z) from target docking pose (dx, dy, dyaw_rad) in base_footprint."""
        pos_err = math.hypot(dx, dy)
        yaw_err = wrap_pi(dyaw_rad)
        yaw_err_deg = math.degrees(yaw_err)

        in_tol = pos_err <= self.pos_tol and abs(yaw_err_deg) <= self.yaw_tol_deg
        if in_tol:
            self._settled_count += 1
            if self._settled_count >= self.settle_ticks:
                return DockingStep(0.0, 0.0, pos_err, yaw_err_deg, True)
            return DockingStep(0.0, 0.0, pos_err, yaw_err_deg, False)

        self._settled_count = 0

        if pos_err <= self.pos_tol:
            # Position satisfied: rotate cleanly in place to align yaw
            v_x = 0.0
            omega_z = max(-self.max_w, min(self.max_w, 2.0 * yaw_err))
            if abs(omega_z) < 0.08:
                omega_z = math.copysign(0.08, yaw_err)
        else:
            alpha = math.atan2(dy, dx)
            if dx < -0.01 or abs(alpha) > 0.40:
                # Target is behind or at steep angle at close range: back up while facing tag
                v_x = -0.14
                omega_z = max(-0.4, min(0.4, 1.5 * yaw_err))
            else:
                beta = wrap_pi(yaw_err - alpha)
                v_x = max(0.04, min(self.max_v, 0.65 * pos_err)) * max(0.2, math.cos(alpha))
                omega_z = max(-self.max_w, min(self.max_w, 2.0 * alpha - 0.7 * beta))

        # Final hard safety clamp
        v_x = max(-self.max_v, min(self.max_v, v_x))
        omega_z = max(-self.max_w, min(self.max_w, omega_z))
        return DockingStep(v_x, omega_z, pos_err, yaw_err_deg, False)
