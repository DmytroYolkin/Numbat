"""Unit tests for numbat_station_align.core (#30, NAV-12)."""
from __future__ import annotations

import math
from pathlib import Path
import shutil

from numbat_config import ConfigError
from numbat_station_align.core import (
    DockingController,
    estimate_tag_pose_from_corners,
    load_station_align_config,
    optical_to_dock_error,
    wrap_pi,
)
import numpy as np
import pytest
import yaml


REPO_CONFIG = Path(__file__).resolve().parents[4] / "config"
CAMERA_K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_configured_dir(tmp_path: Path) -> Path:
    cfg = tmp_path / "config"
    shutil.copytree(REPO_CONFIG, cfg)
    arena = yaml.safe_load((cfg / "arena.yaml").read_text())
    arena["apriltag"] = {"family": "tag36h11", "size_m": 0.08, "mount_height_m": 0.15}
    poses = {
        "home": (0, 0.6, 0.5, 180.0),
        "box_1": (1, 3.4, 0.5, 0.0),
        "box_2": (2, 3.4, 1.0, 0.0),
        "box_3": (3, 3.4, 1.5, 0.0),
        "box_4": (4, 3.4, 2.0, 0.0),
    }
    for st in arena["stations"]:
        tid, x, y, yaw = poses[st["name"]]
        st["tag_id"] = tid
        st["docking_pose"] = {"x_m": x, "y_m": y, "yaw_deg": yaw}
    (cfg / "arena.yaml").write_text(yaml.safe_dump(arena, sort_keys=False))
    return cfg


def project_tag_corners(
    x_r: float,
    y_r: float,
    theta_r: float,
    *,
    tag_size_m: float = 0.08,
    cam_in_base_xy: tuple[float, float] = (0.15, 0.0),
) -> list[tuple[float, float]]:
    """Project 4 corners of a tag at world (0, 0) facing -x_world into camera pixels."""
    c, s = math.cos(theta_r), math.sin(theta_r)
    cam_pos = np.array([
        x_r + cam_in_base_xy[0] * c - cam_in_base_xy[1] * s,
        y_r + cam_in_base_xy[0] * s + cam_in_base_xy[1] * c,
        0.15,
    ])
    x_opt = np.array([s, -c, 0.0])
    y_opt = np.array([0.0, 0.0, -1.0])
    z_opt = np.array([c, s, 0.0])
    r_opt_w = np.column_stack([x_opt, y_opt, z_opt]).T

    r_w_tag = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    tag_pos = np.array([0.0, 0.0, 0.15])

    half = tag_size_m / 2.0
    local_corners = [(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)]
    uvs = []
    for p in local_corners:
        p_w = tag_pos + r_w_tag @ np.array(p)
        p_opt = r_opt_w @ (p_w - cam_pos)
        assert p_opt[2] > 0.05, f"tag behind camera: {p_opt}"
        px = CAMERA_K @ p_opt
        uvs.append((float(px[0] / px[2]), float(px[1] / px[2])))
    return uvs


def test_tbd_config_rejected():
    with pytest.raises(ConfigError):
        load_station_align_config(REPO_CONFIG, require_stations=True)


def test_configured_load(tmp_path: Path):
    cfg_dir = make_configured_dir(tmp_path)
    cfg = load_station_align_config(cfg_dir, require_stations=True)
    assert cfg.tag_family == "tag36h11"
    assert cfg.tag_size_m == pytest.approx(0.08)
    assert cfg.max_linear_speed_mps == pytest.approx(0.3)
    assert cfg.position_tolerance_m == pytest.approx(0.02)
    assert cfg.yaw_tolerance_deg == pytest.approx(3.0)
    assert cfg.stations["box_1"].tag_id == 1


@pytest.mark.parametrize(
    "x_r,y_r,yaw_deg",
    [
        (-0.40, 0.0, 0.0),
        (-0.65, 0.12, -10.0),
        (-0.55, -0.09, 12.0),
        (-0.80, 0.18, -15.0),
    ],
)
def test_homography_recovers_dock_error(x_r: float, y_r: float, yaw_deg: float):
    target_dist = 0.40
    corners = project_tag_corners(x_r, y_r, math.radians(yaw_deg), tag_size_m=0.08)
    r_opt, t_opt = estimate_tag_pose_from_corners(corners, CAMERA_K, 0.08)
    dx, dy, dyaw = optical_to_dock_error(t_opt, r_opt, target_dist_m=target_dist, cam_in_base_xy=(0.15, 0.0))

    # Expected docking target (-target_dist, 0, 0) transformed into base_footprint (x_r, y_r, theta_r)
    th = math.radians(yaw_deg)
    tx_w, ty_w = -target_dist - x_r, -y_r
    exp_dx = math.cos(th) * tx_w + math.sin(th) * ty_w
    exp_dy = -math.sin(th) * tx_w + math.cos(th) * ty_w
    exp_dyaw = wrap_pi(-th)

    assert dx == pytest.approx(exp_dx, abs=1e-3)
    assert dy == pytest.approx(exp_dy, abs=1e-3)
    assert math.degrees(wrap_pi(dyaw - exp_dyaw)) == pytest.approx(0.0, abs=0.25)


@pytest.mark.parametrize(
    "x0,y0,yaw0_deg",
    [
        (-0.75, 0.0, 0.0),
        (-0.70, 0.14, -12.0),
        (-0.65, -0.15, 14.0),
        (-0.90, 0.20, -18.0),
        (-0.52, 0.08, 8.0),
        (-0.34, 0.06, -6.0),
        (-0.42, -0.07, 10.0),
        (-0.40, 0.0, 12.0),
    ],
)
def test_closed_loop_convergence_synthetic_corners(x0: float, y0: float, yaw0_deg: float):
    target_dist = 0.40
    ctrl = DockingController(
        max_linear_speed_mps=0.3,
        max_angular_speed_radps=0.8,
        position_tolerance_m=0.02,
        yaw_tolerance_deg=3.0,
        settle_ticks=3,
    )
    x, y, th = x0, y0, math.radians(yaw0_deg)
    dt = 0.05
    converged = False

    for _ in range(400):
        corners = project_tag_corners(x, y, th, tag_size_m=0.08)
        r_opt, t_opt = estimate_tag_pose_from_corners(corners, CAMERA_K, 0.08)
        dx, dy, dyaw = optical_to_dock_error(t_opt, r_opt, target_dist_m=target_dist)
        step = ctrl.step(dx, dy, dyaw)
        assert abs(step.linear_x_mps) <= 0.3 + 1e-9
        if step.converged:
            converged = True
            break
        x += step.linear_x_mps * math.cos(th) * dt
        y += step.linear_x_mps * math.sin(th) * dt
        th = wrap_pi(th + step.angular_z_radps * dt)

    assert converged, f"Did not converge from ({x0}, {y0}, {yaw0_deg}°); final ({x:.3f}, {y:.3f}, {math.degrees(th):.1f}°)"
    assert math.hypot(x - (-target_dist), y) <= 0.02
    assert abs(math.degrees(th)) <= 3.0
