"""Validate numbat_nav parameter files against config/robot.yaml and config/arena.yaml (#25)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from numbat_nav.params import (
    EXPECTED_PLUGINS,
    VALID_CONTROLLERS,
    controller_params_path,
    default_base_params_path,
    default_map_path,
    load_yaml,
    merge_controller_params,
)

def _find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "config" / "robot.yaml").is_file():
            return parent
    raise FileNotFoundError("Could not locate repo root containing config/robot.yaml")


REPO_ROOT = _find_repo_root()


def _robot_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "config" / "robot.yaml").read_text(encoding="utf-8"))


def _arena_cfg() -> dict:
    return yaml.safe_load((REPO_ROOT / "config" / "arena.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("controller", VALID_CONTROLLERS)
def test_controller_speed_cap_and_plugin(controller: str):
    robot = _robot_cfg()
    max_v = float(robot["base"]["max_linear_speed_mps"])
    lab_max_w = float(robot["base"]["lab_safety_layer"]["max_angular_speed_radps"])
    ctrl_hz = float(robot["timing"]["control_loop_hz"])

    merged = merge_controller_params(controller)
    cs = merged["controller_server"]["ros__parameters"]
    fp = cs["FollowPath"]
    assert fp["plugin"] == EXPECTED_PLUGINS[controller]
    assert float(cs["controller_frequency"]) == pytest.approx(ctrl_hz)

    if controller == "rpp":
        assert float(fp["desired_linear_vel"]) <= max_v
        assert float(fp["rotate_to_heading_angular_vel"]) <= lab_max_w
    elif controller == "dwb":
        assert float(fp["max_vel_x"]) <= max_v
        assert float(fp["max_speed_xy"]) <= max_v
        assert float(fp["max_vel_theta"]) <= lab_max_w
    elif controller == "mppi":
        assert float(fp["vx_max"]) <= max_v
        assert abs(float(fp["vx_min"])) <= max_v
        assert float(fp["wz_max"]) <= lab_max_w


def test_velocity_smoother_and_collision_monitor_safety():
    robot = _robot_cfg()
    max_v = float(robot["base"]["max_linear_speed_mps"])
    lab_max_w = float(robot["base"]["lab_safety_layer"]["max_angular_speed_radps"])
    lab_timeout = float(robot["base"]["lab_safety_layer"]["cmd_vel_timeout_s"])
    half_len = float(robot["platform"]["footprint_mm"]["length"]) / 2000.0

    base = load_yaml(default_base_params_path())
    vs = base["velocity_smoother"]["ros__parameters"]
    assert float(vs["smoothing_frequency"]) >= 20.0
    assert (1.0 / float(vs["smoothing_frequency"])) < lab_timeout
    assert float(vs["max_velocity"][0]) <= max_v
    assert abs(float(vs["min_velocity"][0])) <= max_v
    assert float(vs["max_velocity"][2]) <= lab_max_w

    cm = base["collision_monitor"]["ros__parameters"]
    assert cm["cmd_vel_in_topic"] == "cmd_vel_smoothed"
    assert cm["cmd_vel_out_topic"] == "cmd_vel"
    stop_pts = ast.literal_eval(cm["PolygonStop"]["points"])
    max_x = max(pt[0] for pt in stop_pts)
    # Lab-tuned docking clearance: >= 3.5 cm ahead of front bumper so 5-8 cm box docking does not trip stop
    assert max_x - half_len >= 0.035
    slow_pts = ast.literal_eval(cm["PolygonSlowdown"]["points"])
    assert max(pt[0] for pt in slow_pts) - half_len >= 0.15
    assert "scan" in set(cm["observation_sources"])
    assert cm["depth_points"]["topic"] == "/camera/depth/points"
    assert float(cm["transform_tolerance"]) >= 0.5


def test_planner_amcl_and_costmaps():
    robot = _robot_cfg()
    half_width = float(robot["platform"]["footprint_mm"]["width"]) / 2000.0
    depth_min = float(robot["sensors"]["depth"]["min_range_m"])
    depth_max = float(robot["sensors"]["depth"]["max_range_m"])
    min_obs_h = float(robot["sensors"]["min_obstacle_height_mm"]) / 1000.0

    base = load_yaml(default_base_params_path())
    planner = base["planner_server"]["ros__parameters"]["GridBased"]
    assert planner["plugin"] == "nav2_navfn_planner::NavfnPlanner"
    assert planner["use_astar"] is True

    amcl = base["amcl"]["ros__parameters"]
    assert amcl["robot_model_type"] == "nav2_amcl::DifferentialMotionModel"
    assert amcl["base_frame_id"] == "base_footprint"
    assert amcl["scan_topic"] == "/scan"

    for cmap_key, depth_layer_key in (
        ("local_costmap", "depth_voxel_layer"),
        ("global_costmap", "depth_obstacle_layer"),
    ):
        cmap = base[cmap_key][cmap_key]["ros__parameters"]
        padding = float(cmap["footprint_padding"])
        infl = float(cmap["inflation_layer"]["inflation_radius"])
        # At least 10 cm wall clearance beyond padded footprint
        assert infl >= half_width + padding + 0.10

        dp = cmap[depth_layer_key]["depth_points"]
        assert dp["topic"] == "/camera/depth/points"
        assert float(dp["obstacle_min_range"]) == pytest.approx(depth_min)
        assert float(dp["obstacle_max_range"]) == pytest.approx(depth_max)
        assert float(dp["min_obstacle_height"]) <= min_obs_h


def test_arena_test_map_matches_dimensions():
    arena = _arena_cfg()
    map_yaml = load_yaml(default_map_path())
    pgm_path = default_map_path().parent / map_yaml["image"]
    assert pgm_path.is_file()
    lines = [ln for ln in pgm_path.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    assert lines[0] == "P2"
    w, h = (int(v) for v in lines[1].split())
    res = float(map_yaml["resolution"])
    assert w * res == pytest.approx(float(arena["size_m"]["x"]))
    assert h * res == pytest.approx(float(arena["size_m"]["y"]))


def test_invalid_controller_rejected():
    with pytest.raises(ValueError, match="Unsupported controller"):
        controller_params_path("invalid_ctrl")
