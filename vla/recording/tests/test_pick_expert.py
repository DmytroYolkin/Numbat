"""Robot-free unit and mock integration tests for #140 scripted pick expert."""
from __future__ import annotations

import dataclasses
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT / "vla" / "recording", _REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numbat_config import ConfigError, load_config  # noqa: E402
from numbat_kinematics.core import ArmKinematics  # noqa: E402
from numbat_kinematics.feasibility import check_trajectory_collision_free, class_grasp_heights_m  # noqa: E402
from numbat_kinematics.ik import TopDownIK  # noqa: E402
from numbat_kinematics.look import LookPlanner  # noqa: E402
from pick_expert import (  # noqa: E402
    MOCK_GRASP_OVERRIDES,
    CollisionRisk,
    MockArmTransport,
    PickControllerConfig,
    ScriptedPickExpert,
    arm_to_base_footprint_xy,
    base_footprint_to_arm_xy,
    evaluate_g2_results,
    grasp_params_from_config,
    point_in_polygon,
    require_pick_zone_polygon,
    schedule_zone_from_polygon,
    select_polygon_regions,
)
from session_runner import ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule  # noqa: E402

CONFIG_DIR = _REPO_ROOT / "config"


class _AutoPrompter:
    def on_start_session(self, *_a): pass
    def on_specimen_swap(self, *_a): pass
    def on_base_offset(self, *_a): pass
    def on_prepare_episode(self, *_a): return True
    def on_failure(self, *_a): return "skip"


def _polygon():
    return require_pick_zone_polygon(load_config(CONFIG_DIR).robot)


def _make_expert(*, simulate_empty_grasp: bool = False, simulate_low_lift: bool = False, start: str = "look"):
    cfg = load_config(CONFIG_DIR)
    kin = ArmKinematics.from_robot_config(cfg.robot)
    ik = TopDownIK.from_robot_config(cfg.robot)
    look_planner = LookPlanner.from_robot_config(cfg.robot)
    if start == "carry":
        start_joints = [math.radians(d) for d in cfg.robot["arm"]["carry_pose_deg"]]
    else:
        ax, ay = base_footprint_to_arm_xy(*select_polygon_regions(_polygon(), n_regions=9)[0], kin.mount)
        start_joints = look_planner.for_arm_point(ax, ay).joints_rad
    transport = MockArmTransport(
        start_joints,
        initial_gripper=0.9,
        simulate_empty_grasp=simulate_empty_grasp,
        simulate_low_lift=simulate_low_lift,
    )
    expert = ScriptedPickExpert(
        kin, ik, transport, config_dir=CONFIG_DIR, look_planner=look_planner, grasp_overrides=MOCK_GRASP_OVERRIDES
    )
    return cfg, kin, ik, transport, expert


def _episode(kin: ArmKinematics, *, noise=False, recovery=False, look_err=0.0, r_mm=None, theta_deg=None, cls="eraser"):
    if r_mm is None:
        ax, ay = base_footprint_to_arm_xy(*select_polygon_regions(_polygon(), n_regions=9)[0], kin.mount)
        r_mm, theta_deg = math.hypot(ax, ay) * 1000.0, math.degrees(math.atan2(ay, ax))
    return ScheduledEpisode(
        episode_index=1, block_index=0, class_id=cls, box_id="box 2", instruction=f"pick up the {cls}",
        specimen_id=f"{cls}_01", split="train", task_type="pick", r_mm=r_mm, theta_deg=theta_deg,
        obj_yaw_deg=25.0, gripper_yaw_deg=25.0, position_cell="R1", is_edge=False,
        look_pose_error_deg=look_err, recovery=recovery, noise=noise, distractor=False,
        distractor_class="", distractor_zone="", base_offset={"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0},
    )


def _tcp_bf_xy(kin, joints):
    p = kin.tcp_in_base_footprint(joints)[:3, 3]
    return float(p[0]), float(p[1])


# --- fix 3: grasp parameters only from config (robot.yaml arm.grasp_by_class, DEC-010) --------------------------

def test_grasp_params_come_from_config_and_tbd_is_refused():
    cfg = load_config(CONFIG_DIR)
    heights = class_grasp_heights_m(cfg.objects)   # the heights #139 computed the pick zone for
    for cls in ("screwdriver", "eraser", "glue_stick", "small_block"):
        params = grasp_params_from_config(cls, CONFIG_DIR, overrides=MOCK_GRASP_OVERRIDES)
        grasp = cfg.robot["arm"]["grasp_by_class"][cls]
        assert params.grasp_height_m == heights[cls]
        assert params.open_value == grasp["open_value"]
        assert params.pre_grasp_offset_m == grasp["pre_grasp_offset_m"]
        assert "overrides for TBD" in params.calibration_source
    with pytest.raises(ConfigError, match="close_value"):
        grasp_params_from_config("eraser", CONFIG_DIR)   # robot runs: TBD is never guessed


# --- fix 1: pick zone only from config, fail closed while TBD; schedule samples inside it -------------------------

def test_expert_refuses_to_run_while_pick_zone_is_tbd(tmp_path):
    cfg_dir = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, cfg_dir, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    robot = yaml.safe_load((cfg_dir / "robot.yaml").read_text())
    robot["arm"]["pick_zone_polygon_m"] = "TBD"
    (cfg_dir / "robot.yaml").write_text(yaml.safe_dump(robot, sort_keys=False))
    with pytest.raises(ConfigError, match="pick_zone_polygon_m"):
        ScriptedPickExpert.from_config(MockArmTransport([0.0] * 6), config_dir=cfg_dir)


def test_regions_and_schedule_poses_stay_inside_the_polygon():
    poly = _polygon()
    kin = ArmKinematics.from_robot_config(load_config(CONFIG_DIR).robot)
    regions = select_polygon_regions(poly, n_regions=9)
    assert len(regions) == 9 and all(point_in_polygon(x, y, poly) for x, y in regions)

    zone, contains = schedule_zone_from_polygon(poly, kin.mount)
    sched = generate_schedule(SessionConfig(session_id="s", split="train", seed=3), episodes_per_class=18,
                              zone=zone, contains=contains)
    assert len(sched) == 54
    for ep in sched:
        ax = ep.r_mm / 1000.0 * math.cos(math.radians(ep.theta_deg))
        ay = ep.r_mm / 1000.0 * math.sin(math.radians(ep.theta_deg))
        assert point_in_polygon(*arm_to_base_footprint_xy(ax, ay, kin.mount), poly)


def test_schedule_without_contains_is_unchanged():
    cfg = SessionConfig(session_id="s", split="train", seed=11)
    plain = generate_schedule(cfg, episodes_per_class=6)
    always = generate_schedule(cfg, episodes_per_class=6, contains=lambda r, t: True)
    assert [dataclasses.astuple(e) for e in plain] == [dataclasses.astuple(e) for e in always]


# --- fix 4: collision check on every command, staging into and out of the zone (#139) -----------------------------

def test_unsafe_move_is_refused_before_any_command():
    _, kin, ik, transport, expert = _make_expert()
    # Floor point in front of the Orbbec camera, outside the #139 zone: the elbow enters its keep-out.
    bad = ik.solve(*[float(v) for v in base_footprint_to_arm_xy(0.20, 0.0, kin.mount)], 0.0065, 0.0)
    cur, _ = transport.read_joints()
    assert not check_trajectory_collision_free(ik, [list(cur), list(bad.joints_rad)])[0]
    sent = len(transport.executed_commands)
    with pytest.raises(CollisionRisk):
        expert._move_joint_path(bad.joints_rad, 0.9)
    assert len(transport.executed_commands) == sent


def test_session_start_goes_through_staging_and_park_returns_to_carry():
    cfg, kin, ik, transport, expert = _make_expert(start="carry")
    carry, _ = transport.read_joints()
    ep = _episode(kin)
    expert.reset_for_episode(ep)
    staging = np.array([cfg.robot["arm"]["staging_tcp_m"][k] for k in ("x", "y", "z")])
    tcps = [kin.tcp_in_base_footprint(j)[:3, 3] for j, _ in transport.executed_commands]
    assert min(float(np.linalg.norm(t - staging)) for t in tcps) < 0.002
    assert len(transport.published_labels) == 0   # reset is never recorded
    commands = [list(carry)] + [list(j) for j, _ in transport.executed_commands]
    assert check_trajectory_collision_free(ik, commands)[0]

    expert.park()
    assert np.allclose(transport.read_joints()[0], carry, atol=1e-9)


def test_dart_noise_changes_command_not_label_and_stays_in_zone():
    _, kin, ik, transport, expert = _make_expert()
    ep = _episode(kin, noise=True, recovery=True, look_err=12.0)
    expert.reset_for_episode(ep)
    before = len(transport.executed_commands)
    start, _ = transport.read_joints()
    ok, reason = expert.execute_expert(ep)
    assert ok and reason == "ok"
    executed = transport.executed_commands[before:]
    pushed = [ej for (ej, _), (lj, _) in zip(executed, transport.published_labels) if not np.allclose(ej, lj, atol=1e-6)]
    assert pushed
    # A recovery start may begin outside the zone; a DART push never leaves it, and every command is collision-free.
    assert all(point_in_polygon(*_tcp_bf_xy(kin, j), expert.polygon_bf) for j in pushed)
    assert check_trajectory_collision_free(ik, [list(start)] + [list(j) for j, _ in executed])[0]


def test_unsafe_look_error_is_reduced_and_recorded_in_metadata():
    _, kin, _, transport, expert = _make_expert()
    # r = 241.9 mm, theta = 23.1 deg is inside the zone, but +12 deg aim error puts the wrist camera over the bumper.
    ep = _episode(kin, look_err=12.0, r_mm=241.9, theta_deg=23.1)
    expert.reset_for_episode(ep)
    used = expert.episode_metadata_updates()
    assert used["look_pose_adjusted"] is True and used["look_pose_error_deg"] != 12.0

    runner_cfg = SessionConfig(session_id="meta", split="train", seed=1)
    SessionRunner(runner_cfg, expert, _AutoPrompter()).run([ep])
    assert transport.saved_episodes[-1]["look_pose_error_deg"] == used["look_pose_error_deg"]


# --- controller behaviour (unchanged) ----------------------------------------------------------------------------

def test_step_clamped_to_10mm_and_solves_ik():
    _, kin, _, transport, expert = _make_expert()
    j0, _ = transport.read_joints()
    p0 = kin.tcp_in_arm_frame(j0)[:3, 3]
    expert.step_toward_waypoint(p0 + np.array([0.010, 0.010, -0.030]), math.radians(10.0), 0.9, publish_label=True)
    p1 = kin.tcp_in_arm_frame(transport.read_joints()[0])[:3, 3]
    assert float(np.linalg.norm(p1 - p0)) <= PickControllerConfig().max_step_m + 1e-5
    assert len(transport.published_labels) == 1


def test_reset_uses_look_planner_height_and_publishes_clean_labels():
    cfg, kin, _, transport, expert = _make_expert()
    ep = _episode(kin)
    expert.reset_for_episode(ep)
    assert len(transport.published_labels) == 0
    p_look = kin.tcp_in_arm_frame(transport.read_joints()[0])[:3, 3]
    assert abs(float(p_look[2]) - float(cfg.robot["arm"]["look_pose"]["tcp_height_m"])) < 0.005
    ok, reason = expert.execute_expert(ep)
    assert ok and reason == "ok"
    assert len(transport.published_labels) > 30


def test_failure_detection_empty_grasp_and_low_lift():
    _, kin, _, _, expert_empty = _make_expert(simulate_empty_grasp=True)
    ep = _episode(kin)
    expert_empty.reset_for_episode(ep)
    ok, reason = expert_empty.execute_expert(ep)
    assert not ok and "empty grasp" in reason

    _, kin2, _, _, expert_low = _make_expert(simulate_low_lift=True)
    expert_low.reset_for_episode(_episode(kin2))
    ok2, reason2 = expert_low.execute_expert(_episode(kin2))
    assert not ok2 and "lift below 5 cm" in reason2


def test_session_runner_integration_and_mock_g2_eval():
    _, kin, _, transport, _ = _make_expert(start="carry")
    expert = ScriptedPickExpert.from_config(transport, config_dir=CONFIG_DIR, grasp_overrides=MOCK_GRASP_OVERRIDES)
    zone, contains = schedule_zone_from_polygon(expert.polygon_bf, kin.mount)
    cfg = SessionConfig(session_id="test-140", split="train", seed=7)
    sched = generate_schedule(cfg, episodes_per_class=1, classes=("screwdriver", "eraser", "glue_stick"),
                              zone=zone, contains=contains)
    res = SessionRunner(cfg, expert, _AutoPrompter()).run(sched)
    assert res["completed"] == 3 and all(e["success"] for e in res["episodes"])
    assert len(transport.saved_episodes) == 3

    g2 = evaluate_g2_results([
        {"region": "R1", "class_id": "eraser", "success": True, "cycle_s": 8.0},
        {"region": "R1", "class_id": "eraser", "success": True, "cycle_s": 9.0},
        {"region": "R2", "class_id": "screwdriver", "success": True, "cycle_s": 10.0},
    ], is_mock=True)
    assert "mock_criteria_met" in g2 and "g2_criteria_met" not in g2
    assert g2["mock_criteria_met"] is True
    assert g2["classes"]["eraser"]["trials"] == 2
    assert g2["cycle_time_p50_s"] == 9.0
