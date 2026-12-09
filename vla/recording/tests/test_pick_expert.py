"""Robot-free unit and mock integration tests for #140 scripted pick expert."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT / "vla" / "recording", _REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numbat_config import load_config  # noqa: E402
from numbat_kinematics.core import ArmKinematics  # noqa: E402
from numbat_kinematics.ik import TopDownIK  # noqa: E402
from numbat_kinematics.look import LookPlanner  # noqa: E402
from pick_expert import (  # noqa: E402
    DEFAULT_SAFE_POLYGON_BF,
    MockArmTransport,
    PickControllerConfig,
    ScriptedPickExpert,
    base_footprint_to_arm_xy,
    evaluate_g2_results,
    grasp_params_from_config,
    point_in_polygon,
    select_polygon_regions,
)
from session_runner import FeasibleZone, ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule  # noqa: E402


def _make_expert(*, simulate_empty_grasp: bool = False, simulate_low_lift: bool = False):
    cfg = load_config(_REPO_ROOT / "config")
    kin = ArmKinematics.from_robot_config(cfg.robot)
    ik = TopDownIK.from_robot_config(cfg.robot)
    look_planner = LookPlanner.from_robot_config(cfg.robot)
    regions_bf = select_polygon_regions(DEFAULT_SAFE_POLYGON_BF, n_regions=9)
    ax, ay = base_footprint_to_arm_xy(*regions_bf[0], kin.mount)
    start = look_planner.for_arm_point(ax, ay)
    transport = MockArmTransport(
        start.joints_rad,
        initial_gripper=0.9,
        simulate_empty_grasp=simulate_empty_grasp,
        simulate_low_lift=simulate_low_lift,
    )
    expert = ScriptedPickExpert(
        kin,
        ik,
        transport,
        config_dir=_REPO_ROOT / "config",
        look_planner=look_planner,
        polygon_bf=DEFAULT_SAFE_POLYGON_BF,
    )
    return cfg, kin, ik, transport, expert


def _sample_episode(kin: ArmKinematics, *, noise: bool = False, recovery: bool = False) -> ScheduledEpisode:
    regions_bf = select_polygon_regions(DEFAULT_SAFE_POLYGON_BF, n_regions=9)
    ax, ay = base_footprint_to_arm_xy(*regions_bf[0], kin.mount)
    return ScheduledEpisode(
        episode_index=1,
        block_index=0,
        class_id="eraser",
        box_id="box 2",
        instruction="pick up the eraser",
        specimen_id="eraser_01",
        split="train",
        task_type="pick",
        r_mm=math.hypot(ax, ay) * 1000.0,
        theta_deg=math.degrees(math.atan2(ay, ax)),
        obj_yaw_deg=25.0,
        gripper_yaw_deg=25.0,
        position_cell="R1",
        is_edge=False,
        look_pose_error_deg=12.0 if recovery else 0.0,
        recovery=recovery,
        noise=noise,
        distractor=False,
        distractor_class="",
        distractor_zone="",
        base_offset={"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0},
    )


def test_grasp_params_derived_from_objects_yaml():
    assert grasp_params_from_config("screwdriver").grasp_height_m == 0.0065
    assert grasp_params_from_config("eraser").grasp_height_m == 0.0075
    assert grasp_params_from_config("glue_stick").grasp_height_m == 0.0125
    assert grasp_params_from_config("small_block").grasp_height_m == 0.015


def test_safe_polygon_regions_stay_inside_polygon():
    regions = select_polygon_regions(DEFAULT_SAFE_POLYGON_BF, n_regions=9)
    assert len(regions) == 9
    assert all(point_in_polygon(x, y, DEFAULT_SAFE_POLYGON_BF) for x, y in regions)


def test_step_clamped_to_10mm_and_solves_ik():
    _, kin, _, transport, expert = _make_expert()
    j0, _ = transport.read_joints()
    p0 = kin.tcp_in_arm_frame(j0)[:3, 3]
    target = p0 + np.array([0.030, -0.020, -0.030])

    expert.step_toward_waypoint(target, math.radians(10.0), 0.9, publish_label=True)
    j1, _ = transport.read_joints()
    p1 = kin.tcp_in_arm_frame(j1)[:3, 3]
    assert float(np.linalg.norm(p1 - p0)) <= PickControllerConfig().max_step_m + 1e-5
    assert len(transport.published_labels) == 1


def test_reset_uses_look_planner_height_and_publishes_clean_labels():
    cfg, kin, _, transport, expert = _make_expert()
    ep = _sample_episode(kin, noise=False, recovery=False)
    expert.reset_for_episode(ep)
    assert len(transport.published_labels) == 0

    # Verify reset ends at arm.look_pose.tcp_height_m (0.12 m) from config/robot.yaml (#197)
    j_look, _ = transport.read_joints()
    p_look = kin.tcp_in_arm_frame(j_look)[:3, 3]
    assert abs(float(p_look[2]) - float(cfg.robot["arm"]["look_pose"]["tcp_height_m"])) < 0.005

    ok, reason = expert.execute_expert(ep)
    assert ok and reason == "ok"
    assert len(transport.published_labels) > 30


def test_dart_noise_perturbs_command_but_not_clean_label():
    _, kin, _, transport, expert = _make_expert()
    ep = _sample_episode(kin, noise=True, recovery=True)
    expert.reset_for_episode(ep)
    before_exec = len(transport.executed_commands)
    ok, reason = expert.execute_expert(ep)
    assert ok and reason == "ok"

    ep_exec = transport.executed_commands[before_exec:]
    diffs = sum(
        1 for (ej, _), (lj, _) in zip(ep_exec, transport.published_labels)
        if not np.allclose(ej, lj, atol=1e-6)
    )
    assert diffs > 0


def test_failure_detection_empty_grasp_and_low_lift():
    _, kin, _, _, expert_empty = _make_expert(simulate_empty_grasp=True)
    ep = _sample_episode(kin)
    expert_empty.reset_for_episode(ep)
    ok, reason = expert_empty.execute_expert(ep)
    assert not ok and "empty grasp" in reason

    _, kin2, _, _, expert_low = _make_expert(simulate_low_lift=True)
    expert_low.reset_for_episode(_sample_episode(kin2))
    ok2, reason2 = expert_low.execute_expert(_sample_episode(kin2))
    assert not ok2 and "lift below 5 cm" in reason2


def test_session_runner_integration_and_mock_g2_eval():
    _, kin, _, transport, _ = _make_expert()
    expert_runner = ScriptedPickExpert.from_config(transport, config_dir=_REPO_ROOT / "config")
    cfg = SessionConfig(session_id="test-140", split="train", seed=7)
    sched = generate_schedule(
        cfg,
        episodes_per_class=1,
        classes=("screwdriver", "eraser", "glue_stick"),
        zone=FeasibleZone(r_min_mm=195.0, r_max_mm=235.0, theta_min_deg=-25.0, theta_max_deg=25.0),
    )

    class _Prompter:
        def on_start_session(self, *_a): pass
        def on_specimen_swap(self, *_a): pass
        def on_base_offset(self, *_a): pass
        def on_prepare_episode(self, *_a): return True
        def on_failure(self, *_a): return "skip"

    res = SessionRunner(cfg, expert_runner, _Prompter()).run(sched)
    assert res["completed"] == 3 and all(e["success"] for e in res["episodes"])
    assert len(transport.saved_episodes) == 3

    g2 = evaluate_g2_results([
        {"region": "R1", "class_id": "eraser", "success": True, "cycle_s": 8.0},
        {"region": "R1", "class_id": "eraser", "success": True, "cycle_s": 9.0},
        {"region": "R2", "class_id": "screwdriver", "success": True, "cycle_s": 10.0},
    ], is_mock=True)
    assert "mock_criteria_met" in g2 and "g2_proposal_pass" not in g2
    assert g2["mock_criteria_met"] is True
    assert g2["classes"]["eraser"]["trials"] == 2
    assert g2["cycle_time_p50_s"] == 9.0
