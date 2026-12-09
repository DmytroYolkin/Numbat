"""Robot-free unit and mock integration tests for #140 scripted pick expert."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT / "vla" / "recording", _REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numbat_config import load_config  # noqa: E402
from numbat_kinematics.core import ArmKinematics  # noqa: E402
from numbat_kinematics.ik import TopDownIK  # noqa: E402
from pick_expert import (  # noqa: E402
    MockArmTransport,
    PickControllerConfig,
    ScriptedPickExpert,
    evaluate_g2_results,
)
from session_runner import FeasibleZone, ScheduledEpisode, SessionConfig, SessionRunner, generate_schedule  # noqa: E402


def _make_expert(*, simulate_empty_grasp: bool = False, simulate_low_lift: bool = False):
    cfg = load_config(_REPO_ROOT / "config")
    kin = ArmKinematics.from_robot_config(cfg.robot)
    ik = TopDownIK.from_robot_config(cfg.robot)
    start = ik.solve_polar(0.18, 0.0, 0.14, 0.0)
    transport = MockArmTransport(
        start.joints_rad,
        initial_gripper=0.9,
        simulate_empty_grasp=simulate_empty_grasp,
        simulate_low_lift=simulate_low_lift,
    )
    expert = ScriptedPickExpert(kin, ik, transport, config_dir=_REPO_ROOT / "config")
    return kin, ik, transport, expert


def _sample_episode(*, noise: bool = False, recovery: bool = False) -> ScheduledEpisode:
    return ScheduledEpisode(
        episode_index=1,
        block_index=0,
        class_id="eraser",
        box_id="box 2",
        instruction="pick up the eraser",
        specimen_id="eraser_01",
        split="train",
        task_type="pick",
        r_mm=185.0,
        theta_deg=15.0,
        obj_yaw_deg=25.0,
        gripper_yaw_deg=25.0,
        position_cell="r1_t1_core",
        is_edge=False,
        look_pose_error_deg=12.0 if recovery else 0.0,
        recovery=recovery,
        noise=noise,
        distractor=False,
        distractor_class="",
        distractor_zone="",
        base_offset={"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0},
    )


def test_step_clamped_to_10mm_and_solves_ik():
    kin, _, transport, expert = _make_expert()
    j0, _ = transport.read_joints()
    p0 = kin.tcp_in_arm_frame(j0)[:3, 3]
    target = p0 + np.array([0.040, -0.020, -0.030])

    expert.step_toward_waypoint(target, math.radians(10.0), 0.9, publish_label=True)
    j1, _ = transport.read_joints()
    p1 = kin.tcp_in_arm_frame(j1)[:3, 3]
    step_m = float(np.linalg.norm(p1 - p0))
    assert step_m <= PickControllerConfig().max_step_m + 1e-5
    assert len(transport.published_labels) == 1
    assert len(transport.published_labels[0][0]) == 6


def test_full_cycle_passes_and_publishes_clean_labels():
    _, _, transport, expert = _make_expert()
    ep = _sample_episode(noise=False, recovery=False)
    expert.reset_for_episode(ep)
    assert len(transport.published_labels) == 0  # reset is not recorded

    ok, reason = expert.execute_expert(ep)
    assert ok and reason == "ok"
    assert len(transport.published_labels) > 30  # includes 3 s hold at 10 Hz


def test_dart_noise_perturbs_command_but_not_clean_label():
    _, _, transport, expert = _make_expert()
    ep = _sample_episode(noise=True, recovery=True)
    expert.reset_for_episode(ep)
    before_exec = len(transport.executed_commands)
    ok, reason = expert.execute_expert(ep)
    assert ok and reason == "ok"

    ep_exec = transport.executed_commands[before_exec:]
    # Remove the single close-gripper command (which has no step_toward_waypoint movement);
    # during DART push windows, executed joints differ from published clean labels.
    diffs = sum(
        1 for (ej, _), (lj, _) in zip(ep_exec, transport.published_labels)
        if not np.allclose(ej, lj, atol=1e-6)
    )
    assert diffs > 0


def test_failure_detection_empty_grasp_and_low_lift():
    _, _, _, expert_empty = _make_expert(simulate_empty_grasp=True)
    ep = _sample_episode()
    expert_empty.reset_for_episode(ep)
    ok, reason = expert_empty.execute_expert(ep)
    assert not ok and "empty grasp" in reason

    _, _, _, expert_low = _make_expert(simulate_low_lift=True)
    expert_low.reset_for_episode(ep)
    ok2, reason2 = expert_low.execute_expert(ep)
    assert not ok2 and "lift below 5 cm" in reason2


def test_session_runner_integration_and_g2_eval():
    _, _, transport, expert = _make_expert()
    cfg = SessionConfig(session_id="test-140", split="train", seed=7)
    sched = generate_schedule(cfg, episodes_per_class=1, classes=("screwdriver", "eraser", "glue_stick"), zone=FeasibleZone())

    class _Prompter:
        def on_start_session(self, *_a): pass
        def on_specimen_swap(self, *_a): pass
        def on_base_offset(self, *_a): pass
        def on_prepare_episode(self, *_a): return True
        def on_failure(self, *_a): return "skip"

    res = SessionRunner(cfg, expert, _Prompter()).run(sched)
    assert res["completed"] == 3 and all(e["success"] for e in res["episodes"])
    assert len(transport.saved_episodes) == 3

    g2 = evaluate_g2_results([
        {"region": "r0", "success": True, "cycle_s": 8.0},
        {"region": "r0", "success": True, "cycle_s": 9.0},
        {"region": "r1", "success": True, "cycle_s": 10.0},
    ])
    assert g2["g2_proposal_pass"] is True
    assert g2["cycle_time_p50_s"] == 9.0
    assert g2["wilson_95_ci"][1] == 1.0
