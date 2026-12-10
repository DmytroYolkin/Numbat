"""Robot-free tests for the #141 scripted place expert (simplified: handover instead of the cradle)."""
from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT / "vla" / "recording", _REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numbat_config import ConfigError, load_config  # noqa: E402
from numbat_kinematics.feasibility import check_trajectory_collision_free  # noqa: E402
from pick_expert import MOCK_GRASP_OVERRIDES, CollisionRisk, MockArmTransport  # noqa: E402
from place_expert import MOCK_PLACE_OVERRIDES, ScriptedPlaceExpert, place_config_from_config  # noqa: E402
from run_session import as_place_schedule, place_classes  # noqa: E402
from session_runner import SessionConfig, SessionRunner, generate_schedule  # noqa: E402

CONFIG_DIR = _REPO_ROOT / "config"


def _expert(*, overrides=None, handover=None, empty=False, seed=7):
    cfg = load_config(CONFIG_DIR)
    carry = [math.radians(d) for d in cfg.robot["arm"]["carry_pose_deg"]]
    transport = MockArmTransport(carry, initial_gripper=0.9, simulate_empty_grasp=empty)
    expert = ScriptedPlaceExpert.from_config(
        transport, config_dir=CONFIG_DIR, grasp_overrides=MOCK_GRASP_OVERRIDES,
        place_overrides=overrides or MOCK_PLACE_OVERRIDES, handover=handover, seed=seed)
    return expert, transport


def _schedule(n=3, box=1, seed=5):
    sess = SessionConfig(session_id="t-place", task_type="place", seed=seed)
    return sess, as_place_schedule(generate_schedule(sess, classes=place_classes(box), episodes_per_class=n))


def test_box_pose_tbd_is_refused_and_height_is_the_measured_80_mm():
    with pytest.raises(ConfigError, match="box_center_m"):
        place_config_from_config(CONFIG_DIR)
    assert place_config_from_config(CONFIG_DIR, overrides=MOCK_PLACE_OVERRIDES).box_height_m == pytest.approx(0.08)


def test_place_episode_releases_inside_the_box_with_clean_labels_and_safe_moves():
    handed = []
    expert, transport = _expert(handover=handed.append)
    _, schedule = _schedule(n=1)
    ep = schedule[0]
    assert ep.instruction == "put the screwdriver in box 1" and ep.box_id == "box 1"

    expert.reset_for_episode(ep)
    assert handed == [ep] and transport.published_labels == []      # handover and reset are never recorded
    meta = expert.episode_metadata_updates()
    u, v = meta["release_box_m"]
    p = expert.place
    assert abs(u) <= p.box_length_m / 2 - p.release_margin_m + 1e-9
    assert abs(v) <= p.box_width_m / 2 - p.release_margin_m + 1e-9

    start = len(transport.executed_commands)
    ok, why = expert.execute_expert(ep)
    assert ok, why
    cmds = [list(j) for j, _ in transport.executed_commands[start:]]
    labels = transport.published_labels
    assert len(labels) == len(cmds)                                    # one clean label per executed command
    assert check_trajectory_collision_free(expert.ik, [list(expert.carry_pose_rad)] + cmds)[0]

    hang = expert._hang_m(ep.class_id)
    lowest_over_box = min(float(expert.kin.tcp_in_base_footprint(q)[2, 3]) for q in cmds
                          if p.inside_footprint(*map(float, expert.kin.tcp_in_base_footprint(q)[:2, 3]), 0.02))
    assert lowest_over_box - hang >= p.box_height_m + p.release_above_rim_m - 0.005   # object never below the rim
    grips = [g for _, g in labels]
    first_open = grips.index(max(grips))
    release_tcp = expert.kin.tcp_in_base_footprint(labels[first_open][0])[:3, 3]
    assert p.inside_footprint(float(release_tcp[0]), float(release_tcp[1]), -p.release_margin_m + 0.004)
    assert all(g == grips[0] for g in grips[:first_open]) and grips[-1] == max(grips)   # closed until the release
    final = expert.kin.tcp_in_base_footprint(transport.read_joints()[0])[2, 3]
    assert final == pytest.approx(release_tcp[2] + p.transit_above_rim_m - p.release_above_rim_m, abs=0.005)


def test_release_points_are_seeded_and_varied():
    _, schedule = _schedule(n=6)
    points = []
    for seed in (3, 3):
        expert, _ = _expert(seed=seed)
        pts = []
        for ep in schedule:
            expert.reset_for_episode(ep)
            pts.append(tuple(expert.episode_metadata_updates()["release_box_m"]))
            assert expert.execute_expert(ep)[0]
        points.append(pts)
    assert points[0] == points[1]                     # same seed -> same release points
    assert len(set(points[0])) == len(points[0])      # every episode a different point


def test_nothing_in_the_gripper_fails_the_episode():
    expert, _ = _expert(empty=True)
    _, schedule = _schedule(n=1)
    expert.reset_for_episode(schedule[0])
    ok, why = expert.execute_expert(schedule[0])
    assert not ok and "nothing in the gripper" in why


def test_unreachable_box_is_refused_before_any_recorded_motion():
    expert, transport = _expert(overrides={**MOCK_PLACE_OVERRIDES, "box_center_x_m": 0.60})
    _, schedule = _schedule(n=1)
    with pytest.raises(CollisionRisk):
        expert.reset_for_episode(schedule[0])
    assert transport.published_labels == []


def test_session_runner_confirms_and_rejects_place_episodes(tmp_path):
    class Prompter:
        def on_start_session(self, *_a): pass
        def on_specimen_swap(self, *_a): pass
        def on_base_offset(self, *_a): pass
        def on_prepare_episode(self, *_a): return True
        def on_failure(self, *_a): return "skip"
        def on_episode_saved(self, ep, report): return ep.episode_index != 1

    expert, transport = _expert()
    episode_dir = tmp_path / "episode-abc"
    episode_dir.mkdir()
    transport.stop_recording = lambda: {"success": True, "message": json.dumps({"path": str(episode_dir)})}
    sess, schedule = _schedule(n=3)
    summary = SessionRunner(sess, expert, Prompter()).run(schedule)
    results = {r["episode_index"]: r for r in summary["episodes"]}
    assert results[0]["success"] and results[2]["success"]
    assert not results[1]["success"] and Path(results[1]["rejected_to"]) == tmp_path / "rejected" / "episode-abc"
    assert (tmp_path / "rejected" / "episode-abc").is_dir() and not episode_dir.exists()


def test_place_schedule_is_one_box_without_distractors():
    assert place_classes(1) == ("screwdriver",) and place_classes(3) == ("glue_stick",)
    _, schedule = _schedule(n=20, box=2)
    assert {ep.class_id for ep in schedule} == {"eraser"} and {ep.box_id for ep in schedule} == {"box 2"}
    assert not any(ep.distractor or ep.recovery or ep.noise for ep in schedule)
    assert all(ep.task_type == "place" for ep in schedule)
    assert dataclasses.asdict(schedule[0])["look_pose_error_deg"] == 0.0
    expert, _ = _expert()
    expert.reset_for_episode(schedule[0])
    assert np.isfinite(expert.episode_metadata_updates()["r_mm"])
