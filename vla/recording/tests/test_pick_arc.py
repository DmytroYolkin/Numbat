"""Robot-free tests: pick on the arc (two pieces around the Orbbec camera), --at test points, gripper stall."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT / "vla" / "recording", _REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numbat_config import load_config  # noqa: E402
from numbat_kinematics.feasibility import check_trajectory_collision_free  # noqa: E402
from pick_expert import (  # noqa: E402
    MOCK_GRASP_OVERRIDES, MockArmTransport, RosArmTransport, ScriptedPickExpert, arm_to_base_footprint_xy,
    schedule_zone_from_polygon,
)
from run_session import parse_points, schedule_at_points  # noqa: E402
from session_runner import SessionConfig, generate_schedule  # noqa: E402

CFG = load_config(_REPO_ROOT / "config")
CARRY = [math.radians(d) for d in CFG.robot["arm"]["carry_pose_deg"]]


def _expert(arc=True):
    t = MockArmTransport(CARRY, initial_gripper=0.35)
    return ScriptedPickExpert.from_config(t, grasp_overrides=MOCK_GRASP_OVERRIDES, arc=arc), t


def _bf(ex, ep):
    r, th = ep.r_mm / 1000.0, math.radians(ep.theta_deg)
    return arm_to_base_footprint_xy(r * math.cos(th), r * math.sin(th), ex.kin.mount)


def test_arc_has_two_pieces_and_left_is_the_verified_zone():
    ex, _ = _expert()
    assert len(ex.zones) == 2
    left, _ = _expert(arc=False)
    assert len(left.zones) == 1 and left.zones[0][0] == tuple(map(tuple, CFG.robot["arm"]["pick_zone_polygon_m"]))


def test_schedule_uses_both_sides_of_the_orbbec_camera():
    ex, _ = _expert()
    zone, contains = schedule_zone_from_polygon([z[0] for z in ex.zones], ex.kin.mount)
    sched = generate_schedule(SessionConfig(session_id="t", seed=1), episodes_per_class=10, zone=zone, contains=contains)
    sides = {ex.zone_of(*_bf(ex, ep)) for ep in sched}
    assert sides == {0, 1}


def test_test_points_put_down_and_pick_on_both_sides_without_collision():
    ex, t = _expert()
    zone, contains = schedule_zone_from_polygon([z[0] for z in ex.zones], ex.kin.mount)
    pts = parse_points("0.235,0.085; 0.245,-0.055; 0.228,0.125")
    sched = generate_schedule(SessionConfig(session_id="t", seed=2), episodes_per_class=1, zone=zone, contains=contains)
    sched = schedule_at_points(sched, pts, ex.kin.mount)
    for ep, (x, y) in zip(sched, pts):
        bx, by = _bf(ex, ep)
        assert (bx, by) == pytest.approx((x, y), abs=1e-4) and not ep.recovery and not ep.distractor
        ex.reset_for_episode(ep)
        ok, why = ex.execute_expert(ep)
        assert ok, why
    ex.park()
    cmds = [list(j) for j, _ in t.executed_commands]
    assert check_trajectory_collision_free(ex.ik, [CARRY] + cmds)[0]


def test_gripper_closing_onto_an_object_counts_as_done_once_stopped():
    now = time.monotonic()
    fake = SimpleNamespace(_grip_hist=[(now - 0.45 + 0.05 * i, 0.30) for i in range(10)])
    assert RosArmTransport.gripper_settled(fake, 0.10, 0.30)          # stopped on the object
    assert RosArmTransport.gripper_settled(fake, 0.31, 0.30)          # at the command
    assert not RosArmTransport.gripper_settled(fake, 0.90, 0.30)      # opening: must reach the command
    moving = SimpleNamespace(_grip_hist=[(now - 0.45 + 0.05 * i, 0.80 - 0.05 * i) for i in range(10)])
    assert not RosArmTransport.gripper_settled(moving, 0.10, 0.35)    # still closing
