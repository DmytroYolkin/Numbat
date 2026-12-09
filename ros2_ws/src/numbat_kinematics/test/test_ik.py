"""Top-down grasp IK (#138): round trip, failures, yaw rule, config. No robot, no ROS needed."""
import copy
import math
import random
from pathlib import Path

import pytest

from numbat_config import load_file
from numbat_config.loader import validate_data as validate
from numbat_kinematics import ArmKinematics, CalibrationMissing
from numbat_kinematics.ik import IKLimits, TopDownIK, Unreachable, errors, wrap_half_pi, wrap_pi
from numbat_kinematics import ik_check

CONFIG = Path(__file__).resolve().parents[4] / "config"


def _robot():
    return copy.deepcopy(load_file("robot", CONFIG))


@pytest.fixture(scope="module")
def ik():
    return TopDownIK.from_robot_config(_robot())


@pytest.fixture(scope="module")
def ik_nobox():
    """Without arm.workspace_box_m: the IK's own limits alone."""
    robot = _robot()
    robot["arm"]["workspace_box_m"] = {"min": {a: "TBD" for a in "xyz"}, "max": {a: "TBD" for a in "xyz"}}
    return TopDownIK.from_robot_config(robot)


def test_round_trip_1000_joint_sampled_targets(ik):
    """Acceptance: FK(IK(p)) on >= 1,000 random reachable targets."""
    targets = ik_check._top_down_joint_targets(ik, 1000, random.Random(138))
    res = ik_check.round_trip(ik, targets)
    assert res["solved"] == 1000
    assert res["max_position_error_mm"] < 1e-6
    assert res["max_yaw_error_deg"] < 1e-6
    assert res["max_tilt_deg"] < 1e-6


def test_uniform_targets_solve_exactly_or_fail_with_reason(ik):
    rng = random.Random(7)
    solved = failed = 0
    for _ in range(500):
        r, th = rng.uniform(0, 0.35), rng.uniform(-math.pi, math.pi)
        x, y, z, w = r * math.cos(th), r * math.sin(th), rng.uniform(0, 0.25), rng.uniform(-math.pi, math.pi)
        try:
            s = ik.solve(x, y, z, w)
        except Unreachable as e:
            assert e.reasons, "a failure must say why"
            failed += 1
            continue
        pos, yaw, tilt = errors(ik.kin, s, x, y, z)
        assert pos < 1e-9 and yaw < 1e-9 and tilt < 1e-9
        solved += 1
    assert solved > 100 and failed > 50


@pytest.mark.parametrize("target, reason", [
    ((0.40, 0.0, 0.03), "out of reach"),          # beyond the links
    ((0.03, 0.0, 0.03), "J4 offset"),             # on the J1 axis
    ((0.18, 0.0, -0.02), "flange"),               # below the floor
    ((0.18, 0.0, 0.0), "flange"),                 # TCP on the floor: flange 117.6 mm < 120 mm
])
def test_unreachable_targets_raise_never_clip(ik_nobox, target, reason):
    with pytest.raises(Unreachable) as e:
        ik_nobox.solve(*target, 0.0)
    assert reason in str(e.value)


def test_workspace_box_is_enforced(ik, ik_nobox):
    """VLA-06: a target the arm could reach but outside arm.workspace_box_m (#21) is refused with that reason."""
    box = ik.limits.workspace_box_m
    assert box == ((-0.05, -0.25, -0.01), (0.28, 0.25, 0.5))
    ik_nobox.solve(0.285, 0.0, 0.12, 0.0)                     # kinematically fine (reach 288 mm at 0.12 m)
    for target in ((0.285, 0.0, 0.12), (-0.12, 0.10, 0.05), (0.18, 0.0, -0.02)):
        with pytest.raises(Unreachable, match="workspace_box_m"):
            ik.solve(*target, 0.0)
    ik.solve(0.27, 0.0, 0.05, 0.0)                            # inside the box


def test_no_clipping_just_outside_reach(ik):
    """Walk outward along x: the last solved target is exact, the next one fails (no 'closest pose')."""
    last = None
    for mm in range(150, 400):
        x = mm / 1000.0
        try:
            s = ik.solve(x, 0.0, 0.03, 0.0)
        except Unreachable:
            break
        last = (x, s)
    assert last is not None and last[0] < 0.39
    x, s = last
    assert errors(ik.kin, s, x, 0.0, 0.03)[0] < 1e-9


def test_gripper_yaw_is_normalised_relative_to_bearing(ik):
    a = ik.solve_polar(0.2, 0.4, 0.03, 0.4 + math.radians(30))
    b = ik.solve_polar(0.2, 0.4, 0.03, 0.4 + math.radians(30 + 180))
    assert a.joints_rad == pytest.approx(b.joints_rad, abs=1e-12)    # same grasp, one answer
    assert a.gripper_yaw_rad == pytest.approx(math.radians(30))
    for w_deg in range(-180, 181, 5):
        s = ik.solve_polar(0.2, 0.4, 0.03, 0.4 + math.radians(w_deg))
        assert -math.pi / 2 <= s.gripper_yaw_rad < math.pi / 2


def test_j6_is_continuous_over_the_zone(ik):
    """Relative yaw keeps J6 inside its limits and away from the ±180° wrap everywhere a grasp exists:
    at a fixed (r, θ), J6 follows the gripper yaw 1:1 over the whole [-90°, +90°) range."""
    seen = 0
    for r in (0.1, 0.15, 0.2, 0.25):
        for th_deg in range(-150, 151, 10):
            th = math.radians(th_deg)
            j6 = []
            for w_deg in range(-85, 90, 10):   # off the ±90° boundary, where rounding may pick either end
                try:
                    s = ik.solve_polar(r, th, 0.03, th + math.radians(w_deg))
                except Unreachable:
                    break
                if not s.branch.startswith("front"):
                    break
                j6.append(math.degrees(s.joints_rad[5]))
            else:
                seen += 1
                assert max(abs(v) for v in j6) < 179
                steps = [b - a for a, b in zip(j6, j6[1:])]
                assert steps == pytest.approx([-10.0] * len(steps), abs=1e-6)
    assert seen > 50


def test_seed_keeps_the_branch(ik):
    s0 = ik.solve(0.15, 0.05, 0.08, 0.0)
    # steps of 5 mm keep joints close to the previous answer
    prev = s0
    for k in range(1, 10):
        s = ik.solve(0.15 + 0.005 * k, 0.05, 0.08, 0.0, seed_rad=prev.joints_rad)
        assert s.branch == s0.branch
        assert max(abs(wrap_pi(a - b)) for a, b in zip(s.joints_rad, prev.joints_rad)) < math.radians(10)
        prev = s


def test_candidates_lists_every_valid_branch(ik):
    valid, rejected = ik.candidates(0.18, 0.02, 0.03, 0.0)
    assert {s.branch for s in valid} >= {"front/elbow-up/wrist+"}
    assert all(":" in r for r in rejected)
    assert len(valid) + len(rejected) >= 4


def test_joint_limit_rejection_names_the_joint():
    robot = _robot()
    robot["arm"]["joint_limits_deg"][0] = {"joint": "J1", "min": -10, "max": 10}
    ik = TopDownIK.from_robot_config(robot)
    with pytest.raises(Unreachable) as e:
        ik.solve_polar(0.2, math.radians(90), 0.03, 0.0)
    assert "J1 =" in str(e.value)


def test_limits_come_from_config():
    robot = _robot()
    robot["arm"]["kinematics"]["ik"] = {"min_flange_height_m": 0.2, "shoulder_margin_m": 0.05, "elbow_margin_deg": 10}
    assert validate("robot", robot) == []
    ik = TopDownIK.from_robot_config(robot)
    assert ik.limits.min_flange_height_m == 0.2 and ik.limits.elbow_margin_rad == pytest.approx(math.radians(10))
    with pytest.raises(Unreachable, match="flange"):
        ik.solve(0.18, 0.0, 0.05, 0.0)      # flange 167.6 mm < 200 mm


def test_ik_block_is_optional_and_validated():
    robot = _robot()
    del robot["arm"]["kinematics"]["ik"]
    assert validate("robot", robot) == []
    assert IKLimits.from_robot_config(robot).min_flange_height_m == pytest.approx(0.12)
    robot["arm"]["kinematics"]["ik"] = {"min_flange_height_m": 0.12, "shoulder_margin_m": 0.02}
    assert validate("robot", robot)


def test_tbd_calibration_refuses():
    robot = _robot()
    robot["arm"]["kinematics"]["tcp_length_m"] = "TBD"
    with pytest.raises(CalibrationMissing):
        TopDownIK.from_robot_config(robot)


def test_other_dh_structure_refused():
    robot = _robot()
    robot["arm"]["kinematics"]["dh"][4]["alpha_deg"] = 90
    with pytest.raises(ValueError, match="alpha"):
        TopDownIK(ArmKinematics.from_robot_config(robot), IKLimits.from_robot_config(robot))


def test_bad_input_raises(ik):
    with pytest.raises(ValueError):
        ik.solve(float("nan"), 0.0, 0.03, 0.0)
    with pytest.raises(ValueError):
        ik.solve(0.18, 0.0, 0.03, 0.0, seed_rad=[0.0] * 5)


def test_wrap_helpers():
    assert wrap_pi(math.pi) == pytest.approx(math.pi)
    assert wrap_pi(-math.pi) == pytest.approx(math.pi)
    assert wrap_half_pi(math.pi / 2) == pytest.approx(-math.pi / 2)
    assert wrap_half_pi(math.radians(100)) == pytest.approx(math.radians(-80))
    assert wrap_half_pi(math.radians(-100)) == pytest.approx(math.radians(80))


def test_ik_check_cli(tmp_path):
    out = tmp_path / "rt.json"
    assert ik_check.main(["--config-dir", str(CONFIG), "--n", "200", "--json", str(out)]) == 0
    assert out.exists()
