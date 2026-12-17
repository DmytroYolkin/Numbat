"""Release IK of the demo robot agent (tools/demo/robot_agent.py), with the real arm config. No ROS."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "demo"))
import robot_agent as ra  # noqa: E402


@pytest.fixture(scope="module")
def arm():
    robot = ra.load_robot_yaml()
    kin = ra.load_kinematics(robot)
    return robot, kin.tcp_in_base_footprint, ra.joint_limits_rad(robot)


def test_release_path_from_carry_pose_is_straight_and_keeps_orientation(arm):
    robot, fk, lim = arm
    q0 = np.radians(robot["arm"]["carry_pose_deg"])
    start = fk(q0)
    path = ra.plan_cartesian(fk, q0, [0.05, 0.0, -0.04], lim)
    assert len(path) == 7
    prev = q0
    for i, q in enumerate(path, 1):
        tcp = fk(q)
        expect = start[:3, 3] + np.array([0.05, 0.0, -0.04]) * i / len(path)
        assert np.linalg.norm(tcp[:3, 3] - expect) < 0.001
        assert np.degrees(np.linalg.norm(ra._rot_err(start[:3, :3], tcp[:3, :3]))) < 1.0
        assert np.degrees(np.max(np.abs(q - prev))) < 8.0
        prev = q


def test_out_of_reach_is_refused(arm):
    robot, fk, lim = arm
    q0 = np.radians(robot["arm"]["carry_pose_deg"])
    with pytest.raises(ValueError):
        ra.plan_cartesian(fk, q0, [0.10, 0.0, 0.0], lim)


def test_depth_points_land_in_front_of_the_robot():
    depth = np.full((400, 640), 1000, np.uint16)          # flat wall 1 m in front of the camera
    pts = np.array(ra.depth_points(depth, 67.9, 45.3, ra.optical_to_base_default(0.12, 0.0, 0.12, 0.0)))
    assert len(pts) > 100
    assert np.allclose(pts[:, 0], 1.12, atol=0.011)       # x = camera x + 1 m
    assert pts[:, 1].min() < -0.5 < 0.5 < pts[:, 1].max()  # spans left/right
    assert math.isclose(float(np.median(pts[:, 1])), 0.0, abs_tol=0.05)
