"""Look pose shared by the scripted expert and the coordinator (#144). No robot, no ROS needed."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest

from numbat_config import load_file
from numbat_config.loader import validate_data
from numbat_kinematics import CalibrationMissing, Mount, Unreachable
from numbat_kinematics.look import LookPlanner, LookPoseConfig, map_to_arm_frame

CONFIG = Path(__file__).resolve().parents[4] / "config"


def _robot():
    return copy.deepcopy(load_file("robot", CONFIG))


@pytest.fixture(scope="module")
def planner():
    return LookPlanner.from_robot_config(_robot())


def test_config_values():
    cfg = LookPoseConfig.from_robot_config(_robot())
    assert cfg.tcp_height_m == pytest.approx(0.12) and cfg.gripper_yaw_rad == 0.0


def test_look_pose_is_above_the_target_gripper_down(planner):
    s = planner.for_arm_point(0.20, 0.05)
    m = planner.ik.kin.tcp_in_arm_frame(s.joints_rad)
    assert m[:3, 3] == pytest.approx([0.20, 0.05, 0.12], abs=1e-9)
    assert m[:3, 2] == pytest.approx([0, 0, -1], abs=1e-9)
    assert s.gripper_yaw_rad == pytest.approx(0.0, abs=1e-12)      # fingers' x axis along the bearing


def test_aim_error_turns_around_the_j1_axis(planner):
    e = math.radians(10)
    s = planner.for_arm_point(0.20, 0.0, aim_error_rad=e)
    p = planner.ik.kin.tcp_in_arm_frame(s.joints_rad)[:3, 3]
    assert math.hypot(p[0], p[1]) == pytest.approx(0.20, abs=1e-9)
    assert math.atan2(p[1], p[0]) == pytest.approx(e, abs=1e-9)


def test_map_to_arm_frame_matches_the_transform_chain():
    mount = Mount(0.05, -0.02, 0.15, math.radians(20))
    robot = (1.0, 2.0, math.radians(90))
    point = (0.9, 2.3)
    x, y = map_to_arm_frame(mount, robot, point)

    def mat(tx, ty, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s, tx], [s, c, ty], [0, 0, 1]])
    arm_in_map = mat(*robot) @ mat(mount.x_m, mount.y_m, mount.yaw_rad)
    expected = np.linalg.inv(arm_in_map) @ np.array([point[0], point[1], 1.0])
    assert (x, y) == pytest.approx((expected[0], expected[1]), abs=1e-12)


def test_map_point_equals_arm_point(planner):
    robot = (1.8, 1.0, 0.3)
    point = (2.0, 1.05)
    x, y = map_to_arm_frame(planner.ik.kin.mount, robot, point)
    assert planner.for_map_point(robot, point).joints_rad == pytest.approx(planner.for_arm_point(x, y).joints_rad)


def test_unreachable_look_pose_raises(planner):
    with pytest.raises(Unreachable):
        planner.for_arm_point(0.40, 0.0)
    with pytest.raises(Unreachable):
        planner.for_arm_point(0.02, 0.0)


def test_tbd_and_missing_config():
    robot = _robot()
    robot["arm"]["look_pose"]["tcp_height_m"] = "TBD"
    assert validate_data("robot", robot) == []
    with pytest.raises(CalibrationMissing):
        LookPlanner.from_robot_config(robot)
    del robot["arm"]["look_pose"]
    assert validate_data("robot", robot) == []
    with pytest.raises(ValueError, match="look_pose"):
        LookPoseConfig.from_robot_config(robot)


def test_schema_rejects_bad_values():
    robot = _robot()
    robot["arm"]["look_pose"]["gripper_yaw_deg"] = 120
    assert validate_data("robot", robot)
    robot = _robot()
    robot["arm"]["look_pose"]["tcp_height_m"] = 0
    assert validate_data("robot", robot)
