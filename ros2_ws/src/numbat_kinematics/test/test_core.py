"""FK chain, config handling, fk_provider and the G1 compare tool (#134). No robot, no ROS needed."""
import copy
import csv
import importlib
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from numbat_config import load_file
from numbat_kinematics import ArmKinematics, CalibrationMissing, polar
from numbat_kinematics import g1_check, provider

CONFIG = Path(__file__).resolve().parents[4] / "config"

# Vendor URDF chain, independent of the DH table: elephantrobotics/mycobot_ros2,
# mycobot_description/urdf/mycobot_280_m5/mycobot_280_m5_adaptive_gripper.urdf (joint origins xyz [m], rpy [rad]).
URDF = [((0, 0, 0.13156), (0, 0, 0)), ((0, 0, 0), (0, 1.5708, -1.5708)), ((-0.1104, 0, 0), (0, 0, 0)),
        ((-0.096, 0, 0.06462), (0, 0, -1.5708)), ((0, -0.07318, 0), (1.5708, -1.5708, 0)), ((0, 0.0456, 0), (-1.5708, 0, 0))]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _urdf_flange(q):
    m = np.eye(4)
    for (xyz, rpy), qi in zip(URDF, q):
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = _rpy(*rpy), xyz
        rz = np.eye(4)
        rz[:2, :2] = [[math.cos(qi), -math.sin(qi)], [math.sin(qi), math.cos(qi)]]
        m = m @ t @ rz
    return m


def _robot(mount=None, tcp=None):
    robot = copy.deepcopy(load_file("robot", CONFIG))
    if mount is not None:
        robot["arm"]["kinematics"]["mount"] = mount
    if tcp is not None:
        robot["arm"]["kinematics"]["tcp_length_m"] = tcp
    return robot


MOUNT = {"x_m": 0.05, "y_m": -0.01, "z_m": 0.25, "yaw_deg": 90}


def test_zero_pose_is_straight_up():
    k = ArmKinematics.from_robot_config(_robot())
    x, y, z = k.flange_coords_mm([0] * 6)
    assert (x, y, z) == pytest.approx((45.6, -63.4, 131.22 + 110.4 + 96.0 + 75.05), abs=1e-6)
    # at zero the column is vertical and the flange faces sideways: flange z = arm_base +x
    assert k.flange_in_arm_base([0] * 6)[:3, 2] == pytest.approx([1, 0, 0], abs=1e-9)
    # J2 = -90 deg: arm horizontal, flange (gripper axis) pointing straight down
    assert k.flange_in_arm_base([0, -math.pi / 2, 0, 0, 0, 0])[:3, 2] == pytest.approx([0, 0, -1], abs=1e-9)


def test_dh_matches_vendor_urdf_within_link_length_differences():
    k = ArmKinematics.from_robot_config(_robot())
    rng = np.random.default_rng(134)
    worst = 0.0
    for _ in range(500):
        q = rng.uniform(-2.4, 2.4, 6)
        diff = k.flange_in_arm_base(q)[:3, 3] - _urdf_flange(q)[:3, 3]
        worst = max(worst, float(np.linalg.norm(diff)))
    # DH and URDF link lengths differ by up to 1.9 mm per link; signs/offsets must agree
    assert worst < 0.003


TBD_MOUNT = {"x_m": "TBD", "y_m": "TBD", "z_m": "TBD", "yaw_deg": "TBD"}


def test_tbd_mount_and_tcp_raise_instead_of_guessing():
    k = ArmKinematics.from_robot_config(_robot(mount=TBD_MOUNT, tcp="TBD"))
    k.flange_in_arm_base([0] * 6)  # needs no calibration
    with pytest.raises(CalibrationMissing):
        k.tcp_in_arm_base([0] * 6)
    with pytest.raises(CalibrationMissing):
        ArmKinematics.from_robot_config(_robot(mount=TBD_MOUNT, tcp=0.1)).tcp_in_base_footprint([0] * 6)


def test_repo_config_has_measured_mount_and_tcp():
    k = ArmKinematics.from_robot_config(_robot())  # #21: mount height 150 mm, TCP 117.6 mm (closed jaws)
    assert k.mount.z_m == pytest.approx(0.150) and k.tcp_length_m == pytest.approx(0.1176)


def test_mount_and_tcp_transforms():
    k = ArmKinematics.from_robot_config(_robot(mount=MOUNT, tcp=0.1))
    tcp_base = k.tcp_in_arm_base([0] * 6)[:3, 3]
    assert tcp_base == pytest.approx([0.0456 + 0.1, -0.0634, 0.41267], abs=1e-9)  # tool along flange z (= +x at zero)
    p = k.tcp_in_base_footprint([0] * 6)[:3, 3]
    # yaw 90 deg: arm_base x -> footprint y, arm_base y -> footprint -x
    assert p == pytest.approx([0.05 + 0.0634, -0.01 + 0.1456, 0.25 + 0.41267], abs=1e-9)
    arm = k.tcp_in_arm_frame([0] * 6)[:3, 3]
    assert arm[2] == pytest.approx(0.25 + 0.41267)
    r, theta = polar(arm[0], arm[1])
    assert r == pytest.approx(math.hypot(0.1456, 0.0634)) and theta == pytest.approx(math.atan2(-0.0634, 0.1456))


def test_bad_input_rejected():
    k = ArmKinematics.from_robot_config(_robot())
    with pytest.raises(ValueError):
        k.flange_in_arm_base([0] * 5)
    with pytest.raises(ValueError):
        k.flange_in_arm_base([0, 0, float("nan"), 0, 0, 0])


def _config_dir(tmp_path, mount=MOUNT, tcp=0.1):
    d = tmp_path / "config"
    shutil.copytree(CONFIG, d, ignore=shutil.ignore_patterns("numbat_config", "tests", "*.toml", "__pycache__"))
    robot = yaml.safe_load((d / "robot.yaml").read_text())
    robot["arm"]["kinematics"]["mount"], robot["arm"]["kinematics"]["tcp_length_m"] = mount, tcp
    (d / "robot.yaml").write_text(yaml.safe_dump(robot, sort_keys=False))
    return d


def test_provider_resolves_like_the_arm_driver_plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("NUMBAT_CONFIG_DIR", str(_config_dir(tmp_path)))
    provider.reset()
    module, function = "numbat_kinematics.provider:fk".split(":", 1)
    fk = getattr(importlib.import_module(module), function)  # same lookup as numbat_arm_driver.node.plugin
    xyz = fk((0.0,) * 6)
    assert len(xyz) == 3 and all(math.isfinite(v) for v in xyz)
    assert xyz == pytest.approx((0.05 + 0.0634, -0.01 + 0.1456, 0.25 + 0.41267), abs=1e-9)
    provider.reset()


def test_provider_refuses_while_tbd(tmp_path, monkeypatch):
    monkeypatch.setenv("NUMBAT_CONFIG_DIR", str(_config_dir(tmp_path, mount=TBD_MOUNT, tcp="TBD")))
    provider.reset()
    with pytest.raises(CalibrationMissing):
        provider.fk((0.0,) * 6)
    provider.reset()


def _write(path, header, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_g1_compare_passes_on_consistent_data_and_fails_on_offset(tmp_path):
    cfg = _config_dir(tmp_path)
    k = ArmKinematics.from_robot_config(load_file("robot", cfg))
    rng = np.random.default_rng(1)
    good, bad, floor = [], [], []
    for i in range(10):
        deg = rng.uniform(-90, 90, 6).round(2)
        x, y, z = k.flange_coords_mm(np.radians(deg))
        good.append([f"p{i}", *deg, x, y, z, 0, 0, 0])
        bad.append([f"p{i}", *deg, x + 5.0, y, z, 0, 0, 0])
        if i < 5:
            p = k.tcp_in_base_footprint(np.radians(deg))[:3, 3]
            floor.append([f"f{i}", *deg, p[0] + 0.001, p[1]])
    head = ["label", *g1_check.ANGLE_COLS, *g1_check.COORD_COLS]
    _write(tmp_path / "good.csv", head, good)
    _write(tmp_path / "bad.csv", head, bad)
    _write(tmp_path / "floor.csv", ["label", *g1_check.ANGLE_COLS, "x_m", "y_m"], floor)
    report = tmp_path / "r.md"
    assert g1_check.main(["compare", str(tmp_path / "good.csv"), "--floor", str(tmp_path / "floor.csv"),
                          "--config-dir", str(cfg), "--report", str(report)]) == 0
    assert '"pass": true' in report.read_text()
    assert g1_check.main(["compare", str(tmp_path / "bad.csv"), "--config-dir", str(cfg)]) == 1


def test_repo_robot_config_has_six_dh_rows():
    robot = load_file("robot", CONFIG)
    assert len(robot["arm"]["kinematics"]["dh"]) == robot["arm"]["dof"]
