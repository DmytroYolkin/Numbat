"""Unit tests for the #139 grasp-feasibility map and pick_zone_polygon_m."""
from __future__ import annotations

import copy
import math

import numpy as np
from numbat_config import load_file
from numbat_config.loader import validate_data

from numbat_kinematics.feasibility import (
    _bf_to_arm_frame_matrix,
    _collides_with_orbbec,
    check_trajectory_collision_free,
    class_grasp_heights_m,
    run_feasibility,
)
from numbat_kinematics.ik import TopDownIK


def test_class_grasp_heights_from_objects_yaml():
    objects = load_file("objects")
    heights = class_grasp_heights_m(objects)
    assert set(heights) == {"screwdriver", "eraser", "glue_stick", "small_block"}
    assert heights["screwdriver"] == 0.0065
    assert heights["eraser"] == 0.0075
    assert heights["glue_stick"] == 0.0125
    assert heights["small_block"] == 0.015


def test_feasibility_polygon_and_regions_solve_all_yaws(tmp_path):
    summary = run_feasibility(out_dir=tmp_path, bumper_clearance_m=0.055, step_m=0.005)
    poly = summary["pick_zone_polygon_m"]
    regions = summary["test_regions"]

    assert len(poly) >= 3
    assert len(regions) == 9
    assert all(pt[0] >= summary["min_x_m"] - 1e-9 for pt in poly)
    assert summary["combined_all_yaw_cm2"] > 10.0

    # Validate polygon against robot.schema.json
    robot = copy.deepcopy(load_file("robot"))
    robot["arm"]["pick_zone_polygon_m"] = poly
    assert validate_data("robot", robot) == []

    # Every region R1..R9 and every polygon vertex must solve all 12 relative yaws for every class
    ik = TopDownIK.from_robot_config(robot)
    T_arm_bf = _bf_to_arm_frame_matrix(ik)
    yaws_rel = [math.radians(d) for d in range(-90, 90, 15)]

    # P1 (0.211, 0.0) at z=10 mm puts J4 into the Orbbec camera keep-out box
    p1_arm = T_arm_bf @ np.array([0.211, 0.0, 0.010, 1.0])
    p1_sols, _ = ik.candidates(float(p1_arm[0]), float(p1_arm[1]), float(p1_arm[2]), math.atan2(float(p1_arm[1]), float(p1_arm[0])))
    assert p1_sols and all(_collides_with_orbbec(ik, s.joints_rad) for s in p1_sols)

    test_points = [(r["x_m"], r["y_m"]) for r in regions] + [(p[0], p[1]) for p in poly]
    for cls_name, z_m in summary["class_grasp_heights_m"].items():
        for x_bf, y_bf in test_points:
            p_arm = T_arm_bf @ np.array([x_bf, y_bf, z_m, 1.0])
            bearing = math.atan2(float(p_arm[1]), float(p_arm[0]))
            for w_rel in yaws_rel:
                sols, _ = ik.candidates(float(p_arm[0]), float(p_arm[1]), float(p_arm[2]), bearing + w_rel)
                assert any(
                    abs(s.joints_rad[4]) <= math.radians(155.0) and not _collides_with_orbbec(ik, s.joints_rad)
                    for s in sols
                ), (cls_name, x_bf, y_bf)


def test_direct_carry_to_pick_rejected_and_staged_path_passes(tmp_path):
    robot = load_file("robot")
    ik = TopDownIK.from_robot_config(robot)
    carry_rad = [math.radians(v) for v in robot["arm"]["carry_pose_deg"]]
    # High-forward staging pose well above chassis and Orbbec camera (x~0.22 m, z~0.20 m)
    T_arm_bf = _bf_to_arm_frame_matrix(ik)
    p_stage = T_arm_bf @ np.array([0.220, 0.110, 0.200, 1.0])
    sol_stage = ik.solve(float(p_stage[0]), float(p_stage[1]), float(p_stage[2]), math.atan2(float(p_stage[1]), float(p_stage[0])))

    summary = run_feasibility(out_dir=tmp_path, bumper_clearance_m=0.055, step_m=0.005)
    r1 = summary["test_regions"][0]
    p_r1 = T_arm_bf @ np.array([r1["x_m"], r1["y_m"], 0.015, 1.0])
    sol_r1 = ik.solve(float(p_r1[0]), float(p_r1[1]), float(p_r1[2]), math.atan2(float(p_r1[1]), float(p_r1[0])))

    # Direct carry -> P1 (0.211, 0.0) sweeps into Orbbec/corpus and must be rejected
    p_p1 = T_arm_bf @ np.array([0.211, 0.0, 0.015, 1.0])
    sol_p1 = ik.solve(float(p_p1[0]), float(p_p1[1]), float(p_p1[2]), math.atan2(float(p_p1[1]), float(p_p1[0])))
    ok_direct, _ = check_trajectory_collision_free(ik, [carry_rad, list(sol_p1.joints_rad)])
    assert not ok_direct

    # Staged carry -> high_forward -> R1 -> high_forward -> carry must pass
    ok_staged, reason = check_trajectory_collision_free(
        ik, [carry_rad, list(sol_stage.joints_rad), list(sol_r1.joints_rad), list(sol_stage.joints_rad), carry_rad]
    )
    assert ok_staged, reason
