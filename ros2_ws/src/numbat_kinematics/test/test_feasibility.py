"""Unit tests for the #139 grasp-feasibility map and pick_zone_polygon_m."""
from __future__ import annotations

import copy
import math

import numpy as np
from numbat_config import load_file
from numbat_config.loader import validate_data

from numbat_kinematics.feasibility import (
    _bf_to_arm_frame_matrix,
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
    summary = run_feasibility(out_dir=tmp_path, bumper_clearance_m=0.020, step_m=0.010)
    poly = summary["pick_zone_polygon_m"]
    regions = summary["test_regions"]

    assert len(poly) >= 3
    assert len(regions) == 9
    assert all(pt[0] >= summary["min_x_m"] - 1e-9 for pt in poly)
    assert summary["combined_all_yaw_cm2"] > 20.0

    # Validate polygon against robot.schema.json
    robot = copy.deepcopy(load_file("robot"))
    robot["arm"]["pick_zone_polygon_m"] = poly
    assert validate_data("robot", robot) == []

    # Every region R1..R9 and every polygon vertex must solve all 12 relative yaws for every class
    ik = TopDownIK.from_robot_config(robot)
    T_arm_bf = _bf_to_arm_frame_matrix(ik)
    yaws_rel = [math.radians(d) for d in range(-90, 90, 15)]

    test_points = [(r["x_m"], r["y_m"]) for r in regions] + [(p[0], p[1]) for p in poly]
    for cls_name, z_m in summary["class_grasp_heights_m"].items():
        for x_bf, y_bf in test_points:
            p_arm = T_arm_bf @ np.array([x_bf, y_bf, z_m, 1.0])
            bearing = math.atan2(float(p_arm[1]), float(p_arm[0]))
            for w_rel in yaws_rel:
                sol = ik.solve(float(p_arm[0]), float(p_arm[1]), float(p_arm[2]), bearing + w_rel)
                assert abs(sol.joints_rad[4]) <= math.radians(155.0), (cls_name, x_bf, y_bf)
