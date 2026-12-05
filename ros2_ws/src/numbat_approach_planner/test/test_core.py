"""Approach-pose selection on synthetic grids (#29): free space, wall, corner, re-park, objects, failures."""
import math

import numpy as np
import pytest

from numbat_approach_planner import core

RES = 0.05
# Test fixture geometry, NOT the robot's (pick zone is TBD until #21): zone 0.25..0.40 m ahead, ±8 cm.
ZONE = [(0.25, -0.08), (0.40, -0.08), (0.40, 0.08), (0.25, 0.08)]
FOOTPRINT = core.Footprint.centred(0.322, 0.220)


def arena(size_m=4.0, inner=()):
    """Walled square arena; inner = [(x0, y0, x1, y1)] extra wall rectangles in metres."""
    n = int(round(size_m / RES))
    data = np.zeros((n, n), dtype=np.int16)
    data[0, :] = data[-1, :] = data[:, 0] = data[:, -1] = 100
    for x0, y0, x1, y1 in inner:
        data[int(y0 / RES):int(math.ceil(y1 / RES)), int(x0 / RES):int(math.ceil(x1 / RES))] = 100
    return core.Grid(data, RES, 0.0, 0.0)


def params(**kw):
    return core.Params(pick_zone=ZONE, footprint=FOOTPRINT, **kw)


def assert_valid(grid, target, r, p, objects=()):
    assert r.success, r.reason
    bx, by = core.to_base(*target, r.x, r.y, r.yaw)
    assert core.point_in_polygon(bx, by, p.pick_zone), "target must be inside the pick zone"
    assert core.footprint_free(core.clear_disc(grid, target, p.target_clear_radius_m), p.footprint, r.x, r.y, r.yaw,
                               p.margin_m)
    assert not core.footprint_hits_objects(p.footprint, r.x, r.y, r.yaw, objects, p.other_object_radius_m)


def test_free_space():
    g, p, target = arena(), params(), (2.0, 2.0)
    r = core.select_pose(g, target, p, robot=(1.0, 1.0))
    assert_valid(g, target, r, p)
    assert r.clearance_m == pytest.approx(p.clearance_cap_m)
    # nearest of the max-clearance poses: robot comes from the (1, 1) side
    assert math.hypot(r.x - 1.0, r.y - 1.0) < math.hypot(2.0 - 1.0, 2.0 - 1.0)


def test_near_wall_faces_the_wall():
    g, p, target = arena(), params(), (0.25, 2.0)   # 20 cm from the inner face of the wall
    r = core.select_pose(g, target, p, robot=(2.0, 2.0))
    assert_valid(g, target, r, p)
    assert r.x > target[0]                          # robot cannot stand between wall and target
    assert abs(core.angle_diff(r.yaw, math.pi)) < math.radians(60)


def test_corner():
    g, p, target = arena(), params(), (0.25, 0.25)
    r = core.select_pose(g, target, p, robot=(2.0, 2.0))
    assert_valid(g, target, r, p)
    assert r.x > target[0] and r.y > target[1]      # parked diagonally out of the corner


def test_repark_uses_another_side_max_two():
    g, p, target = arena(), params(max_attempts=3), (2.0, 2.0)
    yaws = []
    for attempt in range(3):
        r = core.select_pose(g, target, p, robot=(1.0, 1.0), previous_yaws=yaws, attempt=attempt)
        assert_valid(g, target, r, p)
        assert all(core.angle_diff(r.yaw, y) >= math.radians(p.min_side_change_deg) - 1e-6 for y in yaws)
        yaws.append(r.yaw)
    r = core.select_pose(g, target, p, robot=(1.0, 1.0), previous_yaws=yaws, attempt=3)
    assert not r.success and "exceeds" in r.reason


def test_repark_tight_to_wall_fails_cleanly():
    """20 cm from a wall only wall-facing headings fit: no second side ≥ 90° away → clear failure."""
    g, p, target = arena(), params(), (0.25, 2.0)
    first = core.select_pose(g, target, p, robot=(2.0, 2.0))
    assert first.success
    second = core.select_pose(g, target, p, robot=(2.0, 2.0), previous_yaws=[first.yaw], attempt=1)
    assert not second.success
    assert second.rejected["side"] > 0 and second.rejected["collision"] > 0


def test_repark_near_wall_uses_side_along_the_wall():
    g, p, target = arena(), params(), (0.40, 2.0)
    first = core.select_pose(g, target, p, robot=(2.0, 2.0))
    second = core.select_pose(g, target, p, robot=(2.0, 2.0), previous_yaws=[first.yaw], attempt=1)
    assert_valid(g, target, second, p)
    assert core.angle_diff(first.yaw, second.yaw) >= math.radians(90) - 1e-6


def test_other_object_blocks_best_pose():
    g, p, target = arena(), params(), (2.0, 2.0)
    free = core.select_pose(g, target, p, robot=(1.0, 1.0))
    blocker = (free.x, free.y)                      # an eraser exactly where the robot wanted to park
    r = core.select_pose(g, target, p, robot=(1.0, 1.0), other_objects=[blocker])
    assert_valid(g, target, r, p, objects=[blocker])
    assert math.hypot(r.x - free.x, r.y - free.y) > 0.1


def test_narrow_slot_fails_with_reason():
    # target at the end of a 30 cm wide dead-end slot: the 22 cm wide robot + 2 × 10 cm margin cannot enter
    g = arena(inner=[(1.0, 1.85, 3.0, 1.9), (1.0, 2.2, 3.0, 2.25), (0.9, 1.85, 1.0, 2.25)])
    r = core.select_pose(g, (1.1, 2.05), params(), robot=(3.5, 3.5))
    assert not r.success
    assert r.reason.startswith("no collision-free pose") and "collision" in r.reason


def test_unreachable_closed_room():
    g = arena(inner=[(1.0, 1.0, 3.0, 1.05), (1.0, 2.95, 3.0, 3.0), (1.0, 1.0, 1.05, 3.0), (2.95, 1.0, 3.0, 3.0)])
    r = core.select_pose(g, (2.0, 2.0), params(), robot=(0.5, 0.5))
    assert not r.success and "unreachable" in r.reason
    assert core.select_pose(g, (2.0, 2.0), params(check_reachability=False), robot=(0.5, 0.5)).success


def test_target_marked_in_costmap_is_ignored():
    g = arena()
    g.data[int(2.0 / RES) - 1:int(2.0 / RES) + 1, int(2.0 / RES) - 1:int(2.0 / RES) + 1] = 100  # depth layer marks it
    r = core.select_pose(g, (2.0, 2.0), params(), robot=(1.0, 1.0))
    assert r.success, r.reason


def test_unknown_cells_count_as_blocked():
    g = arena()
    data = g.data.copy()
    data[:, : int(1.5 / RES)] = -1
    unknown = core.Grid(data, RES, 0.0, 0.0)
    r = core.select_pose(unknown, (1.8, 2.0), params(), robot=(3.0, 2.0))
    assert r.success and r.x - FOOTPRINT.inscribed_radius > 1.5


def test_geometry_comes_from_inputs():
    """Same scene, bigger pick-zone offset → robot parks further away (no hardcoded geometry)."""
    g, target = arena(), (2.0, 2.0)
    near = core.select_pose(g, target, params(), robot=(1.0, 1.0))
    far_zone = [(x + 0.2, y) for x, y in ZONE]
    far = core.select_pose(g, target, core.Params(pick_zone=far_zone, footprint=FOOTPRINT), robot=(1.0, 1.0))
    d_near = math.hypot(near.x - target[0], near.y - target[1])
    d_far = math.hypot(far.x - target[0], far.y - target[1])
    assert d_far == pytest.approx(d_near + 0.2, abs=1e-6)


def test_polygon_helpers():
    assert core.polygon_centroid(ZONE) == pytest.approx((0.325, 0.0))
    assert core.point_in_polygon(0.3, 0.0, ZONE) and not core.point_in_polygon(0.2, 0.0, ZONE)
    with pytest.raises(ValueError):
        core.polygon_centroid([(0, 0), (1, 1), (2, 2)])
