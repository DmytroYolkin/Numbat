"""Arena fit from a saved map and station marking (#203) — pure Python, no ROS graph."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from numbat_nav.arena_map import (GridMap, check_size, fit_arena, load_map, min_area_rect, set_floor_polygon)
from numbat_nav.map_tools import saver_command
from numbat_nav.stations import mean_pose, set_station_pose

REPO = Path(__file__).resolve().parents[4]
ARENA = REPO / "config" / "arena.yaml"


def grid_with_rect(size=(3.0, 3.0), yaw_deg=0.0, res=0.025, margin=0.6, gap=False) -> GridMap:
    """Free rotated rectangle centred at (0, 0), walls one cell thick, unknown elsewhere."""
    n = int(round((max(size) + 2 * margin) * 1.5 / res))
    occ = np.full((n, n), -1, np.int8)
    origin = (-n * res / 2, -n * res / 2, 0.0)
    g = GridMap(occ=occ, resolution=res, origin=origin)
    rows, cols = np.indices(occ.shape)
    xy = g.cell_to_world(rows.ravel(), cols.ravel())
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    lx = xy[:, 0] * c + xy[:, 1] * s
    ly = -xy[:, 0] * s + xy[:, 1] * c
    hx, hy = size[0] / 2, size[1] / 2
    inside = (np.abs(lx) < hx) & (np.abs(ly) < hy)
    wall = ~inside & (np.abs(lx) < hx + 1.5 * res) & (np.abs(ly) < hy + 1.5 * res)
    if gap:   # a hole in the right wall: the free floor outside must not count
        wall &= ~((lx > hx) & (np.abs(ly) < 0.1))
        outside = (lx > hx) & (lx < hx + 1.0) & (np.abs(ly) < 0.1)
        occ.ravel()[outside] = 0
    occ.ravel()[inside] = 0
    occ.ravel()[wall] = 100
    return g


@pytest.mark.parametrize("yaw", [0.0, 7.0, 33.0])
def test_fit_finds_3x3_floor(yaw):
    fit = fit_arena(grid_with_rect(yaw_deg=yaw))
    assert sorted(fit.sides_m) == pytest.approx([3.0, 3.0], abs=0.06)
    assert check_size(fit, {"x": 3.0, "y": 3.0}, 0.06) == []


def test_fit_reports_wrong_size():
    fit = fit_arena(grid_with_rect(size=(3.0, 3.2)))
    problems = check_size(fit, {"x": 3.0, "y": 3.0}, 0.05)
    assert len(problems) == 1 and "3.2" in problems[0]


def test_fit_leaks_through_a_wall_gap_and_says_so():
    fit = fit_arena(grid_with_rect(gap=True))
    assert max(fit.sides_m) > 3.5                      # the corridor outside got in
    assert check_size(fit, {"x": 3.0, "y": 3.0}, 0.05)  # → warning, not silent


def test_min_area_rect_of_rotated_square():
    a = math.radians(20)
    sq = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
    rot = sq @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    _, w, h, _ = min_area_rect(rot)
    assert sorted([w, h]) == pytest.approx([1.0, 2.0])


def test_mock_world_map_fits(tmp_path):
    world = REPO / "ros2_ws" / "src" / "numbat_mock" / "config" / "worlds" / "arena_3x3.yaml"
    fit = fit_arena(load_map(world), (1.5, 1.5))
    assert sorted(fit.sides_m) == pytest.approx([3.0, 3.025], abs=0.03)


def test_set_floor_polygon_keeps_comments():
    text = ARENA.read_text(encoding="utf-8")
    new = set_floor_polygon(text, np.array([[0, 0], [3, 0], [3, 3], [0, 3]], float))
    assert "floor_polygon_m: [[0.000, 0.000], [3.000, 0.000], [3.000, 3.000], [0.000, 3.000]]" in new
    assert new.count("\n") == text.count("\n")
    assert yaml.safe_load(new)["floor_polygon_m"][2] == [3.0, 3.0]


def test_set_station_pose_changes_only_that_line():
    text = ARENA.read_text(encoding="utf-8")
    orig = {s["name"]: s for s in yaml.safe_load(text)["stations"]}
    new = set_station_pose(text, "box_2", "docking_pose", 1.234, -0.5, 90.0)
    d = yaml.safe_load(new)
    st = {s["name"]: s for s in d["stations"]}
    assert st["box_2"]["docking_pose"] == {"x_m": 1.234, "y_m": -0.5, "yaw_deg": 90.0}
    assert st["box_2"]["pose"] == orig["box_2"]["pose"]
    assert st["box_3"]["docking_pose"] == orig["box_3"]["docking_pose"]
    changed = [(a, b) for a, b in zip(text.splitlines(), new.splitlines()) if a != b]
    assert len(changed) == 1


def test_set_station_pose_unknown_station():
    with pytest.raises(KeyError):
        set_station_pose(ARENA.read_text(encoding="utf-8"), "box_9", "pose", 0, 0, 0)


def test_mean_pose_wraps_yaw():
    x, y, yaw = mean_pose([(0, 0, math.pi - 0.01), (2, 2, -math.pi + 0.01)])
    assert (x, y) == (1, 1)
    assert abs(abs(yaw) - math.pi) < 1e-6


def test_saver_command():
    stem = Path("/m/arena")
    cmd = saver_command(stem, 10.0)
    assert cmd[:4] == ["ros2", "run", "nav2_map_server", "map_saver_cli"] and str(stem) in cmd
