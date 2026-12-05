"""Coverage search on 3 test maps (#27): every reachable floor cell is seen (NAV-05)."""
import math

import numpy as np
import pytest
from maps import MAPS, RES, START, arena

from numbat_search_planner import core


def simulate(grid, max_range, start=START, limit=300):
    cov = core.Coverage(grid, core.Params(view=core.View(max_range_m=max_range)))
    x, y, yaw = start
    cov.mark(x, y, yaw)
    poses = []
    while len(poses) < limit:
        nxt = cov.next_lookout((x, y))
        if nxt is None:
            break
        x, y, yaw = nxt
        poses.append(nxt)
        assert cov.mark(x, y, yaw) > 0, "every lookout must reveal new floor"
    return cov, poses, (x, y)


@pytest.mark.parametrize("name", sorted(MAPS))
@pytest.mark.parametrize("max_range", [2.5, 1.0])
def test_full_coverage(name, max_range):
    cov, poses, robot = simulate(MAPS[name], max_range)
    floor = cov.floor(robot)
    assert not cov.unviewable.any(), "every reachable floor cell is viewable on these maps"
    assert (cov.seen & floor).sum() == floor.sum()          # 100 % of reachable cells
    assert cov.ratio(robot) == 1.0
    assert cov.next_lookout(robot) is None                  # "all reachable floor checked"


@pytest.mark.parametrize("name", sorted(MAPS))
def test_lookouts_are_safe_robot_positions(name):
    g = MAPS[name]
    _, poses, _ = simulate(g, 2.5)
    clearance = core.Params(view=core.View()).robot_radius_m + core.Params(view=core.View()).margin_m
    walls = np.argwhere(g.blocked)
    for x, y, _ in poses:
        wx, wy = (walls[:, 1] + 0.5) * RES, (walls[:, 0] + 0.5) * RES
        assert np.min(np.hypot(wx - x, wy - y)) >= clearance - RES


def test_smaller_range_needs_more_lookouts():
    _, far, _ = simulate(MAPS["one_wall"], 2.5)
    _, near, _ = simulate(MAPS["one_wall"], 1.0)
    assert len(near) > len(far)


def test_nearest_unseen_first():
    """From the start corner, the first lookout looks at nearby floor, not the far corner."""
    cov = core.Coverage(MAPS["empty"], core.Params(view=core.View(max_range_m=1.0)))
    cov.mark(*START)
    x, y, _ = cov.next_lookout(START[:2])
    assert math.hypot(x - START[0], y - START[1]) < 1.5


def test_coverage_kept_until_reset():
    cov, _, robot = simulate(MAPS["empty"], 2.5)
    assert cov.next_lookout(robot) is None                  # second delivery: nothing new to search
    cov.reset()
    assert cov.ratio(robot) == 0.0 and cov.next_lookout(robot) is not None


def test_closed_room_is_not_reachable_floor():
    g = arena([(1.0, 1.0, 3.0, 1.05), (1.0, 2.95, 3.0, 3.0), (1.0, 1.0, 1.05, 3.0), (2.95, 1.0, 3.0, 3.0)])
    cov, _, robot = simulate(g, 2.5)
    floor = cov.floor(robot)
    r, c = g.cell(2.0, 2.0)
    assert not floor[r, c]                                  # inside the closed room
    assert cov.ratio(robot) == 1.0


def test_unviewable_cell_excluded():
    """A pocket narrower than the robot that the camera cannot look into is unviewable, not a dead loop."""
    # 10 cm wide, 1 m deep slot in the top wall, opening facing down: only visible almost straight on
    g = arena([(1.0, 2.9, 1.95, 4.0), (2.05, 2.9, 3.0, 4.0)])
    cov, poses, robot = simulate(g, 2.5)
    assert len(poses) < 300
    assert cov.next_lookout(robot) is None and cov.ratio(robot) == 1.0


def test_visibility_respects_walls_fov_and_range():
    g = arena([(2.0, 0.0, 2.05, 4.0)])                      # full-height wall at x = 2
    v = core.visible(g, 1.0, 2.0, 0.0, core.View(max_range_m=3.0))
    assert v[g.cell(1.8, 2.0)] and not v[g.cell(2.5, 2.0)]  # behind the wall
    assert not v[g.cell(1.1, 2.0)]                          # inside 0.3 m blind zone
    assert not v[g.cell(1.0, 3.0)]                          # 90° to the side, outside ±34° FoV
    assert v[g.cell(2.0, 2.0)]                              # the wall face itself is seen
