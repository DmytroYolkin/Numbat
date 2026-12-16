"""Run without ROS using python -m unittest discover -s tools/live_nav."""
import math
import unittest

import numpy as np

from arena_geometry import anchored_pose, _build_costmap, _plan_avoidance_path, _segment_clear, item_range, map_quality


class ArenaTest(unittest.TestCase):
    def setUp(self):
        self.grid = np.zeros((122, 122), np.int8)
        self.grid[[0, -1], :] = self.grid[:, [0, -1]] = 100
        self.meta = dict(res=0.025, ox=0.0, oy=0.0)

    def test_anchored_motion_rotates_delta_and_wraps_heading(self):
        pose = anchored_pose((1.0, 2.0, math.pi / 2), (5.0, 3.0, math.pi),
                             (4.5, 3.0, -math.pi + 0.1))
        np.testing.assert_allclose(pose, (1.0, 2.5, math.pi / 2 + 0.1))

    def test_map_requires_observed_floor_and_surrounding_walls(self):
        self.assertTrue(map_quality(self.grid, 0.025)["ready"])
        self.grid[:, -1] = -1
        self.grid[0, :] = -1
        self.assertFalse(map_quality(self.grid, 0.025)["ready"])
        self.grid[:] = -1
        self.grid[50:70, 50:70] = 0
        self.assertFalse(map_quality(self.grid, 0.025)["ready"])

    def test_no_unknown_shortcuts_or_goal_snapping(self):
        start = (0.5, 1.5)
        self.grid[:, 60] = -1
        for goal in [(2.5, 1.5), (1.51, 1.5), (0.1, 1.5), (-0.01, 1.5)]:
            self.assertIsNone(_plan_avoidance_path(start, goal, [], self.grid, self.meta))

    def test_no_cutting_a_blocked_corner(self):
        grid = np.zeros((2, 2), bool)
        grid[0, 1] = True
        self.assertFalse(_segment_clear((0.01, 0.01), (0.04, 0.04), grid, self.meta))

    def test_no_shrinking_clearance_in_a_narrow_gap(self):
        self.grid[:, 60] = 100
        self.grid[53:68, 60] = 0
        self.assertIsNone(_plan_avoidance_path((0.5, 1.5), (2.5, 1.5), [], self.grid, self.meta))

    def test_avoidance_stays_clear_and_reaches_exact_goal(self):
        start, goal = (0.5, 1.5), (2.511, 1.53)
        items = [(1.5, 1.5)]
        path = _plan_avoidance_path(start, goal, items, self.grid, self.meta)
        self.assertEqual(path[-1], goal)
        blocked = _build_costmap(self.grid, self.meta, items)[0]
        for a, b in zip([start] + path, path):
            self.assertTrue(_segment_clear(a, b, blocked, self.meta))


class DepthTest(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[487, 0, 314], [0, 487, 218], [0, 0, 1]], float)
        self.box = (290, 381, 338, 417)

    def estimate(self, depth):
        return item_range(self.box, self.k, depth, 640, 480)

    def test_axial_depth_is_not_slant_range(self):
        d = self.estimate(np.full((480, 640), 0.445))
        self.assertEqual(d.source, "depth")
        self.assertAlmostEqual(d.optical_z, 0.445)
        self.assertAlmostEqual(d.forward, 0.451, places=3)

    def test_floor_fallback_rejects_background_and_sparse_samples(self):
        depth = np.full((480, 640), np.nan)
        depth[400, 310] = 1.0
        for arr in [None, depth, np.full_like(depth, 1.65)]:
            d = self.estimate(arr)
            self.assertEqual(d.source, "floor")
            self.assertAlmostEqual(d.forward, 0.174 / math.tan(math.atan(199 / 487) - 0.038))

    def test_no_fabricated_range_for_clipped_or_high_box(self):
        for box in [(270, 450, 340, 480), (210, 80, 240, 110)]:
            self.assertIsNone(item_range(box, self.k, None, 640, 480))


if __name__ == "__main__":
    unittest.main()
