"""Mock LiDAR ray-cast against the 3 × 3 m mock world (#203) — pure numpy."""
import math
from pathlib import Path

import numpy as np
import pytest

from numbat_mock.scan import World

WORLD = Path(__file__).resolve().parents[1] / "config" / "worlds" / "arena_3x3.yaml"


def test_ranges_to_the_walls_from_the_centre():
    w = World(WORLD)
    # floor x 0.5 … 3.52; y 0.5 … 3.5 + 3 cm slope (3.515 at x = 2); walls 2 cm thick start right after
    r = w.raycast(2.0, 2.0, 0.0, np.array([0.0, math.pi / 2, math.pi, -math.pi / 2]), 8.0)
    assert r == pytest.approx([1.52, 1.515, 1.5, 1.5], abs=0.03)


def test_no_hit_beyond_range():
    w = World(WORLD)
    assert np.isinf(w.raycast(2.0, 2.0, 0.0, np.array([0.0]), 1.0)[0])
