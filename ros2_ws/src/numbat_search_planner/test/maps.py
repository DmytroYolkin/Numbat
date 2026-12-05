"""Three test arenas (4 × 4 m, 5 cm cells) for the coverage tests (#27)."""
import math

import numpy as np

from numbat_search_planner import core

RES = 0.05


def arena(inner=(), size_m=4.0):
    n = int(round(size_m / RES))
    data = np.zeros((n, n), dtype=np.int16)
    data[0, :] = data[-1, :] = data[:, 0] = data[:, -1] = 100
    for x0, y0, x1, y1 in inner:
        data[int(round(y0 / RES)):int(round(y1 / RES)), int(round(x0 / RES)):int(round(x1 / RES))] = 100
    return core.Grid(data, RES, 0.0, 0.0)


MAPS = {
    # empty arena
    "empty": arena(),
    # one inner wall from the bottom wall up to 2.5 m (context/01 §4.2: 1–2 inner walls)
    "one_wall": arena([(1.6, 0.0, 1.7, 2.5)]),
    # two inner walls forming an S with 0.8 m corridors
    "two_walls": arena([(1.3, 0.0, 1.4, 3.2), (2.6, 0.8, 2.7, 4.0)]),
}
START = (0.5, 0.5, 0.0)
