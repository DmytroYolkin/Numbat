"""Approach-pose selection (NAV-11, context/01 §6 phase 3). Pure numpy, no ROS.

Given a target's map position, an occupancy grid and the pick-zone polygon (base_footprint frame,
config/robot.yaml), find a parking pose of the robot that puts the target inside the pick zone:

  for each candidate heading θ:  robot = target − R(θ) · anchor      (anchor = pick-zone centroid)
  keep the pose if                - the robot footprint (+ margin) is free of walls and other targets,
                                  - the pose is reachable from the robot through free space,
                                  - the target lies inside the pick zone (true by construction),
                                  - for a re-park: θ differs from every earlier attempt by ≥ min_side_change.
  pick the pose with the most clearance (capped), then the shortest straight-line travel.

No geometry is hardcoded: footprint, pick zone and every threshold are inputs.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class Grid:
    """Occupancy grid in the map frame. data[row, col]: -1 unknown, 0..100 occupancy/cost."""

    data: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float
    occupied_threshold: int = 65  # map_server occupied_thresh 0.65; costmap lethal = 100, inscribed = 99
    unknown_is_occupied: bool = True

    @property
    def blocked(self) -> np.ndarray:
        b = self.data >= self.occupied_threshold
        return b | (self.data < 0) if self.unknown_is_occupied else b

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return int(math.floor((y - self.origin_y) / self.resolution)), int(math.floor((x - self.origin_x) / self.resolution))

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < self.data.shape[0] and 0 <= c < self.data.shape[1]

    def cells_blocked(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Per point: blocked, or outside the map (counts as blocked)."""
        rows = np.floor((ys - self.origin_y) / self.resolution).astype(int)
        cols = np.floor((xs - self.origin_x) / self.resolution).astype(int)
        out = (rows < 0) | (cols < 0) | (rows >= self.data.shape[0]) | (cols >= self.data.shape[1])
        res = np.ones(xs.shape, dtype=bool)
        ok = ~out
        res[ok] = self.blocked[rows[ok], cols[ok]]
        return res


@dataclass(frozen=True)
class Footprint:
    """Robot outline in base_footprint (x forward, y left), as a rectangle: x in [x_min, x_max], y in [y_min, y_max]."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @classmethod
    def centred(cls, length: float, width: float, x_offset: float = 0.0) -> "Footprint":
        return cls(x_offset - length / 2, x_offset + length / 2, -width / 2, width / 2)

    @property
    def inscribed_radius(self) -> float:
        return min(self.x_max, -self.x_min, self.y_max, -self.y_min)


@dataclass
class Params:
    pick_zone: Sequence[Point]                # polygon in base_footprint, metres
    footprint: Footprint
    margin_m: float = 0.10                    # ≥ 10 cm from walls (NAV-07 clearance; tune in #37)
    object_margin_m: float = 0.05             # clearance to other remembered targets
    other_object_radius_m: float = 0.06       # half of the largest object (screwdriver/glue stick ≤ 120 mm)
    clearance_cap_m: float = 0.30             # more clearance than this does not rank higher
    clearance_step_m: float = 0.05
    headings: int = 36                        # candidate headings around the target (every 10°)
    min_side_change_deg: float = 90.0         # re-park "from another side"
    max_attempts: int = 3                     # first approach + max_repark_attempts (robot.yaml: 2)
    check_reachability: bool = True
    target_clear_radius_m: float = 0.06       # the costmap's depth layer marks the target itself: ignore it


@dataclass
class Result:
    success: bool
    reason: str = ""
    x: float = float("nan")
    y: float = float("nan")
    yaw: float = float("nan")
    clearance_m: float = float("nan")
    candidates_checked: int = 0
    rejected: dict = field(default_factory=dict)


def polygon_centroid(poly: Sequence[Point]) -> Point:
    """Area centroid of a simple polygon (shoelace)."""
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(poly, list(poly[1:]) + [poly[0]]):
        cross = x1 * y2 - x2 * y1
        a += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(a) < 1e-12:
        raise ValueError("pick-zone polygon has zero area")
    return cx / (3 * a), cy / (3 * a)


def point_in_polygon(x: float, y: float, poly: Sequence[Point]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def to_base(px: float, py: float, rx: float, ry: float, ryaw: float) -> Point:
    """Map point → base_footprint of a robot at (rx, ry, ryaw)."""
    dx, dy = px - rx, py - ry
    c, s = math.cos(ryaw), math.sin(ryaw)
    return c * dx + s * dy, -s * dx + c * dy


def footprint_points(fp: Footprint, margin: float, step: float) -> np.ndarray:
    """Points covering the footprint grown by margin (base frame), spaced ≤ step."""
    x0, x1, y0, y1 = fp.x_min - margin, fp.x_max + margin, fp.y_min - margin, fp.y_max + margin
    nx = max(2, int(math.ceil((x1 - x0) / step)) + 1)
    ny = max(2, int(math.ceil((y1 - y0) / step)) + 1)
    xs, ys = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def footprint_free(grid: Grid, fp: Footprint, x: float, y: float, yaw: float, margin: float) -> bool:
    pts = footprint_points(fp, margin, grid.resolution / 2)
    c, s = math.cos(yaw), math.sin(yaw)
    mx = x + c * pts[:, 0] - s * pts[:, 1]
    my = y + s * pts[:, 0] + c * pts[:, 1]
    return not grid.cells_blocked(mx, my).any()


def footprint_hits_objects(fp: Footprint, x: float, y: float, yaw: float, objects: Sequence[Point], radius: float) -> bool:
    """True if any other object (circle) intersects the footprint rectangle."""
    for ox, oy in objects:
        bx, by = to_base(ox, oy, x, y, yaw)
        dx = max(fp.x_min - bx, 0.0, bx - fp.x_max)
        dy = max(fp.y_min - by, 0.0, by - fp.y_max)
        if math.hypot(dx, dy) < radius:
            return True
    return False


def reachable_mask(grid: Grid, start: Point, radius: float) -> np.ndarray:
    """Cells whose centre the robot (disc of `radius`) can reach from start through free space (4-connected)."""
    blocked = grid.blocked
    k = int(math.ceil(radius / grid.resolution))
    inflated = blocked.copy()
    rows, cols = blocked.shape
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            if (dr * dr + dc * dc) * grid.resolution ** 2 > radius * radius:
                continue
            src = blocked[max(0, -dr):rows - max(0, dr), max(0, -dc):cols - max(0, dc)]
            inflated[max(0, dr):rows - max(0, -dr), max(0, dc):cols - max(0, -dc)] |= src
    seen = np.zeros_like(blocked)
    r0, c0 = grid.cell(*start)
    if not grid.inside(r0, c0) or inflated[r0, c0]:
        return seen
    q = deque([(r0, c0)])
    seen[r0, c0] = True
    while q:
        r, c = q.popleft()
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < rows and 0 <= nc < cols and not seen[nr, nc] and not inflated[nr, nc]:
                seen[nr, nc] = True
                q.append((nr, nc))
    return seen


def clear_disc(grid: Grid, centre: Point, radius: float) -> Grid:
    """Copy of the grid with cells whose centre lies within radius of centre set free (the target's own cells)."""
    if radius <= 0:
        return grid
    rows, cols = np.indices(grid.data.shape)
    xs = grid.origin_x + (cols + 0.5) * grid.resolution
    ys = grid.origin_y + (rows + 0.5) * grid.resolution
    data = grid.data.copy()
    data[(xs - centre[0]) ** 2 + (ys - centre[1]) ** 2 <= radius * radius] = 0
    return Grid(data, grid.resolution, grid.origin_x, grid.origin_y, grid.occupied_threshold, grid.unknown_is_occupied)


def angle_diff(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def select_pose(grid: Grid, target: Point, params: Params, *, robot: Point | None = None,
                previous_yaws: Sequence[float] = (), other_objects: Sequence[Point] = (),
                attempt: int = 0) -> Result:
    """Best parking pose for one target; see module docstring."""
    if attempt >= params.max_attempts:
        return Result(False, f"attempt {attempt} exceeds max {params.max_attempts - 1} re-parks")
    if len(params.pick_zone) < 3:
        return Result(False, "pick zone needs at least 3 points")
    ax, ay = polygon_centroid(params.pick_zone)
    grid = clear_disc(grid, target, params.target_clear_radius_m)
    reach = None
    if params.check_reachability and robot is not None:
        reach = reachable_mask(grid, robot, params.footprint.inscribed_radius)
        if not reach.any():
            return Result(False, "robot pose is not in free space")
    rejected = {"side": 0, "collision": 0, "object": 0, "unreachable": 0, "pick_zone": 0}
    best: tuple | None = None
    min_change = math.radians(params.min_side_change_deg)
    for i in range(params.headings):
        yaw = -math.pi + 2 * math.pi * i / params.headings
        if any(angle_diff(yaw, p) < min_change - 1e-9 for p in previous_yaws):
            rejected["side"] += 1
            continue
        c, s = math.cos(yaw), math.sin(yaw)
        x = target[0] - (c * ax - s * ay)
        y = target[1] - (s * ax + c * ay)
        if not point_in_polygon(*to_base(target[0], target[1], x, y, yaw), params.pick_zone):
            rejected["pick_zone"] += 1
            continue
        if not footprint_free(grid, params.footprint, x, y, yaw, params.margin_m):
            rejected["collision"] += 1
            continue
        if footprint_hits_objects(params.footprint, x, y, yaw, other_objects,
                                  params.other_object_radius_m + params.object_margin_m):
            rejected["object"] += 1
            continue
        if reach is not None:
            r, col = grid.cell(x, y)
            if not grid.inside(r, col) or not reach[r, col]:
                rejected["unreachable"] += 1
                continue
        clearance = params.margin_m
        while clearance + params.clearance_step_m <= params.clearance_cap_m + 1e-9 and footprint_free(
                grid, params.footprint, x, y, yaw, clearance + params.clearance_step_m):
            clearance += params.clearance_step_m
        travel = math.hypot(x - robot[0], y - robot[1]) if robot is not None else 0.0
        key = (-round(clearance, 6), travel, i)
        if best is None or key < best[0]:
            best = (key, x, y, yaw, clearance)
    checked = params.headings
    if best is None:
        reasons = ", ".join(f"{k} {v}" for k, v in rejected.items() if v)
        return Result(False, f"no collision-free pose ({reasons})", candidates_checked=checked, rejected=rejected)
    _, x, y, yaw, clearance = best
    return Result(True, "", x, y, yaw, clearance, checked, rejected)


def grid_from_occupancy(width: int, height: int, resolution: float, origin: Point, data: Sequence[int], **kw) -> Grid:
    """nav_msgs/OccupancyGrid fields (row-major, row 0 = lowest y) → Grid."""
    arr = np.asarray(data, dtype=np.int16).reshape(height, width)
    return Grid(arr, resolution, origin[0], origin[1], **kw)
