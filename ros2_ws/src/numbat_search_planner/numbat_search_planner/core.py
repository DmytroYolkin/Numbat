"""Coverage search (NAV-05, context/01 §6 phase 2). Pure numpy, no ROS.

Reachable floor  = free cells connected to the robot's cell (objects may lie right next to a wall).
Robot positions  = free cells after growing obstacles by the robot's inscribed radius + margin, in the
                   robot's connected component.
Seen             = floor cells inside the camera's view (min..max range, ±hfov/2, line of sight) from a
                   pose where a frame was actually processed (the node marks from each /detections frame).

Next lookout ("nearest unseen first"):
  1. take the unseen reachable floor cell nearest to the robot along free space;
  2. candidate lookouts = robot positions on a lattice that see that cell (heading pointed at it);
  3. of the k nearest candidates (travel distance), take the one revealing the most unseen cells.
  A cell that no candidate can see is marked unviewable and excluded from the coverage ratio.
  No unseen viewable cell left → "all reachable floor checked" (has_lookout = false → phase 6).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    data: np.ndarray            # row 0 = lowest y; -1 unknown, 0..100
    resolution: float
    origin_x: float
    origin_y: float
    occupied_threshold: int = 65

    @property
    def blocked(self) -> np.ndarray:
        return (self.data >= self.occupied_threshold) | (self.data < 0)

    def cell(self, x: float, y: float) -> tuple[int, int]:
        return int(math.floor((y - self.origin_y) / self.resolution)), int(math.floor((x - self.origin_x) / self.resolution))

    def centre(self, r: int, c: int) -> tuple[float, float]:
        return self.origin_x + (c + 0.5) * self.resolution, self.origin_y + (r + 0.5) * self.resolution

    def inside(self, r: int, c: int) -> bool:
        return 0 <= r < self.data.shape[0] and 0 <= c < self.data.shape[1]


@dataclass
class View:
    min_range_m: float = 0.3      # depth blind below 0.3 m (robot.yaml sensors.depth.min_range_m)
    max_range_m: float = 3.0      # = tested detector distance for the requested classes (models.yaml)
    hfov_deg: float = 67.9        # robot.yaml sensors.depth.fov_deg.horizontal
    camera_x_m: float = 0.0       # camera ahead of base_footprint


@dataclass
class Params:
    view: View
    robot_radius_m: float = 0.11          # inscribed radius of the 322 × 220 mm base
    margin_m: float = 0.10                # ≥ 10 cm from walls (NAV-07)
    lookout_spacing_m: float = 0.25       # candidate lattice
    k_nearest: int = 15                   # nearest candidates compared on gain
    min_gain_cells: int = 1


def inflate(mask: np.ndarray, radius_cells: float) -> np.ndarray:
    k = int(math.ceil(radius_cells))
    out = mask.copy()
    rows, cols = mask.shape
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            if dr * dr + dc * dc > radius_cells * radius_cells:
                continue
            src = mask[max(0, -dr):rows - max(0, dr), max(0, -dc):cols - max(0, dc)]
            out[max(0, dr):rows - max(0, -dr), max(0, dc):cols - max(0, -dc)] |= src
    return out


def bfs(free: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Path length in cells (8-connected, diagonal = √2) over free cells; inf where unreachable."""
    dist = np.full(free.shape, np.inf)
    if not (0 <= start[0] < free.shape[0] and 0 <= start[1] < free.shape[1]) or not free[start]:
        return dist
    # Dijkstra with two step costs is cheap on arena-size grids
    import heapq
    dist[start] = 0.0
    heap = [(0.0, start)]
    steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
    rows, cols = free.shape
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if d > dist[r, c]:
            continue
        for dr, dc, w in steps:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and free[nr, nc] and d + w < dist[nr, nc]:
                if dr and dc and not (free[r + dr, c] and free[r, c + dc]):
                    continue  # no corner cutting
                dist[nr, nc] = d + w
                heapq.heappush(heap, (d + w, (nr, nc)))
    return dist


def nearest_free(free: np.ndarray, start: tuple[int, int], max_cells: int = 20) -> tuple[int, int] | None:
    """Closest free cell to start (for a robot pose that sits in the inflated band)."""
    if 0 <= start[0] < free.shape[0] and 0 <= start[1] < free.shape[1] and free[start]:
        return start
    rr, cc = np.nonzero(free)
    if len(rr) == 0:
        return None
    d = (rr - start[0]) ** 2 + (cc - start[1]) ** 2
    i = int(np.argmin(d))
    return (int(rr[i]), int(cc[i])) if d[i] <= max_cells * max_cells else None


def visible(grid: Grid, x: float, y: float, yaw: float, view: View, *, ignore_fov: bool = False) -> np.ndarray:
    """Boolean mask of cells seen from a robot pose: range, horizontal FoV, line of sight through free cells."""
    cx, cy = x + view.camera_x_m * math.cos(yaw), y + view.camera_x_m * math.sin(yaw)
    res = grid.resolution
    rows, cols = grid.data.shape
    r0, c0 = grid.cell(cx - view.max_range_m, cy - view.max_range_m)
    r1, c1 = grid.cell(cx + view.max_range_m, cy + view.max_range_m)
    r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, rows - 1), min(c1, cols - 1)
    out = np.zeros(grid.data.shape, dtype=bool)
    if r0 > r1 or c0 > c1:
        return out
    rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    px = grid.origin_x + (cc + 0.5) * res
    py = grid.origin_y + (rr + 0.5) * res
    dx, dy = px - cx, py - cy
    dist = np.hypot(dx, dy)
    sel = (dist >= view.min_range_m) & (dist <= view.max_range_m)
    if not ignore_fov:
        ang = np.abs(np.arctan2(np.sin(np.arctan2(dy, dx) - yaw), np.cos(np.arctan2(dy, dx) - yaw)))
        sel &= ang <= math.radians(view.hfov_deg) / 2
    rr, cc, dx, dy, dist = rr[sel], cc[sel], dx[sel], dy[sel], dist[sel]
    if len(rr) == 0:
        return out
    blocked = grid.blocked
    n = int(math.ceil(view.max_range_m / (res / 2)))
    t = (np.arange(1, n) / n)[None, :]                          # samples strictly between camera and cell
    sx = cx + dx[:, None] * t
    sy = cy + dy[:, None] * t
    # keep only samples before the cell itself (exclude the last half cell so walls can be seen)
    valid = (dist[:, None] * t) < (dist[:, None] - res * 0.5)
    sr = np.floor((sy - grid.origin_y) / res).astype(int).clip(0, rows - 1)
    sc = np.floor((sx - grid.origin_x) / res).astype(int).clip(0, cols - 1)
    hit = (blocked[sr, sc] & valid).any(axis=1)
    out[rr[~hit], cc[~hit]] = True
    return out


def line_of_sight(grid: Grid, x0: float, y0: float, x1: float, y1: float) -> bool:
    """No blocked cell on the segment, excluding the last half cell (same rule as visible())."""
    dist = math.hypot(x1 - x0, y1 - y0)
    n = max(1, int(math.ceil(dist / (grid.resolution / 2))))
    t = np.arange(1, n) / n
    t = t[dist * t < dist - grid.resolution * 0.5]
    if len(t) == 0:
        return True
    rows, cols = grid.data.shape
    sr = np.floor((y0 + (y1 - y0) * t - grid.origin_y) / grid.resolution).astype(int).clip(0, rows - 1)
    sc = np.floor((x0 + (x1 - x0) * t - grid.origin_x) / grid.resolution).astype(int).clip(0, cols - 1)
    return not grid.blocked[sr, sc].any()


class Coverage:
    """Coverage state kept across deliveries, reset on a new task."""

    def __init__(self, grid: Grid, params: Params) -> None:
        self.grid = grid
        self.p = params
        self.seen = np.zeros(grid.data.shape, dtype=bool)
        self.unviewable = np.zeros(grid.data.shape, dtype=bool)
        self._floor: np.ndarray | None = None
        self._floor_seed: tuple[int, int] | None = None

    def set_grid(self, grid: Grid) -> None:
        if grid.data.shape != self.grid.data.shape or grid.resolution != self.grid.resolution:
            self.seen = np.zeros(grid.data.shape, dtype=bool)
            self.unviewable = np.zeros(grid.data.shape, dtype=bool)
        self.grid, self._floor = grid, None

    def reset(self, view: View | None = None) -> None:
        if view is not None:
            self.p.view = view
        self.seen[:] = False
        self.unviewable[:] = False

    def mark(self, x: float, y: float, yaw: float) -> int:
        """Mark what a processed frame from this pose saw; returns the number of newly seen cells."""
        v = visible(self.grid, x, y, yaw, self.p.view) & ~self.grid.blocked
        new = int((v & ~self.seen).sum())
        self.seen |= v
        return new

    def floor(self, robot: tuple[float, float]) -> np.ndarray:
        """Reachable floor: free cells connected (8-conn) to the robot's free component."""
        free = ~self.grid.blocked
        start = nearest_free(free, self.grid.cell(*robot))
        if start is None:
            return np.zeros_like(free)
        if self._floor is not None and self._floor_seed is not None and self._floor[start]:
            return self._floor
        self._floor = np.isfinite(bfs(free, start))
        self._floor_seed = start
        return self._floor

    def ratio(self, robot: tuple[float, float]) -> float:
        floor = self.floor(robot) & ~self.unviewable
        n = int(floor.sum())
        return float((self.seen & floor).sum() / n) if n else 1.0

    def next_lookout(self, robot: tuple[float, float]) -> tuple[float, float, float] | None:
        """(x, y, yaw) of the next lookout, or None when all reachable, viewable floor is seen."""
        g, p = self.grid, self.p
        floor = self.floor(robot)
        free = ~g.blocked
        robot_free = ~inflate(g.blocked, (p.robot_radius_m + p.margin_m) / g.resolution)
        start = nearest_free(robot_free, g.cell(*robot))
        if start is None:
            return None
        travel = bfs(robot_free, start)                       # where the robot can drive
        start_floor = nearest_free(free, g.cell(*robot))
        floor_dist = bfs(free, start_floor) if start_floor else np.full(free.shape, np.inf)
        step = max(1, int(round(p.lookout_spacing_m / g.resolution)))
        lat = np.zeros_like(robot_free)
        lat[::step, ::step] = True
        cand = np.argwhere(lat & np.isfinite(travel))
        if len(cand) == 0:
            return None
        cand_xy = np.array([g.centre(r, c) for r, c in cand])
        cand_travel = travel[cand[:, 0], cand[:, 1]] * g.resolution
        while True:
            todo = floor & ~self.seen & ~self.unviewable
            if not todo.any():
                return None
            tr, tc = np.argwhere(todo)[np.argmin(np.where(todo, floor_dist, np.inf)[todo])]
            tx, ty = g.centre(int(tr), int(tc))
            d = np.hypot(cand_xy[:, 0] - tx, cand_xy[:, 1] - ty)
            ok = np.nonzero((d >= p.view.min_range_m) & (d <= p.view.max_range_m - g.resolution))[0]
            sees = []
            for i in ok[np.argsort(cand_travel[ok])]:
                x, y = cand_xy[i]
                yaw = math.atan2(ty - y, tx - x)
                cx, cy = x + p.view.camera_x_m * math.cos(yaw), y + p.view.camera_x_m * math.sin(yaw)
                if line_of_sight(g, cx, cy, tx, ty):
                    sees.append((i, yaw))
                    if len(sees) >= p.k_nearest:
                        break
            if not sees:
                self.unviewable[tr, tc] = True
                continue
            best = None
            for i, yaw in sees:
                x, y = cand_xy[i]
                gain = int((visible(g, x, y, yaw, p.view) & todo).sum())
                key = (-gain, cand_travel[i])
                if gain >= p.min_gain_cells and (best is None or key < best[0]):
                    best = (key, x, y, yaw)
            if best is None:
                self.unviewable[tr, tc] = True
                continue
            return float(best[1]), float(best[2]), float(best[3])
