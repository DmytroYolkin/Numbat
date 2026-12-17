"""Geometry shared by live perception, docking and the 3 m arena planner."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import cv2
import numpy as np


def anchored_pose(start_map, start_odom, current_odom):
    """Apply relative wheel/IMU motion in the map frame fixed at departure."""
    yaw = start_map[2] - start_odom[2]
    c, s = math.cos(yaw), math.sin(yaw)
    dx = current_odom[0] - start_odom[0]
    dy = current_odom[1] - start_odom[1]
    return (start_map[0] + c * dx - s * dy,
            start_map[1] + s * dx + c * dy,
            math.remainder(yaw + current_odom[2], 2 * math.pi))


def map_quality(grid, res):
    """Measure contiguous observed floor and angular coverage around its centre."""
    free = ((grid >= 0) & (grid < 50)).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(free, connectivity=4)
    floor = sectors = 0
    walls = np.argwhere(grid >= 50)
    if count > 1:
        idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        floor = float(stats[idx, cv2.CC_STAT_AREA]) * res**2
        dx, dy = walls[:, 1] - centers[idx, 0], walls[:, 0] - centers[idx, 1]
        outer = np.hypot(dx, dy) * res > 1.0
        angles = np.arctan2(dy[outer], dx[outer])
        sectors = int(np.count_nonzero(np.histogram(angles, 24, (-math.pi, math.pi))[0] >= 2))
    # A single scan, scattered returns or just one wall cannot define this arena.
    return dict(free_m2=round(floor, 2), wall_cells=len(walls), wall_sectors=sectors,
                ready=bool(5.5 <= floor <= 16.0 and len(walls) * res >= 5.0 and sectors >= 20))


@dataclass(frozen=True)
class ItemRange:
    optical_z: float
    forward: float
    source: str


def item_range(box, k, depth, width, height):
    """Return optical Z and horizontal forward distance from the RGB optical centre.

    Registered Orbbec depth is camera Z. A ray through the bottom of the box
    intersects the floor at camera height / downward component of the ray.
    Camera mounting matches imu_odom_relay (pitch -0.038, height 0.174 m).
    """
    if k is None or k[0, 0] <= 0 or k[1, 1] <= 0:
        return None
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    fy, cy = k[1, 1], k[1, 2]
    c, s = math.cos(0.038), math.sin(0.038)
    center_y = ((y1 + y2) * 0.5 - cy) / fy
    bottom_y = (y2 - cy) / fy
    down = c * bottom_y - s
    floor_z = 0.174 / down if down > 0.0 and y2 < height - 1 else None
    if depth is not None:
        dh, dw = depth.shape
        dx, dy = (x2 - x1) * 0.22, (y2 - y1) * 0.22
        patch = depth[int((y1 + dy) * dh / height):math.ceil((y2 - dy) * dh / height),
                      int((x1 + dx) * dw / width):math.ceil((x2 - dx) * dw / width)]
        valid = patch[np.isfinite(patch) & (patch >= 0.36) & (patch <= 2.25)]
        if valid.size >= max(6, patch.size * 0.12):
            z = float(np.percentile(valid, 30))
            # Reject isolated returns and background behind a near, depth-blind item.
            supported = np.count_nonzero(abs(valid - z) < max(0.025, 0.05 * z)) >= max(5, valid.size * 0.25)
            if supported and (floor_z is None or z <= floor_z + max(0.08, 0.20 * floor_z)):
                return ItemRange(z, float(z * (c + s * center_y)), "depth")
    if floor_z is not None and 0.18 <= floor_z <= 2.20:
        return ItemRange(float(floor_z), float(floor_z * (c + s * bottom_y)), "floor")
    return None


def _world_to_cell(wx: float, wy: float, meta: dict) -> tuple[int, int]:
    gx = int(math.floor((wx - meta["ox"]) / meta["res"]))
    gy = int(math.floor((wy - meta["oy"]) / meta["res"]))
    return gx, gy


def _cell_to_world(gx: int, gy: int, meta: dict) -> tuple[float, float]:
    return meta["ox"] + (gx + 0.5) * meta["res"], meta["oy"] + (gy + 0.5) * meta["res"]


def _seg_pt_dist(p0: tuple[float, float], p1: tuple[float, float], pt: tuple[float, float]) -> float:
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    wx, wy = pt[0] - p0[0], pt[1] - p0[1]
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return math.hypot(wx, wy)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / l2))
    return math.hypot(pt[0] - (p0[0] + t * vx), pt[1] - (p0[1] + t * vy))


def _disk_kernel(rad_cells: int) -> np.ndarray:
    yy, xx = np.ogrid[-rad_cells:rad_cells + 1, -rad_cells:rad_cells + 1]
    return ((xx * xx + yy * yy) <= rad_cells * rad_cells).astype(np.uint8)


def _build_costmap(
    grid: np.ndarray,
    meta: dict,
    avoid_items: list[tuple[float, float]],
    wall_rad_m: float = 0.21,
    item_rad_m: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = grid.shape[:2]
    res = float(meta["res"])
    wall_hard = ((grid < 0) | (grid >= 50)).astype(np.uint8)
    r_wall = max(1, int(math.ceil(wall_rad_m / res)))
    blocked_wall = cv2.dilate(wall_hard, _disk_kernel(r_wall), borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0

    item_mask = np.zeros((h, w), dtype=np.uint8)
    r_item = max(1, int(math.ceil(item_rad_m / res)))
    for ox, oy in avoid_items:
        gx, gy = _world_to_cell(ox, oy, meta)
        if -r_item <= gx < w + r_item and -r_item <= gy < h + r_item:
            cv2.circle(item_mask, (gx, gy), r_item, 1, -1)

    blocked = blocked_wall | (item_mask > 0)
    dist_px = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5)
    soft = np.where(dist_px < 4.0, (4.0 - dist_px) * 1.2, 0.0).astype(np.float32)
    return blocked, blocked_wall, soft


def _segment_clear(
    p0: tuple[float, float],
    p1: tuple[float, float],
    blocked: np.ndarray,
    meta: dict,
    step_m: float = 0.02,
) -> bool:
    h, w = blocked.shape[:2]
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(2, int(math.ceil(dist / min(step_m, 0.4 * meta["res"]))) + 1)
    prev = None
    for i in range(n):
        t = i / float(n - 1)
        wx = p0[0] + t * (p1[0] - p0[0])
        wy = p0[1] + t * (p1[1] - p0[1])
        gx, gy = _world_to_cell(wx, wy, meta)
        if gx < 0 or gx >= w or gy < 0 or gy >= h or blocked[gy, gx]:
            return False
        if prev is not None and (blocked[gy, prev[0]] or blocked[prev[1], gx]):
            return False
        prev = (gx, gy)
    return True


def _straight_corridor_clear(
    p0: tuple[float, float],
    p1: tuple[float, float],
    avoid_items: list[tuple[float, float]],
    grid: np.ndarray | None,
    meta: dict | None,
    item_rad: float = 0.25,
    wall_rad: float = 0.21,
) -> bool:
    for pt in avoid_items:
        if _seg_pt_dist(p0, p1, pt) < item_rad:
            return False
    if grid is not None and meta is not None:
        _, blocked_wall, _ = _build_costmap(grid, meta, [], wall_rad_m=wall_rad, item_rad_m=item_rad)
        if not _segment_clear(p0, p1, blocked_wall, meta, step_m=0.025):
            return False
    return True


def _plan_avoidance_path(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    avoid_items: list[tuple[float, float]],
    grid: np.ndarray | None,
    meta: dict | None,
    wall_rad_m: float = 0.21,
    item_rad_m: float = 0.25,
) -> list[tuple[float, float]] | None:
    if grid is None or meta is None:
        return None
    h, w = grid.shape[:2]
    nbrs = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
    ]
    blocked, _, soft = _build_costmap(grid, meta, avoid_items, wall_rad_m, item_rad_m)
    sc, gc = _world_to_cell(*start_xy, meta), _world_to_cell(*goal_xy, meta)
    for x, y in (sc, gc):
        if not (0 <= x < w and 0 <= y < h) or blocked[y, x]:
            return None
    if sc == gc:
        return [goal_xy]

    def _h(c: tuple[int, int]) -> float:
        dx = abs(c[0] - gc[0])
        dy = abs(c[1] - gc[1])
        return (dx + dy) + (1.4142 - 2.0) * min(dx, dy)

    g_cost: dict[tuple[int, int], float] = {sc: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, tuple[int, int]]] = [(_h(sc), sc)]
    closed: set[tuple[int, int]] = set()
    found = False
    expansions = 0
    while pq and expansions < 25000:
        _, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        if cur == gc:
            found = True
            break
        closed.add(cur)
        expansions += 1
        cg = g_cost[cur]
        for dx, dy, step_c in nbrs:
            nx, ny = cur[0] + dx, cur[1] + dy
            if not (0 <= nx < w and 0 <= ny < h) or blocked[ny, nx]:
                continue
            if dx != 0 and dy != 0 and (blocked[cur[1], nx] or blocked[ny, cur[0]]):
                continue
            nc = (nx, ny)
            if nc in closed:
                continue
            ng = cg + step_c + float(soft[ny, nx])
            if ng < g_cost.get(nc, 1e18):
                g_cost[nc] = ng
                parent[nc] = cur
                heapq.heappush(pq, (ng + _h(nc), nc))
    if not found:
        return None

    raw_cells = [gc]
    cur = gc
    while cur != sc:
        cur = parent[cur]
        raw_cells.append(cur)
    raw_cells.reverse()
    raw_pts = [_cell_to_world(cx, cy, meta) for cx, cy in raw_cells]
    raw_pts[0], raw_pts[-1] = start_xy, goal_xy

    # Greedy line-of-sight shortcutting capped at 0.90 m per leg
    simp = [raw_pts[0]]
    idx = 0
    while idx < len(raw_pts) - 1:
        nxt = None
        for j in range(len(raw_pts) - 1, idx, -1):
            if math.hypot(raw_pts[j][0] - raw_pts[idx][0], raw_pts[j][1] - raw_pts[idx][1]) <= 0.90 and _segment_clear(
                raw_pts[idx], raw_pts[j], blocked, meta, step_m=0.02
            ):
                nxt = j
                break
        if nxt is None:
            return None
        simp.append(raw_pts[nxt])
        idx = nxt
    return simp[1:]
