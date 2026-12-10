"""Fit the arena's inner floor rectangle from a saved SLAM map and write it to config/arena.yaml (#203).

    ros2 run numbat_nav arena_from_map maps/arena.yaml [--seed X Y] [--arena config/arena.yaml] [--write]

The cardboard walls are uneven (DEC-021: 3 × 3 m ± 5 cm), so the floor is measured, not assumed:
1. load the occupancy grid (map_server YAML + PGM, trinary);
2. close the small unknown holes between LiDAR rays (morphological closing of the free cells, never over an
   occupied cell), then flood-fill the free cells reachable from the seed (default: the map origin pose = where SLAM started,
   which is inside the arena); unknown and occupied cells stop the fill, so the room outside does not leak in;
3. the minimum-area rectangle around that free region = the inner floor (corners in the `map` frame);
4. compare its sides with `size_m` ± `size_tolerance_m` and optionally write `floor_polygon_m`.
Pure numpy (no OpenCV), so it runs in the dev container, on the robot and in CI.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass
class GridMap:
    occ: np.ndarray            # int8 per cell: 0 free, 100 occupied, -1 unknown; row 0 = top of the image
    resolution: float          # m per cell
    origin: tuple[float, float, float]  # pose of the lower-left pixel (map_server convention)

    def cell_to_world(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Cell centres → (x, y) in the map frame (origin yaw is 0 for slam_toolbox maps)."""
        h = self.occ.shape[0]
        x = self.origin[0] + (cols + 0.5) * self.resolution
        y = self.origin[1] + (h - 1 - rows + 0.5) * self.resolution
        return np.stack([x, y], axis=1)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        h = self.occ.shape[0]
        col = int(math.floor((x - self.origin[0]) / self.resolution))
        row = h - 1 - int(math.floor((y - self.origin[1]) / self.resolution))
        return row, col


def read_pgm(path: Path) -> np.ndarray:
    """Binary (P5) or ASCII (P2) 8-bit PGM → uint8 array."""
    data = path.read_bytes()
    tokens: list[bytes] = []
    i = 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            i = data.index(b"\n", i) + 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if maxval > 255:
        raise ValueError(f"{path}: 16-bit PGM not supported")
    if magic == b"P5":
        return np.frombuffer(data, dtype=np.uint8, count=w * h, offset=i + 1).reshape(h, w)
    if magic == b"P2":
        return np.array(data[i:].split()[: w * h], dtype=np.uint8).reshape(h, w)
    raise ValueError(f"{path}: not a PGM (magic {magic!r})")


def load_map(yaml_path: Path) -> GridMap:
    """map_server YAML (trinary or scale) → GridMap, with map_server's thresholds."""
    meta = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    img = read_pgm(Path(yaml_path).parent / meta["image"]).astype(np.float64)
    p = img / 255.0 if meta.get("negate", 0) else (255.0 - img) / 255.0
    occ = np.full(img.shape, -1, dtype=np.int8)
    occ[p > float(meta.get("occupied_thresh", 0.65))] = 100
    occ[p < float(meta.get("free_thresh", 0.25))] = 0
    ox, oy, oyaw = (float(v) for v in meta.get("origin", [0, 0, 0]))
    if abs(oyaw) > 1e-6:
        raise ValueError("map origin with a yaw is not supported (slam_toolbox saves yaw 0)")
    return GridMap(occ=occ, resolution=float(meta["resolution"]), origin=(ox, oy, oyaw))


def _shift_any(mask: np.ndarray, r: int, op) -> np.ndarray:
    """OR (dilate) or AND (erode) of the mask over a (2r+1)² square, edges padded with False."""
    h, w = mask.shape
    pad = np.pad(mask, r, constant_values=False)
    out = mask.copy()
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            out = op(out, pad[r + dr:r + dr + h, r + dc:r + dc + w])
    return out


def close_free(grid: GridMap, radius_cells: int = 2) -> np.ndarray:
    """Free cells with ray gaps (unknown specks between beams far from the LiDAR) filled; walls stay walls."""
    free = grid.occ == 0
    if radius_cells <= 0:
        return free
    closed = _shift_any(_shift_any(free, radius_cells, np.logical_or), radius_cells, np.logical_and)
    return (free | closed) & (grid.occ != 100)


def free_region(grid: GridMap, seed_xy: tuple[float, float], close_cells: int = 2) -> np.ndarray:
    """Boolean mask of the free cells 4-connected to the seed cell (or the nearest free cell to it)."""
    free = close_free(grid, close_cells)
    r0, c0 = grid.world_to_cell(*seed_xy)
    h, w = free.shape
    if not (0 <= r0 < h and 0 <= c0 < w) or not free[r0, c0]:
        rows, cols = np.nonzero(free)
        if rows.size == 0:
            raise ValueError("the map has no free cells")
        k = int(np.argmin((rows - r0) ** 2 + (cols - c0) ** 2))
        r0, c0 = int(rows[k]), int(cols[k])
    seen = np.zeros_like(free)
    seen[r0, c0] = True
    q = deque([(r0, c0)])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and free[rr, cc] and not seen[rr, cc]:
                seen[rr, cc] = True
                q.append((rr, cc))
    return seen


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain; returns the hull vertices counter-clockwise."""
    pts = sorted(set(map(tuple, np.round(points, 9))))
    if len(pts) < 3:
        return np.array(pts, dtype=float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def min_area_rect(points: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Minimum-area enclosing rectangle (rotating the hull edges): corners (4×2, CCW), side a, side b, yaw."""
    hull = convex_hull(points)
    if len(hull) < 3:
        raise ValueError("need at least 3 non-collinear points")
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        ang = math.atan2(e[1], e[0])
        c, s = math.cos(ang), math.sin(ang)
        rot = hull @ np.array([[c, -s], [s, c]])   # into the edge-aligned frame
        lo, hi = rot.min(axis=0), rot.max(axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, ang, lo, hi)
    _, ang, lo, hi = best
    c, s = math.cos(ang), math.sin(ang)
    local = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    corners = local @ np.array([[c, s], [-s, c]])
    return corners, float(hi[0] - lo[0]), float(hi[1] - lo[1]), ang


@dataclass
class ArenaFit:
    corners: np.ndarray        # 4×2, map frame
    sides_m: tuple[float, float]
    yaw_deg: float
    free_area_m2: float


def fit_arena(grid: GridMap, seed_xy: tuple[float, float] = (0.0, 0.0)) -> ArenaFit:
    region = free_region(grid, seed_xy)
    rows, cols = np.nonzero(region)
    centres = grid.cell_to_world(rows, cols)
    half = grid.resolution / 2
    # the cell squares, not only their centres, so a perfect grid rectangle measures its full size
    pts = np.concatenate([centres + [dx, dy] for dx in (-half, half) for dy in (-half, half)])
    corners, a, b, yaw = min_area_rect(pts)
    return ArenaFit(corners=corners, sides_m=(a, b), yaw_deg=math.degrees(yaw),
                    free_area_m2=float(region.sum()) * grid.resolution ** 2)


def check_size(fit: ArenaFit, size_m: dict, tol_m: float) -> list[str]:
    """Problems when the fitted sides differ from the configured size by more than the tolerance."""
    want = sorted([float(size_m["x"]), float(size_m["y"])])
    got = sorted(fit.sides_m)
    return [f"side {g:.3f} m vs {w:.2f} m ± {tol_m:.2f} m" for g, w in zip(got, want) if abs(g - w) > tol_m]


def polygon_yaml(corners: np.ndarray) -> str:
    return "[" + ", ".join(f"[{x:.3f}, {y:.3f}]" for x, y in corners) + "]"


def set_floor_polygon(text: str, corners: np.ndarray) -> str:
    """Replace the value of `floor_polygon_m:` in arena.yaml text, keeping comments and layout."""
    pattern = re.compile(r"^(floor_polygon_m:)[^\n#]*?(\s*#.*)?$", re.M)
    if not pattern.search(text):
        raise ValueError("arena.yaml has no floor_polygon_m line")
    return pattern.sub(lambda m: f"{m.group(1)} {polygon_yaml(corners)}{m.group(2) or ''}", text, count=1)


def default_arena_path() -> Path:
    try:
        from numbat_config.loader import default_config_dir
        return Path(default_config_dir()) / "arena.yaml"
    except Exception:
        return Path("config/arena.yaml")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_yaml", type=Path)
    ap.add_argument("--seed", type=float, nargs=2, default=(0.0, 0.0), metavar=("X", "Y"),
                    help="a point on the arena floor in the map frame (default: SLAM start = 0 0)")
    ap.add_argument("--arena", type=Path, default=None, help="arena.yaml to compare with / write to")
    ap.add_argument("--write", action="store_true", help="write floor_polygon_m into arena.yaml")
    a = ap.parse_args(argv)
    arena_path = a.arena or default_arena_path()
    fit = fit_arena(load_map(a.map_yaml), tuple(a.seed))
    print(f"inner floor: {fit.sides_m[0]:.3f} × {fit.sides_m[1]:.3f} m, yaw {fit.yaw_deg:.1f}°, "
          f"free area {fit.free_area_m2:.2f} m²")
    print(f"floor_polygon_m: {polygon_yaml(fit.corners)}")
    rc = 0
    if arena_path.exists():
        cfg = yaml.safe_load(arena_path.read_text(encoding="utf-8"))
        problems = check_size(fit, cfg["size_m"], float(cfg.get("size_tolerance_m", 0.05)))
        for p in problems:
            print(f"WARNING: {p} (check the walls, or a gap let the fill leak)")
        rc = 1 if problems else 0
        if a.write:
            text = arena_path.read_text(encoding="utf-8")
            arena_path.write_text(set_floor_polygon(text, fit.corners), encoding="utf-8", newline="\n")
            print(f"wrote floor_polygon_m to {arena_path}")
    elif a.write:
        print(f"ERROR: {arena_path} not found", file=sys.stderr)
        return 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
