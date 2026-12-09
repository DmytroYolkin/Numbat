"""Per-class top-down grasp feasibility map and pick_zone_polygon_m generator (#139).

Pure Python + NumPy (matplotlib optional for plots). Reads object sizes from
``config/objects.yaml`` and robot/IK limits from ``config/robot.yaml`` (DEC-010).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

from .ik import TopDownIK


def class_grasp_heights_m(objects_cfg: dict, *, min_height_m: float = 0.006) -> dict[str, float]:
    """Derive nominal top-down grasp height (m above floor) for each class in objects.yaml."""
    heights: dict[str, float] = {}
    for cls in objects_cfg["classes"]:
        name = cls["name"]
        sz = cls["size_mm"]
        if "height" in sz and "min" in sz["height"]:
            dim_mm = float(sz["height"]["min"])
        elif "diameter" in sz and "min" in sz["diameter"]:
            dim_mm = float(sz["diameter"]["min"])
        elif "handle_width" in sz and "min" in sz["handle_width"]:
            dim_mm = float(sz["handle_width"]["min"])
        elif "longest_side" in sz and "max" in sz["longest_side"]:
            # Small cube (30 mm) has longest_side < 40 mm; use half of 30 mm (clamped to max).
            dim_mm = min(30.0, float(sz["longest_side"]["max"]))
        else:
            raise ValueError(f"Cannot infer vertical grasp dimension for class {name!r}: {sz}")
        heights[name] = max(min_height_m, round((dim_mm * 0.5) / 1000.0, 4))
    return heights


def _bf_to_arm_frame_matrix(ik: TopDownIK) -> np.ndarray:
    floor_shift = np.eye(4, dtype=float)
    floor_shift[2, 3] = -ik.kin.mount.z_m
    T_bf_arm = ik.kin.mount.matrix() @ floor_shift
    return np.linalg.inv(T_bf_arm)


def _collides_with_orbbec(
    ik: TopDownIK,
    joints_rad: Iterable[float],
    *,
    x_max_m: float = 0.137,
    half_y_m: float = 0.065,
    z_max_m: float = 0.215,
) -> bool:
    """Return True if J3/J4 arm links enter the Orbbec depth-camera keep-out box."""
    q = list(joints_rad)
    t_mat = ik.kin.arm_base_in_base_footprint()
    t1 = t_mat @ ik.kin.dh[0].matrix(q[0])
    t2 = t1 @ ik.kin.dh[1].matrix(q[1])  # J3 origin
    t3 = t2 @ ik.kin.dh[2].matrix(q[2])  # J4 origin
    p3 = t2[:3, 3]
    p4 = t3[:3, 3]
    pmid = 0.5 * (p3 + p4)
    for pt in (p3, p4, pmid):
        if float(pt[0]) <= x_max_m and abs(float(pt[1])) <= half_y_m and float(pt[2]) <= z_max_m:
            return True
    return False


def _collides_with_corpus(
    ik: TopDownIK,
    joints_rad: Iterable[float],
    *,
    bumper_x_m: float = 0.161,
    half_width_m: float = 0.110,
    chassis_z_m: float = 0.165,
    wrist_radius_m: float = 0.055,
) -> bool:
    """Return True if wrist/gripper/links enter the LIMO chassis + wrist-camera envelope."""
    q = list(joints_rad)
    t_mat = ik.kin.arm_base_in_base_footprint()
    t1 = t_mat @ ik.kin.dh[0].matrix(q[0])
    t2 = t1 @ ik.kin.dh[1].matrix(q[1])  # J3
    t3 = t2 @ ik.kin.dh[2].matrix(q[2])  # J4
    t_flange = t_mat @ ik.kin.flange_in_arm_base(q)
    t_tcp = ik.kin.tcp_in_base_footprint(q)
    for pt in (t2[:3, 3], t3[:3, 3]):
        if float(pt[0]) <= bumper_x_m and abs(float(pt[1])) <= half_width_m and float(pt[2]) <= chassis_z_m:
            return True
    for pt in (t_flange[:3, 3], t_tcp[:3, 3]):
        if (
            float(pt[0]) <= bumper_x_m + wrist_radius_m
            and abs(float(pt[1])) <= half_width_m + wrist_radius_m
            and float(pt[2]) <= chassis_z_m
        ):
            return True
    return False


def check_trajectory_collision_free(
    ik: TopDownIK,
    waypoints_rad: list[Iterable[float]],
    *,
    step_deg: float = 5.0,
    max_j5_abs_deg: float = 155.0,
) -> tuple[bool, str]:
    """Validate 5-deg interpolated joint trajectory against Orbbec, corpus, J5, and USB wrap."""
    if not waypoints_rad:
        return False, "Empty trajectory"
    pts = [list(w) for w in waypoints_rad]
    max_j5_rad = math.radians(max_j5_abs_deg)
    step_rad = math.radians(step_deg)

    for idx in range(len(pts)):
        q_a = pts[idx]
        if idx > 0:
            q_prev = pts[idx - 1]
            for j_idx in (3, 5):
                if abs(math.degrees(q_a[j_idx] - q_prev[j_idx])) >= 180.0:
                    return False, f"Waypoint {idx}: J{j_idx + 1} jump >= 180 deg"
            max_diff = max(abs(a - b) for a, b in zip(q_prev, q_a))
            n_steps = max(1, math.ceil(max_diff / step_rad))
            seg = [[b + (a - b) * k / n_steps for a, b in zip(q_a, q_prev)] for k in range(n_steps + 1)]
        else:
            seg = [q_a]

        for q in seg:
            if abs(q[4]) > max_j5_rad:
                return False, f"Segment to wp {idx}: J5={math.degrees(q[4]):.1f} deg exceeds ±{max_j5_abs_deg}"
            if _collides_with_orbbec(ik, q):
                return False, f"Segment to wp {idx}: Orbbec camera collision"
            if _collides_with_corpus(ik, q):
                return False, f"Segment to wp {idx}: LIMO corpus / wrist-camera collision"
    return True, "ok"


def sweep_class_grid(
    ik: TopDownIK,
    z_m: float,
    *,
    bumper_x_m: float,
    bumper_clearance_m: float = 0.055,
    step_m: float = 0.005,
    x_bounds: tuple[float, float] = (0.16, 0.30),
    y_bounds: tuple[float, float] = (-0.25, 0.25),
    yaws_rel_deg: Iterable[int] = range(-90, 90, 15),
    max_j5_abs_deg: float = 155.0,
) -> dict:
    """Evaluate all-yaw top-down grasp feasibility on a regular base_footprint grid."""
    T_arm_bf = _bf_to_arm_frame_matrix(ik)
    xs = np.arange(x_bounds[0], x_bounds[1] + 1e-9, step_m)
    ys = np.arange(y_bounds[0], y_bounds[1] + 1e-9, step_m)
    yaws_rel = [math.radians(d) for d in yaws_rel_deg]
    max_j5_rad = math.radians(max_j5_abs_deg)
    min_x_m = bumper_x_m + bumper_clearance_m

    fraction = np.zeros((len(ys), len(xs)), dtype=float)
    all_yaw = np.zeros((len(ys), len(xs)), dtype=bool)

    for ix, x_bf in enumerate(xs):
        if float(x_bf) < min_x_m - 1e-9:
            continue
        for iy, y_bf in enumerate(ys):
            p_arm = T_arm_bf @ np.array([float(x_bf), float(y_bf), z_m, 1.0])
            x_a, y_a, z_a = float(p_arm[0]), float(p_arm[1]), float(p_arm[2])
            bearing = math.atan2(y_a, x_a)
            ok = 0
            for w_rel in yaws_rel:
                sols, _ = ik.candidates(x_a, y_a, z_a, bearing + w_rel)
                if any(
                    abs(s.joints_rad[4]) <= max_j5_rad and not _collides_with_orbbec(ik, s.joints_rad)
                    for s in sols
                ):
                    ok += 1
            frac = ok / len(yaws_rel)
            fraction[iy, ix] = frac
            all_yaw[iy, ix] = (ok == len(yaws_rel))

    cell_area_cm2 = (step_m * 100.0) ** 2
    return {
        "xs": xs,
        "ys": ys,
        "fraction": fraction,
        "all_yaw": all_yaw,
        "all_yaw_area_cm2": round(float(np.sum(all_yaw)) * cell_area_cm2, 2),
        "any_yaw_area_cm2": round(float(np.sum(fraction > 0.0)) * cell_area_cm2, 2),
        "min_x_m": min_x_m,
    }


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull (returns CCW vertices)."""
    pts_list = sorted({(float(p[0]), float(p[1])) for p in pts})
    if len(pts_list) <= 2:
        return np.array(pts_list, dtype=float)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts_list:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts_list):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


def _point_in_poly(x: float, y: float, poly: np.ndarray) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _poly_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _poly_interior_valid(
    rounded: list[list[float]],
    xs: np.ndarray,
    ys: np.ndarray,
    combined_mask: np.ndarray,
) -> bool:
    arr = np.array(rounded, dtype=float)
    for vx, vy in rounded:
        ix = int(np.argmin(np.abs(xs - vx)))
        iy = int(np.argmin(np.abs(ys - vy)))
        if not combined_mask[iy, ix]:
            return False
    x_min, y_min = arr.min(axis=0)
    x_max, y_max = arr.max(axis=0)
    for ix, x_val in enumerate(xs):
        if not (x_min <= x_val <= x_max):
            continue
        for iy, y_val in enumerate(ys):
            if y_min <= y_val <= y_max and _point_in_poly(float(x_val), float(y_val), arr):
                if not combined_mask[iy, ix]:
                    return False
    return True


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    """Return 4-connected boolean component masks sorted largest-first."""
    ny, nx = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    comps: list[np.ndarray] = []
    for sy in range(ny):
        for sx in range(nx):
            if not mask[sy, sx] or visited[sy, sx]:
                continue
            comp = np.zeros_like(mask, dtype=bool)
            stack = [(sy, sx)]
            visited[sy, sx] = True
            while stack:
                cy, cx = stack.pop()
                comp[cy, cx] = True
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny_, nx_ = cy + dy, cx + dx
                    if 0 <= ny_ < ny and 0 <= nx_ < nx and mask[ny_, nx_] and not visited[ny_, nx_]:
                        visited[ny_, nx_] = True
                        stack.append((ny_, nx_))
            comps.append(comp)
    comps.sort(key=lambda c: int(np.sum(c)), reverse=True)
    return comps


def extract_conservative_polygon(
    xs: np.ndarray,
    ys: np.ndarray,
    combined_mask: np.ndarray,
    *,
    margin_m: float = 0.005,
    max_vertices: int = 8,
) -> list[list[float]]:
    """Build the largest convex polygon (base_footprint m) 100% inside combined_mask."""
    if np.sum(combined_mask) < 3:
        raise RuntimeError("Fewer than 3 all-yaw feasible cells; cannot build pick_zone_polygon_m")

    work_mask = combined_mask
    if margin_m > 0.0:
        eroded = combined_mask.copy()
        ny, nx = combined_mask.shape
        for iy in range(ny):
            for ix in range(nx):
                if not combined_mask[iy, ix]:
                    continue
                y0, y1 = max(0, iy - 1), min(ny, iy + 2)
                x0, x1 = max(0, ix - 1), min(nx, ix + 2)
                if not np.all(combined_mask[y0:y1, x0:x1]):
                    eroded[iy, ix] = False
        if np.sum(eroded) >= 3:
            work_mask = eroded

    best_poly: list[list[float]] | None = None
    best_area = -1.0
    for comp in _connected_components(work_mask):
        if int(np.sum(comp)) < 3:
            continue
        for x_cut in xs:
            sub_mask = comp.copy()
            sub_mask[:, xs < x_cut - 1e-9] = False
            iy_idx, ix_idx = np.where(sub_mask)
            if len(ix_idx) < 3:
                continue
            pts = np.column_stack([xs[ix_idx], ys[iy_idx]])
            hull = _convex_hull_2d(pts)
            if len(hull) < 3:
                continue
            if len(hull) > max_vertices:
                idx = np.linspace(0, len(hull) - 1, max_vertices, dtype=int)
                hull = hull[idx]
            centroid = hull.mean(axis=0)
            for scale in (0.98, 0.94, 0.90):
                shrunk = centroid + scale * (hull - centroid)
                rounded = [[round(float(x), 3), round(float(y), 3)] for x, y in shrunk]
                if _poly_interior_valid(rounded, xs, ys, combined_mask):
                    area = _poly_area(np.array(rounded, dtype=float))
                    if area > best_area:
                        best_area = area
                        best_poly = rounded
                    break
    if best_poly is not None:
        return best_poly
    raise RuntimeError("Could not extract a convex polygon inside combined_mask")


def select_robot_test_regions(
    poly: list[list[float]],
    xs: np.ndarray,
    ys: np.ndarray,
    combined_mask: np.ndarray,
    n_regions: int = 9,
) -> list[dict]:
    """Select 9 well-spaced interior points (R1..R9) inside pick_zone_polygon_m."""
    arr = np.array(poly, dtype=float)
    x_min, y_min = arr.min(axis=0)
    x_max, y_max = arr.max(axis=0)
    # 3 x-bands, 3 y-bands inside the polygon
    margin_x = min(0.004, 0.15 * (x_max - x_min))
    x_targets = np.linspace(x_min + margin_x, x_max - margin_x, 3)
    regions: list[dict] = []
    idx = 1
    for tx in x_targets:
        # Find feasible y range at this x inside poly
        ix = int(np.argmin(np.abs(xs - tx)))
        valid_ys = [
            float(ys[iy])
            for iy in range(len(ys))
            if combined_mask[iy, ix] and _point_in_poly(float(xs[ix]), float(ys[iy]), arr)
        ]
        if not valid_ys:
            continue
        y_lo, y_hi = min(valid_ys), max(valid_ys)
        y_targets = [y_lo + 0.15 * (y_hi - y_lo), 0.5 * (y_lo + y_hi), y_hi - 0.15 * (y_hi - y_lo)]
        for ty in y_targets:
            regions.append({
                "label": f"R{idx}",
                "x_m": round(float(xs[ix]), 3),
                "y_m": round(float(ty), 3),
            })
            idx += 1
            if idx > n_regions:
                return regions
    return regions


def _save_plot(
    xs: np.ndarray,
    ys: np.ndarray,
    fraction: np.ndarray,
    poly: list[list[float]],
    regions: list[dict],
    title: str,
    out_path: Path,
    min_x_m: float,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=140)
    xs_mm = xs * 1000.0
    ys_mm = ys * 1000.0
    im = ax.imshow(
        fraction,
        origin="lower",
        extent=[xs_mm[0], xs_mm[-1], ys_mm[0], ys_mm[-1]],
        aspect="equal",
        cmap="YlGn",
        vmin=0.0,
        vmax=1.0,
    )
    fig.colorbar(im, ax=ax, label="Fraction of gripper yaws feasible (12 yaws)")
    ax.axvline(min_x_m * 1000.0, color="#c02020", linestyle="--", linewidth=1.2, label="Bumper + clearance")

    p_mm = np.array(poly + [poly[0]], dtype=float) * 1000.0
    ax.plot(p_mm[:, 0], p_mm[:, 1], color="#1a5fb4", linewidth=2.0, label="pick_zone_polygon_m")
    for r in regions:
        rx, ry = r["x_m"] * 1000.0, r["y_m"] * 1000.0
        ax.plot(rx, ry, "o", color="#111111", markersize=4.5)
        ax.text(rx + 2.0, ry + 2.0, r["label"], fontsize=7.5, fontweight="bold")

    ax.set_xlabel("base_footprint x (mm)")
    ax.set_ylabel("base_footprint y (mm)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_feasibility(
    config_dir: Path | str | None = None,
    *,
    out_dir: Path,
    bumper_clearance_m: float = 0.055,
    step_m: float = 0.005,
) -> dict:
    from numbat_config import load_file

    robot = load_file("robot", config_dir)
    objects = load_file("objects", config_dir)
    ik = TopDownIK.from_robot_config(robot)
    bumper_x_m = float(robot["platform"]["footprint_mm"]["length"]) / 2000.0
    heights = class_grasp_heights_m(objects)

    sweeps: dict[str, dict] = {}
    combined_all_yaw = None
    xs_ref = ys_ref = None
    for cls_name, z_m in heights.items():
        res = sweep_class_grid(
            ik, z_m, bumper_x_m=bumper_x_m, bumper_clearance_m=bumper_clearance_m, step_m=step_m
        )
        sweeps[cls_name] = res
        xs_ref, ys_ref = res["xs"], res["ys"]
        combined_all_yaw = res["all_yaw"] if combined_all_yaw is None else (combined_all_yaw & res["all_yaw"])

    assert combined_all_yaw is not None and xs_ref is not None and ys_ref is not None
    poly = extract_conservative_polygon(xs_ref, ys_ref, combined_all_yaw, margin_m=step_m)
    regions = select_robot_test_regions(poly, xs_ref, ys_ref, combined_all_yaw, n_regions=9)

    out_dir.mkdir(parents=True, exist_ok=True)
    for cls_name, res in sweeps.items():
        _save_plot(
            res["xs"], res["ys"], res["fraction"], poly, regions,
            f"Grasp Feasibility: {cls_name} (z={heights[cls_name]*1000:.1f} mm)",
            out_dir / f"feasibility_{cls_name}.png",
            res["min_x_m"],
        )
    _save_plot(
        xs_ref, ys_ref, combined_all_yaw.astype(float), poly, regions,
        "Combined All-Class All-Yaw Feasible Zone",
        out_dir / "feasibility_combined.png",
        bumper_x_m + bumper_clearance_m,
    )

    summary = {
        "bumper_x_m": bumper_x_m,
        "bumper_clearance_m": bumper_clearance_m,
        "min_x_m": bumper_x_m + bumper_clearance_m,
        "orbbec_keepout_m": {"x_max_m": 0.137, "half_y_m": 0.065, "z_max_m": 0.215},
        "step_m": step_m,
        "class_grasp_heights_m": heights,
        "per_class_area_cm2": {
            k: {"all_yaw_cm2": v["all_yaw_area_cm2"], "any_yaw_cm2": v["any_yaw_area_cm2"]}
            for k, v in sweeps.items()
        },
        "combined_all_yaw_cm2": round(float(np.sum(combined_all_yaw)) * ((step_m * 100.0) ** 2), 2),
        "pick_zone_polygon_m": poly,
        "test_regions": regions,
    }
    (out_dir / "feasibility_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compute per-class grasp feasibility maps (#139).")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bumper-clearance-m", type=float, default=0.055)
    ap.add_argument("--step-m", type=float, default=0.005)
    args = ap.parse_args(argv)
    summary = run_feasibility(
        args.config_dir,
        out_dir=args.out_dir,
        bumper_clearance_m=args.bumper_clearance_m,
        step_m=args.step_m,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
