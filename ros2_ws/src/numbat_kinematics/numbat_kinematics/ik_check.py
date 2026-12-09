"""FK(IK(p)) round trip and reachable-area map for the top-down grasp IK (#138). No robot needed.

    PYTHONPATH=config:ros2_ws/src/numbat_kinematics python3 -m numbat_kinematics.ik_check \
        --n 1000 --seed 138 --json out.json --map out.png

Two target sets:
- ``joint``: random joint angles inside the limits, turned top-down (J4 from J2 + J3, J5 = 0),
  then FK → target. Every target is reachable by construction, so IK must solve all of them.
- ``uniform``: targets uniform over r 0–0.35 m, θ ±180°, z 0–0.25 m and every yaw. Some are
  unreachable; for those the failure reasons are counted (IK must fail, not clip).

The map (needs matplotlib) shows where a top-down grasp exists at a given grasp height for
every yaw, some yaws, or none. Kinematics and joint limits only: no collision with the body or
the camera holder (that is the feasibility map of #139).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

from .ik import TopDownIK, Unreachable, errors, wrap_pi


def _top_down_joint_targets(ik: TopDownIK, n: int, rng: random.Random) -> list[tuple[float, float, float, float]]:
    lim = ik.limits
    off = [row.theta_offset_rad for row in ik.kin.dh]
    out: list[tuple[float, float, float, float]] = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 200 * n:
            raise RuntimeError("Could not draw enough top-down joint samples")
        q = [rng.uniform(lim.joint_min_rad[i], lim.joint_max_rad[i]) for i in range(6)]
        # wrist+ branch: θ2 + θ3 + θ4 = 90°, θ5 = 90°  →  joints via the DH offsets
        q[3] = wrap_pi(math.pi / 2 - (q[1] + off[1]) - (q[2] + off[2]) - off[3])
        q[4] = wrap_pi(math.pi / 2 - off[4])
        if not lim.joint_min_rad[3] <= q[3] <= lim.joint_max_rad[3]:
            continue
        m = ik.kin.tcp_in_arm_frame(q)
        x, y, z = (float(v) for v in m[:3, 3])
        yaw = math.atan2(m[1, 0], m[0, 0])
        try:
            ik.solve(x, y, z, yaw)
        except Unreachable:
            continue  # inside the joint limits but rejected by a margin or the flange height
        out.append((x, y, z, yaw))
    return out


def round_trip(ik: TopDownIK, targets, seed_rad=None) -> dict:
    pos, yaw, tilt, times = [], [], [], []
    failures: Counter = Counter()
    branches: Counter = Counter()
    for x, y, z, w in targets:
        t0 = time.perf_counter()
        try:
            s = ik.solve(x, y, z, w, seed_rad)
        except Unreachable as e:
            times.append(time.perf_counter() - t0)
            failures[_first_reason(e)] += 1
            continue
        times.append(time.perf_counter() - t0)
        p, a, t = errors(ik.kin, s, x, y, z)
        pos.append(p)
        yaw.append(a)
        tilt.append(t)
        branches[s.branch] += 1
    times.sort()
    return {
        "targets": len(targets), "solved": len(pos), "unreachable": sum(failures.values()),
        "max_position_error_mm": max(pos) * 1000 if pos else None,
        "max_yaw_error_deg": math.degrees(max(yaw)) if yaw else None,
        "max_tilt_deg": math.degrees(max(tilt)) if tilt else None,
        "solve_time_ms": {"p50": times[len(times) // 2] * 1000, "p99": times[int(len(times) * 0.99)] * 1000} if times else None,
        "branches": dict(branches), "failure_reasons": dict(failures),
    }


def _first_reason(e: Unreachable) -> str:
    """Group failures by the kind of reason of the closest branch (front/wrist+ when present)."""
    reasons = e.reasons or (str(e),)
    best = next((r for r in reasons if r.startswith("front") and "wrist+" in r), reasons[0])
    for key in ("workspace_box", "out of reach", "inside the", "flange", "shoulder singularity", "elbow singularity",
                "outside ["):
        if key in best:
            return {"outside [": "joint limit", "inside the": "inside J4 offset"}.get(key, key)
    return "other"


def reach_map(ik: TopDownIK, z_m: float, step_m: float = 0.005, yaws_deg=range(-90, 90, 15)):
    """Grid over x, y in the arm frame: fraction of yaws with a valid top-down grasp at height z."""
    import numpy as np
    xs = np.arange(-0.32, 0.32 + 1e-9, step_m)
    ys = np.arange(-0.32, 0.32 + 1e-9, step_m)
    grid = np.zeros((len(ys), len(xs)))
    yaws = [math.radians(d) for d in yaws_deg]
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            ok = 0
            for w in yaws:
                bearing = math.atan2(y, x)
                if ik.candidates(float(x), float(y), z_m, bearing + w)[0]:
                    ok += 1
            grid[iy, ix] = ok / len(yaws)
    return xs, ys, grid


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config-dir", default=None, help="config/ folder (default: $NUMBAT_CONFIG_DIR or the repo's)")
    ap.add_argument("--n", type=int, default=1000, help="targets per set")
    ap.add_argument("--seed", type=int, default=138)
    ap.add_argument("--json", type=Path, default=None, help="write the results here")
    ap.add_argument("--map", type=Path, default=None, help="PNG of the reachable area (matplotlib)")
    ap.add_argument("--map-z", type=float, default=0.02, help="grasp height for the map (m above the floor)")
    args = ap.parse_args(argv)

    from numbat_config import load_file
    robot = load_file("robot", args.config_dir)
    ik = TopDownIK.from_robot_config(robot)
    rng = random.Random(args.seed)

    joint = _top_down_joint_targets(ik, args.n, rng)
    uniform = []
    for _ in range(args.n):
        r, th = rng.uniform(0.0, 0.35), rng.uniform(-math.pi, math.pi)
        uniform.append((r * math.cos(th), r * math.sin(th), rng.uniform(0.0, 0.25), rng.uniform(-math.pi, math.pi)))

    result = {"config": {"mount_z_m": ik.kin.mount.z_m, "tcp_length_m": ik.kin.tcp_length_m,
                         "min_flange_height_m": ik.limits.min_flange_height_m,
                         "shoulder_margin_m": ik.limits.shoulder_margin_m,
                         "elbow_margin_deg": math.degrees(ik.limits.elbow_margin_rad)},
              "seed": args.seed, "joint": round_trip(ik, joint), "uniform": round_trip(ik, uniform)}

    if args.map is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs, ys, grid = reach_map(ik, args.map_z)
        cell = (xs[1] - xs[0]) ** 2
        result["map"] = {"z_m": args.map_z, "area_all_yaws_m2": float((grid >= 1.0).sum() * cell),
                         "area_any_yaw_m2": float((grid > 0).sum() * cell)}
        r_all = [math.hypot(x, y) for iy, y in enumerate(ys) for ix, x in enumerate(xs) if grid[iy, ix] >= 1.0]
        if r_all:
            result["map"]["r_all_yaws_m"] = [min(r_all), max(r_all)]
        fig, ax = plt.subplots(figsize=(6, 5.4))
        im = ax.imshow(grid, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="viridis", vmin=0, vmax=1)
        ax.plot(0, 0, "r+", ms=12)
        ax.set_xlabel("x (m, arm frame, forward)")
        ax.set_ylabel("y (m, arm frame, left)")
        ax.set_title(f"Top-down grasp IK: share of yaws solvable at z = {args.map_z * 1000:.0f} mm\n"
                     "(joint limits, margins and arm.workspace_box_m; no collision check, see #139)", fontsize=9)
        fig.colorbar(im, ax=ax, label="share of 12 gripper yaws")
        fig.tight_layout()
        args.map.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.map, dpi=110)

    text = json.dumps(result, indent=2)
    print(text)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    j = result["joint"]
    ok = j["solved"] == j["targets"] and j["max_position_error_mm"] < 1e-3 and j["max_yaw_error_deg"] < 1e-3
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
