"""Offline cross-check of one short forward goal from dashboard /state samples.

Input JSON has stationary initial and final states, goal [x,y], and samples
[[seconds_since_start, state], ...]. LiDAR registration assumes a static
arena with overlapping scans of nonparallel walls. This is not ground truth.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def local_scan(state):
    # Undo the dashboard's map projection at rest, including the base yaw.
    x, y, yaw = state["pose"]
    return (np.asarray(state["scan_pts"]) - [x, y]) @ rotation(yaw)


def register(a, b, seed):
    """Fit the end scan to short segments in the start scan with robust ICP."""
    edges = np.diff(a, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    keep = (lengths > .01) & (lengths < .18)
    edges, points = edges[keep], a[:-1][keep]
    normals = edges @ rotation(math.pi / 2) / lengths[keep, None]
    pose = np.array(seed, dtype=float)
    if len(points) < 20 or len(b) < 20:
        raise ValueError("Too few scan points for registration")
    for step in range(25):
        q = b @ rotation(pose[2]).T
        delta = q[:, None, :] + pose[:2] - points
        u = np.clip((delta * edges).sum(2) / (edges * edges).sum(1), 0, 1)
        distances = np.linalg.norm(delta - u[:, :, None] * edges, axis=2)
        idx = distances.argmin(1)
        nearest = distances.min(1)
        ok = nearest < (.15 if step < 6 else .07)
        n = normals[idx]
        jac = np.column_stack((n, q[:, 0] * n[:, 1] - q[:, 1] * n[:, 0]))
        error = ((q + pose[:2] - points[idx]) * n).sum(1)
        weights = ok / np.sqrt(1 + (error / .025)**2)
        update, _, rank, _ = np.linalg.lstsq(jac * weights[:, None], -error * weights, rcond=None)
        if rank < 3 or ok.sum() < max(20, len(q) // 3):
            raise ValueError("Insufficient independent wall constraints")
        pose += update
    return pose, int(ok.sum()), float(np.median(nearest))


def analyze(run):
    a, b = run["initial"], run["final"]
    start, end = a["pose"], b["pose"]
    wheel = np.zeros(3)
    peak = 0.
    prev_t, prev = 0., a
    for t, s in run["samples"]:
        dt = t - prev_t
        ds = dt * (prev["odom_vx"] + s["odom_vx"]) / 2
        dh = dt * (prev["odom_wz"] + s["odom_wz"]) / 2
        wheel[:2] += rotation(wheel[2] + dh / 2)[:, 0] * ds
        wheel[2] += dh
        mapped = (np.array(s["pose"][:2]) - start[:2]) @ rotation(start[2])
        peak = max(peak, math.dist(mapped, wheel[:2]))
        prev_t, prev = t, s
    scan_a, scan_b = local_scan(a), local_scan(b)
    pose, count, residual = register(scan_a, scan_b, wheel)
    result = dict(requested_m=math.dist(start[:2], run["goal"][:2]),
                  map_m=math.dist(start[:2], end[:2]), integrated_m=math.hypot(*wheel[:2]),
                  peak_map_vs_integrated_m=peak, lidar_m=math.hypot(*pose[:2]),
                  inliers=count, points=len(scan_b), median_residual_m=residual)
    if a.get("odom_pose") and b.get("odom_pose"):
        result["odom_m"] = math.dist(a["odom_pose"][:2], b["odom_pose"][:2])
    if a.get("front_scan_m") and b.get("front_scan_m"):
        result["front_change_m"] = a["front_scan_m"] - b["front_scan_m"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for path in parser.parse_args().logs:
        metrics = analyze(json.loads(path.read_text()))
        print(path.name, {k: round(v, 4) for k, v in metrics.items()})
