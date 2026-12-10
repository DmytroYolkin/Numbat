"""Store the robot's current map pose as a station pose in config/arena.yaml (#203).

    ros2 run numbat_nav mark_station box_1                 # → stations[box_1].pose
    ros2 run numbat_nav mark_station box_1 --docking       # → stations[box_1].docking_pose
    ros2 run numbat_nav mark_station home --dry-run        # print only

Drive (or push) the robot to the spot, then run it. The pose is TF `map → base_footprint` (AMCL or
slam_toolbox must be running), averaged over --samples lookups. Comments and layout of arena.yaml stay as
they are; only the one `pose:` / `docking_pose:` line of that station changes, and the diff is printed.
"""
from __future__ import annotations

import argparse
import difflib
import math
import re
import sys
import time
from pathlib import Path


def pose_flow(x: float, y: float, yaw_deg: float) -> str:
    return f"{{x_m: {x:.3f}, y_m: {y:.3f}, yaw_deg: {yaw_deg:.1f}}}"


def set_station_pose(text: str, name: str, key: str, x: float, y: float, yaw_deg: float) -> str:
    """Return arena.yaml text with stations[name].<key> set; raises KeyError if the station is missing."""
    if key not in ("pose", "docking_pose"):
        raise ValueError(f"key must be pose or docking_pose, got {key!r}")
    lines = text.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if re.match(rf"^\s*-\s*name:\s*{re.escape(name)}\s*(#.*)?$", ln)), None)
    if start is None:
        raise KeyError(f"no station {name!r} in arena.yaml")
    indent = len(lines[start]) - len(lines[start].lstrip())
    for i in range(start + 1, len(lines)):
        ln = lines[i]
        stripped = ln.strip()
        cur = len(ln) - len(ln.lstrip())
        if stripped and (cur <= indent):          # next station or the next top-level key
            break
        m = re.match(rf"^(\s*{key}:\s*)(\{{[^}}]*\}})(.*)$", ln.rstrip("\n"))
        if m:
            lines[i] = f"{m.group(1)}{pose_flow(x, y, yaw_deg)}{m.group(3)}\n"
            return "".join(lines)
    raise KeyError(f"station {name!r} has no {key}: line")


def mean_pose(samples: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    """Mean x, y and circular mean yaw (radians)."""
    n = len(samples)
    x = sum(s[0] for s in samples) / n
    y = sum(s[1] for s in samples) / n
    yaw = math.atan2(sum(math.sin(s[2]) for s in samples), sum(math.cos(s[2]) for s in samples))
    return x, y, yaw


def lookup_pose(samples: int, timeout_s: float, parent: str, child: str) -> tuple[float, float, float]:
    import rclpy
    from rclpy.duration import Duration
    from rclpy.time import Time
    from tf2_ros import Buffer, TransformListener

    rclpy.init()
    node = rclpy.create_node("mark_station")
    buf = Buffer()
    TransformListener(buf, node)
    got: list[tuple[float, float, float]] = []
    deadline = time.monotonic() + timeout_s
    try:
        while len(got) < samples and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                t = buf.lookup_transform(parent, child, Time(), timeout=Duration(seconds=0.0))
            except Exception:
                continue
            q = t.transform.rotation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            got.append((t.transform.translation.x, t.transform.translation.y, yaw))
            time.sleep(0.05)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if not got:
        raise RuntimeError(f"no TF {parent} → {child} within {timeout_s:.0f} s (is AMCL or slam_toolbox running?)")
    return mean_pose(got)


def main(argv=None) -> int:
    from numbat_nav.arena_map import default_arena_path

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("station", help="home, box_1 … box_4")
    ap.add_argument("--docking", action="store_true", help="write docking_pose instead of pose")
    ap.add_argument("--arena", type=Path, default=None)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--frame", default="base_footprint")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    arena = a.arena or default_arena_path()
    x, y, yaw = lookup_pose(a.samples, a.timeout, "map", a.frame)
    key = "docking_pose" if a.docking else "pose"
    old = arena.read_text(encoding="utf-8")
    new = set_station_pose(old, a.station, key, x, y, math.degrees(yaw))
    sys.stdout.writelines(difflib.unified_diff(old.splitlines(True), new.splitlines(True), str(arena), str(arena)))
    if not a.dry_run:
        arena.write_text(new, encoding="utf-8", newline="\n")
        print(f"\n{a.station}.{key} = {pose_flow(x, y, math.degrees(yaw))} written to {arena}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
