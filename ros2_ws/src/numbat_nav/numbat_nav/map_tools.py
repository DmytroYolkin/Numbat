"""Save the current SLAM map (#203, #31).

    ros2 run numbat_nav save_map arena_2026-12-11 [--out-dir ros2_ws/src/numbat_nav/maps]

Calls nav2_map_server's map_saver_cli on /map (trinary, 2.5 cm cells as mapped) and prints the next steps.
The default folder is the numbat_nav source `maps/` when run inside the repo checkout (so the map can be
committed), else ./maps.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def default_out_dir() -> Path:
    for base in (Path.cwd(), *Path.cwd().parents):
        cand = base / "ros2_ws" / "src" / "numbat_nav" / "maps"
        if cand.is_dir():
            return cand
        cand = base / "src" / "numbat" / "ros2_ws" / "src" / "numbat_nav" / "maps"
        if cand.is_dir():
            return cand
    return Path.cwd() / "maps"


def saver_command(stem: Path, timeout_s: float) -> list[str]:
    return ["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", str(stem), "--fmt", "pgm",
            "--ros-args", "-p", f"save_map_timeout:={timeout_s}", "-p", "map_subscribe_transient_local:=true"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="map name, e.g. arena_2026-12-11 (letters, digits, - and _)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.name):
        ap.error("name: letters, digits, - and _ only")
    out = a.out_dir or default_out_dir()
    out.mkdir(parents=True, exist_ok=True)
    stem = out / a.name
    rc = subprocess.call(saver_command(stem, a.timeout))
    if rc != 0 or not stem.with_suffix(".yaml").exists():
        print(f"ERROR: map_saver_cli failed (exit {rc}); is slam_toolbox running and publishing /map?", file=sys.stderr)
        return rc or 1
    print(f"\nsaved {stem}.yaml / .pgm\nnext:\n"
          f"  ros2 run numbat_nav arena_from_map {stem}.yaml --write      # inner floor → arena.yaml\n"
          f"  ros2 launch numbat_nav nav2.launch.py map:={stem}.yaml        # navigate on it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
