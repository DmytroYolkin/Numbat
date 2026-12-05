#!/usr/bin/env python3
"""Navigation fit tests from rosbags (#26), one command per test. See tools/fit_tests/README.md.

  fit_test.py amcl     BAG...  NAV-03  pose error at the 10 floor marks       (cm, °)
  fit_test.py drift    BAG...  NAV-01  end-point drift of a closed loop       (m per 10 m, pose Hz)
  fit_test.py tracking BAG...  NAV-08  distance to the global plan + ctrl Hz  (cm, Hz)  one bag per run
  fit_test.py docking  BAG...  NAV-12  final pose vs docking pose             (cm, °)
  fit_test.py docking --measured runs.csv   NAV-12 from tape measurements (station,dx_cm,dy_cm,dyaw_deg)

Output in --out (default ./fit_<test>_<time>): rows.csv, summary.md + summary.json (successes with a
Wilson 95 % CI, numbat_bench #7) and an error plot (if matplotlib is installed).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fit_tests import arena, metrics, output  # noqa: E402


def _bag_poses(bag_path: str, *sources: str):
    from fit_tests.bagio import Bag

    topics = {"/tf", "/tf_static"} | {s for s in sources if not s.startswith("tf:")}
    bag = Bag.read(bag_path, topics)
    return bag, [bag.poses(s) for s in sources]


def _stop_kwargs(a) -> dict:
    return {"max_speed": a.stop_speed, "min_dwell_s": a.stop_dwell_s, "settle_s": a.settle_s}


def cmd_stops(a, targets, requirement: str, limits: dict) -> tuple[list[dict], dict]:
    rows = []
    for bag_path in a.bags:
        _, (motion, est) = _bag_poses(bag_path, a.motion, a.pose)
        for r in metrics.stop_errors(motion, est, targets, pos_cm=limits["pos_cm"], yaw_deg=limits["yaw_deg"],
                                     order=a.order.split(",") if a.order else None,
                                     match_radius_m=a.match_radius_m, **_stop_kwargs(a)):
            rows.append({"bag": Path(bag_path).name, **r})
    tables = {f"{requirement}: ≤ {limits['pos_cm']:g} cm and {limits['yaw_deg']:g}° per stop":
              metrics.success_rows(rows, group="target")}
    return rows, tables


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="test", required=True)

    def common(p, pose_default: str):
        p.add_argument("bags", nargs="*", help="rosbag2 directories (MCAP or sqlite3)")
        p.add_argument("--out", type=Path, help="output directory (default ./fit_<test>_<time>)")
        p.add_argument("--pose", default=pose_default, help=f"evaluated pose source (default {pose_default})")
        p.add_argument("--no-plot", action="store_true")

    def stops_opts(p):
        p.add_argument("--motion", default="/odometry/filtered", help="dense pose stream used to find stops")
        p.add_argument("--config-dir", help="config directory with arena.yaml (default: repo config/)")
        p.add_argument("--order", help="comma-separated target ids in stop order (default: nearest target)")
        p.add_argument("--match-radius-m", type=float, default=0.5, help="nearest-target radius (default 0.5 m)")
        p.add_argument("--stop-speed", type=float, default=0.01, help="still below this speed, m/s (default 0.01)")
        p.add_argument("--stop-dwell-s", type=float, default=2.0, help="minimum stop length, s (default 2)")
        p.add_argument("--settle-s", type=float, default=0.5, help="ignore the first s of each stop (default 0.5)")

    p = sub.add_parser("amcl", help="NAV-03 AMCL pose error at floor marks")
    common(p, "tf:map>base_footprint")
    stops_opts(p)
    p = sub.add_parser("drift", help="NAV-01 drift over a closed loop, LiDAR corrections off")
    common(p, "/odometry/filtered")
    p.add_argument("--start-s", type=float, help="loop start, s from the bag's first pose (default: first pose)")
    p.add_argument("--end-s", type=float, help="loop end, s from the bag's first pose (default: last pose)")
    p = sub.add_parser("tracking", help="NAV-08 tracking error and controller rate, one bag per run")
    common(p, "tf:map>base_footprint")
    p.add_argument("--plan", default="/plan", help="nav_msgs/Path topic of the global plan (default /plan)")
    p.add_argument("--cmd", default="/cmd_vel_nav", help="controller output topic (default /cmd_vel_nav)")
    p.add_argument("--min-speed", type=float, default=0.02, help="only samples faster than this, m/s")
    p = sub.add_parser("docking", help="NAV-12 docking error (bag or tape measurements)")
    common(p, "tf:map>base_footprint")
    stops_opts(p)
    p.set_defaults(match_radius_m=0.3)
    p.add_argument("--measured", type=Path, help="CSV of tape measurements: station,dx_cm,dy_cm,dyaw_deg[,run]")
    a = ap.parse_args(argv)

    if not a.bags and not getattr(a, "measured", None):
        ap.error("give at least one bag" + (" or --measured" if a.test == "docking" else ""))
    out = a.out or Path(f"fit_{a.test}_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    plot = None

    if a.test == "amcl":
        rows, tables = cmd_stops(a, arena.floor_marks(a.config_dir), "NAV-03", metrics.NAV03)
        req = "NAV-03"
        if not a.no_plot:
            plot = output.plot_errors(rows, out, x="floor mark", y="err_cm", limit=metrics.NAV03["pos_cm"],
                                      title="NAV-03 AMCL position error at floor marks")
    elif a.test == "docking":
        req = "NAV-12"
        if a.measured:
            with a.measured.open(newline="") as f:
                rows = metrics.docking_measured(csv.DictReader(f))
            tables = {"NAV-12: ≤ 2 cm and 3° (tape measurements)": metrics.success_rows(rows, group="target")}
        else:
            rows, tables = cmd_stops(a, arena.docking_poses(a.config_dir), "NAV-12", metrics.NAV12)
        if not a.no_plot:
            plot = output.plot_errors(rows, out, x="station", y="err_cm", limit=metrics.NAV12["pos_cm"],
                                      title="NAV-12 final docking error")
    elif a.test == "drift":
        req = "NAV-01"
        rows = []
        for bag_path in a.bags:
            _, (poses,) = _bag_poses(bag_path, a.pose)
            t0 = poses[0].t if poses else 0.0
            r = metrics.drift_loop(poses, t_start=None if a.start_s is None else t0 + a.start_s,
                                   t_end=None if a.end_s is None else t0 + a.end_s)
            rows.append({"bag": Path(bag_path).name, "target": Path(bag_path).name, **r})
        tables = {"NAV-01 drift ≤ 0.3 m / 10 m": metrics.success_rows(rows, key="pass_drift"),
                  "NAV-01 pose ≥ 30 Hz": metrics.success_rows(rows, key="pass_rate")}
        if not a.no_plot:
            plot = output.plot_errors(rows, out, x="loop", y="drift_m_per_10m", limit=metrics.NAV01["drift_m_per_10m"],
                                      title="NAV-01 drift per 10 m (LiDAR corrections off)")
    else:  # tracking
        from fit_tests.bagio import Bag

        req = "NAV-08"
        rows = []
        for bag_path in a.bags:
            topics = {"/tf", "/tf_static", a.plan, a.cmd} | ({a.pose} if not a.pose.startswith("tf:") else set())
            bag = Bag.read(bag_path, topics)
            r = metrics.tracking_run(bag.poses(a.pose), bag.paths(a.plan), bag.times(a.cmd), min_speed=a.min_speed)
            rows.append({"bag": Path(bag_path).name, "target": Path(bag_path).name, **r})
        tables = {f"NAV-08 tracking {s} ≤ 5 cm": metrics.success_rows(rows, key=f"pass_{s}") for s in ("mean", "p95", "max")}
        tables["NAV-08 controller ≥ 20 Hz"] = metrics.success_rows(rows, key="pass_rate")
        if not a.no_plot:
            plot = output.plot_errors(rows, out, x="run", y="p95_cm", limit=metrics.NAV08["tracking_cm"],
                                      title="NAV-08 tracking error p95 per run")

    output.write_csv(rows, out / "rows.csv")
    md = output.write_summary(out, a.test, req, rows, tables,
                              extra={"bags": [str(b) for b in a.bags], "plot": str(plot) if plot else None})
    print(md.read_text())
    print(f"rows: {out / 'rows.csv'}" + (f"\nplot: {plot}" if plot else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
