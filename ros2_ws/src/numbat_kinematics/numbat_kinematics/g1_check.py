"""Gate G1 (docs/vla-scripted-collection.md §11): FK vs the arm, on the robot.

Two checks, both written to CSV first so the comparison can be re-run offline:

1. ``capture``: read ``get_angles()`` + ``get_coords()`` from the arm at >= 10 poses you choose
   (press Enter at each pose). Uses pymycobot directly; run it when no arm driver owns the port.
   ``--free-move`` releases the servos so the arm can be moved by hand: **hold the arm**, it
   drops under gravity when released.
2. ``compare``: FK flange position vs ``get_coords()`` per pose (mm), and optionally the TCP vs
   tape-measured floor-grid points (``--floor``, needs mount + TCP length in config).

Examples::

    numbat_g1_check capture --port /dev/ttyACM0 --out g1_poses.csv
    numbat_g1_check compare g1_poses.csv --floor g1_floor.csv --report g1_report.md

Floor CSV columns: ``label,j1_deg,...,j6_deg,x_m,y_m`` with x/y measured in ``base_footprint``
while the fingertips touch the marked point. The pass threshold (default 3 mm) is the proposal
in #137 / #134; the team confirms it in the #134 report.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from .core import CalibrationMissing
from .provider import load_model

ANGLE_COLS = [f"j{i}_deg" for i in range(1, 7)]
COORD_COLS = ["x_mm", "y_mm", "z_mm", "rx_deg", "ry_deg", "rz_deg"]


def _connect(port: str, baud: int):
    try:
        from pymycobot import MyCobot280 as Arm  # pymycobot >= 3.6
    except ImportError:
        try:
            from pymycobot import MyCobot as Arm
        except ImportError:
            sys.exit("pymycobot is not installed in this Python environment (pip show pymycobot)")
    return Arm(port, baud)


def _read(arm, tries: int = 5):
    for _ in range(tries):
        angles, coords = arm.get_angles(), arm.get_coords()
        if isinstance(angles, list) and len(angles) == 6 and isinstance(coords, list) and len(coords) == 6:
            return angles, coords
    raise RuntimeError("Arm did not return 6 angles and 6 coords; check the port, power and firmware")


def capture(args) -> int:
    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists; choose a new file (raw data is never overwritten)")
    arm = _connect(args.port, args.baud)
    if args.free_move:
        print("Releasing all servos in 3 s: HOLD THE ARM.")
        import time
        time.sleep(3)
        arm.release_all_servos()
    rows = []
    try:
        while True:
            label = input(f"[{len(rows)} poses] move the arm, then type a label + Enter (empty = 'p{len(rows) + 1}', q = quit): ").strip()
            if label.lower() == "q":
                break
            angles, coords = _read(arm)
            row = {"label": label or f"p{len(rows) + 1}", **dict(zip(ANGLE_COLS, angles)), **dict(zip(COORD_COLS, coords))}
            rows.append(row)
            print("  angles", angles, " coords", coords)
    finally:
        if args.free_move:
            arm.focus_all_servos()
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", *ANGLE_COLS, *COORD_COLS])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} poses to {out}")
    return 0


def _joints(row) -> list[float]:
    return [math.radians(float(row[c])) for c in ANGLE_COLS]


def _summary(errors: list[float]) -> dict:
    s = sorted(errors)
    p95 = s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)] if s else float("nan")
    return {"n": len(s), "p50_mm": statistics.median(s) if s else float("nan"), "p95_mm": p95, "max_mm": max(s) if s else float("nan")}


def compare(args) -> int:
    model = load_model(args.config_dir)
    lines = ["| Pose | FK x, y, z (mm) | get_coords x, y, z (mm) | dx | dy | dz | error (mm) |", "|---|---|---|---|---|---|---|"]
    pose_err = []
    with open(args.poses, newline="") as f:
        for row in csv.DictReader(f):
            fk = model.flange_coords_mm(_joints(row))
            meas = [float(row[c]) for c in ("x_mm", "y_mm", "z_mm")]
            d = [a - b for a, b in zip(fk, meas)]
            e = math.sqrt(sum(v * v for v in d))
            pose_err.append(e)
            lines.append(f"| {row['label']} | {fk[0]:.1f}, {fk[1]:.1f}, {fk[2]:.1f} | {meas[0]:.1f}, {meas[1]:.1f}, {meas[2]:.1f} "
                         f"| {d[0]:+.1f} | {d[1]:+.1f} | {d[2]:+.1f} | {e:.1f} |")
    result = {"threshold_mm": args.threshold_mm, "poses": _summary(pose_err)}
    result["poses"]["pass"] = bool(pose_err) and len(pose_err) >= 10 and max(pose_err) <= args.threshold_mm

    if args.floor:
        lines += ["", "| Floor point | FK TCP x, y (m) | measured x, y (m) | error xy (mm) | FK TCP z (mm) |", "|---|---|---|---|---|"]
        floor_err = []
        try:
            with open(args.floor, newline="") as f:
                for row in csv.DictReader(f):
                    p = model.tcp_in_base_footprint(_joints(row))[:3, 3]
                    mx, my = float(row["x_m"]), float(row["y_m"])
                    e = math.hypot(p[0] - mx, p[1] - my) * 1000.0
                    floor_err.append(e)
                    lines.append(f"| {row['label']} | {p[0]:.3f}, {p[1]:.3f} | {mx:.3f}, {my:.3f} | {e:.1f} | {p[2] * 1000:.1f} |")
        except CalibrationMissing as exc:
            sys.exit(f"Floor check needs the mount and TCP length: {exc}")
        result["floor"] = _summary(floor_err)
        result["floor"]["pass"] = bool(floor_err) and len(floor_err) >= 5 and max(floor_err) <= args.threshold_mm

    text = "\n".join(lines) + "\n\n```json\n" + json.dumps(result, indent=2) + "\n```\n"
    if args.report:
        Path(args.report).write_text(text)
    print(text)
    ok = result["poses"]["pass"] and result.get("floor", {"pass": True})["pass"]
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="numbat_g1_check", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="read angles + coords from the arm at poses you choose")
    c.add_argument("--port", required=True)
    c.add_argument("--baud", type=int, default=115200)
    c.add_argument("--out", required=True)
    c.add_argument("--free-move", action="store_true", help="release servos to move the arm by hand (hold it!)")
    c.set_defaults(func=capture)
    m = sub.add_parser("compare", help="FK vs get_coords (and floor points)")
    m.add_argument("poses")
    m.add_argument("--floor")
    m.add_argument("--report")
    m.add_argument("--config-dir")
    m.add_argument("--threshold-mm", type=float, default=3.0, help="proposal from #137; confirm in the #134 report")
    m.set_defaults(func=compare)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
