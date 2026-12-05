"""The four navigation fit-test metrics (context/01 §7), on pose series. No ROS imports.

Pass marks are the requirement values of context/01 §7 (also in its §13 summary):
  NAV-01  drift ≤ 0.3 m over a 10 m loop (LiDAR corrections off); smooth pose ≥ 30 Hz
  NAV-03  AMCL pose error ≤ 5 cm and 3° at each of 10 taped floor marks
  NAV-08  tracking error ≤ 5 cm; controller 20 Hz on CPU (30 corridor runs)
  NAV-12  final docking error ≤ 2 cm and 3° (30 dockings per station)
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from .geometry import Pose2D, interpolate, path_length, percentile, point_to_polyline, wrap
from .stops import Stop, detect_stops

NAV01 = {"drift_m_per_10m": 0.30, "min_rate_hz": 30.0}
NAV03 = {"pos_cm": 5.0, "yaw_deg": 3.0}
NAV08 = {"tracking_cm": 5.0, "min_rate_hz": 20.0}
NAV12 = {"pos_cm": 2.0, "yaw_deg": 3.0}


def mean_pose(series: Sequence[Pose2D], t0: float, t1: float) -> Pose2D | None:
    """Average pose in [t0, t1] (circular mean for yaw); None if no sample falls inside."""
    inside = [p for p in series if t0 <= p.t <= t1]
    if not inside:
        return None
    n = len(inside)
    yaw = math.atan2(sum(math.sin(p.yaw) for p in inside), sum(math.cos(p.yaw) for p in inside))
    return Pose2D(t1, sum(p.x for p in inside) / n, sum(p.y for p in inside) / n, yaw)


def pose_at_stop(est: Sequence[Pose2D], stop: Stop, settle_s: float) -> Pose2D | None:
    """Estimated pose while standing still: mean after settle_s, else the pose at the stop's end."""
    return mean_pose(est, stop.t_start + settle_s, stop.t_end) or interpolate(est, stop.t_end)


def _error_row(est: Pose2D, truth: Pose2D) -> dict:
    return {
        "est_x_m": round(est.x, 4), "est_y_m": round(est.y, 4), "est_yaw_deg": round(math.degrees(est.yaw), 3),
        "true_x_m": truth.x, "true_y_m": truth.y, "true_yaw_deg": round(math.degrees(truth.yaw), 3),
        "err_cm": round(100 * est.dist(truth), 2),
        "err_deg": round(abs(math.degrees(wrap(est.yaw - truth.yaw))), 3),
    }


def stop_errors(motion: Sequence[Pose2D], est: Sequence[Pose2D], targets: Sequence[tuple[str, Pose2D]], *,
                pos_cm: float, yaw_deg: float, order: Sequence[str] | None = None, match_radius_m: float = 0.5,
                settle_s: float = 0.5, **stop_kwargs) -> list[dict]:
    """One row per stop: estimated pose vs the target it stopped at (floor mark or docking pose).

    Matching: with ``order`` the n-th stop is the n-th target id; otherwise the nearest target within
    match_radius_m. A stop with no target (e.g. a pause on the way) gets target "" and pass = None,
    so it is listed but not counted.
    """
    by_id = dict(targets)
    rows = []
    stops = detect_stops(motion, **stop_kwargs)
    queue = list(order) if order else None
    for stop in stops:
        p = pose_at_stop(est, stop, settle_s)
        if p is None:
            continue
        if queue is not None:
            if not queue:
                break
            tid = queue.pop(0)
            if tid not in by_id:
                raise SystemExit(f"error: --order names {tid!r}, not one of {sorted(by_id)}")
        else:
            near = min(targets, key=lambda kv: p.dist(kv[1]), default=None)
            tid = near[0] if near and p.dist(near[1]) <= match_radius_m else ""
        row = {"target": tid, "t_start_s": round(stop.t_start, 3), "t_end_s": round(stop.t_end, 3)}
        if tid:
            row.update(_error_row(p, by_id[tid]))
            row["pass"] = row["err_cm"] <= pos_cm and row["err_deg"] <= yaw_deg
        else:
            row.update({"est_x_m": round(p.x, 4), "est_y_m": round(p.y, 4), "pass": None})
        rows.append(row)
    return rows


def drift_loop(poses: Sequence[Pose2D], *, t_start: float | None = None, t_end: float | None = None,
               max_drift: float = NAV01["drift_m_per_10m"], min_rate_hz: float = NAV01["min_rate_hz"]) -> dict:
    """NAV-01: closed loop that starts and ends on the same floor mark. End-point error of the EKF pose,
    scaled to 10 m of travel, plus the achieved pose rate."""
    seg = [p for p in poses if (t_start is None or p.t >= t_start) and (t_end is None or p.t <= t_end)]
    if len(seg) < 2:
        raise SystemExit("error: fewer than 2 poses in the loop window")
    length = path_length(seg)
    err = seg[-1].dist(seg[0])
    span = seg[-1].t - seg[0].t
    rate = (len(seg) - 1) / span if span > 0 else 0.0
    per10 = err * 10.0 / length if length > 0 else math.inf
    return {
        "t_start_s": round(seg[0].t, 3), "t_end_s": round(seg[-1].t, 3),
        "length_m": round(length, 3), "end_error_m": round(err, 4),
        "end_yaw_error_deg": round(abs(math.degrees(wrap(seg[-1].yaw - seg[0].yaw))), 3),
        "drift_m_per_10m": round(per10, 4), "pose_rate_hz": round(rate, 2),
        "pass_drift": per10 <= max_drift, "pass_rate": rate >= min_rate_hz,
        "pass": per10 <= max_drift and rate >= min_rate_hz,
    }


def tracking_run(poses: Sequence[Pose2D], paths: Sequence[tuple[float, list]], cmd_times: Sequence[float], *,
                 min_speed: float = 0.02, max_cm: float = NAV08["tracking_cm"],
                 min_rate_hz: float = NAV08["min_rate_hz"]) -> dict:
    """NAV-08: distance from the robot to the latest global plan, sampled while the robot moves.

    Reports mean / p95 / max. context/01 does not say which statistic the 5 cm applies to, so all three
    get a pass column; the experiment owner picks one in the session plan.
    Controller rate = command messages / time between the first and last tracked sample.
    """
    if not paths:
        raise SystemExit("error: no plan messages in the bag")
    errs, tracked = [], []
    k = 0
    for i, p in enumerate(poses):
        while k + 1 < len(paths) and paths[k + 1][0] <= p.t:
            k += 1
        if paths[k][0] > p.t:
            continue
        a, b = poses[max(0, i - 1)], poses[min(len(poses) - 1, i + 1)]
        speed = a.dist(b) / (b.t - a.t) if b.t > a.t else 0.0
        if speed < min_speed:
            continue
        errs.append(100 * point_to_polyline(p.x, p.y, paths[k][1]))
        tracked.append(p.t)
    if not errs:
        raise SystemExit("error: the robot never moved while a plan was active")
    t0, t1 = tracked[0], tracked[-1]
    cmds = [t for t in cmd_times if t0 <= t <= t1]
    rate = (len(cmds) - 1) / (t1 - t0) if len(cmds) > 1 and t1 > t0 else 0.0
    row = {
        "t_start_s": round(t0, 3), "t_end_s": round(t1, 3), "samples": len(errs),
        "mean_cm": round(sum(errs) / len(errs), 2), "p95_cm": round(percentile(errs, 95), 2),
        "max_cm": round(max(errs), 2), "controller_rate_hz": round(rate, 2),
    }
    for stat in ("mean", "p95", "max"):
        row[f"pass_{stat}"] = row[f"{stat}_cm"] <= max_cm
    row["pass_rate"] = rate >= min_rate_hz
    return row


def docking_measured(rows: Iterable[dict], *, pos_cm: float = NAV12["pos_cm"],
                     yaw_deg: float = NAV12["yaw_deg"]) -> list[dict]:
    """NAV-12 from hand measurements against the floor marks: columns station, dx_cm, dy_cm, dyaw_deg."""
    out = []
    for i, r in enumerate(rows, 1):
        try:
            dx, dy, dyaw = float(r["dx_cm"]), float(r["dy_cm"]), float(r["dyaw_deg"])
        except (KeyError, ValueError) as e:
            raise SystemExit(f"error: measured row {i}: needs numeric dx_cm, dy_cm, dyaw_deg ({e})") from None
        err = math.hypot(dx, dy)
        out.append({"target": r.get("station", ""), "run": r.get("run", i), "dx_cm": dx, "dy_cm": dy,
                    "dyaw_deg": dyaw, "err_cm": round(err, 2), "err_deg": abs(dyaw),
                    "pass": err <= pos_cm and abs(dyaw) <= yaw_deg})
    return out


def success_rows(rows: Sequence[dict], key: str = "pass", group: str | None = None) -> list[tuple[str, int, int]]:
    """[(condition, successes, trials)] for numbat_bench.stats.success_table; rows with key None are skipped."""
    counted = [r for r in rows if r.get(key) is not None]
    groups: dict[str, list[dict]] = {}
    if group:
        for r in counted:
            groups.setdefault(str(r.get(group, "")), []).append(r)
    natural = lambda kv: (0, int(kv[0]), "") if kv[0].isdigit() else (1, 0, kv[0])  # noqa: E731  marks 1..10
    out = [(f"{g}", sum(bool(r[key]) for r in rs), len(rs)) for g, rs in sorted(groups.items(), key=natural)]
    if counted:
        out.append(("all", sum(bool(r[key]) for r in counted), len(counted)))
    return out
