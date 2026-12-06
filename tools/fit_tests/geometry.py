"""2D pose maths for the fit tests (flat floor: x, y, yaw; no ROS imports)."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class Pose2D:
    t: float      # seconds (header stamp, or bag receive time where a message has no header)
    x: float      # metres
    y: float      # metres
    yaw: float    # radians

    def dist(self, other: "Pose2D") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


def wrap(a: float) -> float:
    """Angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def compose(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    """Transform a ∘ b (b expressed in a's child frame), each (x, y, yaw)."""
    ax, ay, ayaw = a
    bx, by, byaw = b
    c, s = math.cos(ayaw), math.sin(ayaw)
    return ax + c * bx - s * by, ay + s * bx + c * by, wrap(ayaw + byaw)


def interpolate(series: Sequence[Pose2D], t: float, max_gap_s: float = 1.0) -> Pose2D | None:
    """Pose at time t, linear between neighbours. Within max_gap_s before the first or after the last
    sample the end sample is held (TF style: AMCL's map→odom arrives a little after odom→base).
    None further out, or across a gap > max_gap_s."""
    if not series:
        return None
    times = [p.t for p in series]
    i = bisect_right(times, t)
    if i == 0:
        return series[0] if series[0].t - t <= max_gap_s else None
    if i == len(series):
        return series[-1] if t - series[-1].t <= max_gap_s else None
    a, b = series[i - 1], series[i]
    if b.t - a.t > max_gap_s:
        return None
    f = (t - a.t) / (b.t - a.t) if b.t > a.t else 0.0
    return Pose2D(t, a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), wrap(a.yaw + f * wrap(b.yaw - a.yaw)))


def point_to_polyline(px: float, py: float, line: Sequence[tuple[float, float]]) -> float:
    """Shortest distance from a point to a polyline (metres)."""
    if not line:
        raise ValueError("empty path")
    if len(line) == 1:
        return math.hypot(px - line[0][0], py - line[0][1])
    best = math.inf
    for (x1, y1), (x2, y2) in zip(line, line[1:]):
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        f = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
        best = min(best, math.hypot(px - (x1 + f * dx), py - (y1 + f * dy)))
    return best


def path_length(series: Sequence[Pose2D]) -> float:
    return sum(a.dist(b) for a, b in zip(series, series[1:]))


def percentile(values: Sequence[float], q: float) -> float:
    """Same definition as numbat_bench.stats.percentile (linear between closest ranks)."""
    xs = sorted(values)
    if not xs:
        raise ValueError("percentile of an empty sequence")
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
