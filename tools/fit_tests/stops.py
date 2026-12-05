"""Find the places where the robot stood still (floor-mark stops, docking end poses)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .geometry import Pose2D, wrap


@dataclass(frozen=True)
class Stop:
    t_start: float
    t_end: float

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


def detect_stops(motion: Sequence[Pose2D], *, max_speed: float = 0.01, max_turn_dps: float = 1.0,
                 min_dwell_s: float = 2.0, window_s: float = 0.5) -> list[Stop]:
    """Intervals of at least min_dwell_s where the robot moved < max_speed (m/s) and turned
    < max_turn_dps (deg/s), judged over windows of window_s (smooths sensor noise).

    motion: a dense pose stream (odometry). AMCL poses are too sparse for this: AMCL only updates
    after the robot has moved a set distance.
    """
    if len(motion) < 2:
        return []
    still = []
    j = 0
    for i, p in enumerate(motion):
        while motion[j].t < p.t - window_s:
            j += 1
        q = motion[j]
        dt = p.t - q.t
        if dt <= 0:
            still.append(True if i == 0 else still[-1])
            continue
        speed = p.dist(q) / dt
        turn = math.degrees(abs(wrap(p.yaw - q.yaw))) / dt
        still.append(speed < max_speed and turn < max_turn_dps)
    stops, start, last = [], None, None
    for p, s in zip(motion, still):
        if s:
            start = p.t if start is None else start
            last = p.t  # the stop ends at its last still sample, not the first moving one
        elif start is not None:
            if last - start >= min_dwell_s:
                stops.append(Stop(start, last))
            start = None
    if start is not None and last - start >= min_dwell_s:
        stops.append(Stop(start, last))
    return stops
