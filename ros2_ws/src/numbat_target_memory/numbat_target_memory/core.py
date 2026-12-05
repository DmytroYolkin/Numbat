"""Target memory (NAV-06, PER-03/04/05; context/01 §6 phases 2–4). Pure Python + numpy, no ROS.

Every detection with valid depth becomes an observation (class, map x/y, size). An observation joins the
nearest remembered target of the same class within `merge_distance_m`, else it starts a new candidate.

  candidate ──(≥ confirm_frames observations within confirm_window_s)──▶ confirmed
  candidate ──(not seen for candidate_timeout_s)──▶ forgotten   (limits false targets, PER-04)
  confirmed / attempted / done / unresolved are never forgotten: the remembered map position is what
  the robot drives to inside the 0.3 m depth blind zone (NAV-06), and the coordinator sets
  attempted (+1 attempt), done and unresolved through update().

Positions are a running mean of the observations; position_std_m is their spread. Two targets of the
same class that drift within merge distance of each other are merged (the older ID is kept).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CANDIDATE, CONFIRMED, ATTEMPTED, DONE, UNRESOLVED = "candidate", "confirmed", "attempted", "done", "unresolved"
STATES = (CANDIDATE, CONFIRMED, ATTEMPTED, DONE, UNRESOLVED)


@dataclass
class Params:
    confirm_frames: int = 3            # N observations ... (PER-03: confirmed within 2 s; 3 frames at 10 Hz = 0.3 s)
    confirm_window_s: float = 2.0      # ... within this time
    merge_distance_m: float = 0.10     # d: same object if closer (objects ≤ 120 mm long, PER-05 30 mm)
    candidate_timeout_s: float = 3.0   # unconfirmed candidate forgotten after this silence
    min_score: float = 0.0             # detections below are ignored (yolo_seg already thresholds)
    freeze_after_attempt: bool = True  # attempted targets keep their position (blind zone, NAV-06)


@dataclass
class Observation:
    object_class: str
    x: float
    y: float
    stamp: float                       # capture time, s
    size_mm: float = float("nan")
    score: float = 1.0


@dataclass
class Target:
    id: int
    object_class: str
    state: str
    x: float
    y: float
    observations: int = 1
    attempts: int = 0
    size_mm: float = float("nan")
    first_seen: float = 0.0
    last_seen: float = 0.0
    _sum_x: float = 0.0
    _sum_y: float = 0.0
    _sum_sq: float = 0.0               # Σ (x² + y²) for the spread
    _sizes: list = field(default_factory=list)
    _recent: list = field(default_factory=list)   # stamps of recent observations (confirmation window)

    @property
    def position_std_m(self) -> float:
        """RMS distance of the observations from their mean; NaN with one observation."""
        if self.observations < 2:
            return float("nan")
        n = self.observations
        var = self._sum_sq / n - (self._sum_x / n) ** 2 - (self._sum_y / n) ** 2
        return math.sqrt(max(var, 0.0))


class TargetMemory:
    def __init__(self, params: Params | None = None) -> None:
        self.p = params or Params()
        self.targets: dict[int, Target] = {}
        self._next_id = 1
        self.version = 0               # increments on every change (publish on change)

    # ---------------------------------------------------------------- input
    def observe(self, obs: Observation) -> Target | None:
        """Add one observation; returns the target it joined or created (None if ignored)."""
        if obs.score < self.p.min_score or not (math.isfinite(obs.x) and math.isfinite(obs.y)):
            return None
        t = self._nearest(obs.object_class, obs.x, obs.y)
        if t is None:
            t = Target(self._next_id, obs.object_class, CANDIDATE, obs.x, obs.y, observations=0,
                       first_seen=obs.stamp, last_seen=obs.stamp)
            self._next_id += 1
            self.targets[t.id] = t
        self._add(t, obs)
        self._merge_duplicates(t)
        self.version += 1
        return t

    def _nearest(self, cls: str, x: float, y: float) -> Target | None:
        best, best_d = None, self.p.merge_distance_m
        for t in self.targets.values():
            if t.object_class != cls or t.state == DONE:
                continue
            d = math.hypot(t.x - x, t.y - y)
            if d <= best_d:
                best, best_d = t, d
        return best

    def _add(self, t: Target, obs: Observation) -> None:
        t.observations += 1
        t.last_seen = max(t.last_seen, obs.stamp)
        t._sum_x += obs.x
        t._sum_y += obs.y
        t._sum_sq += obs.x * obs.x + obs.y * obs.y
        frozen = self.p.freeze_after_attempt and t.state in (ATTEMPTED, UNRESOLVED)
        if not frozen:
            t.x, t.y = t._sum_x / t.observations, t._sum_y / t.observations
        if math.isfinite(obs.size_mm):
            t._sizes.append(obs.size_mm)
            t.size_mm = float(np.median(t._sizes))
        t._recent = [s for s in t._recent + [obs.stamp] if obs.stamp - s <= self.p.confirm_window_s]
        if t.state == CANDIDATE and len(t._recent) >= self.p.confirm_frames:
            t.state = CONFIRMED

    def _merge_duplicates(self, t: Target) -> None:
        for other in list(self.targets.values()):
            if other is t or other.object_class != t.object_class or other.state == DONE:
                continue
            if math.hypot(other.x - t.x, other.y - t.y) > self.p.merge_distance_m:
                continue
            keep, drop = (other, t) if other.id < t.id else (t, other)
            keep.observations += drop.observations
            keep._sum_x += drop._sum_x
            keep._sum_y += drop._sum_y
            keep._sum_sq += drop._sum_sq
            keep._sizes += drop._sizes
            keep._recent = sorted(keep._recent + drop._recent)
            keep.attempts = max(keep.attempts, drop.attempts)
            keep.first_seen = min(keep.first_seen, drop.first_seen)
            keep.last_seen = max(keep.last_seen, drop.last_seen)
            if STATES.index(drop.state) > STATES.index(keep.state):
                keep.state = drop.state
            if not (self.p.freeze_after_attempt and keep.state in (ATTEMPTED, UNRESOLVED)):
                keep.x, keep.y = keep._sum_x / keep.observations, keep._sum_y / keep.observations
            if keep._sizes:
                keep.size_mm = float(np.median(keep._sizes))
            del self.targets[drop.id]
            return

    # ---------------------------------------------------------------- time
    def expire(self, now: float) -> list[int]:
        """Forget candidates not seen for candidate_timeout_s; returns their IDs."""
        gone = [t.id for t in self.targets.values()
                if t.state == CANDIDATE and now - t.last_seen > self.p.candidate_timeout_s]
        for i in gone:
            del self.targets[i]
        if gone:
            self.version += 1
        return gone

    # ---------------------------------------------------------------- coordinator
    def update(self, target_id: int, state: str, increment_attempts: bool = False) -> tuple[bool, str]:
        t = self.targets.get(target_id)
        if t is None:
            return False, f"unknown target {target_id}"
        if state and state not in STATES:
            return False, f"unknown state {state!r}"
        if state == CANDIDATE and t.state != CANDIDATE:
            return False, "cannot return a target to candidate"
        if increment_attempts:
            t.attempts += 1
        if state:
            t.state = state
        self.version += 1
        return True, ""

    def reset(self) -> None:
        """New task: forget everything (IDs keep increasing, so an old ID never names a new target)."""
        self.targets.clear()
        self.version += 1

    def snapshot(self) -> list[Target]:
        return sorted(self.targets.values(), key=lambda t: t.id)


# -------------------------------------------------------------------- geometry helpers (used by the node)

def mask_depth(mask: np.ndarray, depth_m: np.ndarray, x0: int, y0: int, min_m: float, max_m: float,
               min_pixels: int = 10) -> tuple[float, float, float, np.ndarray] | None:
    """Median depth under the mask and the mask's pixel centroid in full-image coordinates.

    mask is cropped to the box with origin (x0, y0); depth is the full aligned depth image (m).
    Only depths inside [min_m, max_m] count (depth blind below 0.3 m, §5.3). Returns
    (u, v, depth, valid_pixel_coords) or None when fewer than min_pixels are valid.
    """
    ys, xs = np.nonzero(mask)
    us, vs = xs + x0, ys + y0
    inside = (us >= 0) & (vs >= 0) & (us < depth_m.shape[1]) & (vs < depth_m.shape[0])
    us, vs = us[inside], vs[inside]
    z = depth_m[vs, us]
    ok = np.isfinite(z) & (z >= min_m) & (z <= max_m)
    if ok.sum() < min_pixels:
        return None
    return float(us[ok].mean()), float(vs[ok].mean()), float(np.median(z[ok])), np.stack([us[ok], vs[ok], z[ok]], axis=1)


def back_project(u: float, v: float, z: float, fx: float, fy: float, cx: float, cy: float) -> tuple[float, float, float]:
    """Pixel + depth → point in the camera optical frame (x right, y down, z forward)."""
    return (u - cx) * z / fx, (v - cy) * z / fy, z


def longest_side_mm(pixels_uvz: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> float:
    """Longest side of the object from its valid mask pixels: extent along the first principal axis
    of the back-projected points, plus one pixel footprint (same method as the evaluation script, #42)."""
    if len(pixels_uvz) < 3:
        return float("nan")
    u, v, z = pixels_uvz[:, 0], pixels_uvz[:, 1], pixels_uvz[:, 2]
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1)
    c = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    proj = c @ vt[0]
    return float((proj.max() - proj.min() + np.median(z) / ((fx + fy) / 2)) * 1000.0)
