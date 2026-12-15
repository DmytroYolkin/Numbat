"""Target memory (NAV-06, PER-03/04/05; context/01 §6 phases 2–4). Pure Python + numpy, no ROS.

Every detection with valid depth becomes an observation (class, map x/y, range, score, size).
Observations join the nearest remembered target of the same class within a range-adaptive merge
distance, else they start a new candidate (never shown on the map until confirmed).

  candidate ──(≥ confirm_frames consistent, confident observations within confirm_window_s)──▶ confirmed
  candidate ──(not seen for candidate_timeout_s)──▶ forgotten   (limits false targets, PER-04)
  confirmed ──(continuously refined with inverse-range-squared weighting as robot gets closer)
  confirmed / attempted / done / unresolved persist through the 0.3 m depth blind zone (NAV-06);
  an unattempted confirmed ghost repeatedly observed as empty in the clear frustum can be demoted
  when miss_demote_frames > 0.

Motion / turn gating: during fast rotation (|yaw_rate| > max_turn_rate_radps) and for turn_settle_s
afterward, observations are gated so turn-induced TF/depth skew neither plants new ghosts nor
corrupts confirmed map positions. Once settled, detections resume confirming and refining normally.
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
    confirm_min_span_s: float = 0.0    # minimum time span between first & last confirming obs (robot: ~0.4 s)
    merge_distance_m: float = 0.10     # base association distance at close range (objects ≤ 120 mm, PER-05 30 mm)
    max_merge_distance_m: float = 0.35 # cap for range-adaptive association when reconciling far → close estimates
    range_assoc_slope: float = 0.12    # extra association radius per metre beyond assoc_ref_range_m
    assoc_ref_range_m: float = 0.60    # close range where base merge_distance_m applies
    candidate_timeout_s: float = 3.0   # unconfirmed candidate forgotten after this silence
    min_score: float = 0.0             # detections below are ignored (unsure objects never enter memory)
    min_confirm_score: float = 0.0     # minimum mean score across confirming window to promote to confirmed
    max_confirm_std_m: float = 0.15    # maximum RMS spread (m) to promote candidate → confirmed (<= 0 disables)
    max_observation_range_m: float = 0.0  # >0: reject detections farther than this range (noisy stereo depth)
    max_confirm_range_m: float = 0.0   # >0: detections beyond this can update known targets, not confirm new ones
    range_weight_ref_m: float = 0.40   # denominator floor for inverse-range-squared weighting
    closer_decay_ratio: float = 0.75   # if obs range < best_range * ratio, decay accumulated far-range bias
    closer_decay_factor: float = 0.35  # weight multiplier applied to prior far-range sums on closer approach
    max_turn_rate_radps: float = 0.25  # |yaw_rate| above this triggers turn gating (<= 0 disables)
    turn_settle_s: float = 0.60        # settle time after turning stops before observations resume
    miss_demote_frames: int = 0        # >0: clear-view misses before dropping an unattempted confirmed ghost
    freeze_after_attempt: bool = True  # attempted targets keep their position (blind zone, NAV-06)


@dataclass
class Observation:
    object_class: str
    x: float
    y: float
    stamp: float                       # capture time, s
    size_mm: float = float("nan")
    score: float = 1.0
    range_m: float = float("nan")      # camera-to-object depth (m); NaN falls back to unweighted mean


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
    best_range_m: float = float("nan")
    last_range_m: float = float("nan")
    max_score: float = 0.0
    consecutive_misses: int = 0
    _sum_w: float = 0.0
    _sum_wx: float = 0.0
    _sum_wy: float = 0.0
    _sum_wsq: float = 0.0              # Σ w · (x² + y²) for weighted RMS spread
    _sizes: list = field(default_factory=list)
    _recent: list = field(default_factory=list)         # stamps of recent observations (confirmation window)
    _recent_scores: list = field(default_factory=list)  # parallel scores for recent observations

    @property
    def mean_recent_score(self) -> float:
        if not self._recent_scores:
            return self.max_score
        return float(sum(self._recent_scores) / len(self._recent_scores))

    @property
    def position_std_m(self) -> float:
        """Weighted RMS distance of the observations from their mean; NaN with one observation."""
        if self.observations < 2 or self._sum_w <= 0.0:
            return float("nan")
        mx = self._sum_wx / self._sum_w
        my = self._sum_wy / self._sum_w
        var = self._sum_wsq / self._sum_w - mx * mx - my * my
        return math.sqrt(max(var, 0.0))


class TargetMemory:
    def __init__(self, params: Params | None = None) -> None:
        self.p = params or Params()
        self.targets: dict[int, Target] = {}
        self._next_id = 1
        self.version = 0               # increments on every change (publish on change)
        self._last_turn_stamp: float = -math.inf

    # ---------------------------------------------------------------- motion / turn gating
    def record_motion(self, stamp: float, yaw_rate_radps: float) -> bool:
        """Record base/camera yaw rate at `stamp`. Returns True if turn gating is active."""
        if not (math.isfinite(stamp) and math.isfinite(yaw_rate_radps)):
            return False
        if self.p.max_turn_rate_radps > 0.0 and abs(yaw_rate_radps) > self.p.max_turn_rate_radps:
            self._last_turn_stamp = max(self._last_turn_stamp, stamp)
            return True
        return self.is_turn_gated(stamp)

    def is_turn_gated(self, stamp: float) -> bool:
        """True while turning or during the post-turn settle window."""
        if self.p.max_turn_rate_radps <= 0.0 or not math.isfinite(self._last_turn_stamp):
            return False
        return (self._last_turn_stamp - 0.5) <= stamp < (self._last_turn_stamp + self.p.turn_settle_s)

    # ---------------------------------------------------------------- input
    def observe(self, obs: Observation, *, yaw_rate_radps: float | None = None) -> Target | None:
        """Add one observation; returns the target it joined or created (None if ignored/gated)."""
        if yaw_rate_radps is not None:
            self.record_motion(obs.stamp, yaw_rate_radps)
        if self.is_turn_gated(obs.stamp):
            return None
        if obs.score < self.p.min_score or not (math.isfinite(obs.x) and math.isfinite(obs.y)):
            return None
        if (self.p.max_observation_range_m > 0.0 and math.isfinite(obs.range_m)
                and obs.range_m > self.p.max_observation_range_m):
            return None
        t = self._nearest(obs.object_class, obs.x, obs.y, obs.range_m)
        if t is None:
            t = Target(self._next_id, obs.object_class, CANDIDATE, obs.x, obs.y, observations=0,
                       first_seen=obs.stamp, last_seen=obs.stamp)
            self._next_id += 1
            self.targets[t.id] = t
        self._add(t, obs)
        t = self._merge_duplicates(t)
        self.version += 1
        return t

    def _assoc_distance(self, t: Target, obs_range_m: float) -> float:
        far = self.p.assoc_ref_range_m
        if math.isfinite(t.best_range_m):
            far = max(far, t.best_range_m)
        if math.isfinite(obs_range_m):
            far = max(far, obs_range_m)
        extra = max(0.0, far - self.p.assoc_ref_range_m) * self.p.range_assoc_slope
        return min(self.p.max_merge_distance_m, self.p.merge_distance_m + extra)

    def _nearest(self, cls: str, x: float, y: float, obs_range_m: float = float("nan")) -> Target | None:
        best, best_d = None, math.inf
        for t in self.targets.values():
            if t.object_class != cls or t.state == DONE:
                continue
            d = math.hypot(t.x - x, t.y - y)
            gate = self._assoc_distance(t, obs_range_m)
            if d <= gate and d < best_d:
                best, best_d = t, d
        return best

    def _obs_weight(self, obs: Observation) -> float:
        if not math.isfinite(obs.range_m):
            return 1.0
        r = max(obs.range_m, self.p.range_weight_ref_m)
        conf = max(0.1, min(1.0, obs.score))
        return conf / (r * r)

    def _can_confirm(self, t: Target) -> bool:
        if len(t._recent) < self.p.confirm_frames:
            return False
        if self.p.confirm_min_span_s > 0.0 and (t._recent[-1] - t._recent[0]) < self.p.confirm_min_span_s:
            return False
        if t.mean_recent_score < self.p.min_confirm_score:
            return False
        if (self.p.max_confirm_std_m > 0.0 and t.observations >= 2
                and math.isfinite(t.position_std_m) and t.position_std_m > self.p.max_confirm_std_m):
            return False
        if (self.p.max_confirm_range_m > 0.0 and math.isfinite(t.best_range_m)
                and t.best_range_m > self.p.max_confirm_range_m):
            return False
        return True

    def _add(self, t: Target, obs: Observation) -> None:
        frozen = self.p.freeze_after_attempt and t.state in (ATTEMPTED, UNRESOLVED)
        w = self._obs_weight(obs)
        # When a significantly closer view arrives, decay old far-range accumulated weight so far bias
        # cannot anchor the map estimate away from accurate close-range measurements.
        if (not frozen and t.observations > 0 and math.isfinite(obs.range_m) and math.isfinite(t.best_range_m)
                and obs.range_m < t.best_range_m * self.p.closer_decay_ratio):
            f = self.p.closer_decay_factor
            t._sum_w *= f
            t._sum_wx *= f
            t._sum_wy *= f
            t._sum_wsq *= f

        t.observations += 1
        t.consecutive_misses = 0
        t.last_seen = max(t.last_seen, obs.stamp)
        t.max_score = max(t.max_score, obs.score)
        if math.isfinite(obs.range_m):
            t.last_range_m = obs.range_m
            t.best_range_m = obs.range_m if not math.isfinite(t.best_range_m) else min(t.best_range_m, obs.range_m)
        t._sum_w += w
        t._sum_wx += w * obs.x
        t._sum_wy += w * obs.y
        t._sum_wsq += w * (obs.x * obs.x + obs.y * obs.y)
        if not frozen and t._sum_w > 0.0:
            t.x, t.y = t._sum_wx / t._sum_w, t._sum_wy / t._sum_w
        if math.isfinite(obs.size_mm):
            t._sizes.append(obs.size_mm)
            t.size_mm = float(np.median(t._sizes))

        pairs = [(s, sc) for s, sc in zip(t._recent, t._recent_scores) if obs.stamp - s <= self.p.confirm_window_s]
        pairs.append((obs.stamp, obs.score))
        pairs.sort(key=lambda p: p[0])
        t._recent = [s for s, _ in pairs]
        t._recent_scores = [sc for _, sc in pairs]
        if t.state == CANDIDATE and self._can_confirm(t):
            t.state = CONFIRMED

    def _merge_duplicates(self, t: Target) -> Target:
        for other in list(self.targets.values()):
            if other is t or other.object_class != t.object_class or other.state == DONE:
                continue
            gate = self._assoc_distance(other, t.best_range_m)
            if math.hypot(other.x - t.x, other.y - t.y) > gate:
                continue
            keep, drop = (other, t) if other.id < t.id else (t, other)
            keep.observations += drop.observations
            keep.consecutive_misses = min(keep.consecutive_misses, drop.consecutive_misses)
            keep._sum_w += drop._sum_w
            keep._sum_wx += drop._sum_wx
            keep._sum_wy += drop._sum_wy
            keep._sum_wsq += drop._sum_wsq
            keep._sizes += drop._sizes
            pairs = sorted(
                list(zip(keep._recent, keep._recent_scores)) + list(zip(drop._recent, drop._recent_scores)),
                key=lambda p: p[0],
            )
            keep._recent = [s for s, _ in pairs]
            keep._recent_scores = [sc for _, sc in pairs]
            keep.attempts = max(keep.attempts, drop.attempts)
            keep.max_score = max(keep.max_score, drop.max_score)
            keep.first_seen = min(keep.first_seen, drop.first_seen)
            keep.last_seen = max(keep.last_seen, drop.last_seen)
            if math.isfinite(drop.best_range_m):
                keep.best_range_m = (
                    drop.best_range_m if not math.isfinite(keep.best_range_m)
                    else min(keep.best_range_m, drop.best_range_m)
                )
            if math.isfinite(drop.last_range_m):
                keep.last_range_m = drop.last_range_m
            if STATES.index(drop.state) > STATES.index(keep.state):
                keep.state = drop.state
            if not (self.p.freeze_after_attempt and keep.state in (ATTEMPTED, UNRESOLVED)) and keep._sum_w > 0.0:
                keep.x, keep.y = keep._sum_wx / keep._sum_w, keep._sum_wy / keep._sum_w
            if keep.state == CANDIDATE and self._can_confirm(keep):
                keep.state = CONFIRMED
            if keep._sizes:
                keep.size_mm = float(np.median(keep._sizes))
            del self.targets[drop.id]
            return keep
        return t

    # ---------------------------------------------------------------- negative evidence & expiry
    def apply_frustum_misses(self, seen_ids: set[int], visible_ids: set[int], stamp: float) -> list[int]:
        """Drop unattempted confirmed ghosts after repeated clear frustum views with no detection."""
        if self.p.miss_demote_frames <= 0 or self.is_turn_gated(stamp):
            return []
        removed: list[int] = []
        for tid in list(visible_ids):
            if tid in seen_ids:
                continue
            t = self.targets.get(tid)
            if t is None or t.state != CONFIRMED:
                continue
            t.consecutive_misses += 1
            needed = self.p.miss_demote_frames
            if math.isfinite(t.best_range_m) and t.best_range_m <= 0.90 and t.observations >= 8:
                needed = int(needed * 2)
            if t.consecutive_misses >= needed:
                del self.targets[tid]
                removed.append(tid)
        if removed:
            self.version += 1
        return removed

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
        self._last_turn_stamp = -math.inf
        self.version += 1

    def snapshot(self) -> list[Target]:
        return sorted(self.targets.values(), key=lambda t: t.id)


# -------------------------------------------------------------------- geometry helpers (used by the node)

def mask_depth(mask: np.ndarray, depth_m: np.ndarray, x0: int, y0: int, min_m: float, max_m: float,
               min_pixels: int = 10) -> tuple[float, float, float, np.ndarray] | None:
    """Foreground-trimmed depth under the mask and pixel centroid in full-image coordinates.

    mask is cropped to the box with origin (x0, y0); depth is the full aligned depth image (m).
    Only depths inside [min_m, max_m] count (depth blind below 0.3 m, §5.3). For masks with
    >= 25 valid pixels, uses the 35th percentile (median of the closer 70%) so background floor
    pixels leaking into mask edges do not bias the object farther away. Returns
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
    z_ok = z[ok]
    z_est = float(np.percentile(z_ok, 35.0)) if z_ok.size >= 25 else float(np.median(z_ok))
    return float(us[ok].mean()), float(vs[ok].mean()), z_est, np.stack([us[ok], vs[ok], z_ok], axis=1)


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
