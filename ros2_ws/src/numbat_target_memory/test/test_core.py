"""Target memory core (#28): confirmation, duplicate merging, blind-zone persistence, attempts, expiry."""
import math

import numpy as np
import pytest

from numbat_target_memory import core
from numbat_target_memory.core import Observation as Obs


def mem(**kw):
    return core.TargetMemory(core.Params(**kw))


def test_confirmed_after_n_frames_within_window():
    m = mem(confirm_frames=3, confirm_window_s=2.0)
    t = m.observe(Obs("eraser", 1.0, 1.0, 0.0))
    assert t.state == core.CANDIDATE
    m.observe(Obs("eraser", 1.01, 1.0, 0.1))
    assert t.state == core.CANDIDATE
    m.observe(Obs("eraser", 0.99, 1.0, 0.2))
    assert t.state == core.CONFIRMED and len(m.targets) == 1


def test_sparse_frames_do_not_confirm():
    m = mem(confirm_frames=3, confirm_window_s=1.0, candidate_timeout_s=10.0)
    for i in range(3):
        t = m.observe(Obs("eraser", 1.0, 1.0, i * 1.5))   # 1.5 s apart: never 3 inside a 1 s window
    assert t.state == core.CANDIDATE


def test_far_observations_are_separate_targets():
    m = mem(merge_distance_m=0.10)
    a = m.observe(Obs("eraser", 1.0, 1.0, 0.0))
    b = m.observe(Obs("eraser", 1.2, 1.0, 0.0))
    c = m.observe(Obs("screwdriver", 1.0, 1.0, 0.0))     # same place, other class
    assert len({a.id, b.id, c.id}) == 3


def test_position_is_mean_with_spread():
    m = mem()
    for x in (0.98, 1.00, 1.02):
        t = m.observe(Obs("glue_stick", x, 2.0, 0.0))
    assert (t.x, t.y) == pytest.approx((1.0, 2.0))
    assert t.position_std_m == pytest.approx(math.sqrt((0.02 ** 2 * 2) / 3))
    assert t.observations == 3


def test_duplicates_merge_when_they_drift_together():
    m = mem(merge_distance_m=0.10)
    a = m.observe(Obs("eraser", 1.00, 1.0, 0.0))
    b = m.observe(Obs("eraser", 1.12, 1.0, 0.0))
    assert len(m.targets) == 2
    # 1.07 joins the nearer b (0.05 vs 0.07) and pulls it to 1.095 → within 0.10 of a → merged into the older ID
    m.observe(Obs("eraser", 1.07, 1.0, 0.1))
    assert len(m.targets) == 1 and a.id in m.targets and b.id not in m.targets
    assert m.targets[a.id].observations == 3


def test_candidate_expires_confirmed_persists():
    m = mem(candidate_timeout_s=3.0)
    ghost = m.observe(Obs("eraser", 3.0, 3.0, 0.0))        # one false detection
    real = m.observe(Obs("eraser", 1.0, 1.0, 0.0))
    for s in (0.1, 0.2):
        m.observe(Obs("eraser", 1.0, 1.0, s))
    assert m.expire(10.0) == [ghost.id]
    assert real.id in m.targets and m.targets[real.id].state == core.CONFIRMED


def test_blind_zone_target_kept_without_observations():
    """Robot drives to the target; inside 0.3 m no depth → no observations for a long time; target stays."""
    m = mem()
    for s in (0.0, 0.1, 0.2):
        t = m.observe(Obs("small_block", 1.0, 1.0, s, size_mm=32.0))
    for now in (5.0, 60.0, 600.0):
        m.expire(now)
    assert t.id in m.targets and (t.x, t.y) == (1.0, 1.0) and t.size_mm == 32.0


def test_attempt_counter_and_states():
    m = mem()
    for s in (0.0, 0.1, 0.2):
        t = m.observe(Obs("eraser", 1.0, 1.0, s))
    assert m.update(t.id, core.ATTEMPTED, increment_attempts=True) == (True, "")
    assert m.update(t.id, core.ATTEMPTED, increment_attempts=True) == (True, "")
    assert t.attempts == 2 and t.state == core.ATTEMPTED
    assert m.update(t.id, core.UNRESOLVED)[0] and t.state == core.UNRESOLVED
    assert m.update(t.id, core.CANDIDATE) == (False, "cannot return a target to candidate")
    assert m.update(99, core.DONE)[0] is False
    assert m.update(t.id, "bogus")[0] is False


def test_attempted_position_frozen_but_observations_counted():
    m = mem()
    for s in (0.0, 0.1, 0.2):
        t = m.observe(Obs("eraser", 1.0, 1.0, s))
    m.update(t.id, core.ATTEMPTED, increment_attempts=True)
    m.observe(Obs("eraser", 1.05, 1.0, 1.0))               # object nudged by the failed grasp, seen again
    assert (t.x, t.y) == (1.0, 1.0) and t.observations == 4


def test_done_target_does_not_absorb_new_objects():
    m = mem()
    for s in (0.0, 0.1, 0.2):
        t = m.observe(Obs("eraser", 1.0, 1.0, s))
    m.update(t.id, core.DONE)
    n = m.observe(Obs("eraser", 1.0, 1.0, 5.0))
    assert n.id != t.id and n.state == core.CANDIDATE


def test_reset_keeps_ids_unique():
    m = mem()
    first = m.observe(Obs("eraser", 1.0, 1.0, 0.0)).id
    m.reset()
    assert not m.targets
    assert m.observe(Obs("eraser", 1.0, 1.0, 0.0)).id > first


def test_score_and_nan_filter():
    m = mem(min_score=0.5)
    assert m.observe(Obs("eraser", 1.0, 1.0, 0.0, score=0.3)) is None
    assert m.observe(Obs("eraser", float("nan"), 1.0, 0.0)) is None
    assert not m.targets


def test_mask_depth_ignores_blind_zone_and_floor():
    depth = np.full((100, 100), 1.0, np.float32)
    mask = np.ones((10, 10), bool)
    r = core.mask_depth(mask, depth, 40, 40, 0.3, 3.0)
    assert r is not None and r[:3] == pytest.approx((44.5, 44.5, 1.0))
    depth[40:50, 40:50] = 0.2                                # inside the blind zone
    assert core.mask_depth(mask, depth, 40, 40, 0.3, 3.0) is None


def test_back_project_and_size():
    assert core.back_project(320, 200, 1.0, 500, 500, 320, 200) == pytest.approx((0.0, 0.0, 1.0))
    assert core.back_project(370, 200, 2.0, 500, 500, 320, 200)[0] == pytest.approx(0.2)
    us, vs = np.meshgrid(np.arange(30, 50), np.arange(40, 50))
    pix = np.stack([us.ravel(), vs.ravel(), np.ones(us.size)], axis=1)
    assert core.longest_side_mm(pix, 500, 500, 50, 50) == pytest.approx(40.0, abs=0.5)
