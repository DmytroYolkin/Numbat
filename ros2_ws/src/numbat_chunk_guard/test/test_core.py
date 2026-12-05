"""ChunkGuard decisions without ROS (#56)."""
import pytest

from numbat_chunk_guard.core import ChunkGuard

S = 1_000_000_000
NOW = 1000 * S


def guard(**kw):
    clears = []
    g = ChunkGuard(log=lambda _m: None, on_clear=clears.append, **kw)
    g.set_active_goal("goal-a")
    g.set_task_status("running", 4, NOW)
    return g, clears


def age(ms):
    return NOW - int(ms * 1e6)


def test_valid_chunk_passes():
    g, _ = guard()
    assert g.check("goal-a", 1, 4, age(120), NOW)
    assert g.rejects == []


@pytest.mark.parametrize("ms,ok", [(0, True), (500, True), (500.001, False), (501, False), (5000, False)])
def test_image_age_boundary(ms, ok):
    g, _ = guard()
    assert g.check("goal-a", 1, 4, age(ms), NOW) is ok
    if not ok:
        assert g.rejects[-1].category == "image_age" and "> 500 ms" in g.rejects[-1].detail


def test_future_image_rejected():
    g, _ = guard()
    assert not g.check("goal-a", 1, 4, NOW + 50_000_000, NOW)
    assert g.rejects[-1].category == "future_image"


@pytest.mark.parametrize("setup,goal,phase,category", [
    (lambda g: None, "goal-old", 4, "obsolete_goal"),
    (lambda g: g.set_active_goal(""), "goal-a", 4, "no_active_goal"),
    (lambda g: g.set_task_status("running", 5, NOW), "goal-a", 4, "phase"),
    (lambda g: g.set_task_status("pausing", 4, NOW), "goal-a", 4, "task_state"),
    (lambda g: g.set_task_status("paused", 4, NOW), "goal-a", 4, "task_state"),
    (lambda g: g.set_task_status("stopping", 6, NOW), "goal-a", 4, "task_state"),
    (lambda g: g.set_task_status("idle", 0, NOW), "goal-a", 4, "task_state"),
    (lambda g: None, "goal-a", 3, "phase"),
])
def test_obsolete_chunk_rejected(setup, goal, phase, category):
    g, _ = guard()
    setup(g)
    assert not g.check(goal, 1, phase, age(50), NOW)
    assert g.rejects[-1].category == category


def test_stale_or_missing_status_rejected():
    g = ChunkGuard(log=lambda _m: None)
    g.set_active_goal("goal-a")
    assert not g.check("goal-a", 1, 4, age(10), NOW)
    assert g.rejects[-1].category == "status_stale"
    g.set_task_status("running", 4, NOW - 4 * S)          # last status 4 s ago (> 3 s)
    assert not g.check("goal-a", 2, 4, age(10), NOW)
    assert g.rejects[-1].category == "status_stale"


@pytest.mark.parametrize("change,reason", [
    (lambda g: g.set_task_status("pausing", 4, NOW), "task pausing"),
    (lambda g: g.set_task_status("stopping", 6, NOW), "task stopping"),
    (lambda g: g.set_task_status("running", 5, NOW), "phase change 4 -> 5"),
    (lambda g: g.set_active_goal("goal-b"), "active goal changed"),
    (lambda g: g.set_active_goal(""), "active goal changed"),
])
def test_pause_stop_phase_goal_change_clear_the_queue(change, reason):
    g, clears = guard()
    change(g)
    assert len(clears) == 1 and reason in clears[0]


def test_no_clear_on_first_status_repeat_or_resume():
    clears = []
    g = ChunkGuard(log=lambda _m: None, on_clear=clears.append)
    g.set_task_status("paused", 4, NOW)        # first status
    g.set_task_status("running", 4, NOW)       # resume: queue is already empty
    g.set_task_status("running", 4, NOW)       # periodic repeat
    g.set_active_goal("goal-a")                # first goal
    assert clears == []


def test_every_reject_is_logged_with_reason():
    logs = []
    g = ChunkGuard(log=logs.append)
    g.set_active_goal("goal-a")
    g.set_task_status("running", 4, NOW)
    g.check("goal-a", 7, 4, age(900), NOW)
    assert logs and "goal-a#7" in logs[-1] and "image age 900 ms" in logs[-1]


def test_authorisation_only_check_ignores_image_age():
    """Per dispatched point: a chunk that started fresh keeps running as its image ages, but still stops on Pause."""
    g, _ = guard()
    assert g.check("goal-a", 1, 4, age(900), NOW, check_age=False)
    g.set_task_status("pausing", 4, NOW)
    assert not g.check("goal-a", 1, 4, age(900), NOW, check_age=False)
    assert g.rejects[-1].category == "task_state"
