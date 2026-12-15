"""Coordinator scenario tests on the simulated world (#67): commands × phases, duplicates, disconnect,
failed pick → re-park (max 2) → unresolved, interlocks, CTL-04."""
import pytest
from sim import World

from numbat_coordinator import core
from numbat_coordinator.core import (ACCEPTED, BUSY, DUPLICATE, FAILED, IDLE, OK, PAUSED, PAUSING, REJECTED,
                                     RUNNING, STOPPING, UNCERTAIN, Result)

TWO_ERASERS = dict(objects={1: ("eraser", 1.5, 1.0), 2: ("eraser", 2.5, 3.0)},
                   lookouts=[((1.0, 1.0, 0.0), [1]), ((2.0, 3.0, 0.0), [2]), ((3.0, 3.0, 0.0), [])])
MIXED = dict(objects={1: ("eraser", 1.5, 1.0), 2: ("screwdriver", 2.5, 3.0), 3: ("glue_stick", 1.0, 3.0),
                      4: ("small_block", 2.0, 2.0)},
             lookouts=[((1.0, 1.0, 0.0), [1, 4]), ((2.0, 3.0, 0.0), [2, 3])])


def started(world_kw=TWO_ERASERS, action="collect", cls="eraser", **settings):
    w = World(**world_kw, **settings)
    assert w.cmd(action, cls) == ACCEPTED
    return w


# ------------------------------------------------------------------ whole tasks

def test_collect_all_erasers():
    w = started()
    w.run()
    assert w.c.state == IDLE and len(w.reports) == 1
    r = w.reports[0]
    assert r["completed"] and not r["stopped_by_user"]
    assert r["objects_per_box"] == [0, 2, 0, 0] and r["objects_unresolved"] == 0
    places = [a for k, a in w.log if k == "manipulate" and a["primitive"] == "place"]
    assert [p["box"] for p in places] == [2, 2] and places[0]["instruction"] == "put the eraser in box 2"
    assert w.log[-1][0] == "align" and w.log[-1][1]["station"] == "home"


def test_sort_everything_each_to_own_box():
    w = started(MIXED, action="sort", cls="")
    w.run()
    assert w.reports[0]["objects_per_box"] == [1, 1, 1, 1] and w.reports[0]["completed"]


def test_collect_ignores_other_classes():
    w = started(MIXED, cls="screwdriver")
    w.run()
    assert w.reports[0]["objects_per_box"] == [1, 0, 0, 0]


def test_nothing_found_returns_home():
    w = started(dict(objects={}, lookouts=[((1.0, 1.0, 0.0), [])]))
    w.run()
    assert w.c.state == IDLE and w.reports[0]["objects_per_box"] == [0, 0, 0, 0]
    assert "manipulate" not in w.kinds()


def test_status_counts_and_phases():
    w = started()
    w.run()
    phases = [s["phase"] for s in w.statuses]
    for p in (1, 2, 3, 4, 5, 6):
        assert p in phases
    assert max(s["objects_found"] for s in w.statuses) == 2


# ------------------------------------------------------------------ failed picks (§6 phase 4)

def test_failed_pick_then_success_reparks():
    w = World(**TWO_ERASERS)
    w.outcomes["pick"].extend([FAILED])
    w.cmd("collect", "eraser")
    w.run()
    attempts = [a["attempt"] for k, a in w.log if k == "approach_pose"]
    assert attempts[:2] == [0, 1]                   # re-park from another side
    assert w.reports[0]["objects_per_box"] == [0, 2, 0, 0]
    assert w.statuses[-2]["retries"] == 1 or any(s["retries"] == 1 for s in w.statuses)
    assert dict(zip(w.reports[0]["failure_causes"], w.reports[0]["failure_counts"]))["grasp"] == 1


def test_three_failed_picks_mark_unresolved():
    w = World(**TWO_ERASERS)
    w.outcomes["pick"].extend([FAILED, FAILED, FAILED])
    w.cmd("collect", "eraser")
    w.run()
    attempts = [a["attempt"] for k, a in w.log if k == "approach_pose"]
    assert attempts[:3] == [0, 1, 2] and attempts[3] == 0     # max 2 re-parks, then next object
    updates = [a for k, a in w.log if k == "target_update" and a["target_id"] == 1]
    assert updates[-1]["state"] == core.T_UNRESOLVED and w.found[1].attempts == 3
    r = w.reports[0]
    assert r["objects_unresolved"] == 1 and r["objects_per_box"] == [0, 1, 0, 0] and not r["completed"]


def test_approach_without_pose_counts_as_attempt():
    w = World(**TWO_ERASERS)
    w.outcomes["approach_pose"].extend([Result(FAILED, "no collision-free pose")] * 3)
    w.cmd("collect", "eraser")
    w.run()
    assert w.reports[0]["objects_unresolved"] == 1


def test_uncertain_pick_pauses_then_continue():
    w = World(**TWO_ERASERS)
    w.outcomes["pick"].append(UNCERTAIN)
    w.cmd("collect", "eraser")
    w.run()
    assert w.c.state == PAUSED and w.c.paused and "uncertain" in w.c.last_error
    assert w.cmd("continue") == ACCEPTED
    w.run()
    assert w.reports[0]["objects_per_box"] == [0, 2, 0, 0]
    # resumed in phase 4: the pick is retried without driving to a new parking pose first
    i = max(i for i, (k, a) in enumerate(w.log) if k == "camera_check")
    after = [k for k, _ in w.log[i:]]
    assert after.index("manipulate") < after.index("drive")


# ------------------------------------------------------------------ command rules (CTL-02)

def test_duplicate_command_id_ignored():
    w = World(**TWO_ERASERS)
    assert w.cmd("collect", "eraser", cid="same") == ACCEPTED
    task = w.c.task.task_id
    assert w.cmd("collect", "eraser", cid="same") == DUPLICATE
    assert w.c.task.task_id == task and w.c.status()["last_command_reply"] == DUPLICATE


def test_collect_while_running_is_busy():
    w = started()
    w.hold = {"drive"}
    w.run()
    assert w.cmd("collect", "screwdriver") == BUSY and w.c.task.object_class == "eraser"


@pytest.mark.parametrize("action", ["pause", "continue", "stop"])
def test_control_commands_need_a_task(action):
    assert World().cmd(action, task_id="") == REJECTED


def test_late_command_for_old_task_rejected():
    w = started()
    old = w.c.task.task_id
    w.run()                                          # task finished
    assert w.cmd("collect", "eraser") == ACCEPTED
    assert w.cmd("stop", task_id=old) == REJECTED and w.c.state == RUNNING


def test_unknown_class_and_action_rejected():
    w = World()
    assert w.cmd("collect", "banana") == REJECTED
    assert w.cmd("dance") == REJECTED


def test_continue_while_running_and_pause_while_paused_rejected():
    w = started()
    w.hold = {"drive"}
    w.run()
    assert w.cmd("continue") == REJECTED
    assert w.cmd("pause") == ACCEPTED and w.c.state == PAUSED
    assert w.cmd("pause") == REJECTED


# ------------------------------------------------------------------ pause / continue / stop in every phase

def hold_in_phase(w, phase, kind):
    """Run until an operation of `kind` is pending while the task is in `phase`."""
    w.hold = {kind}
    for _ in range(50):
        w.run()
        if kind in w.pending and w.c.task.phase == phase:
            return
        if kind in w.pending:
            w.complete(kind)
    raise AssertionError(f"never reached {kind} in phase {phase}")


PHASE_OPS = [(2, "drive"), (2, "next_lookout"), (3, "drive"), (3, "approach_pose"), (4, "manipulate"),
             (5, "drive"), (5, "align"), (5, "manipulate"), (6, "drive"), (6, "align")]


@pytest.mark.parametrize("phase,kind", PHASE_OPS)
def test_pause_then_continue_in_every_phase(phase, kind):
    w = started()
    hold_in_phase(w, phase, kind)
    assert w.cmd("pause") == ACCEPTED
    assert w.c.state == PAUSED and w.c.paused
    if kind in core.MOTION:
        assert w.cancelled and w.cancelled[-1].kind == kind     # base stops / arm holds
    assert w.interlock[-1] is True                              # base stopped
    w.hold = set()
    w.pending.clear()
    assert w.cmd("continue") == ACCEPTED
    w.run()
    assert w.c.state == IDLE
    r = w.reports[-1]
    assert r["objects_per_box"] == [0, 2, 0, 0] and not r["stopped_by_user"]
    assert w.c.status()["phase"] == 0
    kinds = w.kinds()
    i = len(kinds) - 1 - kinds[::-1].index("camera_check")
    assert kinds[i - 1] == "localize"                           # fresh localisation + camera check


@pytest.mark.parametrize("phase,kind", PHASE_OPS)
def test_stop_in_every_phase_returns_home(phase, kind):
    w = started()
    hold_in_phase(w, phase, kind)
    held = w.c.task.held
    assert w.cmd("stop") == ACCEPTED
    w.hold = set()
    w.pending.clear()
    w.run()
    assert w.c.state == IDLE
    r = w.reports[-1]
    assert r["stopped_by_user"] and not r["completed"]
    tail = w.log[-4:]
    assert [k for k, _ in tail][-3:] == ["carry_pose", "drive", "align"] and tail[-1][1]["station"] == "home"
    if held:                                                     # held object is kept, not placed
        i = max(i for i, (k, _) in enumerate(w.log) if k == "carry_pose")
        assert not any(k == "manipulate" for k, _ in w.log[i:])


@pytest.mark.parametrize("phase,kind", [(3, "drive"), (5, "manipulate")])
def test_stop_while_paused(phase, kind):
    w = started()
    hold_in_phase(w, phase, kind)
    w.cmd("pause")
    w.hold, _ = set(), w.pending.clear()
    assert w.cmd("stop") == ACCEPTED
    w.run()
    assert w.c.state == IDLE and w.reports[-1]["stopped_by_user"]


def test_pause_during_return_after_stop_keeps_stopped_flag():
    w = started()
    hold_in_phase(w, 3, "drive")
    w.cmd("stop")
    w.pending.clear()
    hold_in_phase(w, 6, "align")
    assert w.cmd("pause") == ACCEPTED and w.c.state == PAUSED
    w.hold, _ = set(), w.pending.clear()
    assert w.cmd("continue") == ACCEPTED and w.c.state == STOPPING
    w.run()
    assert w.reports[-1]["stopped_by_user"]


def test_pausing_until_base_confirms_stop():
    """CTL-04: 'pausing' → 'paused' only after the motion ended AND the base reports stopped."""
    w = started()
    hold_in_phase(w, 3, "drive")
    w.c.on_base_stopped(False)                   # odometry still shows motion
    assert w.cmd("pause") == ACCEPTED
    assert w.c.state == PAUSING and not w.c.paused
    assert w.statuses[-1]["state"] == PAUSING and not w.statuses[-1]["paused"]
    w.c.on_base_stopped(True)
    assert w.c.state == PAUSED and w.c.paused


def test_new_collect_replaces_paused_task_held_object_first():
    w = started()
    hold_in_phase(w, 5, "drive")                 # carrying an eraser to box 2
    assert w.c.task.held == "eraser"
    w.cmd("pause")
    w.hold, _ = set(), w.pending.clear()
    old = w.c.task.task_id
    assert w.cmd("collect", "screwdriver", task_id="") == ACCEPTED
    assert w.c.task.task_id != old
    w.run()
    places = [a for k, a in w.log if k == "manipulate" and a["primitive"] == "place"]
    assert places[-1]["box"] == 2                # the held eraser went to its own box
    assert w.reports[0]["task_id"] == old and "replaced" in w.reports[0]["failure_causes"]
    assert w.reports[-1]["objects_per_box"][1] == 1


# ------------------------------------------------------------------ safety

def test_contact_loss_pauses():
    w = started()
    w.hold = {"drive"}
    w.run()
    w.tick(2.0)
    assert w.c.state == RUNNING
    w.tick(1.5)                                   # 3.5 s without heartbeat > 3 s (SAF-03)
    assert w.c.state == PAUSED and "contact" in w.c.last_error
    w.c.on_heartbeat()
    w.tick(0.5)
    assert w.c.state == PAUSED                    # reconnect does not resume on its own


def test_contact_loss_does_not_pause_return_home():
    w = started()
    hold_in_phase(w, 3, "drive")
    w.cmd("stop")
    w.pending.clear()
    hold_in_phase(w, 6, "align")                  # returning home, no heartbeat from here on
    w.tick(5.0)
    assert w.c.state == STOPPING and "contact" not in w.c.last_error
    w.hold = set()
    w.complete("align")                           # home reached
    w.run()
    assert w.c.state == IDLE and w.reports[-1]["stopped_by_user"]


def test_heartbeat_keeps_running():
    w = started()
    w.hold = {"drive"}
    w.run()
    for _ in range(10):
        w.c.on_heartbeat()
        w.tick(1.0)
    assert w.c.state == RUNNING


def test_interlock_and_carry_pose_around_every_drive():
    w = started()
    w.run()
    kinds = w.kinds()
    for i, k in enumerate(kinds):
        if k == "drive":
            assert kinds[i - 1] == "carry_pose"
    # interlock: False before each drive/align, True after; starts and ends True
    assert w.interlock[0] is True and w.interlock[-1] is True
    n_motion = sum(1 for k in kinds if k in ("drive", "align"))
    assert w.interlock.count(False) == n_motion


def test_yolo_paused_only_in_pick_and_place():
    w = started()
    w.run()
    phase = None
    paused = False
    for k, a in w.log:
        if k == "yolo_paused":
            paused = a["paused"]
        if k == "manipulate":
            assert paused
        if k == "next_lookout":
            assert not paused


def test_localisation_failure_pauses():
    w = World(**TWO_ERASERS)
    w.outcomes["localize"].append(Result(FAILED, "covariance too large"))
    w.cmd("collect", "eraser")
    w.run()
    assert w.c.state == PAUSED and "localisation" in w.c.last_error


def test_repeated_nav_failures_pause():
    w = World(**TWO_ERASERS)
    w.outcomes["drive"].extend([FAILED, FAILED, FAILED])
    w.cmd("collect", "eraser")
    w.run()
    assert w.c.state == PAUSED and "navigation failed 3" in w.c.last_error


def test_place_failure_retries_then_pauses():
    w = World(**TWO_ERASERS)
    w.outcomes["place"].extend([FAILED, FAILED])
    w.cmd("collect", "eraser")
    w.run()
    assert w.c.state == PAUSED and "not verified" in w.c.last_error
    assert w.c.task.held == "eraser"


def test_target_confirmed_while_driving_to_lookout_interrupts():
    w = started()
    hold_in_phase(w, 2, "drive")
    lookout = w.pending["drive"]
    w.found[9] = core.TargetInfo(9, "eraser", core.T_CONFIRMED, 1.2, 0.8)
    w.objects[9] = ("eraser", 1.2, 0.8)
    w._publish_targets()
    assert w.cancelled and w.cancelled[-1] is lookout
    w.hold = set()
    w.run()
    first_pick = next(a for k, a in w.log if k == "manipulate" and a["primitive"] == "pick")
    assert first_pick["target_id"] == 9


# ------------------------------------------------------------------ look pose before pick (#144)
def _arm_ops(w):
    """(phase-relevant) sequence of approach drives, look poses, picks and places."""
    out = []
    for k, a in w.log:
        if k == "drive" and a["purpose"] == "approach":
            out.append("park")
        elif k == "manipulate":
            out.append(a["primitive"])
    return out


def test_look_pose_between_parking_and_every_pick():
    w = started()
    w.run()
    assert _arm_ops(w) == ["park", "look_pose", "pick", "place", "park", "look_pose", "pick", "place"]
    looks = [a for k, a in w.log if k == "manipulate" and a["primitive"] == "look_pose"]
    assert [(a["target_id"], a["x"], a["y"]) for a in looks] == [(1, 1.5, 1.0), (2, 2.5, 3.0)]
    assert all(a["object_class"] == "eraser" and a["box"] == 0 for a in looks)


def test_look_pose_uses_the_latest_remembered_position():
    w = started()
    w.hold = {"manipulate"}
    w.run()
    assert w.pending["manipulate"].args["primitive"] == "look_pose"
    w.found[1].x, w.found[1].y = 1.55, 1.02                          # memory refined meanwhile
    w._publish_targets()
    w.hold = set()
    w.complete("manipulate", Result(FAILED, "sim: unreachable"))      # first look fails → re-park, look again
    looks = [a for k, a in w.log if k == "manipulate" and a["primitive"] == "look_pose" and a["target_id"] == 1]
    assert (looks[0]["x"], looks[0]["y"]) == (1.5, 1.0)
    assert (looks[1]["x"], looks[1]["y"]) == (1.55, 1.02)


def test_failed_look_pose_counts_as_attempt_and_reparks():
    w = started()
    w.outcomes["look_pose"].extend([FAILED])
    w.run()
    assert _arm_ops(w)[:5] == ["park", "look_pose", "park", "look_pose", "pick"]
    r = w.reports[-1]
    assert r["objects_per_box"] == [0, 2, 0, 0] and r["failure_causes"] == ["look_pose"]
    ups = [a for k, a in w.log if k == "target_update" and a["state"] == core.T_ATTEMPTED]
    assert ups == [{"target_id": 1, "state": core.T_ATTEMPTED, "increment": True}]


def test_look_pose_failing_every_time_marks_unresolved():
    w = started()
    w.outcomes["look_pose"].extend([FAILED] * 3)
    w.run()
    assert "pick" not in _arm_ops(w)[:7]
    assert w.reports[-1]["objects_unresolved"] == 1


def test_uncertain_look_pose_pauses():
    w = started()
    w.outcomes["look_pose"].append(UNCERTAIN)
    w.run()
    assert w.c.state == PAUSED and "look pose uncertain" in w.c.last_error


def test_continue_in_phase_4_repeats_look_pose_before_pick():
    w = started()
    w.hold = {"manipulate"}
    w.run()
    w.complete("manipulate")                                          # look pose done, pick now pending
    assert w.pending["manipulate"].args["primitive"] == "pick"
    assert w.cmd("pause") == ACCEPTED and w.c.state == PAUSED
    w.hold = set()
    w.pending.clear()
    n = len(w.log)
    assert w.cmd("continue") == ACCEPTED
    w.run()
    after = [a["primitive"] for k, a in w.log[n:] if k == "manipulate"]
    assert after[:2] == ["look_pose", "pick"]                         # no re-park, look pose again
    assert not any(k == "drive" and a["purpose"] == "approach" for k, a in w.log[n:n + 8])


def test_place_has_no_look_pose():
    w = started()
    w.run()
    ops = _arm_ops(w)
    for i, op in enumerate(ops):
        if op == "place":
            assert ops[i - 1] == "pick"


def test_approach_refines_once_when_target_sharpens_during_drive():
    """If close-range localization shifts a target > 4 cm during approach drive, re-approach once before pick."""
    w = started()
    hold_in_phase(w, 3, "drive")
    # While driving to the initial far-range estimate (1.5, 1.0), close-range observations sharpen it by 12 cm
    w.found[1].x, w.found[1].y = 1.62, 1.00
    w._publish_targets()
    w.hold = set()
    w.complete("drive")
    w.run()
    approaches_t1 = [a for k, a in w.log if k == "approach_pose" and a["target_id"] == 1]
    assert len(approaches_t1) == 2 and [a["attempt"] for a in approaches_t1] == [0, 0]
    looks_t1 = [a for k, a in w.log if k == "manipulate" and a["primitive"] == "look_pose" and a["target_id"] == 1]
    assert (looks_t1[0]["x"], looks_t1[0]["y"]) == (1.62, 1.00)
    assert w.reports[-1]["objects_per_box"] == [0, 2, 0, 0]

