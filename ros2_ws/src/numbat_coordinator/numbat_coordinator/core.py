"""Coordinator state machine (context/01 §3.2, §6, §11.2; CTL-01/02/04, SAF-03/04). Pure Python, no ROS.

The task is a *script*: a generator that yields operations (drive, align, manipulate, service calls, waits)
and receives each result. The ROS node (or a test world) executes the operations and feeds the results
back through ``Coordinator.on_result``. Commands and safety events arrive through ``on_command``,
``tick`` (heartbeat watchdog) and ``on_targets``.

  Pause    : the script is dropped; a running motion (drive/align/manipulate) is cancelled. "pausing" turns
             into "paused" only after every motion goal has ended and the base is stopped (CTL-04).
  Continue : fresh localisation + camera check, then the same phase restarts from its beginning, with the
             task context (current target, attempt, held object) kept.
  Stop     : script dropped, motion cancelled, carry pose, return home (phase 6), report.
  New collect/sort while paused: replaces the task; an object in the gripper goes to its own box first.

Look pose (#144, DEC-018): in phase 4 the arm first goes to the look pose above the target's remembered
position (``manipulate`` with primitive ``look_pose``; the executor turns the map point into joints with
numbat_kinematics.look), then the pick starts, so the policy sees the same start as in the demonstrations.
A failed look pose counts as a failed attempt (re-park from another side).

Interlocks (SAF-04): before every drive the arm goes to carry pose and /interlock/base_stopped turns false;
after every drive it turns true again. Manipulation is only started with the base stopped. YOLO is paused
in phases 4–5 and resumed when phases 1–3 start. Only one wheel owner at a time: Nav2 or station_align,
never both (drive and align are separate, sequential operations).
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, Optional

# --------------------------------------------------------------------------- constants (match the .msg files)
IDLE, RUNNING, PAUSING, PAUSED, STOPPING = "idle", "running", "pausing", "paused", "stopping"
P_COMMAND, P_WHERE, P_SEARCH, P_APPROACH, P_PICK, P_PLACE, P_RETURN = range(7)
COLLECT, SORT, PAUSE, CONTINUE, STOP = "collect", "sort", "pause", "continue", "stop"
ACCEPTED, BUSY, REJECTED, DUPLICATE = "accepted", "busy", "rejected", "duplicate"
T_CANDIDATE, T_CONFIRMED, T_ATTEMPTED, T_DONE, T_UNRESOLVED = "candidate", "confirmed", "attempted", "done", "unresolved"
OK, FAILED, CANCELED, UNCERTAIN = "ok", "failed", "canceled", "uncertain"
MOTION = ("drive", "align", "manipulate")


@dataclass
class Op:
    """One operation for the executor. kind: drive | align | manipulate | carry_pose | localize |
    camera_check | next_lookout | approach_pose | target_update | target_reset | yolo_paused | wait."""
    kind: str
    args: dict = field(default_factory=dict)
    token: int = 0
    interruptible: bool = False      # drive/wait in search: cancelled when a requested target is confirmed


@dataclass
class Result:
    status: str                      # OK | FAILED | CANCELED | UNCERTAIN
    reason: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class TargetInfo:
    id: int
    object_class: str
    state: str
    x: float
    y: float
    attempts: int = 0


@dataclass
class Settings:
    classes: dict                    # name -> {"box": int, "pick_instruction": str, "place_instruction": str}
    stations: dict                   # name -> (x, y, yaw) docking pose in map ("home", "box_1" ...)
    max_repark: int = 2              # robot.yaml navigation.max_repark_attempts
    contact_loss_s: float = 3.0      # robot.yaml timing.contact_loss_pause_s (SAF-03)
    predock_distance_m: float = 0.40 # waiting spot in front of a station before AprilTag alignment
    lookout_dwell_s: float = 1.0     # time at a lookout for detections to be confirmed
    manipulate_timeout_s: float = 60.0
    look_pose_timeout_s: float = 15.0
    align_timeout_s: float = 30.0
    max_nav_failures: int = 3        # consecutive drive failures before pausing with an error
    place_retries: int = 1
    approach_refine_threshold_m: float = 0.04  # re-approach once if target pose sharpened > 4 cm during drive


@dataclass
class Task:
    task_id: str
    action: str
    object_class: str                # empty for sort
    start: float
    phase: int = P_WHERE
    target_id: int = 0               # current target (phases 3–5)
    attempt: int = 0                 # approach attempt for the current target (0 first, then re-parks)
    held: str = ""                   # class of the object in the gripper
    lookout_reset: bool = True       # next lookout request resets coverage (first one of the task)
    objects_per_box: list = field(default_factory=lambda: [0, 0, 0, 0])
    unresolved: int = 0
    retries: int = 0
    interventions: int = 0
    failures: dict = field(default_factory=dict)
    nav_failures: int = 0
    stopped: bool = False            # Stop received: the return home ends with stopped_by_user

    def fail(self, cause: str) -> None:
        self.failures[cause] = self.failures.get(cause, 0) + 1


Script = Generator[Op, Result, None]


class _Halt(Exception):
    """Raised inside a script to pause with an error; ends the script at once."""


class Coordinator:
    def __init__(self, settings: Settings, now: Callable[[], float],
                 execute: Callable[[Op], None], cancel: Callable[[Op], None],
                 publish: Callable[["Coordinator"], None], report: Callable[[dict], None],
                 set_interlock: Callable[[bool], None], robot_xy: Callable[[], Optional[tuple]] = lambda: None,
                 new_id: Callable[[], str] = lambda: str(uuid.uuid4())) -> None:
        self.s = settings
        self.now, self._execute, self._cancel = now, execute, cancel
        self._publish, self._report, self._interlock, self._robot_xy = publish, report, set_interlock, robot_xy
        self._new_id = new_id
        self.state = IDLE
        self.paused = False
        self.task: Task | None = None
        self.last_error = ""
        self.last_command_id = self.last_reply = self.last_message = ""
        self.seen_commands: set[str] = set()
        self.targets: dict[int, TargetInfo] = {}
        self.base_stopped = True
        self.last_heartbeat = now()
        self._script: Script | None = None
        self._op: Op | None = None
        self._token = 0
        self._after_motion: Callable[[], None] | None = None   # what to do once the cancelled motion ended
        self._interlock(True)

    # ======================================================================= public API (events)
    def on_command(self, cmd: dict) -> str:
        """cmd: command_id, task_id, action, object_class. Returns the reply (also in the status)."""
        cid = cmd.get("command_id", "")
        if not cid:
            return self._reply(cid, REJECTED, "command without command_id")
        if cid in self.seen_commands:
            return self._reply(cid, DUPLICATE, "command already received")
        self.seen_commands.add(cid)
        action, tid = cmd.get("action", ""), cmd.get("task_id", "")
        if action in (COLLECT, SORT):
            if self.state in (RUNNING, PAUSING, STOPPING):
                return self._reply(cid, BUSY, f"busy with task {self.task.task_id if self.task else ''}")
            cls = cmd.get("object_class", "")
            if action == COLLECT and cls not in self.s.classes:
                return self._reply(cid, REJECTED, f"unknown object class {cls!r}")
            self._start_task(action, cls if action == COLLECT else "")
            return self._reply(cid, ACCEPTED, f"task {self.task.task_id} started")
        if action not in (PAUSE, CONTINUE, STOP):
            return self._reply(cid, REJECTED, f"unknown action {action!r}")
        if self.task is None or self.state == IDLE:
            return self._reply(cid, REJECTED, "no task")
        if tid != self.task.task_id:
            return self._reply(cid, REJECTED, f"command for task {tid!r}, current task is {self.task.task_id!r}")
        if action == PAUSE:
            if self.state not in (RUNNING, STOPPING):
                return self._reply(cid, REJECTED, f"cannot pause while {self.state}")
            self._pause("paused by user")
            return self._reply(cid, ACCEPTED, "pausing")
        if action == CONTINUE:
            if self.state != PAUSED:
                return self._reply(cid, REJECTED, f"cannot continue while {self.state}")
            self._continue()
            return self._reply(cid, ACCEPTED, "continuing")
        # STOP
        if self.task.stopped:
            return self._reply(cid, REJECTED, "already stopping")
        self._stop()
        return self._reply(cid, ACCEPTED, "stopping")

    def on_heartbeat(self) -> None:
        self.last_heartbeat = self.now()

    def tick(self) -> None:
        """Periodic: control-page watchdog (SAF-03). Only while running: the return home after Stop is not
        paused on contact loss (decision 2026-12-05), so a lost page cannot leave the robot halfway home."""
        if self.state == RUNNING and self.now() - self.last_heartbeat > self.s.contact_loss_s:
            self._pause("control page contact lost")

    def on_targets(self, targets: list[TargetInfo]) -> None:
        self.targets = {t.id: t for t in targets}
        op = self._op
        if op is not None and op.interruptible and self.state == RUNNING and self._pick_target() is not None:
            self._cancel(op)             # requested object confirmed while searching → go and get it

    def on_base_stopped(self, stopped: bool) -> None:
        """Base speed below threshold (from odometry); completes a pending pause."""
        self.base_stopped = stopped
        self._maybe_finish_motion()

    def on_result(self, token: int, result: Result) -> None:
        op = self._op
        if op is None or token != op.token:
            return                       # stale result (operation of a dropped script)
        self._op = None
        if op.kind in ("drive", "align"):
            self._interlock(True)
        if self._after_motion is not None:
            self._maybe_finish_motion()
            return
        self._advance(result)

    # ======================================================================= status
    def objects_found(self) -> int:
        return sum(1 for t in self.targets.values() if self._requested(t.object_class) and t.state != T_CANDIDATE)

    def status(self) -> dict:
        t = self.task
        return {"task_id": t.task_id if t else "", "state": self.state, "paused": self.paused,
                "phase": t.phase if t else P_COMMAND, "action": t.action if t else "",
                "object_class": t.object_class if t else "",
                "objects_per_box": list(t.objects_per_box) if t else [0, 0, 0, 0],
                "objects_found": self.objects_found() if t else 0, "objects_unresolved": t.unresolved if t else 0,
                "retries": t.retries if t else 0, "last_error": self.last_error,
                "last_command_id": self.last_command_id, "last_command_reply": self.last_reply,
                "last_command_message": self.last_message}

    # ======================================================================= internals: commands
    def _reply(self, cid: str, reply: str, message: str) -> str:
        self.last_command_id, self.last_reply, self.last_message = cid, reply, message
        self._publish(self)
        return reply

    def _requested(self, cls: str) -> bool:
        t = self.task
        return t is not None and (t.action == SORT or cls == t.object_class)

    def _start_task(self, action: str, cls: str) -> None:
        held = ""
        if self.task is not None:        # replacing a paused task
            held = self.task.held
            self._send_report(completed=False, stopped=False, replaced=True)
        self.task = Task(self._new_id(), action, cls, self.now(), held=held)
        self.last_error = ""
        self.last_heartbeat = self.now()  # grace period for the control-page watchdog
        self.state, self.paused = RUNNING, False
        self._run(self._main(new_task=True))

    def _pause(self, why: str) -> None:
        self.state, self.last_error = PAUSING, ("" if why == "paused by user" else why)
        self._drop_script(then=self._paused)

    def _paused(self) -> None:
        self.state, self.paused = PAUSED, True
        self._publish(self)

    def _continue(self) -> None:
        self.state = STOPPING if self.task.stopped else RUNNING
        self.paused, self.last_error = False, ""
        self.last_heartbeat = self.now()
        self._run(self._resume())

    def _stop(self) -> None:
        self.state, self.paused = STOPPING, False
        self.task.stopped = True
        self._drop_script(then=lambda: self._run(self._return_home(stopped=True)))

    def _drop_script(self, then: Callable[[], None]) -> None:
        self._script = None
        op = self._op
        if op is not None and op.kind in MOTION:
            self._after_motion = then
            self._cancel(op)
            self._publish(self)
            return
        self._op = None                  # non-motion op: its result will be ignored
        then()

    def _maybe_finish_motion(self) -> None:
        if self._after_motion is None or self._op is not None or not self.base_stopped:
            return
        then, self._after_motion = self._after_motion, None
        then()

    # ======================================================================= internals: script driver
    def _run(self, script: Script) -> None:
        self._script = script
        self._advance(None)

    def _advance(self, result: Result | None) -> None:
        if self._script is None:
            return
        try:
            op = self._script.send(result) if result is not None else next(self._script)
        except StopIteration:
            self._script = None
            return
        except _Halt as halt:
            self._script = None
            self.state, self.paused, self.last_error = PAUSED, True, str(halt)
            self._publish(self)
            return
        self._token += 1
        op.token = self._token
        self._op = op
        if op.kind in ("drive", "align"):
            self._interlock(False)
        self._publish(self)
        self._execute(op)

    def _phase(self, p: int) -> Generator[Op, Result, None]:
        self.task.phase = p
        self._publish(self)
        if p in (P_WHERE, P_SEARCH, P_APPROACH):
            yield Op("yolo_paused", {"paused": False})
        elif p in (P_PICK, P_PLACE):
            yield Op("yolo_paused", {"paused": True})

    # ======================================================================= task scripts
    def _main(self, new_task: bool = False) -> Script:
        t = self.task
        if new_task:
            yield Op("target_reset")
            if t.held:                   # object from the replaced task first goes to its own box
                yield from self._deliver(t.held)
        while True:
            yield from self._phase(P_WHERE)
            r = yield Op("localize")
            if r.status != OK:
                self._error_pause(f"localisation not confident: {r.reason}")
            target = yield from self._search()
            if target is None:
                break
            ok = yield from self._approach_and_pick(target)
            if ok:
                yield from self._deliver(t.held)
        yield from self._return_home(stopped=False)

    def _resume(self) -> Script:
        t = self.task
        yield from self._phase(t.phase)
        r = yield Op("localize")
        if r.status != OK:
            self._error_pause(f"localisation not confident: {r.reason}")
        r = yield Op("camera_check")
        if r.status != OK:
            self._error_pause(f"camera check failed: {r.reason}")
        if t.phase == P_RETURN:
            yield from self._return_home(stopped=t.stopped)
            return
        if t.held:
            yield from self._deliver(t.held)
        elif t.phase in (P_APPROACH, P_PICK) and t.target_id in self.targets:
            ok = yield from self._approach_and_pick(self.targets[t.target_id], resume=True)
            if ok:
                yield from self._deliver(t.held)
        yield from self._main()

    def _pick_target(self) -> TargetInfo | None:
        cands = [x for x in self.targets.values()
                 if self._requested(x.object_class) and x.state in (T_CONFIRMED, T_ATTEMPTED)
                 and x.attempts <= self.s.max_repark]
        if not cands:
            return None
        xy = self._robot_xy()
        if xy is None:
            return min(cands, key=lambda c: c.id)
        return min(cands, key=lambda c: (math.hypot(c.x - xy[0], c.y - xy[1]), c.id))

    def _search(self) -> Generator[Op, Result, TargetInfo | None]:
        t = self.task
        yield from self._phase(P_SEARCH)
        while True:
            target = self._pick_target()
            if target is not None:
                return target
            classes = [t.object_class] if t.action == COLLECT else sorted(self.s.classes)
            r = yield Op("next_lookout", {"classes": classes, "reset": t.lookout_reset})
            if r.status != OK:
                self._error_pause(f"search planner: {r.reason}")
            t.lookout_reset = False
            if not r.data.get("has_lookout"):
                return None              # all reachable floor checked → phase 6
            r = yield from self._drive(r.data["pose"], "lookout", interruptible=True)
            if r.status == CANCELED:     # interrupted: a requested target was confirmed
                continue
            yield Op("wait", {"seconds": self.s.lookout_dwell_s}, interruptible=True)

    def _drive(self, pose, purpose: str, interruptible: bool = False) -> Generator[Op, Result, Result]:
        """Carry pose, drive, count failures. Pauses with an error after max_nav_failures in a row."""
        t = self.task
        r = yield Op("carry_pose")
        if r.status != OK:
            self._error_pause(f"carry pose failed: {r.reason}")
        r = yield Op("drive", {"pose": pose, "purpose": purpose}, interruptible=interruptible)
        if r.status == FAILED:
            t.fail("navigation")
            t.nav_failures += 1
            if t.nav_failures >= self.s.max_nav_failures:
                self._error_pause(f"navigation failed {t.nav_failures}× ({purpose}): {r.reason}")
        elif r.status == OK:
            t.nav_failures = 0
        return r

    def _approach_and_pick(self, target: TargetInfo, resume: bool = False) -> Generator[Op, Result, bool]:
        """Phases 3–4 for one target. True = holding it, False = gave up (unresolved).

        resume=True continues the current target: from phase 4 the pick is retried without re-parking."""
        t = self.task
        skip_approach = resume and t.target_id == target.id and t.phase == P_PICK
        if not (resume and t.target_id == target.id):
            t.target_id, t.attempt = target.id, target.attempts
        refined_first_approach = False
        while t.attempt <= self.s.max_repark:
            if not skip_approach:
                yield from self._phase(P_APPROACH)
                cur_before = self.targets.get(target.id, target)
                before_xy = (float(cur_before.x), float(cur_before.y))
                r = yield Op("approach_pose", {"target_id": target.id, "attempt": t.attempt})
                if r.status != OK:
                    t.fail("navigation")
                    self._next_attempt()
                    continue
                r = yield from self._drive(r.data["pose"], "approach")
                if r.status != OK:
                    self._next_attempt()
                    continue
                # Close-range observations during the approach drive can sharpen a far estimate:
                # if the target shifted beyond the pick-zone tolerance, do one quick final adjustment.
                cur_after = self.targets.get(target.id, cur_before)
                if (t.attempt == 0 and not refined_first_approach and self.s.approach_refine_threshold_m > 0.0
                        and math.hypot(cur_after.x - before_xy[0], cur_after.y - before_xy[1])
                        > self.s.approach_refine_threshold_m):
                    refined_first_approach = True
                    continue
            skip_approach = False
            yield from self._phase(P_PICK)
            cls = target.object_class
            ok = yield from self._look_pose(target)
            if not ok:
                self._next_attempt()
                continue
            r = yield Op("manipulate", {"primitive": "pick", "instruction": self.s.classes[cls]["pick_instruction"],
                                        "object_class": cls, "target_id": target.id, "box": 0,
                                        "timeout_s": self.s.manipulate_timeout_s})
            if r.status == OK:
                t.held = cls
                return True
            if r.status == UNCERTAIN:
                self._error_pause(f"pick uncertain, check the robot: {r.reason}")
            t.fail("grasp")
            yield Op("target_update", {"target_id": target.id, "state": T_ATTEMPTED, "increment": True})
            self._next_attempt()
        yield Op("target_update", {"target_id": target.id, "state": T_UNRESOLVED, "increment": False})
        t.unresolved += 1
        t.target_id, t.attempt = 0, 0
        return False

    def _look_pose(self, target: TargetInfo) -> Generator[Op, Result, bool]:
        """Arm to the look pose above the target's latest remembered position (base stopped, gripper open)."""
        cur = self.targets.get(target.id, target)
        r = yield Op("manipulate", {"primitive": "look_pose", "instruction": "", "object_class": target.object_class,
                                    "target_id": target.id, "box": 0, "x": cur.x, "y": cur.y,
                                    "timeout_s": self.s.look_pose_timeout_s})
        if r.status == OK:
            return True
        if r.status == UNCERTAIN:
            self._error_pause(f"look pose uncertain, check the robot: {r.reason}")
        self.task.fail("look_pose")
        yield Op("target_update", {"target_id": target.id, "state": T_ATTEMPTED, "increment": True})
        return False

    def _next_attempt(self) -> None:
        t = self.task
        t.attempt += 1
        if t.attempt <= self.s.max_repark:
            t.retries += 1               # a re-park from another side follows

    def _station_drive(self, station: str) -> Generator[Op, Result, None]:
        x, y, yaw = self.s.stations[station]
        d = self.s.predock_distance_m
        for _ in range(self.s.max_nav_failures):
            r = yield from self._drive((x - d * math.cos(yaw), y - d * math.sin(yaw), yaw), f"station {station}")
            if r.status == OK:
                break
        else:
            self._error_pause(f"cannot reach station {station}")
        for _ in range(2):
            r = yield Op("align", {"station": station, "timeout_s": self.s.align_timeout_s})
            if r.status == OK:
                return
            self.task.fail("navigation")
        self._error_pause(f"alignment at {station} failed: {r.reason}")

    def _deliver(self, cls: str) -> Generator[Op, Result, None]:
        """Phase 5: to the class's box, align, place (pauses with an error if the place is not verified)."""
        t = self.task
        box = int(self.s.classes[cls]["box"])
        yield from self._phase(P_PLACE)
        yield from self._station_drive(f"box_{box}")
        for _ in range(1 + self.s.place_retries):
            r = yield Op("manipulate", {"primitive": "place", "instruction": self.s.classes[cls]["place_instruction"],
                                        "object_class": cls, "target_id": 0, "box": box,
                                        "timeout_s": self.s.manipulate_timeout_s})
            if r.status == OK:
                t.held = ""
                t.objects_per_box[box - 1] += 1
                if t.target_id:
                    yield Op("target_update", {"target_id": t.target_id, "state": T_DONE, "increment": False})
                t.target_id, t.attempt = 0, 0
                return
            if r.status == UNCERTAIN:
                break
            t.fail("place")
        self._error_pause(f"place in box {box} not verified: {r.reason}")

    def _return_home(self, stopped: bool) -> Script:
        t = self.task
        self.state = STOPPING if (stopped or t.stopped) else self.state
        t.stopped = t.stopped or stopped
        yield from self._phase(P_RETURN)
        yield from self._station_drive("home")
        self._send_report(completed=not t.stopped and t.unresolved == 0 and not t.held, stopped=t.stopped)
        self.state, self.paused = IDLE, False
        self.task = None
        self._publish(self)

    @staticmethod
    def _error_pause(why: str) -> None:
        """Pause from inside a script (no motion op is running, the base is stopped)."""
        raise _Halt(why)

    def _send_report(self, completed: bool, stopped: bool, replaced: bool = False) -> None:
        t = self.task
        now = self.now()
        failures = dict(t.failures)
        if replaced:
            failures["replaced"] = 1
        self._report({"task_id": t.task_id, "action": t.action, "object_class": t.object_class,
                      "completed": completed, "stopped_by_user": stopped, "start": t.start, "end": now,
                      "duration_s": now - t.start, "objects_per_box": list(t.objects_per_box),
                      "objects_unresolved": t.unresolved, "interventions": t.interventions,
                      "failure_causes": list(failures), "failure_counts": list(failures.values())})
