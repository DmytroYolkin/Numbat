"""Deterministic simulated world for coordinator scenario tests (no ROS)."""
from __future__ import annotations

from collections import deque

from numbat_coordinator import core
from numbat_coordinator.core import CANCELED, FAILED, OK, UNCERTAIN, Op, Result, TargetInfo

CLASSES = {"screwdriver": {"box": 1, "pick_instruction": "pick up the screwdriver", "place_instruction": "put the screwdriver in box 1"},
           "eraser": {"box": 2, "pick_instruction": "pick up the eraser", "place_instruction": "put the eraser in box 2"},
           "glue_stick": {"box": 3, "pick_instruction": "pick up the glue stick", "place_instruction": "put the glue stick in box 3"},
           "small_block": {"box": 4, "pick_instruction": "pick up the small block", "place_instruction": "put the small block in box 4"}}
STATIONS = {"home": (0.5, 0.5, 3.14159), "box_1": (3.5, 0.5, 0.0), "box_2": (3.5, 1.0, 0.0),
            "box_3": (3.5, 1.5, 0.0), "box_4": (3.5, 2.0, 0.0)}


class World:
    """Executes coordinator operations against a small world model.

    objects: {id: (class, x, y)}; lookouts: list of (pose, [object ids revealed there]).
    hold: op kinds left pending until complete() is called (to inject commands mid-operation).
    """

    def __init__(self, objects=None, lookouts=None, **settings):
        self.t = 0.0
        self.objects = dict(objects or {})
        self.lookouts = list(lookouts or [])
        self.found: dict[int, TargetInfo] = {}
        self.robot = (0.5, 0.5)
        self.queue: deque = deque()
        self.pending: dict[str, Op] = {}
        self.hold: set[str] = set()
        self.log: list[tuple[str, dict]] = []
        self.statuses: list[dict] = []
        self.reports: list[dict] = []
        self.interlock: list[bool] = []
        self.yolo_paused = False
        self.outcomes = {"pick": deque(), "look_pose": deque(), "place": deque(), "drive": deque(), "approach_pose": deque(),
                         "align": deque(), "localize": deque(), "camera_check": deque()}
        self.cancelled: list[Op] = []
        self.ids = (f"task-{i}" for i in range(1, 1000))
        s = core.Settings(classes=CLASSES, stations=STATIONS, **settings)
        self.c = core.Coordinator(s, now=lambda: self.t, execute=self.queue.append, cancel=self._cancel,
                                  publish=lambda c: self.statuses.append(c.status()), report=self.reports.append,
                                  set_interlock=self.interlock.append, robot_xy=lambda: self.robot,
                                  new_id=lambda: next(self.ids))

    # ------------------------------------------------------------------ helpers for tests
    def cmd(self, action, cls="", task_id=None, cid=None):
        self.n = getattr(self, "n", 0) + 1
        tid = self.c.task.task_id if task_id is None and self.c.task else (task_id or "")
        return self.c.on_command({"command_id": cid or f"cmd-{self.n}", "task_id": tid, "action": action,
                                  "object_class": cls})

    def run(self, max_ops=2000):
        """Execute queued operations until nothing is left (or only held ones)."""
        n = 0
        while self.queue and n < max_ops:
            op = self.queue.popleft()
            n += 1
            self.log.append((op.kind, dict(op.args)))
            if op.kind in self.hold:
                self.pending[op.kind] = op
                continue
            self.c.on_result(op.token, self._do(op))
        assert n < max_ops, "runaway script"

    def complete(self, kind, result=None):
        op = self.pending.pop(kind)
        self.c.on_result(op.token, result or self._do(op))
        self.run()

    def tick(self, dt):
        self.t += dt
        self.c.tick()
        self.run()

    def kinds(self):
        return [k for k, _ in self.log]

    def _cancel(self, op):
        self.cancelled.append(op)
        if self.pending.get(op.kind) is op:
            del self.pending[op.kind]
            self.c.on_result(op.token, Result(CANCELED, "cancelled"))
        else:                                         # queued, not started yet
            try:
                self.queue.remove(op)
            except ValueError:
                return
            self.c.on_result(op.token, Result(CANCELED, "cancelled"))

    def _next(self, key, default=OK):
        q = self.outcomes[key]
        out = q.popleft() if q else default
        return out if isinstance(out, Result) else Result(out, "" if out == OK else f"sim {key} {out}")

    def _publish_targets(self):
        self.c.on_targets(list(self.found.values()))

    # ------------------------------------------------------------------ operation semantics
    def _do(self, op: Op) -> Result:
        a = op.args
        k = op.kind
        if k == "drive":
            r = self._next("drive")
            if r.status == OK:
                x, y, _ = a["pose"]
                self.robot = (x, y)
                if a["purpose"] == "lookout":
                    i = self.visited = getattr(self, "visited", -1) + 1
                    for oid in self.lookouts[i][1] if i < len(self.lookouts) else []:
                        cls, ox, oy = self.objects[oid]
                        self.found[oid] = TargetInfo(oid, cls, core.T_CONFIRMED, ox, oy)
                    self._publish_targets()
            return r
        if k == "next_lookout":
            i = getattr(self, "visited", -1) + 1
            if i < len(self.lookouts):
                return Result(OK, data={"has_lookout": True, "pose": self.lookouts[i][0]})
            return Result(OK, data={"has_lookout": False})
        if k == "approach_pose":
            r = self._next("approach_pose")
            if r.status == OK:
                t = self.found[a["target_id"]]
                r.data = {"pose": (t.x - 0.4, t.y, 0.0)}
            return r
        if k == "manipulate":
            r = self._next(a["primitive"])
            if a["primitive"] in ("look_pose", "pick"):
                assert self.interlock[-1] is True, f"{a['primitive']} with base not stopped"
                assert self.yolo_paused, "YOLO must be paused in phase 4"
            return r
        if k == "align":
            return self._next("align")
        if k in ("localize", "camera_check"):
            return self._next(k)
        if k == "yolo_paused":
            self.yolo_paused = a["paused"]
            return Result(OK)
        if k == "target_update":
            t = self.found[a["target_id"]]
            if a["increment"]:
                t.attempts += 1
            t.state = a["state"]
            self._publish_targets()
            return Result(OK)
        if k == "target_reset":
            self.found.clear()
            self._publish_targets()
            return Result(OK)
        if k in ("carry_pose", "wait"):
            return Result(OK)
        raise AssertionError(f"unknown op {k}")
