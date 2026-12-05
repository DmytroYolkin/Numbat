"""Chunk guards (#56, VLA-04/05/06, SAF-04): decide whether an ActionChunk may still move the arm.

Pure Python (no ROS). A chunk is authorised only if ALL hold at the moment of the check:
  - its source image is 0 … max_image_age_ms old (VLA-04: no action from an image > 500 ms old);
  - its goal_id is the active Manipulate goal (published by vla_adapter on vla/active_goal);
  - the coordinator's TaskStatus is fresh, state == running, and its phase == chunk.phase (4 pick / 5 place);
  - the chunk's own phase is pick or place.
The arm driver runs the full check on arrival and again when a queued chunk starts (image age "at execution
start", VLA-04), and the authorisation part (goal, phase, task state; no age) before every point it
dispatches, so a Pause/Stop/phase/goal change also stops a chunk that is already running.
Any of those changes calls on_clear(reason) so the driver discards its queued chunks (VLA-06).
Joint-limit, workspace and interlock checks live in the arm driver core (#17) and run on every command.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Callable

PHASE_PICK, PHASE_PLACE = 4, 5
RUNNING = "running"


@dataclass
class Reject:
    goal_id: str
    sequence: int
    category: str            # image_age | future_image | no_active_goal | obsolete_goal | phase | task_state | status_stale
    detail: str


@dataclass
class ChunkGuard:
    max_image_age_ms: float = 500.0
    status_timeout_s: float = 3.0           # TaskStatus comes on change and at >= 1 Hz
    log: Callable[[str], None] = print
    on_clear: Callable[[str], None] | None = None
    active_goal: str = ""
    task_state: str | None = None
    task_phase: int | None = None
    status_ns: int | None = None
    rejects: list[Reject] = field(default_factory=list)
    clears: list[str] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    # ------------------------------------------------------------- inputs
    def set_active_goal(self, goal_id: str) -> None:
        clear_reason = None
        with self._lock:
            if goal_id != self.active_goal:
                old, self.active_goal = self.active_goal, goal_id
                if old:
                    clear_reason = f"active goal changed {old[:8] or '-'} -> {goal_id[:8] or 'none'}"
                    self.clears.append(clear_reason)
        if clear_reason is not None:
            self._notify_clear(clear_reason)

    def set_task_status(self, state: str, phase: int, now_ns: int) -> None:
        clear_reason = None
        with self._lock:
            old_state, old_phase = self.task_state, self.task_phase
            self.task_state, self.task_phase, self.status_ns = state, int(phase), now_ns
            if old_state is not None:
                if old_state == RUNNING and state != RUNNING:
                    clear_reason = f"task {state}"                       # Pause (pausing/paused), Stop (stopping), idle
                    self.clears.append(clear_reason)
                elif state == RUNNING and old_phase != self.task_phase:
                    clear_reason = f"phase change {old_phase} -> {self.task_phase}"
                    self.clears.append(clear_reason)
        if clear_reason is not None:
            self._notify_clear(clear_reason)

    def _notify_clear(self, reason: str) -> None:
        self.log(f"chunk guard: discard queued chunks ({reason})")
        if self.on_clear is not None:
            self.on_clear(reason)

    # ------------------------------------------------------------- decision
    def reason(self, goal_id: str, phase: int, image_stamp_ns: int, now_ns: int, *,
               check_age: bool = True) -> tuple[str, str] | None:
        """(category, detail) why the chunk must not move the arm now, or None if it may.
        check_age=False: authorisation only (used per dispatched point of a chunk that already started)."""
        with self._lock:
            age_ms = (now_ns - image_stamp_ns) / 1e6
            if check_age and age_ms < 0:
                return "future_image", f"image stamp {-age_ms:.0f} ms in the future"
            if check_age and age_ms > self.max_image_age_ms:
                return "image_age", f"image age {age_ms:.0f} ms > {self.max_image_age_ms:.0f} ms"
            if phase not in (PHASE_PICK, PHASE_PLACE):
                return "phase", f"chunk phase {phase} is not pick/place"
            if not self.active_goal:
                return "no_active_goal", "no active manipulate goal"
            if goal_id != self.active_goal:
                return "obsolete_goal", f"goal {goal_id[:8] or '-'} is not the active goal {self.active_goal[:8]}"
            if self.status_ns is None or (now_ns - self.status_ns) / 1e9 > self.status_timeout_s:
                return "status_stale", "no fresh task status from the coordinator"
            if self.task_state != RUNNING:
                return "task_state", f"task {self.task_state}"
            if phase != self.task_phase:
                return "phase", f"chunk phase {phase} != task phase {self.task_phase}"
            return None

    def check(self, goal_id: str, sequence: int, phase: int, image_stamp_ns: int, now_ns: int, *,
              check_age: bool = True, record: bool = True) -> bool:
        with self._lock:
            r = self.reason(goal_id, phase, image_stamp_ns, now_ns, check_age=check_age)
            if r is None:
                return True
            if record:
                self.rejects.append(Reject(goal_id, sequence, *r))
                self.log(f"chunk rejected: {goal_id[:8] or '-'}#{sequence}: {r[1]}")
            return False

    def last_reject(self) -> Reject | None:
        with self._lock:
            return self.rejects[-1] if self.rejects else None


def stamp_ns(t) -> int:
    return int(t.sec) * 1_000_000_000 + int(t.nanosec)
