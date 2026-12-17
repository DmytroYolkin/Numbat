"""Mission runner: turns "collect all screwdrivers" into steps and runs them, automatic or manual.

Rules (agreed in the design review):

- A run starts **automatic**: each step runs on its own and is labelled ``auto``.
- **Interrupt** (button, voice "stop"/"pause", E-STOP) or a **failed step** switches the run to
  **manual** at that step. The robot stops what it does; finished steps keep their label.
- In manual the operator runs the current step with a button, marks it done (did it by hand) or
  skips it. Those steps are labelled ``manual``.
- **Resume automatic** continues on its own from the current step.
- A new command during a run is held as *pending*: the operator replaces the run or queues it.
"""
from __future__ import annotations

import itertools
import math
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .robot import RobotError, RobotLink
from .skills import (SKILLS, VLA_CLASSES, Interrupted, Settings, SkillContext, StepFailed,
                     stop_everything)

# Steps for one object. Custom skills can be added here (see skills.py).
OBJECT_STEPS_VLA = ("drive_to_object", "vla_pick", "secure_grip", "drive_to_box", "release")
OBJECT_STEPS_HAND = ("drive_to_object", "hand_pick", "secure_grip", "drive_to_box", "release")
FINAL_STEPS = ("go_home",)

WAITING, RUNNING, DONE, FAILED, SKIPPED, INTERRUPTED = "waiting", "running", "done", "failed", "skipped", "interrupted"
OPEN_STATES = (WAITING, FAILED, INTERRUPTED)


def object_steps(cls: str) -> tuple[str, ...]:
    return OBJECT_STEPS_VLA if cls in VLA_CLASSES else OBJECT_STEPS_HAND


@dataclass
class Step:
    skill: str
    label: str
    status: str = WAITING
    mode: str = ""                 # "auto" | "manual" once it ran or was settled by the operator
    started: float | None = None
    ended: float | None = None
    message: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


@dataclass
class Item:
    """One object to collect (or the final "return home" group when ``cls`` is empty)."""
    key: str
    name: str
    cls: str
    x: float
    y: float
    box: int
    steps: list[Step]
    include: bool = True
    nav_id: int | None = None
    distance_m: float | None = None

    def target(self) -> dict:
        return {"class": self.cls, "x": self.x, "y": self.y, "box": self.box, "id": self.nav_id}


@dataclass
class Mission:
    id: str
    title: str
    command: str
    source: str
    object_class: str
    items: list[Item]
    created: float = field(default_factory=time.time)
    state: str = "running"         # running | finished | ended
    mode: str = "auto"             # auto | manual
    manual_since: float | None = None
    chain: list[dict] = field(default_factory=list)


@dataclass
class LogEntry:
    t: float
    text: str
    mode: str = ""
    level: str = "info"


class MissionController:
    """Owns the current mission and the one worker thread that runs robot steps."""

    def __init__(self, link: RobotLink, box_by_class: dict[str, int], settings: Settings | None = None,
                 time_scale: float = 1.0, poll_s: float = 0.3):
        self.link = link
        self.box_by_class = dict(box_by_class)
        self.settings = settings or Settings()
        self.time_scale = time_scale
        self.poll_s = poll_s
        self._lock = threading.RLock()
        self.mission: Mission | None = None
        self.pending: dict | None = None
        self.queued: list[dict] = []
        self.log: list[LogEntry] = []
        self.phases: list[dict] = []          # {skill, start, end, mode, ok} for the dashboard
        self._worker: threading.Thread | None = None
        self._cancel = threading.Event()
        self._running_step: Step | None = None
        self._running_skill: str | None = None
        self.version = 0                       # bumps on every change (SSE clients compare)
        self._seq = itertools.count(1)
        self.on_change: Callable[[], None] | None = None

    # --- helpers ---------------------------------------------------------------------------------
    def _changed(self) -> None:
        self.version += 1
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                pass

    def note(self, text: str, mode: str = "", level: str = "info") -> None:
        with self._lock:
            self.log.append(LogEntry(time.time(), text, mode, level))
            del self.log[:-300]
            self._changed()

    def _ctx(self) -> SkillContext:
        return SkillContext(self.link, self._cancel, self.settings, log=lambda m: self.note(m),
                            poll_s=self.poll_s, time_scale=self.time_scale)

    def busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def active(self) -> bool:
        return self.mission is not None and self.mission.state == "running"

    def _all_steps(self, m: Mission) -> list[tuple[Item, Step]]:
        return [(it, st) for it in m.items if it.include for st in it.steps]

    def current(self) -> tuple[Item, Step] | None:
        """First step that is not settled yet (waiting, failed or interrupted)."""
        m = self.mission
        if m is None:
            return None
        for it, st in self._all_steps(m):
            if st.status in OPEN_STATES or st.status == RUNNING:
                return it, st
        return None

    # --- planning --------------------------------------------------------------------------------
    def plan(self, object_class: str, nav_state: dict) -> list[Item]:
        """Objects of ``object_class`` ("" = every class with a box), nearest-first from the robot."""
        targets = [t for t in nav_state.get("targets", []) or []
                   if (t.get("class") == object_class if object_class else t.get("class") in self.box_by_class)]
        pose = nav_state.get("pose") or nav_state.get("odom_pose")
        here = (float(pose[0]), float(pose[1])) if pose else (0.0, 0.0)
        order: list[dict] = []
        left = list(targets)
        while left:
            nxt = min(left, key=lambda t: math.hypot(float(t["x"]) - here[0], float(t["y"]) - here[1]))
            order.append(nxt)
            left.remove(nxt)
            here = (float(nxt["x"]), float(nxt["y"]))
        items: list[Item] = []
        per_class: dict[str, int] = {}
        for t in order:
            cls = t["class"]
            per_class[cls] = per_class.get(cls, 0) + 1
            dist = math.hypot(float(t["x"]) - (pose[0] if pose else 0.0), float(t["y"]) - (pose[1] if pose else 0.0))
            items.append(Item(
                key=f"obj{t.get('id', len(items))}", name=f"{cls.replace('_', ' ').capitalize()} #{t.get('id', '?')}",
                cls=cls, x=float(t["x"]), y=float(t["y"]), box=self.box_by_class.get(cls, 0),
                steps=[Step(s, SKILLS[s].label) for s in object_steps(cls)], nav_id=t.get("id"),
                distance_m=round(dist, 2)))
        items.append(Item(key="finish", name="Finish", cls="", x=0.0, y=0.0, box=0,
                          steps=[Step(s, SKILLS[s].label) for s in FINAL_STEPS]))
        return items

    def start(self, object_class: str, *, command: str = "", source: str = "button",
              chain: list[dict] | None = None) -> dict:
        """Start a run, or hold it as pending when one is already running."""
        with self._lock:
            request = {"object_class": object_class, "command": command or self._title(object_class),
                       "source": source, "chain": chain or [], "t": time.time()}
            if self.active():
                self.pending = request
                self.note(f"New command held: “{request['command']}”. Replace the run or queue it.")
                return {"ok": True, "pending": True, "message": "A run is in progress: replace it or queue the new one"}
        return self._start_now(request)

    def _title(self, object_class: str) -> str:
        return f"collect all {object_class.replace('_', ' ')}s" if object_class else "sort everything"

    def _start_now(self, request: dict) -> dict:
        try:
            nav = self.link.get("nav", "/state")
        except RobotError as exc:
            return {"ok": False, "message": f"Navigation page unreachable: {exc}"}
        items = self.plan(request["object_class"], nav)
        if len(items) <= 1:
            what = request["object_class"].replace("_", " ") + "s" if request["object_class"] else "objects"
            return {"ok": False, "message": f"No {what} on the map yet. Scan the map first."}
        with self._lock:
            if self.busy():
                return {"ok": False, "message": "The robot is still finishing a step"}
            chain = list(request.get("chain") or [])
            chain.append({"name": "Arena map", "detail": "locked" if nav.get("map_phase") in ("locked", "frozen")
                          else str(nav.get("map_phase") or "map"), "ok": True})
            n = len(items) - 1
            chain.append({"name": "Plan", "detail": f"{n} object{'s' if n != 1 else ''}", "ok": True})
            self.mission = Mission(id=f"run{next(self._seq)}", title=request["command"].capitalize(),
                                   command=request["command"], source=request["source"],
                                   object_class=request["object_class"], items=items, chain=chain)
            self.pending = None
            self.note(f"Run started: “{request['command']}” ({n} objects)", "auto")
            self._spawn_auto()
            return {"ok": True, "message": f"Started: {n} objects"}

    # --- running ---------------------------------------------------------------------------------
    def _spawn_auto(self) -> None:
        self._cancel = threading.Event()
        self._worker = threading.Thread(target=self._auto_loop, daemon=True, name="mission-auto")
        self._worker.start()

    def _auto_loop(self) -> None:
        while True:
            with self._lock:
                m = self.mission
                if m is None or m.state != "running" or m.mode != "auto" or self._cancel.is_set():
                    return
                cur = self.current()
                if cur is None:
                    self._finish()
                    return
                item, step = cur
            if not self._run(item, step, "auto"):
                return

    def _run(self, item: Item, step: Step, mode: str) -> bool:
        """Run one step. Returns True when it finished; on failure/interrupt the run goes manual."""
        sk = SKILLS[step.skill]
        with self._lock:
            step.status, step.mode, step.started, step.ended, step.message = RUNNING, mode, time.time(), None, ""
            self._running_step, self._running_skill = step, step.skill
            phase = {"skill": step.skill, "start": step.started, "end": None, "mode": mode, "ok": None,
                     "item": item.name}
            self.phases.append(phase)
            self.note(f"{step.label} started" + (f" · {item.name}" if item.cls else ""), mode)
        ok = False
        try:
            msg = sk.fn(self._ctx(), item.target() if item.cls else None)
            with self._lock:
                step.status, step.message = DONE, msg
                ok = True
                self.note(f"{step.label} done: {msg}", mode)
        except Interrupted as exc:
            with self._lock:
                step.status, step.message = INTERRUPTED, str(exc)
                self._go_manual(f"{step.label} interrupted")
        except StepFailed as exc:
            with self._lock:
                step.status, step.message = FAILED, str(exc)
                self._go_manual(f"{step.label} failed: {exc}", level="warn")
        except Exception as exc:  # noqa: BLE001 - a bug must not kill the run silently
            with self._lock:
                step.status, step.message = FAILED, f"Error: {exc}"
                self._go_manual(f"{step.label} error: {exc}", level="error")
        finally:
            with self._lock:
                step.ended = time.time()
                phase["end"], phase["ok"] = step.ended, ok
                self._running_step, self._running_skill = None, None
                self._changed()
        return ok

    def _go_manual(self, why: str, level: str = "info") -> None:
        m = self.mission
        if m is not None and m.mode != "manual":
            m.mode, m.manual_since = "manual", time.time()
        self.note(why + " · manual control", "manual", level)

    def _finish(self) -> None:
        m = self.mission
        if m is None:
            return
        m.state = "finished"
        self.note("Run finished", m.mode)
        if self.queued:
            nxt = self.queued.pop(0)
            threading.Thread(target=self._start_now, args=(nxt,), daemon=True).start()

    # --- operator controls -----------------------------------------------------------------------
    def interrupt(self, source: str = "button") -> dict:
        with self._lock:
            m = self.mission
            running = self._running_step
            if m is None or m.state != "running":
                stop_everything(self.link)
                return {"ok": True, "message": "Robot stopped (no run)"}
            m.mode = "manual"
            m.manual_since = m.manual_since or time.time()
            self._cancel.set()
            skill_name = self._running_skill
        cancel = SKILLS[skill_name].cancel if skill_name else None
        if cancel:
            cancel(self.link)
        else:
            stop_everything(self.link)
        if running is None:
            self.note(f"Interrupted ({source}) · manual control", "manual")
        return {"ok": True, "message": "Interrupted: manual control"}

    def resume_auto(self) -> dict:
        with self._lock:
            m = self.mission
            if m is None or m.state != "running":
                return {"ok": False, "message": "No run to resume"}
            if self.busy():
                return {"ok": False, "message": "Wait for the current step to stop"}
            m.mode, m.manual_since = "auto", None
            self.note("Resumed automatic", "auto")
            self._spawn_auto()
            return {"ok": True, "message": "Automatic"}

    def run_step(self, step_id: str | None = None) -> dict:
        """Run the current step once with a button (manual)."""
        with self._lock:
            m = self.mission
            cur = self.current()
            if m is None or m.state != "running" or cur is None:
                return {"ok": False, "message": "No step to run"}
            if self.busy():
                return {"ok": False, "message": "A step is already running"}
            item, step = cur
            if step_id and step.id != step_id:
                return {"ok": False, "message": "That is not the current step"}
            m.mode = "manual"
            m.manual_since = m.manual_since or time.time()
            self._cancel = threading.Event()
            self._worker = threading.Thread(target=self._run, args=(item, step, "manual"), daemon=True,
                                            name="mission-manual")
            self._worker.start()
            return {"ok": True, "message": f"Running {step.label}"}

    def _settle(self, status: str, text: str) -> dict:
        with self._lock:
            m = self.mission
            cur = self.current()
            if m is None or m.state != "running" or cur is None:
                return {"ok": False, "message": "No current step"}
            if self.busy():
                return {"ok": False, "message": "Interrupt the running step first"}
            item, step = cur
            m.mode = "manual"
            m.manual_since = m.manual_since or time.time()
            step.status, step.mode, step.message = status, "manual", text
            step.ended = time.time()
            self.note(f"{step.label} {text}" + (f" · {item.name}" if item.cls else ""), "manual")
            if self.current() is None:
                self._finish()
            return {"ok": True, "message": text}

    def mark_done(self) -> dict:
        return self._settle(DONE, "done by hand")

    def skip(self) -> dict:
        return self._settle(SKIPPED, "skipped")

    def set_include(self, key: str, include: bool) -> dict:
        with self._lock:
            m = self.mission
            if m is None:
                return {"ok": False, "message": "No run"}
            for it in m.items:
                if it.key == key and it.cls:
                    if any(s.status != WAITING for s in it.steps):
                        return {"ok": False, "message": "This object is already in progress"}
                    it.include = bool(include)
                    self.note(f"{it.name} {'included' if include else 'skipped by operator'}")
                    return {"ok": True}
            return {"ok": False, "message": "Unknown object"}

    def end(self, go_home: bool = True) -> dict:
        """End the run: stop the robot, mark open steps skipped, then (optionally) drive home."""
        self.interrupt("end run")
        if self._worker is not None:
            self._worker.join(timeout=5.0)
        with self._lock:
            m = self.mission
            if m is not None and m.state == "running":
                for _, st in self._all_steps(m):
                    if st.status in OPEN_STATES:
                        st.status, st.mode = SKIPPED, st.mode or "manual"
                m.state = "ended"
                self.note("Run ended by operator", "manual")
            self.pending = None
        if go_home:
            return self.run_skill("go_home")
        return {"ok": True, "message": "Run ended"}

    def replace_with_pending(self) -> dict:
        with self._lock:
            req = self.pending
        if req is None:
            return {"ok": False, "message": "Nothing pending"}
        self.end(go_home=False)
        if self._worker is not None:
            self._worker.join(timeout=5.0)
        return self._start_now(req)

    def queue_pending(self) -> dict:
        with self._lock:
            req = self.pending
            if req is None:
                return {"ok": False, "message": "Nothing pending"}
            self.pending = None
            if self.active() or self.busy():
                self.queued.append(req)
                self.note(f"Queued: “{req['command']}”")
                return {"ok": True, "message": "Queued after this run"}
        return self._start_now(req)        # the run ended meanwhile: start it now

    def dismiss_pending(self) -> dict:
        with self._lock:
            self.pending = None
            self._changed()
            return {"ok": True}

    def run_skill(self, name: str, target: dict | None = None) -> dict:
        """Run one skill outside the mission flow (buttons on the Navigate/Arm tabs, "Go home")."""
        if name not in SKILLS:
            return {"ok": False, "message": f"Unknown skill {name}"}
        with self._lock:
            if self.busy():
                return {"ok": False, "message": "The robot is busy: interrupt first"}
            if self.active() and self.mission.mode == "auto":
                return {"ok": False, "message": "A run is in automatic mode: interrupt first"}
            if SKILLS[name].needs_target and not target:
                return {"ok": False, "message": "Choose an object first"}
            self._cancel = threading.Event()
            step = Step(name, SKILLS[name].label)
            item = Item(key="adhoc", name=(target or {}).get("name", ""), cls=(target or {}).get("class", ""),
                        x=float((target or {}).get("x", 0.0)), y=float((target or {}).get("y", 0.0)),
                        box=int((target or {}).get("box") or self.box_by_class.get((target or {}).get("class", ""), 0)),
                        steps=[step], nav_id=(target or {}).get("id"))
            self._worker = threading.Thread(target=self._run_adhoc, args=(item, step), daemon=True,
                                            name=f"skill-{name}")
            self._worker.start()
            return {"ok": True, "message": f"{step.label} started"}

    def _run_adhoc(self, item: Item, step: Step) -> None:
        sk = SKILLS[step.skill]
        phase = {"skill": step.skill, "start": time.time(), "end": None, "mode": "manual", "ok": None,
                 "item": item.name}
        with self._lock:
            self._running_skill = step.skill
            self.phases.append(phase)
            self.note(f"{step.label} started (button)", "manual")
        try:
            msg = sk.fn(self._ctx(), item.target() if item.cls else None)
            phase["ok"] = True
            self.note(f"{step.label} done: {msg}", "manual")
        except (Interrupted, StepFailed) as exc:
            phase["ok"] = False
            self.note(f"{step.label}: {exc}", "manual", "warn")
        except Exception as exc:  # noqa: BLE001
            phase["ok"] = False
            self.note(f"{step.label} error: {exc}", "manual", "error")
        finally:
            with self._lock:
                phase["end"] = time.time()
                self._running_skill = None
                self._changed()

    def stop_adhoc(self) -> None:
        with self._lock:
            name = self._running_skill
            self._cancel.set()
        if name and SKILLS[name].cancel:
            SKILLS[name].cancel(self.link)

    # --- snapshot for the web page ---------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            m = self.mission
            cur = self.current()
            out: dict[str, Any] = {
                "version": self.version,
                "busy": self.busy(),
                "running_skill": self._running_skill,
                "pending": self.pending,
                "queued": [q["command"] for q in self.queued],
                "log": [asdict(e) for e in self.log[-80:]][::-1],
                "phases": self.phases[-200:],
                "settings": asdict(self.settings),
                "mission": None,
            }
            if m is not None:
                out["mission"] = {
                    "id": m.id, "title": m.title, "command": m.command, "source": m.source,
                    "object_class": m.object_class, "created": m.created, "state": m.state, "mode": m.mode,
                    "manual_since": m.manual_since, "chain": m.chain,
                    "current_step": cur[1].id if cur else None,
                    "current_item": cur[0].key if cur else None,
                    "items": [{**{k: v for k, v in asdict(it).items() if k != "steps"},
                               "steps": [asdict(s) for s in it.steps]} for it in m.items],
                }
            return out
