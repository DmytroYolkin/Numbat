"""Skill registry: every robot action the mission runner (and the buttons) can run.

A skill is a blocking function ``fn(ctx, target) -> str`` that returns a short result message, raises
``StepFailed`` when the robot did not manage, and ``Interrupted`` when ``ctx.cancel`` was set.
It only uses the robot pages' existing HTTP APIs.

Adding a custom skill takes one decorator, for example::

    @skill("wave", "Wave", cancel=stop_agent)
    def wave(ctx, target):
        ctx.link.post("agent", "/api/nudge", {"dz": 0.03})
        ctx.sleep(1.0)
        ctx.link.post("agent", "/api/nudge", {"dz": -0.03})
        return "Waved"

and, to run it inside every pick, adding its name to ``OBJECT_STEPS`` in ``mission.py``.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .robot import RobotError, RobotLink

# Classes the VLA policy was trained on (small screwdrivers and small glue sticks only).
VLA_CLASSES = ("screwdriver", "glue_stick")
VLA_INSTRUCTIONS = {"screwdriver": "pick up the screwdriver", "glue_stick": "pick up the glue stick"}
# AprilTag ids on the navigation page: 0 = home, 1..4 = box_1..box_4.
HOME_TAG = 0

# VLA episode end reasons that mean the pick never really ran (anything else: the VLA finished its chunks,
# and since it cannot tell success, the run goes on to "secure grip").
VLA_INFRA_FAILURES = ("carry pose not reached", "action server unavailable", "goal rejected",
                      "result wait timed out", "no /joint_states")


class StepFailed(RuntimeError):
    """The robot did not complete the step. The mission switches to manual at this step."""


class Interrupted(RuntimeError):
    """The step was stopped on purpose (Interrupt, voice "stop", E-STOP)."""


@dataclass
class Settings:
    gap_m: float = 0.07              # stop gap in front of an object (navigation page default)
    grip_close: float = 0.0          # gripper value for "secure grip" (0 = closed, 0.95 = open)
    grip_open: float = 0.95
    release_forward_m: float = 0.05  # release: move the gripper this far forward...
    release_drop_m: float = 0.04     # ...and this far down (smoother than forward only), then open
    vla_timeout_s: float = 90.0
    nav_timeout_s: float = 150.0
    scan_timeout_s: float = 300.0

    def update(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if hasattr(self, key) and isinstance(value, (int, float)) and not isinstance(value, bool):
                setattr(self, key, float(value))


@dataclass
class SkillContext:
    link: RobotLink
    cancel: threading.Event
    settings: Settings
    log: Callable[[str], None] = print
    poll_s: float = 0.3
    time_scale: float = 1.0          # tests shorten waits

    def sleep(self, seconds: float) -> None:
        if self.cancel.wait(seconds * self.time_scale):
            raise Interrupted("Interrupted")

    def check(self) -> None:
        if self.cancel.is_set():
            raise Interrupted("Interrupted")


@dataclass
class Skill:
    name: str
    label: str
    fn: Callable[[SkillContext, dict | None], str]
    cancel: Callable[[RobotLink], None] | None = None
    needs_target: bool = False
    tags: tuple[str, ...] = field(default_factory=tuple)


SKILLS: dict[str, Skill] = {}


def skill(name: str, label: str, *, cancel: Callable[[RobotLink], None] | None = None,
          needs_target: bool = False, tags: tuple[str, ...] = ()):
    """Register ``fn`` under ``name``. ``cancel(link)`` is called when the step is interrupted."""

    def register(fn: Callable[[SkillContext, dict | None], str]) -> Callable[[SkillContext, dict | None], str]:
        SKILLS[name] = Skill(name, label, fn, cancel, needs_target, tags)
        return fn

    return register


def _safe(fn: Callable[[], Any]) -> None:
    try:
        fn()
    except RobotError:
        pass


def cancel_nav(link: RobotLink) -> None:
    _safe(lambda: link.post("nav", "/cancel_scan"))


def cancel_vla(link: RobotLink) -> None:
    _safe(lambda: link.post("vla", "/api/episode/cancel"))


def stop_agent(link: RobotLink) -> None:
    _safe(lambda: link.post("agent", "/api/stop"))


def stop_everything(link: RobotLink) -> None:
    """What Interrupt does on the robot: base stops, VLA cancelled, arm holds its pose."""
    cancel_nav(link)
    cancel_vla(link)
    stop_agent(link)


# --- navigation jobs -----------------------------------------------------------------------------

def run_nav_job(ctx: SkillContext, path: str, body: dict, ok: tuple[str, ...], warn: tuple[str, ...] = (),
                timeout_s: float = 150.0) -> str:
    """Start one navigation-page job and wait for it to end; judge the result from ``scan_status``.

    The page has no job id: a job counts as started once ``scan_active`` turns true, or once the status
    text changes (very short jobs).
    """
    try:
        before = ctx.link.get("nav", "/state")
    except RobotError as exc:
        raise StepFailed(f"Navigation page unreachable: {exc}") from exc
    if before.get("estop"):
        raise StepFailed("E-STOP is on. Clear it first.")
    if before.get("scan_active"):
        raise StepFailed(f"Navigation is busy: {before.get('scan_status', '')}")
    try:
        ctx.link.post("nav", path, body)
    except RobotError as exc:
        raise StepFailed(str(exc)) from exc
    started = False
    t0 = time.monotonic()
    last_status = before.get("scan_status", "")
    while True:
        try:
            ctx.sleep(ctx.poll_s)
        except Interrupted:
            _wait_nav_idle(ctx)
            raise
        try:
            st = ctx.link.get("nav", "/state")
        except RobotError as exc:
            ctx.log(f"Navigation page not answering ({exc}); still waiting")
            st = None
        elapsed = (time.monotonic() - t0) / max(ctx.time_scale, 1e-6)
        if st is not None:
            status = st.get("scan_status", "") or ""
            if st.get("scan_active"):
                started = True
            elif started or status != last_status:
                break
            elif elapsed > 6.0:
                raise StepFailed(f"Navigation did not start ({status or 'no status'})")
        if elapsed > timeout_s:
            cancel_nav(ctx.link)
            raise StepFailed("Navigation timed out")
    status = st.get("scan_status", "") or ""
    if status.startswith(ok):
        return status
    if warn and status.startswith(warn):
        ctx.log(f"Warning: {status}")
        return status
    if status.startswith(("Cancelled", "Scan cancelled", "Stopped by E-STOP")):
        raise Interrupted(status)
    raise StepFailed(status or "Navigation stopped without a result")


def _wait_nav_idle(ctx: SkillContext, timeout_s: float = 8.0) -> None:
    """After an interrupt: wait until the navigation page reports the job stopped."""
    t0 = time.monotonic()
    while (time.monotonic() - t0) / max(ctx.time_scale, 1e-6) < timeout_s:
        try:
            if not ctx.link.get("nav", "/state").get("scan_active"):
                return
        except RobotError:
            return
        time.sleep(ctx.poll_s * ctx.time_scale)


def _target(target: dict | None) -> dict:
    if not target or "class" not in target:
        raise StepFailed("No object selected")
    return target


@skill("scan_map", "Scan map (360°)", cancel=cancel_nav)
def scan_map(ctx: SkillContext, target: dict | None = None) -> str:
    return run_nav_job(ctx, "/scan_map", {"auto_lock": True}, ok=("360° scan complete",),
                       timeout_s=ctx.settings.scan_timeout_s)


@skill("drive_to_object", "Drive to object", cancel=cancel_nav, needs_target=True)
def drive_to_object(ctx: SkillContext, target: dict | None) -> str:
    t = _target(target)
    return run_nav_job(ctx, "/dock_item",
                       {"class": t["class"], "x": float(t["x"]), "y": float(t["y"]), "gap_m": ctx.settings.gap_m},
                       ok=("Stopped in front of", "Arrived", "Holding"), timeout_s=ctx.settings.nav_timeout_s)


@skill("drive_to_box", "Drive to box", cancel=cancel_nav, needs_target=True)
def drive_to_box(ctx: SkillContext, target: dict | None) -> str:
    t = _target(target)
    box = int(t.get("box") or 0)
    if not 1 <= box <= 4:
        raise StepFailed(f"No box for class {t['class']}")
    return run_nav_job(ctx, "/dock_tag", {"id": box}, ok=("Arrived at", "Holding at"),
                       warn=("Stopped outside target gap",), timeout_s=ctx.settings.nav_timeout_s)


@skill("go_home", "Return home", cancel=cancel_nav)
def go_home(ctx: SkillContext, target: dict | None = None) -> str:
    return run_nav_job(ctx, "/dock_tag", {"id": HOME_TAG}, ok=("Arrived at", "Holding at"),
                       warn=("Stopped outside target gap",), timeout_s=ctx.settings.nav_timeout_s)


def drive_to_box_tag(box: int) -> Callable[[SkillContext, dict | None], str]:
    def run(ctx: SkillContext, target: dict | None = None) -> str:
        return drive_to_box(ctx, {"class": f"box {box}", "box": box})
    return run


# --- arm ---------------------------------------------------------------------------------------------

def _wait_episode_end(ctx: SkillContext, timeout_s: float = 8.0) -> None:
    """After an interrupt: give the VLA page time to cancel, so the next start is not refused (409)."""
    t0 = time.monotonic()
    while (time.monotonic() - t0) / max(ctx.time_scale, 1e-6) < timeout_s:
        try:
            if ctx.link.get("vla", "/api/status").get("episode", {}).get("state") not in ("running", "moving_carry",
                                                                                          "canceling"):
                return
        except RobotError:
            return
        time.sleep(ctx.poll_s * ctx.time_scale)


@skill("vla_pick", "VLA pick", cancel=cancel_vla, needs_target=True, tags=("vla",))
def vla_pick(ctx: SkillContext, target: dict | None) -> str:
    t = _target(target)
    cls = t["class"]
    if cls not in VLA_CLASSES:
        raise StepFailed(f"The VLA only picks {', '.join(c.replace('_', ' ') for c in VLA_CLASSES)}")
    try:
        ctx.link.post("vla", "/api/episode/start", {
            "object_class": cls, "instruction": VLA_INSTRUCTIONS[cls], "auto_carry": True,
            "timeout_s": ctx.settings.vla_timeout_s}, timeout_s=5.0)
    except RobotError as exc:
        raise StepFailed(f"VLA did not start: {exc}") from exc
    t0 = time.monotonic()
    ep: dict = {}
    while True:
        try:
            ctx.sleep(ctx.poll_s)
        except Interrupted:
            _wait_episode_end(ctx)
            raise
        try:
            ep = ctx.link.get("vla", "/api/status").get("episode", {}) or {}
        except RobotError as exc:
            ctx.log(f"VLA page not answering ({exc}); still waiting")
            continue
        if ep.get("state") in ("done", "failed", "canceled"):
            break
        if (time.monotonic() - t0) / max(ctx.time_scale, 1e-6) > ctx.settings.vla_timeout_s + 30:
            cancel_vla(ctx.link)
            raise StepFailed("VLA pick timed out")
    state, reason, chunks = ep.get("state"), str(ep.get("reason") or ""), ep.get("chunks", 0)
    if state == "canceled":
        raise Interrupted("VLA pick cancelled")
    if state == "failed" and any(k in reason.lower() for k in VLA_INFRA_FAILURES):
        raise StepFailed(f"VLA pick failed: {reason}")
    # The VLA cannot tell whether it holds the object: secure grip comes next either way.
    return f"VLA finished: {chunks} chunks" + (f" ({reason})" if reason and state != "done" else "")


@skill("hand_pick", "Pick by hand")
def hand_pick(ctx: SkillContext, target: dict | None) -> str:
    """Placeholder pick for classes the VLA does not handle: the operator does it and presses Mark done."""
    raise StepFailed("The VLA does not pick this class. Put the object in the gripper, then press Mark done.")


@skill("secure_grip", "Secure grip")
def secure_grip(ctx: SkillContext, target: dict | None = None) -> str:
    """Close the gripper firmly, then go to the carry pose keeping the grip."""
    try:
        ctx.link.post("vla", "/api/gripper", {"value": ctx.settings.grip_close})
        ctx.sleep(2.2)
        for attempt in range(3):
            try:
                ctx.link.post("vla", "/api/carry", {"open_gripper": False}, timeout_s=20.0)
                break
            except RobotError as exc:
                if attempt == 2 or "busy" not in str(exc).lower():
                    raise
                ctx.sleep(1.0)
    except RobotError as exc:
        raise StepFailed(f"Secure grip failed: {exc}") from exc
    return "Gripper closed, carry pose"


def wait_agent_action(ctx: SkillContext, key: str, timeout_s: float = 30.0) -> str:
    t0 = time.monotonic()
    while True:
        ctx.sleep(ctx.poll_s)
        try:
            act = ctx.link.get("agent", "/api/status").get(key, {}) or {}
        except RobotError as exc:
            ctx.log(f"Robot agent not answering ({exc}); still waiting")
            continue
        state = act.get("state")
        if state == "done":
            return str(act.get("message") or "Done")
        if state in ("failed", "stopped"):
            raise StepFailed(str(act.get("message") or f"{key} {state}"))
        if (time.monotonic() - t0) / max(ctx.time_scale, 1e-6) > timeout_s:
            stop_agent(ctx.link)
            raise StepFailed(f"{key} timed out")


@skill("release", "Release", cancel=stop_agent)
def release(ctx: SkillContext, target: dict | None = None) -> str:
    """Gripper 5 cm forward and 4 cm down, open, back to the carry pose. Runs in the robot agent (:8893)."""
    try:
        ctx.link.post("agent", "/api/release", {"forward_m": ctx.settings.release_forward_m,
                                                "drop_m": ctx.settings.release_drop_m,
                                                "open_value": ctx.settings.grip_open})
    except RobotError as exc:
        raise StepFailed(f"Release did not start: {exc}") from exc
    return wait_agent_action(ctx, "release")


@skill("carry_open", "Carry pose, gripper open")
def carry_open(ctx: SkillContext, target: dict | None = None) -> str:
    try:
        ctx.link.post("vla", "/api/carry", {"open_gripper": True}, timeout_s=20.0)
    except RobotError as exc:
        raise StepFailed(str(exc)) from exc
    return "Carry pose, gripper open"
