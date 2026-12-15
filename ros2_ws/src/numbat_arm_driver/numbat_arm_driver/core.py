"""ROS-independent guarded execution. No measured FK/workspace => no physical motion."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
import time


class GuardError(ValueError):
    pass


@dataclass(frozen=True)
class Point:
    time_s: float
    positions_rad: tuple[float, ...]
    gripper: float


@dataclass(frozen=True)
class Result:
    outcome: str
    reason: str
    duration_s: float
    points_executed: int


def finite(values):
    return all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in values)


class ArmDriver:
    def __init__(self, backend, robot, *, fk=None, clock=time.monotonic, sleep=time.sleep):
        self.backend, self.robot, self.fk = backend, robot, fk
        self.clock, self.sleep = clock, sleep
        self.names = [f"joint{i + 1}" for i in range(robot["arm"]["dof"])]
        self.limits = [(math.radians(row["min"]), math.radians(row["max"])) for row in robot["arm"]["joint_limits_deg"]]
        if len(self.names) != 6 or len(self.limits) != 6 or any(not finite(pair) or pair[0] >= pair[1] for pair in self.limits):
            raise GuardError("Expected six finite configured joint ranges")
        self.period_s = 1 / robot["timing"]["control_loop_hz"]
        self.lock = threading.RLock()
        self.busy = False
        self.base_stopped = False
        self.cancelled = threading.Event()
        # Streaming (#217): a newer target replaces the motion in flight. Not a cancel: no stop is sent, because
        # the next target is commanded right after, and it passes every guard again from the measured state.
        self.superseded = threading.Event()
        self.cancellation_generation = 0
        self.fault = ""
        self.last_motion = []
        self.last_dispatch_time = None

    def set_base_stopped(self, value):
        if value is not True:
            self.cancelled.set()
        with self.lock:
            self.base_stopped = value is True
            if not self.base_stopped and self.busy:
                self.cancel()

    def supersede(self):
        """End the motion in flight at its next wait (before or after its dispatch) with outcome "superseded"."""
        self.superseded.set()

    def cancel(self, *, send_stop=True):
        self.cancelled.set()
        with self.lock:
            self.cancellation_generation += 1
            if self.busy and send_stop:
                try:
                    self.backend.stop()
                except Exception as error:
                    self.fault = f"Stop communication failed: {error}"

    def read_state(self):
        with self.lock:
            angles, gripper = self.backend.read()
            if len(angles) != 6 or not finite([*angles, gripper]) or not 0 <= gripper <= 1:
                raise GuardError("Invalid joint/gripper feedback")
            return list(angles), gripper

    def _joint_guard(self, angles):
        if len(angles) != 6 or not finite(angles):
            raise GuardError("Expected six finite joint positions in radians")
        if any(not low <= angle <= high for angle, (low, high) in zip(angles, self.limits)):
            raise GuardError("Joint limit exceeded")

    def _workspace_guard(self, angles):
        # A synthetic FK may be injected ONLY for a mock backend in tests. Real
        # deployment must supply calibrated base_footprint FK and measured bounds.
        box = self.robot["arm"]["workspace_box_m"]
        if self.fk is None or any(not finite([box[bound][axis]]) for bound in ("min", "max") for axis in ("x", "y", "z")):
            raise GuardError("Verified FK and numeric workspace bounds required (TBD is not permissive)")
        xyz = self.fk(tuple(angles))
        if len(xyz) != 3 or not finite(xyz):
            raise GuardError("FK returned invalid tool coordinates")
        if any(not box["min"][axis] <= value <= box["max"][axis] for axis, value in zip(("x", "y", "z"), xyz)):
            raise GuardError("Workspace limit exceeded")

    def validate(self, points, start):
        if not points or len(points) > 500:
            raise GuardError("Motion needs 1..500 points")
        previous, last_time = list(start), None
        self._joint_guard(previous)
        for point in points:
            if not finite([point.time_s, point.gripper]) or point.time_s < 0 or not 0 <= point.gripper <= 1:
                raise GuardError("Invalid point time or normalized gripper")
            if last_time is not None and point.time_s - last_time < self.period_s - 1e-9:
                raise GuardError("Point times must increase at no more than the configured control rate")
            self._joint_guard(point.positions_rad)
            steps = max(1, math.ceil(max(abs(a - b) for a, b in zip(previous, point.positions_rad)) / math.radians(5)))
            for i in range(steps + 1):
                angles = [a + (b - a) * i / steps for a, b in zip(previous, point.positions_rad)]
                self._workspace_guard(angles)
            previous, last_time = point.positions_rad, point.time_s

    def execute(self, points, *, speed=10, timeout_s=10, extra_guard=None, cancellation_generation=None):
        start_time, sent, attempted = self.clock(), 0, False
        reserved = False
        try:
            if not isinstance(speed, int) or isinstance(speed, bool) or not 1 <= speed <= 100:
                raise GuardError("Speed must be an integer in 1..100")
            if not finite([timeout_s]) or timeout_s <= 0:
                raise GuardError("Timeout must be finite and positive")
            with self.lock:
                if cancellation_generation is not None and cancellation_generation != self.cancellation_generation:
                    raise GuardError("Request cancelled before execution started")
                if self.busy:
                    raise GuardError("Arm is busy")
                if self.fault:
                    raise GuardError(self.fault)
                if not self.base_stopped:
                    raise GuardError("Base-stopped interlock is not confirmed")
                angles, _ = self.read_state()
                self.busy, reserved = True, True
                self.cancelled.clear()
                self.superseded.clear()
            # Plan validation may be expensive. Do not hold the serial/interlock
            # lock over FK evaluation or let that time escape the request deadline.
            self.validate(points, angles)
            if self.cancelled.is_set() or not self.base_stopped:
                raise GuardError("Motion cancelled/interlock lost during validation")
            if extra_guard is not None and extra_guard() is not True:
                raise GuardError("Additional chunk guard rejected motion")
            deadline = start_time + timeout_s
            motion_start = max(self.clock(), self.last_dispatch_time + self.period_s if self.last_dispatch_time is not None else self.clock())
            if motion_start + points[-1].time_s >= deadline:
                raise GuardError("Motion extends beyond request timeout")
            for point in points:
                while self.clock() < motion_start + point.time_s:
                    if self.superseded.is_set():
                        return Result("superseded", "Replaced by a newer target", self.clock() - start_time, sent)
                    if self.cancelled.is_set() or not self.base_stopped:
                        raise GuardError("Motion cancelled/interlock lost")
                    if self.clock() >= deadline:
                        raise GuardError("Motion timed out")
                    self.sleep(min(0.01, max(0, point.time_s - (self.clock() - motion_start))))
                with self.lock:
                    if self.cancelled.is_set() or not self.base_stopped:
                        raise GuardError("Motion cancelled/interlock lost")
                    if self.clock() >= deadline:
                        raise GuardError("Motion timed out")
                    if sent == 0 and self.clock() - motion_start - point.time_s > self.period_s:
                        # Nothing was sent yet, so a late first point is not a burst: start the motion later
                        # (#217, carry pose and streamed targets under start-up load). Later points stay strict.
                        motion_start = self.clock() - point.time_s
                        if motion_start + points[-1].time_s >= deadline:
                            raise GuardError("Motion extends beyond request timeout")
                    if self.clock() - motion_start - point.time_s > self.period_s:
                        raise GuardError("Motion deadline missed; refusing a late burst")
                    current, _ = self.read_state()
                    self.validate([Point(0.0, point.positions_rad, point.gripper)], current)
                    if extra_guard is not None and extra_guard() is not True:
                        raise GuardError("Additional chunk guard rejected motion")
                    if self.cancelled.is_set() or self.clock() >= deadline or self.clock() - motion_start - point.time_s > self.period_s:
                        raise GuardError("Motion cancelled or dispatch deadline missed")
                    attempted = True
                    self.backend.command(point.positions_rad, point.gripper, speed)
                    self.last_dispatch_time = self.clock()
                    sent += 1
            # Feedback, not a successful serial write, establishes motion completion.
            grip_stable_since = None
            last_grip = None
            while True:
                if self.superseded.is_set():
                    self.last_motion = list(points)
                    return Result("superseded", "Dispatched, then replaced by a newer target", self.clock() - start_time, sent)
                if self.cancelled.is_set() or not self.base_stopped:
                    raise GuardError("Motion cancelled/interlock lost")
                current, gripper = self.read_state()
                final = points[-1]
                if self.clock() >= deadline:
                    self.cancel()
                    return Result("uncertain", "Motion completion not confirmed before timeout", self.clock() - start_time, sent)
                joints_ok = all(abs(a - b) <= math.radians(3.0) for a, b in zip(current, final.positions_rad))
                if joints_ok:
                    if last_grip is None or abs(gripper - last_grip) > 0.03:
                        last_grip = gripper
                        grip_stable_since = self.clock()
                    grip_ok = abs(gripper - final.gripper) <= 0.15 or (self.clock() - grip_stable_since >= 0.35)
                else:
                    grip_stable_since = None
                    last_grip = None
                    grip_ok = False
                if not self.cancelled.is_set() and self.base_stopped and joints_ok and grip_ok:
                    self.last_motion = list(points)
                    return Result("success", "Commanded motion reached; no object-outcome verification", self.clock() - start_time, sent)
                self.sleep(0.01)
        except Exception as error:
            if reserved:
                self.cancel(send_stop=attempted)
                if not isinstance(error, GuardError):
                    self.fault = f"Serial/guard failure: {error}"
            return Result("failure", str(error), self.clock() - start_time, sent)
        finally:
            if reserved:
                with self.lock:
                    self.busy = False

    def carry_points(self, duration_s=1):
        pose = self.robot["arm"]["carry_pose_deg"]
        if not isinstance(pose, list) or len(pose) != 6 or not finite(pose):
            raise GuardError("Carry pose is TBD; no guessed fold pose")
        _, gripper = self.read_state()
        return [Point(duration_s, tuple(math.radians(v) for v in pose), gripper)]


def save_motion(path, points, joint_names):
    path = Path(path)
    if path.exists():
        raise ValueError("Recording output already exists")
    payload = {"schema_version": 1, "units": "radians", "gripper_units": "normalized_open_fraction",
               "joint_names": joint_names, "points": [asdict(point) for point in points]}
    path.write_bytes((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())


def load_motion(path, joint_names):
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != 1 or payload.get("units") != "radians" or payload.get("joint_names") != joint_names or payload.get("gripper_units") != "normalized_open_fraction":
        raise GuardError("Recording schema, units or joint names differ")
    return [Point(row["time_s"], tuple(row["positions_rad"]), row["gripper"]) for row in payload["points"]]


def jog_points(driver, axes, *, deadman, step_rad=0.02):
    if not deadman:
        driver.cancel()
        return []
    if len(axes) != 6 or not finite([*axes, step_rad]) or any(abs(v) > 1 for v in axes) or not 0 < step_rad <= 0.1:
        raise GuardError("Jog requires six normalized axes and a bounded positive step")
    current, gripper = driver.read_state()
    return [Point(0, tuple(value + axis * step_rad for value, axis in zip(current, axes)), gripper)]
