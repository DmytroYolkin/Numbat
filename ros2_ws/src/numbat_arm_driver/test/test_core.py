import copy
import math
from pathlib import Path

import pytest
import yaml

from numbat_arm_driver.backend import MockSerial, PymycobotSerial
from numbat_arm_driver.core import ArmDriver, GuardError, Point, jog_points, load_motion, save_motion
from numbat_arm_driver.tools import Recorder

ROOT = Path(__file__).resolve().parents[4]


class Clock:
    now = 0.0
    hook = None

    def time(self):
        return self.now

    def sleep(self, duration):
        self.now += duration
        if self.hook:
            self.hook()


def make_driver(backend=None):
    robot = yaml.safe_load((ROOT / "config/robot.yaml").read_text())
    robot["arm"]["workspace_box_m"] = {"min": dict(x=-0.5, y=-0.5, z=0.0), "max": dict(x=0.5, y=0.5, z=0.5)}
    robot["arm"]["carry_pose_deg"] = [0.0] * 6  # synthetic fixture, not a measured pose
    clock = Clock()
    driver = ArmDriver(backend or MockSerial(), robot, fk=lambda q: (q[0] * 0.1, q[1] * 0.1, 0.2), clock=clock.time, sleep=clock.sleep)
    driver.set_base_stopped(True)
    return driver, clock


def motion():
    return [Point(0.0, (0.1, 0, 0, 0, 0, 0), 0.8), Point(0.1, (0.2, 0, 0, 0, 0, 0), 0.6)]


def test_joint_read_and_execute_then_record_replay(tmp_path):
    driver, _ = make_driver()
    assert driver.read_state() == ([0.0] * 6, 1.0)
    result = driver.execute(motion())
    assert result.outcome == "success" and result.points_executed == 2
    save_motion(tmp_path / "motion.json", driver.last_motion, driver.names)
    second, _ = make_driver()
    replay = second.execute(load_motion(tmp_path / "motion.json", second.names))
    assert replay.outcome == "success"
    assert driver.backend.commands == second.backend.commands
    with pytest.raises(ValueError):
        save_motion(tmp_path / "motion.json", driver.last_motion, driver.names)


@pytest.mark.parametrize("points", [
    [], [Point(0, (math.pi, 0, 0, 0, 0, 0), 1)],
    [Point(0, (float("nan"), 0, 0, 0, 0, 0), 1)],
    [Point(0, (0, 0), 1)], [Point(0, (0,) * 6, 2)],
    [Point(0.1, (0,) * 6, 1), Point(0.1, (0,) * 6, 1)],
    [Point(0, (0,) * 6, 1), Point(0.01, (0,) * 6, 1)],
])
def test_entire_plan_rejected_before_first_write(points):
    driver, _ = make_driver()
    result = driver.execute(points)
    assert result.outcome == "failure" and not driver.backend.commands
    assert driver.backend.stops == 0


def test_workspace_bounds_and_missing_fk_are_not_permissive():
    driver, _ = make_driver()
    driver.robot["arm"]["workspace_box_m"]["max"]["x"] = 0.005
    assert driver.execute(motion()).outcome == "failure"
    assert not driver.backend.commands
    driver.fk = None
    assert "FK" in driver.execute(motion()).reason


def test_swept_path_checks_intermediate_points():
    driver, _ = make_driver()
    driver.fk = lambda q: (0.8 if 0.05 < q[0] < 0.15 else 0.0, 0.0, 0.2)
    result = driver.execute([Point(0, (0.2, 0, 0, 0, 0, 0), 1)])
    assert result.outcome == "failure" and not driver.backend.commands


def test_interlock_loss_stops_and_prevents_later_points():
    driver, clock = make_driver()
    clock.hook = lambda: driver.set_base_stopped(False)
    result = driver.execute(motion())
    assert result.outcome == "failure" and result.points_executed == 1
    assert driver.backend.stops >= 1
    assert driver.execute(motion()).outcome == "failure"


def test_no_interlock_and_external_guard_rejection():
    driver, _ = make_driver()
    driver.set_base_stopped(False)
    assert driver.execute(motion()).outcome == "failure"
    driver.set_base_stopped(True)
    assert driver.execute(motion(), extra_guard=lambda: False).outcome == "failure"
    assert not driver.backend.commands


def test_control_rate_is_enforced_between_separate_jog_requests():
    driver, clock = make_driver()
    assert driver.execute([motion()[0]]).outcome == "success"
    first = driver.last_dispatch_time
    assert driver.execute([motion()[0]]).outcome == "success"
    assert driver.last_dispatch_time - first >= driver.period_s


def test_late_scheduler_does_not_burst_stale_targets():
    driver, clock = make_driver()
    clock.hook = lambda: setattr(clock, "now", clock.now + 0.2)
    result = driver.execute(motion())
    assert result.outcome == "failure" and result.points_executed == 1
    assert "deadline" in result.reason


def test_cancelled_worker_request_cannot_be_revived():
    driver, _ = make_driver()
    generation = driver.cancellation_generation
    driver.cancel()
    result = driver.execute(motion(), cancellation_generation=generation)
    assert result.outcome == "failure" and not driver.backend.commands
    assert "cancelled before" in result.reason


def test_plan_validation_time_counts_against_request_timeout():
    driver, clock = make_driver()
    def slow_fk(q):
        clock.now += 0.1
        return (0, 0, 0.2)
    driver.fk = slow_fk
    result = driver.execute(motion(), timeout_s=0.2)
    assert result.outcome == "failure" and not driver.backend.commands


def test_tbd_workspace_rejected_before_serial_write():
    driver, _ = make_driver()
    driver.robot["arm"]["workspace_box_m"]["max"]["x"] = "TBD"
    result = driver.execute(motion())
    assert result.outcome == "failure" and not driver.backend.commands


def test_serial_error_faults_and_stops():
    class Broken(MockSerial):
        def command(self, *args):
            raise OSError("mock disconnect")
    driver, _ = make_driver(Broken())
    assert driver.execute(motion()).outcome == "failure"
    assert driver.fault and driver.backend.stops
    assert driver.execute(motion()).points_executed == 0


def test_feedback_timeout_is_uncertain_not_success():
    class NoFeedback(MockSerial):
        def command(self, *args):
            pass
    driver, _ = make_driver(NoFeedback())
    result = driver.execute(motion(), timeout_s=0.3)
    assert result.outcome == "uncertain"
    assert driver.backend.stops


def test_carry_grip_preservation_and_tbd_pose():
    driver, _ = make_driver()
    driver.backend.gripper = 0.3
    assert driver.execute(driver.carry_points()).outcome == "success"
    assert driver.backend.gripper == 0.3
    driver.robot["arm"]["carry_pose_deg"] = "TBD"
    with pytest.raises(GuardError):
        driver.carry_points()


def test_deadman_and_jog_same_guard_path():
    driver, _ = make_driver()
    points = jog_points(driver, [1, 0, 0, 0, 0, 0], deadman=True)
    assert driver.execute(points).outcome == "success"
    assert driver.backend.angles[0] == 0.02
    assert jog_points(driver, [1] * 6, deadman=False) == []
    with pytest.raises(GuardError):
        jog_points(driver, [2] * 6, deadman=True)


def test_recorder_units_and_timestamps(tmp_path):
    recorder = Recorder()
    recorder.append(100, [0.1] * 6, 0.5)
    recorder.append(100.1, [0.2] * 6, 0.4)
    assert recorder.points[0].time_s == 0
    with pytest.raises(GuardError):
        recorder.append(99, [0] * 6, 1)
    save_motion(tmp_path / "motion.json", recorder.points, [f"joint{i + 1}" for i in range(6)])
    with pytest.raises(GuardError):
        load_motion(tmp_path / "motion.json", ["wrong"])


def test_real_adapter_conversion_with_fake_client():
    class Client:
        calls = []
        def get_angles(self): return [180.0] * 6
        def get_gripper_value(self): return 25
        def send_angles(self, value, speed): self.calls.append((value, speed))
        def set_gripper_value(self, value, speed): self.calls.append((value, speed))
        def stop(self): self.calls.append("stop")
        def gripper_stop(self): self.calls.append("gripper_stop")
    client = Client()
    backend = PymycobotSerial("fake", client=client, gripper_open_value=0, gripper_closed_value=100)
    assert backend.read() == ([math.pi] * 6, 0.75)
    backend.command([math.pi / 2] * 6, 0.5, 10)
    assert client.calls[:2] == [([90.0] * 6, 10), (50, 10)]
    backend.stop()
    assert client.calls[-2:] == ["stop", "gripper_stop"]
    with pytest.raises(ValueError):
        PymycobotSerial("fake", client=client)


def test_late_first_point_starts_later_instead_of_refusing():
    # #217: under start-up load the first point of a carry/stream motion was refused as a "late burst"
    driver, clock = make_driver()
    clock.hook = lambda: setattr(clock, "now", clock.now + 0.2)
    result = driver.execute([Point(0.1, (0.1, 0, 0, 0, 0, 0), 0.8)])
    assert result.outcome == "success" and result.points_executed == 1


def test_supersede_ends_motion_without_stop_before_and_after_dispatch():
    driver, clock = make_driver()
    clock.hook = lambda: driver.supersede() if clock.now > 0.05 else None
    result = driver.execute([Point(0.5, (0.1, 0, 0, 0, 0, 0), 0.8)])        # still waiting for its time
    assert result.outcome == "superseded" and result.points_executed == 0 and not driver.backend.commands
    assert driver.backend.stops == 0 and not driver.busy

    driver, clock = make_driver()
    driver.backend.read = lambda: ([0.0] * 6, 1.0)                           # never converges
    clock.hook = lambda: driver.supersede() if driver.backend.commands else None
    result = driver.execute([Point(0.0, (0.1, 0, 0, 0, 0, 0), 0.8)])
    assert result.outcome == "superseded" and result.points_executed == 1 and driver.backend.stops == 0
    clock.hook = None
    driver.backend.read = lambda: (list(driver.backend.angles), driver.backend.gripper)
    assert driver.execute([Point(0.0, (0.05, 0, 0, 0, 0, 0), 0.8)]).outcome == "success"   # the flag is per motion
