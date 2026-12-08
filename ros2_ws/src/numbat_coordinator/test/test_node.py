"""Coordinator node on the mock robot (#67): numbat_mock base + arm, fakes for the nodes of other issues
(search_planner #27, approach_planner #29, target_memory #28, station_align #30)."""
import math
import shutil
import uuid
from pathlib import Path

import pytest
import yaml
from conftest import wait_for
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Bool, Header
from std_srvs.srv import Trigger

from numbat_interfaces.action import AlignStation
from numbat_interfaces.msg import Target, TargetArray, TaskCommand, TaskReport, TaskStatus
from numbat_interfaces.srv import ApproachPose, NextLookout, UpdateTarget

from numbat_coordinator.node import LATCHED, RELIABLE, SENSOR, CoordinatorNode
from numbat_kinematics.look import LookPlanner, map_to_arm_frame
from numbat_mock.arm import MockArm
from numbat_mock.base import MockBase

CONFIG = Path(__file__).resolve().parents[4] / "config"
PARK_BACK_M = 0.20
STATIONS = {"home": (0.6, 0.5, 180.0), "box_1": (3.4, 0.5, 0.0), "box_2": (3.4, 1.0, 0.0),
            "box_3": (3.4, 1.5, 0.0), "box_4": (3.4, 2.0, 0.0)}


@pytest.fixture
def config_dir(tmp_path):
    """Repo config with test station poses (arena.yaml docking poses are TBD until #11)."""
    d = tmp_path / "config"
    shutil.copytree(CONFIG, d, ignore=shutil.ignore_patterns("tests", "numbat_config*", "*.egg-info", "__pycache__"))
    arena = yaml.safe_load((d / "arena.yaml").read_text())
    for st in arena["stations"]:
        x, y, yaw = STATIONS[st["name"]]
        st["docking_pose"] = {"x_m": x, "y_m": y, "yaw_deg": yaw}
    (d / "arena.yaml").write_text(yaml.safe_dump(arena, sort_keys=False))
    return d


class FakeStack(Node):
    """Search planner, approach planner, target memory and station_align with scripted behaviour."""

    def __init__(self, lookouts, target):
        super().__init__(f"fake_stack_{uuid.uuid4().hex[:6]}")
        self.lookouts, self.target = list(lookouts), target
        self.calls = {"next_lookout": 0, "approach": [], "update": [], "reset": 0, "align": []}
        self.targets: dict[int, Target] = {}
        self.pub = self.create_publisher(TargetArray, "targets", LATCHED)
        self.create_service(NextLookout, "next_lookout", self._lookout)
        self.create_service(ApproachPose, "approach_pose", self._approach)
        self.create_service(UpdateTarget, "target_memory/update", self._update)
        self.create_service(Trigger, "target_memory/reset", self._reset)
        self.align = ActionServer(self, AlignStation, "align_station", execute_callback=self._align)
        self._publish()

    def _publish(self):
        msg = TargetArray()
        msg.header.frame_id = "map"
        msg.targets = list(self.targets.values())
        self.pub.publish(msg)

    def _lookout(self, req, res):
        i = self.calls["next_lookout"]
        self.calls["next_lookout"] += 1
        if i == 1 and self.target is not None:      # the object is "detected" after the first lookout
            tid, cls, x, y = self.target
            t = Target(id=tid, object_class=cls, state=Target.STATE_CONFIRMED)
            t.pose.header.frame_id = "map"
            t.pose.pose.position.x, t.pose.pose.position.y = x, y
            self.targets[tid] = t
            self._publish()
        res.has_lookout = i < len(self.lookouts)
        res.coverage_ratio = min(1.0, i / max(len(self.lookouts), 1))
        if res.has_lookout:
            res.pose.header.frame_id = "map"
            res.pose.pose.position.x, res.pose.pose.position.y = self.lookouts[i]
            res.pose.pose.orientation.w = 1.0
        return res

    def _approach(self, req, res):
        self.calls["approach"].append((req.target_id, req.attempt))
        t = self.targets[req.target_id]
        res.success = True
        res.pose.header.frame_id = "map"
        # 0.20 m behind the object: inside arm reach at the look height (#144; the real planner uses pick_zone_polygon_m)
        res.pose.pose.position.x, res.pose.pose.position.y = t.pose.pose.position.x - PARK_BACK_M, t.pose.pose.position.y
        res.pose.pose.orientation.w = 1.0
        return res

    def _update(self, req, res):
        self.calls["update"].append((req.target_id, req.state))
        t = self.targets[req.target_id]
        t.state = req.state
        t.attempts += 1 if req.increment_attempts else 0
        self._publish()
        res.success = True
        return res

    def _reset(self, _req, res):
        self.calls["reset"] += 1
        self.targets.clear()
        self._publish()
        res.success = True
        return res

    def _align(self, gh):
        self.calls["align"].append(gh.request.station)
        gh.succeed()
        return AlignStation.Result(success=True, position_error_m=0.01, yaw_error_deg=1.0, duration_s=0.1)


@pytest.fixture
def stack(ros, config_dir):
    base = ros.add(MockBase(parameter_overrides=[Parameter("nav_speed_mps", value=4.0),
                                                 Parameter("nav_min_duration_s", value=0.1)]))
    arm = ros.add(MockArm(parameter_overrides=[Parameter("manipulate_duration_s", value=0.2),
                                               Parameter("chunk_period_s", value=0.1),
                                               Parameter("require_base_stopped", value=True)]))
    fake = ros.add(FakeStack(lookouts=[(1.5, 1.5), (2.5, 2.5), (1.0, 3.0)], target=(7, "eraser", 2.0, 1.0)))
    coord = ros.add(CoordinatorNode(parameter_overrides=[
        Parameter("config_dir", value=str(config_dir)), Parameter("require_localization", value=False),
        Parameter("require_camera", value=False), Parameter("lookout_dwell_s", value=0.2),
        Parameter("status_rate_hz", value=5.0)]))
    statuses, reports, interlock = [], [], []
    ros.node.create_subscription(TaskStatus, "task_status", statuses.append, LATCHED)
    ros.node.create_subscription(TaskReport, "task_report", reports.append, LATCHED)
    ros.node.create_subscription(Bool, "interlock/base_stopped", lambda m: interlock.append(m.data), LATCHED)
    cmd_pub = ros.node.create_publisher(TaskCommand, "task_command", RELIABLE)
    hb_pub = ros.node.create_publisher(Header, "control_heartbeat", SENSOR)
    ros.node.create_timer(0.5, lambda: hb_pub.publish(Header()))
    assert wait_for(lambda: cmd_pub.get_subscription_count() > 0 and statuses, 5)
    assert wait_for(lambda: coord.nav.server_is_ready() and coord.manip.server_is_ready()
                    and coord.align.server_is_ready() and all(c.service_is_ready() for k, c in coord.srv.items()
                                                              if k != "yolo_paused"), 10)

    def send(action, cls="", task_id=None, cid=None):
        msg = TaskCommand(command_id=cid or str(uuid.uuid4()), action=action, object_class=cls,
                          task_id=statuses[-1].task_id if task_id is None else task_id,
                          scope="all" if action in ("collect", "sort") else "", source="button")
        cmd_pub.publish(msg)
        return msg

    return type("Stack", (), dict(base=base, arm=arm, fake=fake, coord=coord, statuses=statuses, reports=reports,
                                  interlock=interlock, send=staticmethod(send)))


def test_collect_end_to_end_on_mocks(stack):
    s = stack
    s.send("collect", "eraser", task_id="")
    assert wait_for(lambda: s.reports, 60), (s.statuses[-1] if s.statuses else None)
    r = s.reports[-1]
    assert r.completed and list(r.objects_per_box) == [0, 1, 0, 0] and not r.stopped_by_user
    assert s.fake.calls["reset"] == 1 and s.fake.calls["approach"] == [(7, 0)]
    assert (7, "done") in s.fake.calls["update"]
    assert s.fake.calls["align"] == ["box_2", "home"]
    assert False in s.interlock and s.interlock[-1] is True
    assert wait_for(lambda: s.statuses[-1].state == "idle", 5)
    phases = {m.phase for m in s.statuses}
    assert {1, 2, 3, 4, 5, 6} <= phases
    assert s.arm.picks_seen == 1                      # arm accepted the pick: interlock said base stopped


def test_pause_continue_while_driving(stack):
    s = stack
    s.base.set_parameters([Parameter("nav_speed_mps", value=0.3)])     # slow drive to pause in
    s.send("collect", "eraser", task_id="")
    assert wait_for(lambda: s.statuses[-1].state == "running" and s.statuses[-1].phase == 2
                    and s.interlock and s.interlock[-1] is False, 10)
    s.send("pause")
    assert wait_for(lambda: s.statuses[-1].state in ("pausing", "paused"), 2)
    assert wait_for(lambda: s.statuses[-1].paused and s.statuses[-1].state == "paused", 1.5)   # CTL-01: ≤ 1 s (+ margin)
    assert s.interlock[-1] is True
    s.base.set_parameters([Parameter("nav_speed_mps", value=4.0)])
    s.send("continue")
    assert wait_for(lambda: s.reports, 60)
    assert s.reports[-1].completed


def test_duplicate_and_busy_over_ros(stack):
    s = stack
    s.base.set_parameters([Parameter("nav_speed_mps", value=0.3)])
    first = s.send("collect", "eraser", task_id="")
    assert wait_for(lambda: s.statuses[-1].last_command_id == first.command_id, 5)
    task = s.statuses[-1].task_id
    s.send("collect", "eraser", task_id="", cid=first.command_id)
    assert wait_for(lambda: s.statuses[-1].last_command_reply == "duplicate", 5)
    s.send("collect", "screwdriver", task_id="")
    assert wait_for(lambda: s.statuses[-1].last_command_reply == "busy", 5)
    assert s.statuses[-1].task_id == task
    s.send("stop")
    s.base.set_parameters([Parameter("nav_speed_mps", value=4.0)])
    assert wait_for(lambda: s.reports and s.reports[-1].stopped_by_user, 60)


def test_look_pose_before_pick_with_shared_joints(stack, config_dir):
    """#144: park → look_pose → pick; the goal carries LookPlanner's joints (the expert's function) for the
    remembered target and the robot pose at that moment."""
    s = stack
    calls = []
    original = s.coord.look_pose_joints

    def recording(x, y):
        pose = s.coord._robot_pose()
        joints = original(x, y)
        calls.append((pose, (x, y), joints))
        return joints
    s.coord.look_pose_joints = recording
    s.send("collect", "eraser", task_id="")
    assert wait_for(lambda: s.reports, 60), (s.statuses[-1] if s.statuses else None)
    assert s.reports[-1].completed
    prims = [p for p, _ in s.arm.goals]
    i = prims.index("look_pose")
    assert prims[i + 1] == "pick" and prims.count("look_pose") == 1
    assert len(calls) == 1
    pose, point, joints = calls[0]
    assert point == pytest.approx((2.0, 1.0))                     # target_memory position of the eraser
    assert s.arm.goals[i][1] == pytest.approx(joints)
    from numbat_config import load_file
    planner = LookPlanner.from_robot_config(load_file("robot", config_dir))
    assert joints == pytest.approx(list(planner.for_map_point(pose, point).joints_rad), abs=1e-9)
    x, y = map_to_arm_frame(planner.ik.kin.mount, pose, point)
    assert 0.1 < math.hypot(x, y) < 0.3                          # parked with the object inside arm reach
