"""#126 test, robot side: the real coordinator (#67, PR #116) on the mock robot, with no heartbeat source
except the control page (no mock_control_link).

In one process: numbat_mock base + arm, fakes for search_planner (#27), approach_planner (#29),
target_memory (#28) and station_align (#30), the coordinator, and a monitor that writes every
/control_heartbeat arrival and every /task_status change (wall-clock receive time) as JSON lines.
The search never finds the object, so a collect task keeps driving between lookouts until stopped.
rosbridge runs next to it (`ros2 run rosbridge_server rosbridge_websocket`).

    python3 robot_side.py --config /path/to/repo/config --log /tmp/robot126.jsonl
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path

import rclpy
import yaml
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from numbat_coordinator.node import LATCHED, SENSOR, CoordinatorNode
from numbat_interfaces.action import AlignStation
from numbat_interfaces.msg import TargetArray, TaskStatus
from numbat_interfaces.srv import ApproachPose, NextLookout, UpdateTarget
from numbat_mock.arm import MockArm
from numbat_mock.base import MockBase

# Test station poses: arena.yaml docking poses are TBD until #11 (same values as the coordinator's test_node.py).
STATIONS = {"home": (0.6, 0.5, 180.0), "box_1": (3.4, 0.5, 0.0), "box_2": (3.4, 1.0, 0.0),
            "box_3": (3.4, 1.5, 0.0), "box_4": (3.4, 2.0, 0.0)}
LOOKOUTS = [(1.0 + (i % 3), 1.0 + (i // 3) % 3) for i in range(400)]   # never runs out in a test


def test_config(repo_config: Path) -> Path:
    d = Path(tempfile.mkdtemp(prefix="cfg126_")) / "config"
    shutil.copytree(repo_config, d, ignore=shutil.ignore_patterns("tests", "numbat_config*", "*.egg-info", "__pycache__"))
    arena = yaml.safe_load((d / "arena.yaml").read_text())
    for st in arena["stations"]:
        x, y, yaw = STATIONS[st["name"]]
        st["docking_pose"] = {"x_m": x, "y_m": y, "yaw_deg": yaw}
    (d / "arena.yaml").write_text(yaml.safe_dump(arena, sort_keys=False))
    return d


class FakeStack(Node):
    """Search planner with many lookouts and no detection; approach / target memory / align stubs."""

    def __init__(self):
        super().__init__("fake_stack_126")
        self.i = 0
        self.pub = self.create_publisher(TargetArray, "targets", LATCHED)
        self.pub.publish(TargetArray())
        self.create_service(NextLookout, "next_lookout", self._lookout)
        self.create_service(ApproachPose, "approach_pose", lambda _q, r: r)
        self.create_service(UpdateTarget, "target_memory/update", lambda _q, r: r)
        self.create_service(Trigger, "target_memory/reset", self._reset)
        self.align = ActionServer(self, AlignStation, "align_station", execute_callback=self._align)

    def _lookout(self, _req, res):
        res.has_lookout = self.i < len(LOOKOUTS)
        res.coverage_ratio = self.i / len(LOOKOUTS)
        if res.has_lookout:
            res.pose.header.frame_id = "map"
            res.pose.pose.position.x, res.pose.pose.position.y = LOOKOUTS[self.i]
            res.pose.pose.orientation.w = 1.0
        self.i += 1
        return res

    def _reset(self, _req, res):
        self.i = 0
        res.success = True
        return res

    def _align(self, gh):
        gh.succeed()
        return AlignStation.Result(success=True, position_error_m=0.01, yaw_error_deg=1.0, duration_s=0.1)


class Monitor(Node):
    def __init__(self, log: Path):
        super().__init__("monitor_126")
        self.f = log.open("a", encoding="utf-8")
        self.lock = threading.Lock()
        self.last_state = None
        self.create_subscription(Header, "control_heartbeat", self._hb, SENSOR)
        self.create_subscription(TaskStatus, "task_status", self._st, LATCHED)

    def _write(self, rec: dict) -> None:
        with self.lock:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()

    def _hb(self, m: Header) -> None:
        self._write({"t": time.time(), "ev": "heartbeat", "frame_id": m.frame_id,
                     "stamp": m.stamp.sec + m.stamp.nanosec / 1e9})

    def _st(self, m: TaskStatus) -> None:
        key = (m.state, m.paused, m.phase, m.task_id, m.last_error, m.last_command_id)
        if key != self.last_state:
            self.last_state = key
            self._write({"t": time.time(), "ev": "status", "state": m.state, "paused": m.paused, "phase": m.phase,
                         "task_id": m.task_id, "last_error": m.last_error, "reply": m.last_command_reply,
                         "message": m.last_command_message})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--nav-speed", type=float, default=0.3, help="mock base speed, m/s (SAF-01 cap)")
    a = ap.parse_args()
    cfg = test_config(a.config)
    rclpy.init()
    ex = MultiThreadedExecutor(num_threads=8)
    nodes = [
        MockBase(parameter_overrides=[Parameter("nav_speed_mps", value=a.nav_speed)]),
        MockArm(parameter_overrides=[Parameter("require_base_stopped", value=True)]),
        FakeStack(),
        CoordinatorNode(parameter_overrides=[
            Parameter("config_dir", value=str(cfg)), Parameter("require_localization", value=False),
            Parameter("require_camera", value=False), Parameter("lookout_dwell_s", value=1.0),
            Parameter("status_rate_hz", value=5.0)]),
        Monitor(a.log),
    ]
    for n in nodes:
        ex.add_node(n)
    print(f"robot side up: config {cfg}, log {a.log}", flush=True)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        ex.shutdown(timeout_sec=2)
        for n in nodes:
            n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
