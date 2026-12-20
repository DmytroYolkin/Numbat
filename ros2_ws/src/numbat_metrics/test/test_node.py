"""metrics node on the mock stack (#69): fake_tegrastats replaying a saved Orin Nano log, MockArm joint states,
synthetic detections / action chunks / task status from the test."""
import sys
import time
from pathlib import Path

import pytest
from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from conftest import wait_for
from numbat_interfaces.msg import ActionChunk, DetectionArray, TaskStatus
from numbat_metrics.node import MetricsNode
from numbat_mock.arm import MockArm

ROOT = Path(__file__).resolve().parents[4]
LOG = ROOT / "bench" / "tests" / "fixtures" / "tegrastats_jp6_orin_nano.log"
SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)


def values(msg: DiagnosticArray) -> dict[str, dict[str, str]]:
    return {s.name: {kv.key: kv.value for kv in s.values} for s in msg.status}


@pytest.fixture
def stack(ros):
    ros.add(MockArm())                                         # /joint_states at 20 Hz
    node = ros.add(MetricsNode(parameter_overrides=[
        Parameter("config_dir", value=str(ROOT / "config")),
        Parameter("window_s", value=5.0),
        Parameter("tegrastats_command", value=[sys.executable, "-m", "numbat_mock.fake_tegrastats",
                                               "--replay", str(LOG), "--interval", "100"])]))
    got = []
    ros.node.create_subscription(DiagnosticArray, "metrics", got.append, RELIABLE)
    return node, got


def stamp(node, age_ms):
    n = node.get_clock().now().nanoseconds - int(age_ms * 1e6)
    return Time(sec=n // 10**9, nanosec=n % 10**9)


def test_metrics_stream_on_mock_stack(ros, stack):
    node, got = stack
    det = ros.node.create_publisher(DetectionArray, "detections", SENSOR)
    chunks = ros.node.create_publisher(ActionChunk, "action_chunks", RELIABLE)
    status = ros.node.create_publisher(TaskStatus, "task_status", LATCHED)
    status.publish(TaskStatus(state="running", phase=2, objects_per_box=[0, 0, 0, 0]))
    joint_times = []
    ros.node.create_subscription(JointState, "joint_states",
                                 lambda _m: joint_times.append(time.monotonic()), SENSOR)
    traj = JointTrajectory(joint_names=[f"joint{i}" for i in range(1, 7)],
                           points=[JointTrajectoryPoint(positions=[0.0] * 6)] * 10)

    sent = {"det": [], "chunk": []}

    def tick():
        sent["det"].append(time.monotonic())
        m = DetectionArray(model="yolo11n-seg fp16", inference_ms=25.0)
        m.header.stamp = stamp(ros.node, 60.0)                  # captured 60 ms ago
        det.publish(m)

    def chunk():
        sent["chunk"].append(time.monotonic())
        chunks.publish(ActionChunk(goal_id="g", phase=4, image_stamp=stamp(ros.node, 150.0), inference_ms=180.0,
                                   trajectory=traj, gripper=[1.0] * 10))

    ros.node.create_timer(0.1, tick)                           # 10 Hz detections
    ros.node.create_timer(0.5, chunk)                          # 2 Hz chunks
    assert wait_for(lambda: got and values(got[-1])["numbat/compute"].get("tegrastats_samples", "0") not in ("", "0")
                    and float(values(got[-1])["numbat/yolo"]["frames"]) >= 20, 15.0)
    # LATCHED depth 1: wait until each status is processed before the next one
    status.publish(TaskStatus(state="running", phase=4, objects_per_box=[0, 0, 0, 0]))
    assert wait_for(lambda: node.core._task and node.core._task["phase"] == 4)
    status.publish(TaskStatus(state="running", phase=2, objects_per_box=[0, 1, 0, 0]))
    assert wait_for(lambda: values(got[-1])["numbat/task"].get("picks") == "1", 20.0)   # CI runners are slow
    v = values(got[-1])
    assert set(v) == {"numbat/compute", "numbat/yolo", "numbat/vla", "numbat/control", "numbat/task"}
    y, a, c, k, t = v["numbat/yolo"], v["numbat/vla"], v["numbat/control"], v["numbat/compute"], v["numbat/task"]
    def rate(ts):                      # what the test really sent over the 5 s window (timers jitter under load)
        r = [x for x in ts if x > ts[-1] - 5.0]
        return (len(r) - 1) / (r[-1] - r[0])

    assert float(y["rate_hz"]) == pytest.approx(rate(sent["det"]), rel=0.25) and y["model"] == "yolo11n-seg fp16"
    assert 60.0 <= float(y["latency_ms_p50"]) < 400.0 and float(y["inference_ms_p50"]) == 25.0
    assert float(a["inference_ms_p99"]) == 180.0 and 150.0 <= float(a["image_age_ms_p50"]) < 500.0
    assert float(a["chunk_rate_hz"]) == pytest.approx(rate(sent["chunk"]), rel=0.3)
    assert float(a["action_rate_hz"]) == pytest.approx(10 * float(a["chunk_rate_hz"]), rel=0.3)   # 10 points per chunk
    recent = [x for x in joint_times if x > joint_times[-1] - 5.0]       # what the test itself received
    observed = (len(recent) - 1) / (recent[-1] - recent[0])
    assert float(c["joint_state_rate_hz"]) == pytest.approx(observed, rel=0.25), observed
    assert float(k["power_w"]) > 0 and float(k["ram_total_mb"]) == 7620 and float(k["gpu_pct"]) >= 0
    assert float(k["mem_available_mb"]) > 0
    assert t["phase_changes"] == "2" and t["state"] == "running" and t["last_event"].startswith(("pick", "phase"))
    assert v["numbat/vla"]["window_s"] == "5.00"


def test_warn_levels(ros, stack):
    node, got = stack
    chunks = ros.node.create_publisher(ActionChunk, "action_chunks", RELIABLE)
    status = ros.node.create_publisher(TaskStatus, "task_status", LATCHED)
    status.publish(TaskStatus(state="running", phase=4, objects_per_box=[0, 0, 0, 0]))
    assert wait_for(lambda: node.core._task is not None)
    assert wait_for(lambda: chunks.get_subscription_count() > 0)
    chunks.publish(ActionChunk(goal_id="g", phase=4, image_stamp=stamp(ros.node, 900.0), inference_ms=180.0))
    status.publish(TaskStatus(state="paused", phase=4, objects_per_box=[0, 0, 0, 0], last_error="object not lifted"))

    def level(name):
        return next((s.level for s in got[-1].status if s.name == name), None) if got else None

    assert wait_for(lambda: level("numbat/vla") == DiagnosticStatus.WARN and level("numbat/task") == DiagnosticStatus.WARN, 5.0)
    assert values(got[-1])["numbat/vla"]["image_age_over_500ms"] == "1"
