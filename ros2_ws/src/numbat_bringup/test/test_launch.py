"""Per-layer launch files and the full stack via `ros2 launch`, checked from outside like a real client (#68).

Values that are TBD in config/ come from the existing package tests, never from the launch files (DEC-010):
station docking poses from numbat_coordinator/test/test_node.py, the pick zone from
numbat_approach_planner/test/test_node.py, the fallback range from numbat_search_planner/test/test_node.py.
"""
import os
import shutil
import signal
import socket
import subprocess
import time
import uuid
from pathlib import Path

import pytest
import yaml
from conftest import wait_for
from diagnostic_msgs.msg import DiagnosticArray
from nav_msgs.msg import OccupancyGrid
from numbat_interfaces.action import Manipulate
from numbat_interfaces.msg import TaskStatus
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

CONFIG = Path(__file__).resolve().parents[4] / "config"
STATIONS = {"home": (0.6, 0.5, 180.0), "box_1": (3.4, 0.5, 0.0), "box_2": (3.4, 1.0, 0.0),   # test fixture
            "box_3": (3.4, 1.5, 0.0), "box_4": (3.4, 2.0, 0.0)}
PICK_ZONE = "[0.25, -0.08, 0.40, -0.08, 0.40, 0.08, 0.25, 0.08]"                           # test fixture
FALLBACK_RANGE_M = "2.5"                                                                     # test fixture

LAYER_NODES = {
    "drivers": {"mock_base", "camera_replay", "wrist_camera_replay"},
    "localization": {"map_server", "lifecycle_manager_localization"},
    "navigation": {"search_planner", "approach_planner"},
    "perception": {"yolo_seg", "target_memory"},
    "manipulation": {"mock_arm", "vla_adapter"},
    "control": {"mock_control_link", "coordinator", "metrics", "rosbridge_websocket"},
}
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)


@pytest.fixture(scope="module")
def test_config(tmp_path_factory):
    """Repo config with the coordinator test's station poses (arena.yaml docking poses are TBD until #11)."""
    d = tmp_path_factory.mktemp("bringup") / "config"
    shutil.copytree(CONFIG, d, ignore=shutil.ignore_patterns("tests", "numbat_config*", "*.egg-info", "__pycache__"))
    arena = yaml.safe_load((d / "arena.yaml").read_text())
    for st in arena["stations"]:
        x, y, yaw = STATIONS[st["name"]]
        st["docking_pose"] = {"x_m": x, "y_m": y, "yaw_deg": yaw}
    (d / "arena.yaml").write_text(yaml.safe_dump(arena, sort_keys=False))
    return d


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def mock_args(test_config) -> list[str]:
    return ["mock:=true", f"config_dir:={test_config}", f"pick_zone_override:={PICK_ZONE}",
            f"fallback_range_m:={FALLBACK_RANGE_M}", f"rosbridge_port:={free_port()}",
            f"policy_endpoint:=unix:///tmp/numbat_bringup_{uuid.uuid4().hex[:8]}.sock"]


@pytest.fixture
def launch():
    procs = []

    def start(launch_file, *args):
        p = subprocess.Popen(["ros2", "launch", "numbat_bringup", launch_file, *args], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, start_new_session=True, env=os.environ.copy())
        procs.append(p)
        return p

    yield start
    for p in procs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()


def output(proc) -> str:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
    return proc.communicate(timeout=15)[0][-4000:]


ALL_NODES = set().union(*LAYER_NODES.values())


def wait_graph_clear(ros):
    """Nodes of an earlier test's launch can stay in the DDS graph for a moment after it stopped."""
    stale = lambda: ALL_NODES & set(ros.node.get_node_names())  # noqa: E731
    assert wait_for(lambda: not stale(), timeout=60.0), stale()   # DDS leases expire late on busy CI runners


def expect_nodes(ros, proc, nodes: set[str], timeout: float = 40.0):
    """All nodes come up and are still there (no ConfigError, no crash) a few seconds later."""
    names = lambda: set(ros.node.get_node_names())  # noqa: E731
    if not wait_for(lambda: nodes <= names(), timeout=timeout):
        pytest.fail(f"missing nodes {nodes - names()}\n{output(proc)}")
    time.sleep(3.0)
    if not nodes <= names() or proc.poll() is not None:
        pytest.fail(f"nodes gone after start: {nodes - names()}\n{output(proc)}")


def latched(ros, msg_type, topic, qos=LATCHED, timeout=20.0):
    got = []
    ros.node.create_subscription(msg_type, topic, got.append, qos)
    assert wait_for(lambda: got, timeout=timeout), f"nothing on {topic}"
    return got[-1]


def check_layer(ros, layer: str):
    """One interface the layer provides, used as a real client would."""
    if layer == "drivers":
        topics = {"/odom", "/tf", "/camera/color/image_raw", "/camera/depth/image_raw", "/wrist_camera/image_raw"}
        assert wait_for(lambda: topics <= {n for n, _ in ros.node.get_topic_names_and_types()}, timeout=20)
    elif layer == "localization":
        grid = latched(ros, OccupancyGrid, "map")
        assert grid.info.width > 0 and grid.info.height > 0
    elif layer == "navigation":
        services = {"/next_lookout", "/approach_pose"}
        assert wait_for(lambda: services <= {n for n, _ in ros.node.get_service_names_and_types()}, timeout=20)
    elif layer == "perception":
        services = {"/yolo_seg/set_paused", "/target_memory/update", "/target_memory/reset"}
        assert wait_for(lambda: services <= {n for n, _ in ros.node.get_service_names_and_types()}, timeout=20)
    elif layer == "manipulation":
        assert ActionClient(ros.node, Manipulate, "manipulate").wait_for_server(timeout_sec=20)
    elif layer == "control":
        assert latched(ros, TaskStatus, "task_status") is not None
        assert latched(ros, DiagnosticArray, "metrics", qos=RELIABLE).status


@pytest.mark.parametrize("launch_file", [f"{layer}.launch.py" for layer in LAYER_NODES] + ["bringup.launch.py"])
def test_robot_mode_fails_closed(launch, launch_file):
    proc = launch(launch_file)  # mock defaults to false
    out = proc.communicate(timeout=60)[0]
    assert proc.returncode != 0, out
    assert "not verified yet" in out and "mock:=true" in out, out


@pytest.mark.parametrize("layer", list(LAYER_NODES))
def test_layer_starts_alone(ros, launch, test_config, layer):
    wait_graph_clear(ros)
    proc = launch(f"{layer}.launch.py", *mock_args(test_config))
    expect_nodes(ros, proc, LAYER_NODES[layer])
    assert not (ALL_NODES - LAYER_NODES[layer]) & set(ros.node.get_node_names()), "started another layer's nodes"
    check_layer(ros, layer)


def test_full_stack_starts(ros, launch, test_config):
    wait_graph_clear(ros)
    proc = launch("bringup.launch.py", *mock_args(test_config))
    expect_nodes(ros, proc, ALL_NODES, timeout=60.0)
    for layer in LAYER_NODES:
        check_layer(ros, layer)
    assert proc.poll() is None, "launch exited early"


def test_layer_can_be_left_out(ros, launch, test_config):
    wait_graph_clear(ros)
    proc = launch("bringup.launch.py", *mock_args(test_config), "manipulation:=false", "control:=false")
    started = set().union(*(LAYER_NODES[n] for n in ("drivers", "localization", "navigation", "perception")))
    expect_nodes(ros, proc, started)
    assert not (LAYER_NODES["manipulation"] | LAYER_NODES["control"]) & set(ros.node.get_node_names())


def test_unknown_scenario_is_rejected(launch):
    proc = launch("drivers.launch.py", "mock:=true", "scenario:=no_such_scenario")
    out = proc.communicate(timeout=60)[0]
    assert proc.returncode != 0 and "unknown scenario" in out and "nominal" in out, out


def test_control_link_false_omits_mock_control_link(ros, launch, test_config):
    wait_graph_clear(ros)
    proc = launch("control.launch.py", *mock_args(test_config), "control_link:=false")
    expected = {"coordinator", "metrics", "rosbridge_websocket"}
    expect_nodes(ros, proc, expected)
    assert "mock_control_link" not in set(ros.node.get_node_names())
    check_layer(ros, "control")

