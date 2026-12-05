"""#49 end to end on ROS: control server → real rosbridge_server → /task_command → coordinator stand-in →
/task_status ack → back to the HTTP client. Runs where ROS 2 + numbat_interfaces are sourced (dev container,
CI pytest step); skipped elsewhere."""
from __future__ import annotations

import json
import os
import random
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("numbat_interfaces.msg")
if shutil.which("ros2") is None:
    pytest.skip("ros2 CLI not available", allow_module_level=True)

from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402

from numbat_interfaces.msg import TaskCommand, TaskStatus  # noqa: E402
from numbat_laptop.control_server import ControlServer, create_http_server  # noqa: E402
from numbat_laptop.parser import CommandParser  # noqa: E402
from numbat_laptop.rosbridge import RosbridgeClient  # noqa: E402

from test_control_server import wav  # noqa: E402

CONFIG = Path(__file__).resolve().parents[2] / "config"
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def ros_side():
    os.environ["ROS_DOMAIN_ID"] = str(random.randint(110, 180))
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    port = free_port()
    bridge = subprocess.Popen(["ros2", "run", "rosbridge_server", "rosbridge_websocket", "--ros-args",
                               "-p", f"port:={port}", "-p", "address:=127.0.0.1"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    rclpy.init()
    node = rclpy.create_node("coordinator_stand_in")
    pub = node.create_publisher(TaskStatus, "task_status", LATCHED)
    received: list[TaskCommand] = []
    current = {"msg": TaskStatus(state="idle", objects_per_box=[0, 0, 0, 0])}

    def on_command(cmd: TaskCommand):                     # acknowledges like the coordinator (#67)
        received.append(cmd)
        task = cmd.task_id or "task-e2e"
        state = {"pause": "paused", "stop": "stopping"}.get(cmd.action, "running")
        current["msg"] = TaskStatus(task_id=task, state=state, paused=state == "paused", phase=2,
                                    objects_per_box=[0, 0, 0, 0], last_command_id=cmd.command_id,
                                    last_command_reply="accepted", last_command_message=f"{cmd.action} accepted")
        pub.publish(current["msg"])

    node.create_subscription(TaskCommand, "task_command", on_command, 10)
    # on change + >= 1 Hz, like the coordinator: rosbridge may subscribe before it has discovered this
    # publisher (then volatile) and would miss a single latched message
    node.create_timer(1.0, lambda: pub.publish(current["msg"]))
    pub.publish(current["msg"])
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    stop = threading.Event()
    threading.Thread(target=lambda: [ex.spin_once(timeout_sec=0.05) for _ in iter(stop.is_set, True)], daemon=True).start()
    yield f"ws://127.0.0.1:{port}", received
    stop.set()
    time.sleep(0.1)
    node.destroy_node()
    rclpy.try_shutdown()
    os.killpg(bridge.pid, 15)
    bridge.wait(10)


def post(url, path, body, headers=None):
    req = urllib.request.Request(url + path, data=body, method="POST", headers={"X-Access-Code": "c", **(headers or {})})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def test_clip_in_command_on_ros_ack_back(ros_side):
    ws_url, received = ros_side
    client = RosbridgeClient(ws_url, reconnect_s=0.5)
    texts = iter(["sort everything", "pause"])
    srv = ControlServer(client, CommandParser(CONFIG), lambda _a: next(texts), access_code="c", ack_timeout_s=5.0,
                        log=lambda _m: None)
    client.start()
    assert client.wait_connected(30.0), "rosbridge did not come up"
    deadline = time.time() + 20                           # wait for the latched idle status through rosbridge
    while time.time() < deadline and srv.status.get("state") != "idle":
        time.sleep(0.1)
    assert srv.status.get("state") == "idle"
    httpd = create_http_server(srv, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        body = post(url, "/api/clip", wav(1.0), {"X-Speech-End-Ms": f"{time.time() * 1000:.0f}"})
        assert body["ok"] and body["reply"] == "accepted", body
        assert received and received[-1].action == "sort" and received[-1].command_id == body["command"]["command_id"]
        t = body["timing_ms"]
        assert t["published"] <= t["acked"]
        body = post(url, "/api/clip", wav(1.0))           # "pause": uses the current task from /task_status
        assert body["ok"] and received[-1].action == "pause" and received[-1].task_id == "task-e2e"
        assert srv.public_status()["status"]["paused"] is True
        print(f"e2e timings (ms from end of speech): {t}")
    finally:
        httpd.shutdown()
        httpd.server_close()
        client.close()
