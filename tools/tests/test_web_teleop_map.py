"""web_teleop map extras (#208): MarkerArray objects on the web map and a Nav2 goal from a map click.
Needs ROS 2 (dev container); skipped elsewhere."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PORT = 18897
URL = f"http://127.0.0.1:{PORT}"
ros = pytest.mark.skipif(shutil.which("ros2") is None or os.name == "nt", reason="needs ROS 2 (dev container)")

MARKERS = ("{markers: ["
           "{header: {frame_id: map}, ns: targets, id: 1, type: 3, action: 0, pose: {position: {x: 1.2, y: 0.8}},"
           " scale: {x: 0.06, y: 0.06, z: 0.03}, color: {r: 1.0, g: 0.45, b: 0.1, a: 1.0}},"
           "{header: {frame_id: map}, ns: target_labels, id: 1, type: 9, action: 0, pose: {position: {x: 1.2, y: 0.8}},"
           " text: '#1 screwdriver -> box 1', color: {r: 1.0, g: 1.0, b: 1.0, a: 1.0}},"
           "{header: {frame_id: odom}, ns: targets, id: 2, type: 1, action: 0}]}")


def _post(path: str) -> tuple[int, str]:
    try:
        r = urllib.request.urlopen(urllib.request.Request(URL + path, method="POST"), timeout=3)
        return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def _get(path: str) -> dict:
    return json.loads(urllib.request.urlopen(URL + path, timeout=3).read())


@ros
def test_markers_and_click_goal():
    tele = subprocess.Popen([sys.executable, str(REPO / "tools" / "capture43" / "web_teleop.py"), "--map",
                             "--auto-topic", "/cmd_vel_auto", "--markers", "targets/markers", "--port", str(PORT)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    echo = None
    try:
        time.sleep(3.0)
        subprocess.run(["ros2", "topic", "pub", "--once", "-w", "1", "--qos-durability", "transient_local",
                        "--qos-reliability", "reliable", "targets/markers", "visualization_msgs/msg/MarkerArray",
                        MARKERS], check=True, capture_output=True, timeout=30)
        marks = []
        for _ in range(20):
            marks = _get("/trail")["marks"]
            if marks:
                break
            time.sleep(0.5)
        assert len(marks) == 2                                   # the odom-frame marker is not drawn
        body = next(m for m in marks if m["ns"] == "targets")
        assert (body["x"], body["y"], body["kind"], body["r"]) == (1.2, 0.8, 3, 0.03)
        assert next(m for m in marks if m["kind"] == 9)["text"].startswith("#1 screwdriver")

        assert _post("/estop")[0] == 200
        assert _post("/goal?x=1.5&y=1.0")[0] == 423              # no goal while the E-STOP is latched
        assert _post("/reset")[0] == 200
        assert _post("/goal?x=abc&y=1")[0] == 400
        echo = subprocess.Popen(["ros2", "topic", "echo", "--once", "/goal_pose", "geometry_msgs/msg/PoseStamped"],
                                stdout=subprocess.PIPE, text=True, start_new_session=True)
        time.sleep(3.0)
        code, text = 0, ""
        for _ in range(5):                                       # the echo subscription may need a moment
            code, text = _post("/goal?x=1.5&y=1.0")
            try:
                out = echo.communicate(timeout=2)[0]
                break
            except subprocess.TimeoutExpired:
                continue
        else:
            raise AssertionError("no /goal_pose received")
        assert code == 200 and text == "goal sent"
        assert "frame_id: map" in out and "x: 1.5" in out and "y: 1.0" in out
    finally:
        if echo and echo.poll() is None:
            os.killpg(echo.pid, signal.SIGKILL)
        os.killpg(tele.pid, signal.SIGINT)
        tele.wait(timeout=10)
