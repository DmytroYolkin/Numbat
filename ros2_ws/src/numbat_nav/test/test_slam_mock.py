"""End-to-end home test of the Friday mapping chain (#203): slam.launch.py mock:=true → drive with
/cmd_vel → save_map → arena_from_map finds the 3 × 3 m floor of the mock world (± tolerance)."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

import pytest
import yaml
from conftest import wait_for
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from numbat_nav.arena_map import check_size, fit_arena, load_map

REPO = Path(__file__).resolve().parents[4]

LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)

# (v m/s, w rad/s, seconds): two turns on the spot, then a short loop through the arena and back
DRIVE = [(0.0, 0.6, 11.0), (0.2, 0.0, 3.0), (0.0, 0.6, 5.0), (0.2, 0.0, 3.0), (0.0, 0.6, 5.0),
         (0.2, 0.0, 3.0), (0.0, 0.6, 5.0), (0.2, 0.0, 3.0), (0.0, 0.6, 11.0)]


@pytest.fixture
def slam_mock():
    p = subprocess.Popen(["ros2", "launch", "numbat_nav", "slam.launch.py", "mock:=true"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                         env=os.environ.copy())
    yield p
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGINT)
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=5)


def test_slam_maps_the_mock_arena(ros, slam_mock, tmp_path):
    maps: list[OccupancyGrid] = []
    ros.node.create_subscription(OccupancyGrid, "/map", maps.append, LATCHED)
    pub = ros.node.create_publisher(Twist, "/cmd_vel", RELIABLE)

    if not wait_for(lambda: maps, timeout=40.0, step=0.2):
        os.killpg(slam_mock.pid, signal.SIGINT)
        pytest.fail("no /map from slam_toolbox\n" + slam_mock.communicate(timeout=15)[0][-4000:])

    for v, w, secs in DRIVE:
        t_end = time.monotonic() + secs
        while time.monotonic() < t_end:
            msg = Twist()
            msg.linear.x, msg.angular.z = v, w
            pub.publish(msg)
            time.sleep(0.05)
    pub.publish(Twist())
    time.sleep(3.0)                       # map_update_interval 2 s

    stem = tmp_path / "mock_arena"
    rc = subprocess.call(["ros2", "run", "numbat_nav", "save_map", stem.name, "--out-dir", str(tmp_path)],
                         timeout=60)
    assert rc == 0 and stem.with_suffix(".yaml").exists()

    fit = fit_arena(load_map(stem.with_suffix(".yaml")))   # seed = SLAM start (0, 0)
    print("fitted sides", fit.sides_m, "free area", fit.free_area_m2)
    # mock world: 3.000 × 3.025 m (uneven walls); DEC-021 tolerance 5 cm per wall, + 1 cell for SLAM
    assert check_size(fit, {"x": 3.0, "y": 3.0}, 0.05 + 0.025) == [], fit.sides_m

    # mark_station reads map → base_footprint from slam_toolbox's TF and writes it into a copy of arena.yaml
    arena = tmp_path / "arena.yaml"
    arena.write_text((REPO / "config" / "arena.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    rc = subprocess.call(["ros2", "run", "numbat_nav", "mark_station", "box_1", "--arena", str(arena)], timeout=60)
    assert rc == 0
    st = {s["name"]: s for s in yaml.safe_load(arena.read_text(encoding="utf-8"))["stations"]}
    pose = st["box_1"]["pose"]
    assert all(isinstance(pose[k], float) for k in ("x_m", "y_m", "yaw_deg"))
    lo, hi = fit.corners.min(axis=0), fit.corners.max(axis=0)
    assert lo[0] < pose["x_m"] < hi[0] and lo[1] < pose["y_m"] < hi[1]   # on the mapped floor
