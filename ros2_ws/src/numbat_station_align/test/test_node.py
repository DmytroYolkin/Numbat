"""ROS 2 integration tests for numbat_station_align.node (#30, NAV-12)."""
from __future__ import annotations

import math
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from apriltag_msgs.msg import AprilTagDetection, AprilTagDetectionArray, Point
from conftest import wait_for
from geometry_msgs.msg import Twist
from numbat_interfaces.action import AlignStation
from rclpy.action import ActionClient
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo
from test_core import CAMERA_K, make_configured_dir, project_tag_corners

from numbat_station_align import node as station_node
from numbat_station_align.core import wrap_pi
from numbat_station_align.node import StationAlignNode


SENSOR_QOS = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
CMD_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)


def _camera_info_msg(stamp) -> CameraInfo:
    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = "camera_color_optical_frame"
    msg.width = 640
    msg.height = 480
    msg.k = [float(v) for v in CAMERA_K.reshape(-1)]
    return msg


def _det_msg(stamp, tag_id: int, corners_uv: list[tuple[float, float]]) -> AprilTagDetectionArray:
    arr = AprilTagDetectionArray()
    arr.header.stamp = stamp
    arr.header.frame_id = "camera_color_optical_frame"
    det = AprilTagDetection()
    det.family = "tag36h11"
    det.id = tag_id
    det.corners = [Point(x=float(u), y=float(v)) for u, v in corners_uv]
    arr.detections.append(det)
    return arr


def test_idle_silence_and_closed_loop_docking(ros, tmp_path):
    cfg_dir = make_configured_dir(tmp_path)
    node = ros.add(StationAlignNode(config_dir=str(cfg_dir)))

    cmd_msgs: list[tuple[float, float]] = []
    ros.node.create_subscription(
        Twist,
        "/cmd_vel_smoothed",
        lambda m: cmd_msgs.append((float(m.linear.x), float(m.angular.z))),
        CMD_QOS,
    )
    pub_info = ros.node.create_publisher(CameraInfo, "/camera/color/camera_info", SENSOR_QOS)
    pub_det = ros.node.create_publisher(AprilTagDetectionArray, "/tag_detections", SENSOR_QOS)

    client = ActionClient(ros.node, AlignStation, "align_station")
    assert client.wait_for_server(timeout_sec=5.0)

    # 1. Idle silence check before any goal (even while tag detections are streaming!)
    pose = [-0.72, 0.10, math.radians(-10.0)]
    for _ in range(12):
        stamp = ros.node.get_clock().now().to_msg()
        pub_info.publish(_camera_info_msg(stamp))
        pub_det.publish(_det_msg(stamp, 1, project_tag_corners(pose[0], pose[1], pose[2])))
        time.sleep(0.05)
    assert len(cmd_msgs) == 0, f"Published /cmd_vel_smoothed while inactive: {cmd_msgs}"

    # 2. Advance the simulated plant one controller tick per received command.
    def _on_cmd_sim(msg: Twist) -> None:
        dt = 0.05
        pose[0] += msg.linear.x * math.cos(pose[2]) * dt
        pose[1] += msg.linear.x * math.sin(pose[2]) * dt
        pose[2] = wrap_pi(pose[2] + msg.angular.z * dt)

    sim_sub = ros.node.create_subscription(Twist, "/cmd_vel_smoothed", _on_cmd_sim, CMD_QOS)

    goal = AlignStation.Goal()
    goal.station = "box_1"
    goal.timeout_s = 45.0  # Allow CI to deliver the simulated ticks under load.
    send_fut = client.send_goal_async(goal)
    gh = ros.result(send_fut, timeout=5.0)
    assert gh.accepted
    res_fut = gh.get_result_async()

    while not res_fut.done():
        stamp = ros.node.get_clock().now().to_msg()
        pub_info.publish(_camera_info_msg(stamp))
        pub_det.publish(_det_msg(stamp, 1, project_tag_corners(pose[0], pose[1], pose[2])))
        time.sleep(0.04)

    res = res_fut.result().result
    ros.node.destroy_subscription(sim_sub)

    assert res.success is True, res.reason
    assert res.position_error_m <= 0.02
    assert res.yaw_error_deg <= 3.0
    assert len(cmd_msgs) > 5
    assert all(abs(vx) <= 0.3 + 1e-6 for vx, _ in cmd_msgs)
    assert cmd_msgs[-1] == (0.0, 0.0)

    # 3. Post-goal silence check: zero new messages after completion
    count_at_done = len(cmd_msgs)
    time.sleep(0.8)
    assert len(cmd_msgs) == count_at_done, "Published /cmd_vel_smoothed after goal finished"


def test_control_loop_schedules_commands_at_20_hz(ros, tmp_path, monkeypatch):
    node = ros.add(StationAlignNode(config_dir=str(make_configured_dir(tmp_path))))
    elapsed = 0.0
    published = []

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    # Two approach updates, three settled updates, and the immediate stop.
    aligned = (0.0, 0.0, 0.0)
    errors = iter(((0.30, 0.0, 0.0), (0.20, 0.0, 0.0), aligned, aligned, aligned))
    monkeypatch.setattr(station_node, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=advance))
    monkeypatch.setattr(node, "_lookup_tag_error", lambda _: next(errors))
    monkeypatch.setattr(node._cmd_pub, "publish", lambda msg: published.append((elapsed, msg)))
    goal = Mock(request=AlignStation.Goal(station="box_1", timeout_s=2.0), is_cancel_requested=False)

    result = node._execute_goal(goal)

    assert result.success, result.reason
    goal.succeed.assert_called_once()
    assert [stamp for stamp, _ in published] == pytest.approx([0.0, 0.05, 0.10, 0.15, 0.20, 0.20])
    assert all(abs(msg.linear.x) > 0.0 for _, msg in published[:2])
    assert published[-1][1] == Twist()


def test_timeout_and_cancel(ros, tmp_path):
    cfg_dir = make_configured_dir(tmp_path)
    ros.add(StationAlignNode(config_dir=str(cfg_dir)))
    client = ActionClient(ros.node, AlignStation, "align_station")
    assert client.wait_for_server(timeout_sec=5.0)

    # Timeout with no tag detections
    goal = AlignStation.Goal()
    goal.station = "box_1"
    goal.timeout_s = 0.4
    gh = ros.result(client.send_goal_async(goal))
    assert gh.accepted
    res = ros.result(gh.get_result_async()).result
    assert res.success is False
    assert "timeout" in res.reason

    # Cancel active goal
    goal2 = AlignStation.Goal()
    goal2.station = "box_1"
    goal2.timeout_s = 5.0
    gh2 = ros.result(client.send_goal_async(goal2))
    assert gh2.accepted
    time.sleep(0.15)
    cancel_resp = ros.result(gh2.cancel_goal_async())
    assert len(cancel_resp.goals_canceling) == 1
    res2 = ros.result(gh2.get_result_async()).result
    assert res2.success is False
    assert res2.reason == "canceled"
    assert wait_for(lambda: True, timeout=0.1)
