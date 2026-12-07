"""Mock nodes in-process: nominal behaviour and every scenario switch (#6)."""
import time

import numpy as np
import pytest
from action_msgs.msg import GoalStatus
from conftest import wait_for
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from numbat_interfaces.action import Manipulate
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, Image, JointState
from std_msgs.msg import Bool, Header
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from numbat_mock.arm import MockArm
from numbat_mock.base import MockBase
from numbat_mock.camera_replay import CameraReplay
from numbat_mock.common import LATCHED, yaw_to_quat
from numbat_mock.control_link import MockControlLink
from numbat_mock import fake_tegrastats


def overrides(**kw):
    return [Parameter(k, value=v) for k, v in kw.items()]


def nav_goal(x, y, yaw=0.0):
    g = NavigateToPose.Goal()
    g.pose = PoseStamped()
    g.pose.header.frame_id = "map"
    g.pose.pose.position.x, g.pose.pose.position.y = x, y
    g.pose.pose.orientation = yaw_to_quat(yaw)
    return g


def send(ros, client, goal, timeout=10.0):
    assert client.wait_for_server(timeout_sec=5.0)
    handle = ros.result(client.send_goal_async(goal), timeout)
    assert handle.accepted
    return ros.result(handle.get_result_async(), timeout)


# ----------------------------------------------------------------------------- base + navigation


def test_base_publishes_odom_tf_battery(ros):
    ros.add(MockBase())
    odom, battery = [], []
    ros.node.create_subscription(Odometry, "odom", odom.append, 10)
    ros.node.create_subscription(BatteryState, "battery_state", battery.append, qos_profile_sensor_data)
    buf = Buffer()
    TransformListener(buf, ros.node)
    assert wait_for(lambda: len(odom) > 5 and battery, 5)
    assert wait_for(lambda: buf.can_transform("map", "base_link", Time()), 5)
    t = buf.lookup_transform("map", "base_link", Time())
    assert (round(t.transform.translation.x, 3), round(t.transform.translation.y, 3)) == (0.5, 0.5)
    assert buf.can_transform("base_link", "camera_link", Time())
    assert battery[-1].voltage == 12.0 and 0.79 < battery[-1].percentage <= 0.8


def test_navigate_succeeds_and_moves_robot(ros):
    base = ros.add(MockBase(parameter_overrides=overrides(nav_speed_mps=3.0)))
    client = ActionClient(ros.node, NavigateToPose, "navigate_to_pose")
    feedback = []
    assert client.wait_for_server(timeout_sec=5.0)
    handle = ros.result(client.send_goal_async(nav_goal(2.0, 1.5, 1.57), feedback_callback=feedback.append))
    res = ros.result(handle.get_result_async())
    assert res.status == GoalStatus.STATUS_SUCCEEDED
    x, y, yaw = base.pose_map()
    assert (round(x, 3), round(y, 3), round(yaw, 2)) == (2.0, 1.5, 1.57)
    assert feedback and feedback[-1].feedback.distance_remaining == pytest.approx(0.0, abs=1e-6)


def test_nav_abort_scenario(ros):
    base = ros.add(MockBase(parameter_overrides=overrides(nav_outcome="abort", nav_abort_after_s=0.3)))
    client = ActionClient(ros.node, NavigateToPose, "navigate_to_pose")
    t0 = time.monotonic()
    res = send(ros, client, nav_goal(3.5, 3.5))
    assert res.status == GoalStatus.STATUS_ABORTED
    assert res.result.error_code == 1 and "abort" in res.result.error_msg
    assert 0.25 < time.monotonic() - t0 < 2.0
    x, _, _ = base.pose_map()
    assert 0.5 < x < 3.5          # stopped part-way


def test_nav_outcome_switch_at_runtime(ros):
    base = ros.add(MockBase(parameter_overrides=overrides(nav_speed_mps=5.0)))
    client = ActionClient(ros.node, NavigateToPose, "navigate_to_pose")
    assert send(ros, client, nav_goal(1.0, 0.5)).status == GoalStatus.STATUS_SUCCEEDED
    base.set_parameters(overrides(nav_outcome="abort", nav_abort_after_s=0.1))
    assert send(ros, client, nav_goal(2.0, 0.5)).status == GoalStatus.STATUS_ABORTED
    base.set_parameters(overrides(nav_outcome="succeed"))
    assert send(ros, client, nav_goal(1.0, 1.0)).status == GoalStatus.STATUS_SUCCEEDED


# ----------------------------------------------------------------------------- arm


def pick(box=0, primitive=Manipulate.Goal.PRIMITIVE_PICK):
    return Manipulate.Goal(goal_id="g", primitive=primitive, instruction="pick up the eraser",
                           object_class="eraser", target_id=1, box=box, timeout_s=5.0)


FAST_ARM = dict(manipulate_duration_s=0.2, chunk_period_s=0.1)


def test_joint_states_rate_and_names(ros):
    ros.add(MockArm())
    msgs = []
    ros.node.create_subscription(JointState, "joint_states", msgs.append, 50)
    assert wait_for(lambda: msgs, 5)
    n0 = len(msgs)
    time.sleep(1.0)
    assert len(msgs) - n0 >= 10                       # ≥ 10 Hz (EC-04); default 20 Hz
    assert msgs[-1].name[-1] == "gripper" and len(msgs[-1].position) == 7


def test_pick_and_place_succeed(ros):
    ros.add(MockArm(parameter_overrides=overrides(**FAST_ARM)))
    client = ActionClient(ros.node, Manipulate, "manipulate")
    res = send(ros, client, pick())
    assert res.status == GoalStatus.STATUS_SUCCEEDED and res.result.outcome == "success"
    assert res.result.chunks_executed == 2
    res = send(ros, client, pick(box=2, primitive=Manipulate.Goal.PRIMITIVE_PLACE))
    assert res.result.outcome == "success" and "box 2" in res.result.reason


def test_failed_pick_scenario(ros):
    arm = ros.add(MockArm(parameter_overrides=overrides(fail_picks=1, **FAST_ARM)))
    client = ActionClient(ros.node, Manipulate, "manipulate")
    first = send(ros, client, pick())
    assert first.status == GoalStatus.STATUS_ABORTED and first.result.outcome == "failure"
    assert "not lifted" in first.result.reason
    assert send(ros, client, pick()).result.outcome == "success"
    arm.set_parameters(overrides(fail_picks=3))        # runtime switch: picks 3 fails, 4 succeeds
    assert send(ros, client, pick()).result.outcome == "failure"
    assert send(ros, client, pick()).result.outcome == "success"


def test_uncertain_pick_scenario(ros):
    ros.add(MockArm(parameter_overrides=overrides(pick_outcome="uncertain", **FAST_ARM)))
    res = send(ros, ActionClient(ros.node, Manipulate, "manipulate"), pick())
    assert res.result.outcome == "uncertain"


def test_interlock_scenario(ros):
    arm = ros.add(MockArm(parameter_overrides=overrides(require_base_stopped=True, **FAST_ARM)))
    pub = ros.node.create_publisher(Bool, "interlock/base_stopped", LATCHED)
    client = ActionClient(ros.node, Manipulate, "manipulate")
    pub.publish(Bool(data=False))
    assert wait_for(lambda: arm.base_stopped is False, 3)
    res = send(ros, client, pick())
    assert res.result.outcome == "failure" and "SAF-04" in res.result.reason
    pub.publish(Bool(data=True))
    assert wait_for(lambda: arm.base_stopped is True, 3)
    assert send(ros, client, pick()).result.outcome == "success"


def test_carry_pose_service(ros):
    arm = ros.add(MockArm())
    cli = ros.node.create_client(Trigger, "arm/carry_pose")
    assert cli.wait_for_service(timeout_sec=5)
    assert ros.result(cli.call_async(Trigger.Request())).success
    assert arm.positions == pytest.approx(list(arm.get_parameter("carry_pose_rad").value))


# ----------------------------------------------------------------------------- cameras


def collect_images(ros, topic):
    got = []
    ros.node.create_subscription(Image, topic, lambda m: got.append((m, ros.node.get_clock().now())),
                                 qos_profile_sensor_data)
    return got


def age_ms(msg, received):
    return (received - Time.from_msg(msg.header.stamp)).nanoseconds / 1e6


def test_synthetic_camera(ros):
    ros.add(CameraReplay(parameter_overrides=overrides(rate_hz=20.0)))
    color, depth = collect_images(ros, "camera/color/image_raw"), collect_images(ros, "camera/depth/image_raw")
    assert wait_for(lambda: len(color) > 3 and len(depth) > 3, 5)
    m = color[-1][0]
    assert (m.width, m.height, m.encoding) == (640, 400, "rgb8") and len(m.data) == 640 * 400 * 3
    assert depth[-1][0].encoding == "16UC1" and len(depth[-1][0].data) == 640 * 400 * 2
    assert age_ms(*color[-1]) < 200


def publish_ages(cam):
    """Age (ms) of every colour stamp at the moment the camera publishes it.

    Measured inside the publisher, so DDS delivery and test-executor delay under CPU load (#156)
    do not add to it; ages measured at the subscriber are only bounded from below.
    """
    ages, publish = [], cam.color_pub.publish

    def wrapped(msg):
        ages.append((cam.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds / 1e6)
        publish(msg)

    cam.color_pub.publish = wrapped
    return ages


def test_delayed_images_scenario(ros):
    cam = ros.add(CameraReplay(parameter_overrides=overrides(rate_hz=20.0, delay_ms=600.0)))
    pub_ages = publish_ages(cam)
    color = collect_images(ros, "camera/color/image_raw")
    assert wait_for(lambda: len(color) > 5 and len(pub_ages) > 5, 10)
    # Stamp = publish time − 600 ms: every image is ≥ 600 ms old when published, and so when received
    # (> 500 ms reject limit, VLA-04); delivery delay only adds to the received age.
    before = list(pub_ages)
    assert min(before) >= 600 and min(before) < 650, before    # delay applied once, not twice
    received = sorted(age_ms(m, r) for m, r in color)
    # Median, not min: a wall-clock step back during delivery (Docker Desktop VM under load) shortens one age.
    assert received[len(received) // 2] >= 600, received
    cam.set_parameters(overrides(delay_ms=0.0))         # runtime switch back
    k = len(pub_ages) + 1                               # skip a tick that was stamped during the switch
    assert wait_for(lambda: len(pub_ages) > k + 3, 10)
    after = pub_ages[k:]
    assert max(after) < 600 and min(after) < 50, after


def test_folder_replay_keeps_original_stamps(ros, tmp_path):
    from PIL import Image as PILImage

    (tmp_path / "color").mkdir()
    (tmp_path / "depth").mkdir()
    stamps = [1_700_000_000_000_000_000 + i * 100_000_000 for i in range(3)]
    for i, s in enumerate(stamps):
        PILImage.fromarray(np.full((48, 64, 3), 40 * i, np.uint8)).save(tmp_path / "color" / f"{s}.png")
        PILImage.fromarray(np.full((48, 64), 1000 + i, np.uint16)).save(tmp_path / "depth" / f"{s}.png")
    ros.add(CameraReplay(parameter_overrides=overrides(source="folder", path=str(tmp_path), restamp=False,
                                                       rate_hz=20.0, loop=False)))
    color, depth = collect_images(ros, "camera/color/image_raw"), collect_images(ros, "camera/depth/image_raw")
    assert wait_for(lambda: len(color) == 3 and len(depth) == 3, 5)
    assert [Time.from_msg(m.header.stamp).nanoseconds for m, _ in color] == stamps
    d = depth[0][0]
    assert d.encoding == "16UC1" and np.frombuffer(bytes(d.data), np.uint16)[0] == 1000


def test_bag_replay_keeps_original_stamps(ros, tmp_path):
    import rosbag2_py
    from rclpy.serialization import serialize_message

    from numbat_mock.camera_replay import make_image

    uri = str(tmp_path / "bag")
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=uri, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
    writer.create_topic(rosbag2_py.TopicMetadata(id=0, name="/camera/color/image_raw", type="sensor_msgs/msg/Image",
                                                 serialization_format="cdr"))
    stamps = [1_700_000_000_000_000_000 + i * 50_000_000 for i in range(4)]
    for s in stamps:
        img = make_image(np.zeros((8, 8, 3), np.uint8), "rgb8", "camera_color_optical_frame")
        img.header.stamp = Time(nanoseconds=s).to_msg()
        writer.write("/camera/color/image_raw", serialize_message(img), s)
    del writer
    ros.add(CameraReplay(parameter_overrides=overrides(source="bag", path=uri, restamp=False, loop=False)))
    color = collect_images(ros, "camera/color/image_raw")
    assert wait_for(lambda: len(color) == 4, 5)
    assert [Time.from_msg(m.header.stamp).nanoseconds for m, _ in color] == stamps
    # Recorded timing: 3 × 50 ms = 150 ms from first to last (an instant dump would be ≈ 0 ms).
    # Per-gap receive times jitter with the test executor, so the total span is checked;
    # the upper bound is generous to avoid flaking on loaded 2-vCPU CI runners (#107).
    span_ms = (color[-1][1] - color[0][1]).nanoseconds / 1e6
    assert 100 < span_ms < 2000, span_ms


# ----------------------------------------------------------------------------- control link, tegrastats


def test_disconnect_scenario(ros):
    ros.add(MockControlLink(parameter_overrides=overrides(rate_hz=10.0, disconnect_after_s=0.5,
                                                          reconnect_after_s=1.5)))
    beats = []
    ros.node.create_subscription(Header, "control_heartbeat", lambda m: beats.append(time.monotonic()),
                                 qos_profile_sensor_data)
    assert wait_for(lambda: beats and beats[-1] - beats[0] > 1.9, 5)   # a few beats after reconnect
    gaps = [b - a for a, b in zip(beats, beats[1:])]
    assert max(gaps) > 0.8                              # silence while disconnected
    assert gaps[-1] < 0.3                               # back after reconnect


def test_control_link_runtime_switch(ros):
    link = ros.add(MockControlLink(parameter_overrides=overrides(rate_hz=10.0)))
    assert wait_for(lambda: link.sent > 2, 3)
    link.set_parameters(overrides(connected=False))
    n = link.sent
    time.sleep(0.5)
    assert link.sent == n
    link.set_parameters(overrides(connected=True))
    assert wait_for(lambda: link.sent > n, 3)


def test_fake_tegrastats_lines(capsys, tmp_path):
    import re

    assert fake_tegrastats.main(["--interval", "1", "--profile", "load", "--count", "3"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3
    m = re.search(r"RAM (\d+)/7620MB .* GR3D_FREQ (\d+)%.* VDD_IN (\d+)mW/\d+mW", lines[0])
    assert m and 8500 < int(m.group(3)) < 10500 and int(m.group(2)) > 70
    log = tmp_path / "t.log"
    log.write_text("noise\n" + lines[0] + "\n")
    assert fake_tegrastats.main(["--replay", str(log), "--interval", "1", "--count", "2"]) == 0
    assert capsys.readouterr().out.splitlines() == [lines[0], lines[0]]
