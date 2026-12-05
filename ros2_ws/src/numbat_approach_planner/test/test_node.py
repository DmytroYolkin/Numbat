"""approach_planner node: service round trip on a synthetic map + targets (#29)."""
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import wait_for
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.parameter import Parameter
from tf2_ros import StaticTransformBroadcaster

from numbat_interfaces.msg import Target, TargetArray
from numbat_interfaces.srv import ApproachPose

from numbat_approach_planner import core
from numbat_approach_planner.node import LATCHED, ApproachPlanner, load_geometry

CONFIG = Path(__file__).resolve().parents[4] / "config"
ZONE = [0.25, -0.08, 0.40, -0.08, 0.40, 0.08, 0.25, 0.08]   # fixture, not measured


def grid_msg():
    n = 80
    data = np.zeros((n, n), dtype=np.int8)
    data[0, :] = data[-1, :] = data[:, 0] = data[:, -1] = 100
    m = OccupancyGrid()
    m.header.frame_id = "map"
    m.info.resolution, m.info.width, m.info.height = 0.05, n, n
    m.data = data.ravel().tolist()
    return m


def targets_msg():
    msg = TargetArray()
    msg.header.frame_id = "map"
    for tid, (x, y), state in [(1, (2.0, 2.0), Target.STATE_CONFIRMED), (2, (0.3, 3.7), Target.STATE_CONFIRMED)]:
        t = Target(id=tid, object_class="eraser", state=state)
        t.pose.header.frame_id = "map"
        t.pose.pose.position.x, t.pose.pose.position.y = x, y
        msg.targets.append(t)
    return msg


def robot_tf(node, x, y):
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = "map", "base_footprint"
    tf.header.stamp = node.get_clock().now().to_msg()
    tf.transform.translation.x, tf.transform.translation.y = x, y
    tf.transform.rotation.w = 1.0
    StaticTransformBroadcaster(node).sendTransform(tf)


@pytest.fixture
def planner(ros):
    node = ros.add(ApproachPlanner(parameter_overrides=[Parameter("pick_zone_override", value=ZONE),
                                                        Parameter("config_dir", value=str(CONFIG))]))
    ros.node.create_publisher(OccupancyGrid, "map", LATCHED).publish(grid_msg())
    ros.node.create_publisher(TargetArray, "targets", LATCHED).publish(targets_msg())
    robot_tf(ros.node, 1.0, 1.0)
    assert wait_for(lambda: node._grid is not None and len(node._targets) == 2, 5)
    return node


def call(ros, target_id, attempt):
    client = ros.node.create_client(ApproachPose, "approach_pose")
    assert client.wait_for_service(timeout_sec=5)
    return ros.result(client.call_async(ApproachPose.Request(target_id=target_id, attempt=attempt)))


def yaw(q):
    return 2 * math.atan2(q.z, q.w)


def test_service_returns_pose_with_target_in_pick_zone(ros, planner):
    res = call(ros, 1, 0)
    assert res.success, res.reason
    assert res.pose.header.frame_id == "map"
    bx, by = core.to_base(2.0, 2.0, res.pose.pose.position.x, res.pose.pose.position.y, yaw(res.pose.pose.orientation))
    assert core.point_in_polygon(bx, by, [(ZONE[i], ZONE[i + 1]) for i in range(0, 8, 2)])


def test_repark_differs_and_is_limited(ros, planner):
    yaws = []
    for attempt in range(3):
        res = call(ros, 1, attempt)
        assert res.success, res.reason
        y = yaw(res.pose.pose.orientation)
        assert all(core.angle_diff(y, p) >= math.radians(90) - 1e-3 for p in yaws)
        yaws.append(y)
    res = call(ros, 1, 3)   # robot.yaml navigation.max_repark_attempts = 2
    assert not res.success and "exceeds" in res.reason


def test_unknown_target(ros, planner):
    res = call(ros, 99, 0)
    assert not res.success and "unknown target" in res.reason


def test_tbd_pick_zone_fails_clearly():
    """Without an override the node needs arm.pick_zone_polygon_m, still TBD until #21."""
    from numbat_config import ConfigError, load_config
    if not isinstance(load_config(CONFIG).robot["arm"]["pick_zone_polygon_m"], str):
        pytest.skip("pick zone measured: TBD path no longer applies")
    with pytest.raises(ConfigError, match="pick_zone_polygon_m"):
        load_geometry(str(CONFIG), [0.0], 0.0)
