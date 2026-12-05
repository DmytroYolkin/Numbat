"""search_planner node: mock run with TF teleporting to each lookout until coverage is complete (#27)."""
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import wait_for
from geometry_msgs.msg import TransformStamped
from maps import MAPS
from nav_msgs.msg import OccupancyGrid
from rclpy.parameter import Parameter
from tf2_ros import TransformBroadcaster

from numbat_interfaces.msg import DetectionArray
from numbat_interfaces.srv import NextLookout

from numbat_search_planner.node import LATCHED, SENSOR, SearchPlanner

CONFIG = Path(__file__).resolve().parents[4] / "config"


def map_msg(g):
    m = OccupancyGrid()
    m.header.frame_id = "map"
    m.info.resolution, m.info.width, m.info.height = g.resolution, g.data.shape[1], g.data.shape[0]
    m.data = g.data.astype(np.int8).ravel().tolist()
    return m


def test_mock_run_reaches_full_coverage(ros):
    node = ros.add(SearchPlanner(parameter_overrides=[Parameter("config_dir", value=str(CONFIG)),
                                                      Parameter("fallback_range_m", value=2.5),
                                                      Parameter("mark_period_s", value=0.0)]))
    ros.node.create_publisher(OccupancyGrid, "map", LATCHED).publish(map_msg(MAPS["one_wall"]))
    det = ros.node.create_publisher(DetectionArray, "detections", SENSOR)
    cov_msgs = []
    ros.node.create_subscription(OccupancyGrid, "search_planner/coverage", cov_msgs.append, LATCHED)
    tfb = TransformBroadcaster(ros.node)
    assert wait_for(lambda: node.cov is not None, 5)
    client = ros.node.create_client(NextLookout, "next_lookout")
    assert client.wait_for_service(timeout_sec=5)

    def teleport(x, y, yaw):
        stamp = ros.node.get_clock().now().to_msg()
        tf = TransformStamped()
        tf.header.frame_id, tf.child_frame_id, tf.header.stamp = "map", "base_footprint", stamp
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        tfb.sendTransform(tf)
        assert wait_for(lambda: node._pose(stamp) is not None, 2)
        before = node.marks
        a = DetectionArray()
        a.header.stamp, a.header.frame_id = stamp, "camera_color_optical_frame"
        det.publish(a)                                        # one processed (empty) frame from this pose
        assert wait_for(lambda: node.marks > before, 2)

    teleport(0.5, 0.5, 0.0)
    req = NextLookout.Request(object_classes=["eraser"], reset_coverage=True)
    ratios = []
    for _ in range(100):
        res = ros.result(client.call_async(req), 20)
        ratios.append(res.coverage_ratio)
        if not res.has_lookout:
            break
        q = res.pose.pose.orientation
        teleport(res.pose.pose.position.x, res.pose.pose.position.y, 2 * math.atan2(q.z, q.w))
        req = NextLookout.Request(object_classes=["eraser"], reset_coverage=False)
    assert not res.has_lookout and res.coverage_ratio == pytest.approx(1.0)
    assert ratios == sorted(ratios)                           # coverage only grows
    assert wait_for(lambda: cov_msgs and 60 not in cov_msgs[-1].data, 5)   # no unseen floor left in RViz grid


def test_tbd_range_without_fallback_fails():
    from numbat_config import ConfigError, load_config
    if load_config(CONFIG).models["perception"].get("detection_range_m", {}).get("eraser") != "TBD":
        pytest.skip("detection ranges measured")
    import rclpy
    with pytest.raises(ConfigError, match="detection_range_m"):
        SearchPlanner(parameter_overrides=[Parameter("config_dir", value=str(CONFIG))])
