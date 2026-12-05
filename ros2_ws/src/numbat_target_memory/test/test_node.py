"""target_memory node replay with mock detections, depth and TF (#28)."""
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import wait_for
from geometry_msgs.msg import TransformStamped
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster

from numbat_interfaces.msg import Detection, DetectionArray, Target, TargetArray
from numbat_interfaces.srv import UpdateTarget

from numbat_target_memory.node import LATCHED, SENSOR, TargetMemoryNode, quat_rotate

CONFIG = Path(__file__).resolve().parents[4] / "config"
W, H, F = 640, 400, 500.0
FRAME = "camera_color_optical_frame"


def camera_tf(node):
    """Camera at map (1, 1, 0.2) looking along +x (optical z = map x, optical x = −map y, optical y = −map z)."""
    tf = TransformStamped()
    tf.header.frame_id, tf.child_frame_id = "map", FRAME
    tf.header.stamp = node.get_clock().now().to_msg()
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = 1.0, 1.0, 0.2
    tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = -0.5, 0.5, -0.5, 0.5
    StaticTransformBroadcaster(node).sendTransform(tf)


def depth_msg(stamp, metres):
    m = Image(height=H, width=W, encoding="16UC1", step=W * 2)
    m.header.stamp, m.header.frame_id = stamp, FRAME
    m.data = np.full((H, W), int(metres * 1000), np.uint16).tobytes()
    return m


def detection_msg(stamp, cls="eraser", u=320, v=200, size=20):
    d = Detection(object_class=cls, score=0.9, x_min=float(u - size // 2), y_min=float(v - size // 2),
                  x_max=float(u + size // 2), y_max=float(v + size // 2))
    d.mask = Image(height=size, width=size, encoding="mono8", step=size, data=bytes([255]) * size * size)
    a = DetectionArray(image_width=W, image_height=H, model="mock", detections=[d])
    a.header.stamp, a.header.frame_id = stamp, FRAME
    return a


@pytest.fixture
def setup(ros):
    node = ros.add(TargetMemoryNode(parameter_overrides=[Parameter("config_dir", value=str(CONFIG))]))
    camera_tf(ros.node)
    pubs = {"depth": ros.node.create_publisher(Image, "camera/depth/image_raw", SENSOR),
            "info": ros.node.create_publisher(CameraInfo, "camera/color/camera_info", SENSOR),
            "det": ros.node.create_publisher(DetectionArray, "detections", SENSOR)}
    got = []
    ros.node.create_subscription(TargetArray, "targets", got.append, LATCHED)
    info = CameraInfo(width=W, height=H)
    info.header.frame_id = FRAME
    info.k = [F, 0.0, W / 2, 0.0, F, H / 2, 0.0, 0.0, 1.0]
    assert wait_for(lambda: pubs["det"].get_subscription_count() > 0 and got, 5)
    for _ in range(3):
        pubs["info"].publish(info)
    assert wait_for(lambda: node._info is not None, 5)
    return node, pubs, got


def replay(ros, node, pubs, metres, frames=3, **det):
    for _ in range(frames):
        stamp = ros.node.get_clock().now().to_msg()
        pubs["depth"].publish(depth_msg(stamp, metres))
        assert wait_for(lambda: any(e[1].header.stamp == stamp for e in node._depth), 2)
        pubs["det"].publish(detection_msg(stamp, **det))


def test_quat_rotate_optical_to_map():
    assert quat_rotate((-0.5, 0.5, -0.5, 0.5), (0.0, 0.0, 1.0)) == pytest.approx((1.0, 0.0, 0.0))
    assert quat_rotate((-0.5, 0.5, -0.5, 0.5), (1.0, 0.0, 0.0)) == pytest.approx((0.0, -1.0, 0.0))


def test_replay_confirms_target_at_map_position(ros, setup):
    node, pubs, got = setup
    replay(ros, node, pubs, 1.0, frames=3)
    assert wait_for(lambda: got and got[-1].targets and got[-1].targets[0].state == Target.STATE_CONFIRMED, 5), \
        node.stats
    t = got[-1].targets[0]
    assert t.object_class == "eraser" and t.observations == 3
    assert (t.pose.pose.position.x, t.pose.pose.position.y) == pytest.approx((2.0, 1.0), abs=0.01)
    assert t.pose.header.frame_id == "map"
    assert t.size_mm == pytest.approx(40.0, abs=3.0)   # 20 px at 1 m with f = 500 px


def test_blind_zone_and_services(ros, setup):
    node, pubs, got = setup
    replay(ros, node, pubs, 1.0, frames=3)
    assert wait_for(lambda: got and got[-1].targets and got[-1].targets[0].state == Target.STATE_CONFIRMED, 5)
    tid = got[-1].targets[0].id
    replay(ros, node, pubs, 0.2, frames=3)               # inside the 0.3 m depth blind zone
    assert wait_for(lambda: node.stats["no_depth"] >= 3, 5)
    assert len(got[-1].targets) == 1 and got[-1].targets[0].observations == 3
    upd = ros.node.create_client(UpdateTarget, "target_memory/update")
    assert upd.wait_for_service(timeout_sec=5)
    res = ros.result(upd.call_async(UpdateTarget.Request(target_id=tid, state=Target.STATE_ATTEMPTED,
                                                         increment_attempts=True)))
    assert res.success
    assert wait_for(lambda: got[-1].targets[0].attempts == 1 and got[-1].targets[0].state == "attempted", 5)
    reset = ros.node.create_client(Trigger, "target_memory/reset")
    assert reset.wait_for_service(timeout_sec=5)
    assert ros.result(reset.call_async(Trigger.Request())).success
    assert wait_for(lambda: not got[-1].targets, 5)


def test_unknown_class_ignored(ros, setup):
    node, pubs, got = setup
    replay(ros, node, pubs, 1.0, frames=1, cls="banana")
    assert wait_for(lambda: node.stats["unknown_class"] == 1, 5)
    assert not got[-1].targets
