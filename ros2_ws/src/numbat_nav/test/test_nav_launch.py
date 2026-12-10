"""CI launch tests for numbat_nav across all 3 controllers (rpp, dwb, mppi) (#25)."""
from __future__ import annotations

import math
import os
import signal
import subprocess
import threading

import pytest
import rclpy
from conftest import wait_for
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from numbat_nav.params import EXPECTED_PLUGINS, VALID_CONTROLLERS

LIFECYCLE_NODES = (
    "map_server",
    "amcl",
    "controller_server",
    "planner_server",
    "behavior_server",
    "bt_navigator",
    "velocity_smoother",
    "collision_monitor",
)


class _MockSensors(Node):
    """Minimal sensor + TF publisher for Nav2 lifecycle activation without mock_base conflicts."""

    def __init__(self) -> None:
        super().__init__("mock_nav_sensors")
        reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.odom_pub = self.create_publisher(Odometry, "/odometry/filtered", reliable)
        self.init_pose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", reliable)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
        self.pc_pub = self.create_publisher(PointCloud2, "/camera/depth/points", qos_profile_sensor_data)
        self.tf_pub = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_static()
        self.create_timer(1.0 / 30.0, self._tick_odom)
        self.create_timer(0.1, self._tick_sensors)
        self.create_timer(0.5, self._tick_initial_pose)

    def _tf(self, parent: str, child: str, x: float, y: float, z: float, stamp) -> TransformStamped:
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = parent
        t.child_frame_id = child
        t.transform.translation.x = x
        t.transform.translation.y = y
        t.transform.translation.z = z
        t.transform.rotation.w = 1.0
        return t

    def _publish_static(self) -> None:
        now = self.get_clock().now().to_msg()
        self.static_tf.sendTransform([
            self._tf("base_footprint", "base_link", 0.0, 0.0, 0.1, now),
            self._tf("base_link", "laser", 0.0, 0.0, 0.15, now),
            self._tf("base_link", "camera_link", 0.12, 0.0, 0.2, now),
        ])

    def _tick_odom(self) -> None:
        now = self.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_footprint"
        odom.pose.pose.position.x = 1.0
        odom.pose.pose.position.y = 1.0
        odom.pose.pose.orientation.w = 1.0
        self.odom_pub.publish(odom)
        self.tf_pub.sendTransform(self._tf("odom", "base_footprint", 1.0, 1.0, 0.0, now))

    def _tick_sensors(self) -> None:
        now = self.get_clock().now().to_msg()
        scan = LaserScan()
        scan.header.stamp = now
        scan.header.frame_id = "laser"
        scan.angle_min = -math.pi
        scan.angle_max = math.pi
        scan.angle_increment = math.pi / 90.0
        scan.range_min = 0.02
        scan.range_max = 12.0
        scan.ranges = [2.0] * 180
        self.scan_pub.publish(scan)

        pc = PointCloud2()
        pc.header.stamp = now
        pc.header.frame_id = "camera_link"
        pc.height = 1
        pc.width = 0
        pc.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        pc.point_step = 12
        pc.row_step = 0
        pc.is_dense = True
        self.pc_pub.publish(pc)

    def _tick_initial_pose(self) -> None:
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.pose.pose.position.x = 1.0
        msg.pose.pose.position.y = 1.0
        msg.pose.pose.orientation.w = 1.0
        msg.pose.covariance[0] = 0.05
        msg.pose.covariance[7] = 0.05
        msg.pose.covariance[35] = 0.05
        self.init_pose_pub.publish(msg)


@pytest.fixture
def mock_sensors(ros):
    node = _MockSensors()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    stop = threading.Event()
    thread = threading.Thread(
        target=lambda: _spin(executor, stop),
        daemon=True,
    )
    thread.start()
    yield node
    stop.set()
    thread.join(timeout=2.0)
    executor.shutdown()
    node.destroy_node()


def _spin(executor: SingleThreadedExecutor, stop: threading.Event) -> None:
    while not stop.is_set() and rclpy.ok():
        executor.spin_once(timeout_sec=0.05)


@pytest.fixture
def launch_nav():
    procs: list[subprocess.Popen[str]] = []

    def start(controller: str) -> subprocess.Popen[str]:
        p = subprocess.Popen(
            ["ros2", "launch", "numbat_nav", "nav2.launch.py", f"controller:={controller}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=os.environ.copy(),
        )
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
                p.wait(timeout=5)


def _get_lifecycle_state(ros, node_name: str, timeout: float = 2.0) -> int | None:
    client = ros.node.create_client(GetState, f"/{node_name}/get_state")
    try:
        if not client.wait_for_service(timeout_sec=timeout):
            return None
        resp = ros.result(client.call_async(GetState.Request()), timeout=2.0)
        return resp.current_state.id
    except TimeoutError:
        return None
    finally:
        ros.node.destroy_client(client)


def _get_params(ros, node_name: str, names: list[str]) -> dict[str, object]:
    client = ros.node.create_client(GetParameters, f"/{node_name}/get_parameters")
    try:
        assert client.wait_for_service(timeout_sec=10.0)
        resp = ros.result(client.call_async(GetParameters.Request(names=names)), timeout=5.0)
        out: dict[str, object] = {}
        for name, val in zip(names, resp.values):
            if val.type == 3:
                out[name] = val.double_value
            elif val.type == 4:
                out[name] = val.string_value
            elif val.type == 8:
                out[name] = list(val.double_array_value)
            else:
                out[name] = val
        return out
    finally:
        ros.node.destroy_client(client)


@pytest.mark.parametrize("controller", VALID_CONTROLLERS)
def test_nav2_launches_and_activates_all_nodes(ros, mock_sensors, launch_nav, controller: str):
    proc = launch_nav(controller)

    # Wait until every lifecycle node reaches ACTIVE (id == 3).
    active_states: dict[str, int | None] = {}

    def all_active() -> bool:
        for name in LIFECYCLE_NODES:
            if active_states.get(name) != 3:
                active_states[name] = _get_lifecycle_state(ros, name, timeout=2.0)
        return all(active_states.get(name) == 3 for name in LIFECYCLE_NODES)

    ok = wait_for(all_active, timeout=45.0, step=0.5)
    if not ok:
        os.killpg(proc.pid, signal.SIGINT)
        out = proc.communicate(timeout=15)[0][-4000:]
        pytest.fail(f"Nav2 lifecycle states for {controller}: {active_states}\n{out}")

    # Verify map and navigate_to_pose action server are live.
    map_received: list[OccupancyGrid] = []
    latched = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )
    sub = ros.node.create_subscription(OccupancyGrid, "/map", map_received.append, latched)
    try:
        assert wait_for(lambda: len(map_received) > 0, timeout=10.0)
        assert map_received[0].info.width == 120   # 3 × 3 m at 2.5 cm (DEC-021)
        assert map_received[0].info.height == 120
    finally:
        ros.node.destroy_subscription(sub)

    nav_client = ActionClient(ros.node, NavigateToPose, "navigate_to_pose")
    try:
        assert nav_client.wait_for_server(timeout_sec=10.0)
    finally:
        nav_client.destroy()

    # Verify active controller plugin and 0.3 m/s cap on both controller_server and velocity_smoother.
    speed_key = {
        "rpp": "FollowPath.desired_linear_vel",
        "dwb": "FollowPath.max_vel_x",
        "mppi": "FollowPath.vx_max",
    }[controller]
    cs_params = _get_params(ros, "controller_server", ["FollowPath.plugin", speed_key, "controller_frequency"])
    assert cs_params["FollowPath.plugin"] == EXPECTED_PLUGINS[controller]
    assert float(cs_params[speed_key]) <= 0.3
    assert float(cs_params["controller_frequency"]) == pytest.approx(20.0)

    vs_params = _get_params(ros, "velocity_smoother", ["max_velocity", "smoothing_frequency"])
    assert float(vs_params["max_velocity"][0]) <= 0.3
    assert float(vs_params["smoothing_frequency"]) == pytest.approx(20.0)

    assert proc.poll() is None, f"nav2.launch.py exited early for {controller}"
