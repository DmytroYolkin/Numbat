import os
import threading
import time

import pytest
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from numbat_interfaces.action import Manipulate

from numbat_arm_driver.node import ArmNode, trajectory_points
from numbat_arm_driver.core import GuardError

WARMUP_MESSAGES = 5
RATE_WINDOW_S = 2.0
MIN_LOOP_RATE_HZ = 5.0  # alive and periodic; not the EC-04 hardware minimum


def wait(predicate, seconds=5):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


@pytest.fixture
def ros():
    rclpy.init()
    namespace = f"arm_test_{os.getpid()}"
    driver = ArmNode(namespace=namespace, parameter_overrides=[Parameter("joint_state_rate_hz", value=20.0)])
    client = rclpy.create_node("driver_test", namespace=namespace)
    client.test_actions = []
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(driver)
    executor.add_node(client)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        yield driver, client
    finally:
        executor.shutdown(timeout_sec=3)
        thread.join(timeout=3)
        for action in client.test_actions:
            action.destroy()
        driver.destroy_node()
        client.destroy_node()
        rclpy.try_shutdown()


def interlock(driver, client, value=True):
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    publisher = client.create_publisher(Bool, "interlock/base_stopped", qos)
    assert wait(lambda: publisher.get_subscription_count() > 0)
    publisher.publish(Bool(data=value))
    assert wait(lambda: driver.driver.base_stopped is value)
    return publisher


def test_joint_read_loop_rate_and_guarded_command(ros):
    driver, client = ros
    received = []
    sub = client.create_subscription(JointState, "joint_states", lambda msg: received.append((time.monotonic(), msg)), 10)
    # #121: skip executor start-up, then measure over a 2 s window. This only checks that the read
    # loop is alive and periodic. The rate itself depends on the machine: with 2 CPUs and 4 busy
    # processes the 20 Hz timer really ran at 11.6-14.5 Hz (median), and a shared CI runner once gave
    # 9.1 Hz. The EC-04 >= 10 Hz minimum is checked by the on-robot measurement (#20), not here.
    assert wait(lambda: len(received) >= WARMUP_MESSAGES)
    start = len(received)
    time.sleep(RATE_WINDOW_S)
    samples = [t for t, _ in received[start - 1:]]
    assert len(samples) >= 2, f"no joint states in {RATE_WINDOW_S} s after warm-up"
    rate = (len(samples) - 1) / (samples[-1] - samples[0])
    assert rate >= MIN_LOOP_RATE_HZ, f"mean rate {rate:.2f} Hz < {MIN_LOOP_RATE_HZ} Hz: read loop stalled"
    assert received[-1][1].name == driver.driver.names + ["gripper"]
    publisher = interlock(driver, client)
    targets = client.create_publisher(JointTrajectory, "arm/joint_targets", 10)
    assert wait(lambda: targets.get_subscription_count() > 0)
    message = JointTrajectory(joint_names=driver.driver.names + ["gripper"],
        points=[JointTrajectoryPoint(positions=[0.1] * 6 + [0.4])])
    targets.publish(message)
    assert wait(lambda: len(driver.driver.backend.commands) == 1)
    assert wait(lambda: driver._future is not None and driver._future.done())
    assert driver._future.result().outcome == "success"
    message.points[0].positions = [4.0] * 6 + [0.4]
    prior = driver._future
    targets.publish(message)
    assert wait(lambda: driver._future is not prior and driver._future.done())
    assert driver._future.result().outcome == "failure"
    assert len(driver.driver.backend.commands) == 1
    print(f"Mock joint state observed rate: {rate:.3f} Hz")


def test_carry_interlock_and_pick_result_are_explicit(ros):
    driver, client = ros
    service = client.create_client(Trigger, "arm/carry_pose")
    assert service.wait_for_service(timeout_sec=3)
    future = service.call_async(Trigger.Request())
    assert wait(future.done)
    assert not future.result().success and "Base-stopped" in future.result().message
    action = ActionClient(client, Manipulate, "arm/manipulate")
    client.test_actions.append(action)
    assert action.wait_for_server(timeout_sec=3)
    goal = action.send_goal_async(Manipulate.Goal(goal_id="mock-pick", primitive="pick", timeout_s=2.0))
    assert wait(goal.done)
    handle = goal.result()
    assert handle.accepted
    result = handle.get_result_async()
    assert wait(result.done)
    assert result.result().result.outcome == "uncertain"
    assert not driver.driver.backend.commands


def test_ros_interlock_interrupts_trajectory(ros):
    driver, client = ros
    publisher = interlock(driver, client)
    targets = client.create_publisher(JointTrajectory, "arm/joint_targets", 10)
    assert wait(lambda: targets.get_subscription_count() > 0)
    first = JointTrajectoryPoint(positions=[0.1] * 6 + [0.8])
    second = JointTrajectoryPoint(positions=[0.2] * 6 + [0.6])
    second.time_from_start.nanosec = 500_000_000
    targets.publish(JointTrajectory(joint_names=driver.driver.names + ["gripper"], points=[first, second]))
    assert wait(lambda: len(driver.driver.backend.commands) == 1)
    publisher.publish(Bool(data=False))
    assert wait(lambda: driver._future is not None and driver._future.done())
    assert driver._future.result().outcome == "failure"
    assert len(driver.driver.backend.commands) == 1 and driver.driver.backend.stops > 0


def test_trajectory_rejects_mismatched_names_and_missing_gripper():
    with pytest.raises(GuardError):
        trajectory_points(JointTrajectory(joint_names=["wrong"]), [f"joint{i+1}" for i in range(6)])


@pytest.fixture
def ros_stream():
    rclpy.init()
    namespace = f"arm_stream_{os.getpid()}"
    driver = ArmNode(namespace=namespace, parameter_overrides=[Parameter("joint_state_rate_hz", value=20.0),
                                                                Parameter("stream_targets", value=True)])
    client = rclpy.create_node("driver_stream_test", namespace=namespace)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(driver)
    executor.add_node(client)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        yield driver, client
    finally:
        executor.shutdown(timeout_sec=3)
        thread.join(timeout=3)
        driver.destroy_node()
        client.destroy_node()
        rclpy.try_shutdown()


def test_streamed_10hz_targets_are_all_dispatched(ros_stream):
    # #217: a 10 Hz stream of small targets with time_from_start 0.1 s (the expert / jog page) was ~4 targets/s
    driver, client = ros_stream
    interlock(driver, client)
    targets = client.create_publisher(JointTrajectory, "arm/joint_targets", 10)
    assert wait(lambda: targets.get_subscription_count() > 0)
    errors = []
    log = driver.get_logger().error
    driver.get_logger().error = lambda message, **kw: (errors.append(message), log(message, **kw))
    n = 30
    for i in range(n):
        point = JointTrajectoryPoint(positions=[0.002 * (i + 1)] * 6 + [0.8])
        point.time_from_start.nanosec = 100_000_000
        targets.publish(JointTrajectory(joint_names=driver.driver.names + ["gripper"], points=[point]))
        time.sleep(0.1)
    assert wait(lambda: driver._future is not None and driver._future.done())
    sent = driver.driver.backend.commands
    assert len(sent) >= n - 2, f"{len(sent)} of {n} dispatched; errors: {errors[:3]}"
    assert abs(sent[-1][0][0] - 0.002 * n) < 1e-9          # the newest target always wins
    assert not [e for e in errors if "busy" in e or "late burst" in e]
    assert driver._future.result().outcome == "success" and driver.driver.backend.stops == 0
