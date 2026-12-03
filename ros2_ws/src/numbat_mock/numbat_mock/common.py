"""Small helpers shared by the mock nodes."""
from __future__ import annotations

import math

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Quaternion
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

# QoS profiles of docs/topics.md
SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST, depth=5)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)


def yaw_to_quat(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def quat_to_yaw(q: Quaternion) -> float:
    return 2 * math.atan2(q.z, q.w)  # flat floor (context/03 formula sheet)


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def time_minus(stamp: Time, seconds: float) -> Time:
    ns = stamp.sec * 1_000_000_000 + stamp.nanosec - int(seconds * 1e9)
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def declare(node: Node, defaults: dict) -> None:
    """Declare every parameter with its default; values are read on use, so runtime changes apply."""
    for name, value in defaults.items():
        node.declare_parameter(name, value)


def param(node: Node, name: str):
    return node.get_parameter(name).value
