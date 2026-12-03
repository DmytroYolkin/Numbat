"""Mock control-page link: /control_heartbeat at 2 Hz, as the laptop control server will send it.

Disconnect scenario (SAF-03: 3 s silence → robot pauses):
  disconnect_after_s  stop sending after this many seconds (< 0 = never)
  reconnect_after_s   resume after this many seconds (< 0 = never)
  connected           runtime switch: `ros2 param set /mock_control_link connected false`
"""
from __future__ import annotations

import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Header

from .common import SENSOR, declare, param

DEFAULTS = {"rate_hz": 2.0, "disconnect_after_s": -1.0, "reconnect_after_s": -1.0, "connected": True}


class MockControlLink(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("mock_control_link", **kwargs)
        declare(self, DEFAULTS)
        self.pub = self.create_publisher(Header, "control_heartbeat", SENSOR)
        self.t0 = time.monotonic()
        self.sent = 0
        self.create_timer(1.0 / param(self, "rate_hz"), self._tick)

    def is_connected(self) -> bool:
        if not param(self, "connected"):
            return False
        t = time.monotonic() - self.t0
        off, on = param(self, "disconnect_after_s"), param(self, "reconnect_after_s")
        if off >= 0 and t >= off and not (on >= 0 and t >= on):
            return False
        return True

    def _tick(self) -> None:
        if self.is_connected():
            msg = Header(frame_id="mock_control_page")
            msg.stamp = self.get_clock().now().to_msg()
            self.pub.publish(msg)
            self.sent += 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MockControlLink()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
