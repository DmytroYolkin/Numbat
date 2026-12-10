"""Mock 2D LiDAR: ray-casts a world occupancy map from the mock base pose and publishes /scan (#203).

The mock base's odom frame starts at the robot (like the real LIMO), so the world pose is
(world_x0, world_y0, world_yaw0) ∘ odom pose. The world map (map_server YAML + PGM) holds the walls the
LiDAR sees; boxes and specimens are below the scan plane and are not in it.

Parameters: world_yaml, start_x / start_y / start_yaw (where odom 0 is in the world), rate_hz, beams,
range_min / range_max (m), noise_m (Gaussian σ), frame_id.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from .common import RELIABLE, SENSOR, declare, param, quat_to_yaw

DEFAULTS = {
    "world_yaml": "",
    "start_x": 1.5,
    "start_y": 1.5,
    "start_yaw": 0.0,
    "rate_hz": 10.0,
    "beams": 360,
    "range_min": 0.12,
    "range_max": 8.0,
    "noise_m": 0.005,
    "frame_id": "laser",
    "laser_x": 0.0,          # laser offset in base_footprint (mock_base publishes base_link → laser at x 0)
}


def read_pgm(path: Path) -> np.ndarray:
    """8-bit binary PGM (P5), header comments allowed."""
    data = path.read_bytes()
    tokens: list[bytes] = []
    i = 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            i = data.index(b"\n", i) + 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if magic != b"P5" or maxval > 255:
        raise ValueError(f"{path}: need an 8-bit binary PGM (P5)")
    return np.frombuffer(data, dtype=np.uint8, count=w * h, offset=i + 1).reshape(h, w)


class World:
    """Occupied cells of a map_server map, indexable by world (x, y)."""

    def __init__(self, yaml_path: str | Path):
        meta = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        img = read_pgm(Path(yaml_path).parent / meta["image"]).astype(float)
        p = img / 255.0 if meta.get("negate", 0) else (255.0 - img) / 255.0
        self.occupied = p > float(meta.get("occupied_thresh", 0.65))
        self.res = float(meta["resolution"])
        self.ox, self.oy = float(meta["origin"][0]), float(meta["origin"][1])

    def raycast(self, x: float, y: float, yaw: float, angles: np.ndarray, range_max: float) -> np.ndarray:
        """Range to the first occupied cell along each beam (inf when none within range_max)."""
        h, w = self.occupied.shape
        step = self.res / 2
        d = np.arange(step, range_max + step, step)
        a = yaw + angles[:, None]
        px = x + d[None, :] * np.cos(a)
        py = y + d[None, :] * np.sin(a)
        col = np.floor((px - self.ox) / self.res).astype(int)
        row = h - 1 - np.floor((py - self.oy) / self.res).astype(int)
        inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        hit = np.zeros_like(inside)
        hit[inside] = self.occupied[row[inside], col[inside]]
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        return np.where(first >= 0, d[np.clip(first, 0, None)], np.inf)


class MockScan(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("mock_scan", **kwargs)
        declare(self, DEFAULTS)
        if not param(self, "world_yaml"):
            raise RuntimeError("mock_scan: world_yaml is required")
        self.world = World(param(self, "world_yaml"))
        self.pose = (0.0, 0.0, 0.0)          # odom
        self.rng = np.random.default_rng(0)
        self.pub = self.create_publisher(LaserScan, "scan", SENSOR)
        self.create_subscription(Odometry, "odom", self._on_odom, RELIABLE)
        self.create_timer(1.0 / param(self, "rate_hz"), self._tick)
        self.get_logger().info(f"mock_scan ready: world {param(self, 'world_yaml')}")

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, quat_to_yaw(p.orientation))

    def world_pose(self) -> tuple[float, float, float]:
        x0, y0, a0 = param(self, "start_x"), param(self, "start_y"), param(self, "start_yaw")
        ox, oy, oyaw = self.pose
        c, s = math.cos(a0), math.sin(a0)
        yaw = a0 + oyaw
        lx = param(self, "laser_x")
        return x0 + c * ox - s * oy + lx * math.cos(yaw), y0 + s * ox + c * oy + lx * math.sin(yaw), yaw

    def _tick(self) -> None:
        n = int(param(self, "beams"))
        amin, inc = -math.pi, 2 * math.pi / n
        angles = amin + inc * np.arange(n)
        rmin, rmax = param(self, "range_min"), param(self, "range_max")
        r = self.world.raycast(*self.world_pose(), angles, rmax)
        r = r + self.rng.normal(0.0, param(self, "noise_m"), n)
        r[(r < rmin) | ~np.isfinite(r)] = np.inf
        msg = LaserScan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = param(self, "frame_id")
        msg.angle_min, msg.angle_increment = amin, inc
        msg.angle_max = amin + inc * (n - 1)
        msg.scan_time = 1.0 / param(self, "rate_hz")
        msg.range_min, msg.range_max = rmin, rmax
        msg.ranges = [float(v) for v in r]
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MockScan()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
