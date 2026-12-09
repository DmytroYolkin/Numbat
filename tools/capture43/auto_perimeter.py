#!/usr/bin/env python3
"""Geofenced perimeter drive for #43 (Claude-driven, operator-approved 2026-12-08).

Drive area: a 2 x 2 m square in front of the start pose (start frame: x forward 0..2 m,
y left -1..1 m); the robot starts at the middle of the near edge facing in. Objects lie
in the central zone, so the robot drives a ring of waypoints 0.3 m inside the boundary,
forward legs only (rotate, then drive), and at each waypoint turns to face the centre
and pauses so the camera looks across the objects.

Safety (all motion still goes through web_teleop: 0.20 m/s cap, ramp, 0.3 s deadman,
latched E-STOP):
  * geofence: if the odometry pose ever leaves x in [-0.05, 1.85], y in [-0.85, 0.85]
    (robot centre; half-width 0.16 m keeps the body inside the 2 x 2 m square) the run
    stops at once;
  * every waypoint is checked against the fence before driving;
  * forward legs stop if the depth camera sees anything < 0.5 m in the mid-image band;
  * E-STOP (HTTP 423) or the time limit ends the run.
"""
import math
import sys
import time
import urllib.request

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image

V, W_MAX = 0.15, 0.5
FENCE = (-0.05, 1.85, -0.85, 0.85)        # x_min, x_max, y_min, y_max (start frame)
CENTRE = (1.0, 0.0)
RING = [(0.3, 0.0), (0.3, 0.7), (1.0, 0.7), (1.7, 0.7), (1.7, 0.0),
        (1.7, -0.7), (1.0, -0.7), (0.3, -0.7), (0.3, 0.0)]
LOOK_S = 2.5   # >= 2 captured frames (1 Hz) facing the objects per waypoint
OBST_M, OBST_FRAC = 0.50, 0.03
T_LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 125.0
URL = "http://127.0.0.1:8888"


class Abort(Exception):
    pass


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def inside(p, m=0.0):
    return FENCE[0] + m <= p[0] <= FENCE[1] - m and FENCE[2] + m <= p[1] <= FENCE[3] - m


class Driver(Node):
    def __init__(self):
        super().__init__("auto_perimeter")
        self.raw = None
        self.blocked = False
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, 2)
        self.t0 = time.time()
        self.origin = None

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.raw = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def on_depth(self, m):
        d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, : m.width]
        h, w = d.shape
        band = d[int(h * 0.25):int(h * 0.70), int(w * 0.25):int(w * 0.75)]
        self.blocked = ((band > 50) & (band < OBST_M * 1000)).mean() > OBST_FRAC

    @property
    def pose(self):
        """Pose in the start frame (x forward, y left)."""
        x0, y0, th0 = self.origin
        dx, dy = self.raw[0] - x0, self.raw[1] - y0
        c, s = math.cos(-th0), math.sin(-th0)
        return (c * dx - s * dy, s * dx + c * dy, wrap(self.raw[2] - th0))

    def log(self, s):
        print(f"[{time.time() - self.t0:5.1f}s] {s}", flush=True)

    def send(self, vx, wz):
        if time.time() - self.t0 > T_LIMIT:
            raise Abort("time limit reached")
        if self.origin is not None and not inside(self.pose):
            self._zero()
            raise Abort(f"GEOFENCE: pose {tuple(round(v, 2) for v in self.pose)} outside area")
        req = urllib.request.Request(f"{URL}/cmd?vx={vx:.3f}&wz={wz:.3f}", method="POST")
        try:
            urllib.request.urlopen(req, timeout=0.5).read()
        except urllib.error.HTTPError as e:
            if e.code == 423:
                raise Abort("E-STOP latched by operator")
            raise

    def _zero(self):
        try:
            urllib.request.urlopen(urllib.request.Request(f"{URL}/cmd?vx=0&wz=0", method="POST"), timeout=0.5)
        except Exception:
            pass

    def step(self):
        rclpy.spin_once(self, timeout_sec=0.05)

    def hold(self, secs):
        end = time.time() + secs
        while time.time() < end:
            self.send(0.0, 0.0)
            self.step()

    def rotate_to(self, yaw_t):
        while True:
            self.step()
            err = wrap(yaw_t - self.pose[2])
            if abs(err) < 0.04:
                self.hold(0.25)
                return
            wz = max(-W_MAX, min(W_MAX, 1.2 * err))
            if abs(wz) < 0.2:
                wz = math.copysign(0.2, err)
            self.send(0.0, wz)

    def face(self, p):
        return math.atan2(p[1] - self.pose[1], p[0] - self.pose[0])

    def goto(self, p):
        if not inside(p, 0.0):
            raise Abort(f"waypoint {p} outside fence")
        yaw_t = self.face(p)
        self.rotate_to(yaw_t)
        while True:
            self.step()
            x, y, yaw = self.pose
            rem = math.hypot(p[0] - x, p[1] - y)
            if rem <= 0.02:
                self.hold(0.25)
                return True
            if self.blocked:
                self.hold(0.3)
                self.log(f"obstacle < {OBST_M} m ahead at {x:.2f},{y:.2f}; skipping waypoint")
                return False
            yaw_t = self.face(p)
            v = min(V, max(0.05, 0.8 * rem))
            wz = max(-0.3, min(0.3, 1.2 * wrap(yaw_t - yaw)))
            self.send(v, wz)

    def run(self):
        while self.raw is None:
            self.step()
        self.origin = self.raw
        self.log(f"origin(odom) {tuple(round(v, 3) for v in self.origin)}; fence {FENCE}")
        for i, wp in enumerate(RING):
            ok = self.goto(wp)
            self.log(f"waypoint {i} {wp} {'reached' if ok else 'blocked'} pose {tuple(round(v, 2) for v in self.pose)}")
            if not ok:
                return
            self.rotate_to(self.face(CENTRE))
            self.hold(LOOK_S)
        self.log("ring complete")


def main():
    rclpy.init()
    n = Driver()
    try:
        n.run()
    except Abort as e:
        n.log(str(e))
    finally:
        n._zero()
        if n.origin is not None and n.raw is not None:
            n.log(f"end pose (start frame) {tuple(round(v, 2) for v in n.pose)}")


if __name__ == "__main__":
    main()
