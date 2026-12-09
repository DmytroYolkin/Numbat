#!/usr/bin/env python3
"""Scripted near-side 'fan' drive for #43 (Claude-driven, operator-approved 2026-12-08).

All motion goes through web_teleop (/cmd), so its caps (0.20 m/s, 0.6 rad/s), ramp,
0.3 s deadman and latched E-STOP still apply. Odometry-only, open loop w.r.t. the patch:

  start pose P0 faces the patch centre C (CENTER_M ahead). Stations in the start frame
  (x forward, y left): P0, P1 (left), P2 (right). At each station: face C, drive in
  APPROACH_M, pan +-PAN_DEG, reverse APPROACH_M. Transfers rotate to face the next
  station and drive forward to it (never reverse into unseen space).

Safety: forward motion stops if > OBST_FRAC of the mid-image band (rows 25-70 %, cols
25-75 %) has depth < OBST_M; E-STOP (HTTP 423) or the time limit ends the run; any
crash leaves the deadman to zero the base within 0.3 s.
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

V, W_MAX = 0.12, 0.45
CENTER_M, APPROACH_M, PAN_DEG = 1.5, 0.25, 20.0
STATIONS = [(0.0, 0.0), (0.25, 0.45), (0.25, -0.45)]
OBST_M, OBST_FRAC = 0.50, 0.03
T_LIMIT = float(sys.argv[1]) if len(sys.argv) > 1 else 76.0
URL = "http://127.0.0.1:8888"


class EStop(Exception):
    pass


class TimeUp(Exception):
    pass


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Driver(Node):
    def __init__(self):
        super().__init__("auto_drive")
        self.pose = None
        self.blocked = False
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, 2)
        self.t0 = time.time()

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def on_depth(self, m):
        d = np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, : m.width]
        h, w = d.shape
        band = d[int(h * 0.25):int(h * 0.70), int(w * 0.25):int(w * 0.75)]
        near = ((band > 50) & (band < OBST_M * 1000)).mean()
        self.blocked = near > OBST_FRAC

    def log(self, s):
        print(f"[{time.time() - self.t0:5.1f}s] {s}", flush=True)

    def send(self, vx, wz):
        if time.time() - self.t0 > T_LIMIT:
            raise TimeUp()
        req = urllib.request.Request(f"{URL}/cmd?vx={vx:.3f}&wz={wz:.3f}", method="POST")
        try:
            urllib.request.urlopen(req, timeout=0.5).read()
        except urllib.error.HTTPError as e:
            if e.code == 423:
                raise EStop()
            raise

    def step(self):
        rclpy.spin_once(self, timeout_sec=0.05)

    def stop(self, secs=0.0):
        end = time.time() + secs
        while True:
            self.send(0.0, 0.0)
            self.step()
            if time.time() >= end:
                return

    def wait_pose(self):
        while self.pose is None:
            self.step()

    def rotate_to(self, yaw_t):
        while True:
            self.step()
            err = wrap(yaw_t - self.pose[2])
            if abs(err) < 0.04:
                self.stop(0.3)
                return
            wz = max(-W_MAX, min(W_MAX, 1.2 * err))
            if abs(wz) < 0.2:
                wz = math.copysign(0.2, err)
            self.send(0.0, wz)

    def drive(self, dist, yaw_hold):
        """Straight line, signed dist (m), holding heading. Forward legs check depth."""
        x0, y0, _ = self.pose
        sgn = 1.0 if dist >= 0 else -1.0
        while True:
            self.step()
            done = math.hypot(self.pose[0] - x0, self.pose[1] - y0)
            rem = abs(dist) - done
            if rem <= 0.01:
                self.stop(0.3)
                return True
            if sgn > 0 and self.blocked:
                self.stop(0.3)
                self.log(f"obstacle < {OBST_M} m ahead: stopped after {done:.2f} m")
                return False
            v = min(V, max(0.05, 0.8 * rem))
            wz = max(-0.3, min(0.3, 1.0 * wrap(yaw_hold - self.pose[2])))
            self.send(sgn * v, wz)

    def to_world(self, p):
        x0, y0, th = self.origin
        return (x0 + p[0] * math.cos(th) - p[1] * math.sin(th),
                y0 + p[0] * math.sin(th) + p[1] * math.cos(th))

    def face(self, target):
        return math.atan2(target[1] - self.pose[1], target[0] - self.pose[0])

    def approach(self, centre):
        yaw_c = self.face(centre)
        self.rotate_to(yaw_c)
        self.log("drive in")
        ok = self.drive(APPROACH_M, yaw_c)
        self.stop(1.5)
        for d in (+PAN_DEG, -PAN_DEG, 0.0):
            self.rotate_to(yaw_c + math.radians(d))
            self.stop(1.0)
        if ok:
            self.log("back out")
            self.drive(-APPROACH_M, yaw_c)
        self.stop(0.5)

    def run(self):
        self.wait_pose()
        self.origin = self.pose
        centre = self.to_world((CENTER_M, 0.0))
        self.log(f"origin {tuple(round(v, 3) for v in self.origin)} centre {tuple(round(v, 3) for v in centre)}")
        for i, st in enumerate(STATIONS):
            target = self.to_world(st)
            if i > 0:
                yaw_t = self.face(target)
                self.rotate_to(yaw_t)
                dist = math.hypot(target[0] - self.pose[0], target[1] - self.pose[1])
                self.log(f"transfer to station {i} ({dist:.2f} m)")
                if not self.drive(dist, yaw_t):
                    self.log("transfer blocked; ending run")
                    return
            self.log(f"station {i}")
            self.approach(centre)
        self.log("pattern complete")


def main():
    rclpy.init()
    n = Driver()
    try:
        n.run()
    except EStop:
        n.log("E-STOP latched by operator; exiting")
    except TimeUp:
        n.log("time limit reached")
    finally:
        try:
            n.send(0.0, 0.0)
        except Exception:
            pass
        n.log(f"end pose {n.pose}")


if __name__ == "__main__":
    main()
