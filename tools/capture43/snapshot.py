#!/usr/bin/env python3
"""Grab one aligned colour+depth frame; save /out/snap.jpg with a labelled grid and print
median depth (m) per cell, so objects can be located from the robot's viewpoint."""
import time
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

GR, GC = 12, 16  # grid rows/cols


class Snap(Node):
    def __init__(self):
        super().__init__("snap")
        self.c = self.d = None
        self.create_subscription(Image, "/camera/color/image_raw", lambda m: setattr(self, "c", m), 2)
        self.create_subscription(Image, "/camera/depth/image_raw", lambda m: setattr(self, "d", m), 2)


rclpy.init()
n = Snap()
t0 = time.time()
while (n.c is None or n.d is None) and time.time() - t0 < 10:
    rclpy.spin_once(n, timeout_sec=0.2)
c, d = n.c, n.d
rgb = np.frombuffer(c.data, np.uint8).reshape(c.height, c.step)[:, : c.width * 3].reshape(c.height, c.width, 3)
bgr = rgb[:, :, ::-1].copy() if c.encoding == "rgb8" else rgb.copy()
dep = np.frombuffer(d.data, np.uint16).reshape(d.height, d.step // 2)[:, : d.width].astype(np.float32) / 1000.0
dep = cv2.resize(dep, (c.width, c.height), interpolation=cv2.INTER_NEAREST)
h, w = dep.shape
print("depth median per cell (m), rows top->bottom; '-' = no depth")
for r in range(GR):
    row = []
    for k in range(GC):
        cell = dep[r * h // GR:(r + 1) * h // GR, k * w // GC:(k + 1) * w // GC]
        v = cell[cell > 0]
        row.append(f"{np.median(v):4.2f}" if v.size > cell.size * 0.2 else "  - ")
    print(f"r{r:02d} " + " ".join(row))
for r in range(1, GR):
    cv2.line(bgr, (0, r * h // GR), (w, r * h // GR), (0, 255, 255), 1)
for k in range(1, GC):
    cv2.line(bgr, (k * w // GC, 0), (k * w // GC, h), (0, 255, 255), 1)
for r in range(GR):
    cv2.putText(bgr, f"r{r}", (2, r * h // GR + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
for k in range(GC):
    cv2.putText(bgr, f"c{k}", (k * w // GC + 2, h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
cv2.imwrite("/out/snap.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("saved /out/snap.jpg", c.width, c.height, c.encoding)
