#!/usr/bin/env python3
"""Quick QA of one #43 bag: contact sheet (RGB | depth) of N evenly spaced pairs + stats.
Usage: qa_bag.py <session_dir> [n_frames]   (writes <session_dir>/qa/)"""
import json, math, os, sys
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry

try:
    import cv2
except ImportError:
    cv2 = None

sd = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
out = os.path.join(sd, "qa")
os.makedirs(out, exist_ok=True)

r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=os.path.join(sd, "bag"), storage_id="mcap"),
       rosbag2_py.ConverterOptions("cdr", "cdr"))
color, depth, odom = [], [], []
while r.has_next():
    topic, data, t = r.read_next()
    if topic == "/capture/color/image_raw":
        color.append(deserialize_message(data, Image))
    elif topic == "/capture/depth/image_raw":
        depth.append(deserialize_message(data, Image))
    elif topic == "/odom":
        m = deserialize_message(data, Odometry)
        odom.append((t * 1e-9, m.pose.pose.position.x, m.pose.pose.position.y,
                     m.twist.twist.linear.x, m.twist.twist.angular.z))


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def to_rgb(m):
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
    return a[:, :, ::-1] if m.encoding.lower().startswith("bgr") else a


def to_depth(m):
    return np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, : m.width]


dmap = {round(stamp(d), 3): d for d in depth}
pairs = []
for c in color:
    sc = stamp(c)
    best = min(depth, key=lambda d: abs(stamp(d) - sc))
    pairs.append((c, best, abs(stamp(best) - sc) * 1e3))

st = [stamp(c) for c, _, _ in pairs]
gaps = np.diff(st) if len(st) > 1 else np.array([0.0])
rows, per = [], []
for i, (c, d, sk) in enumerate(pairs):
    rgb = to_rgb(c)
    dep = to_depth(d)
    valid = float((dep > 0).mean())
    g = rgb.mean(axis=2)
    sat = float(((rgb >= 250).all(axis=2)).mean())
    blur = float(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).var()) if cv2 is not None else float("nan")
    per.append(dict(i=i, t=round(st[i] - st[0], 2), skew_ms=round(sk, 1), depth_valid=round(valid, 3),
                    mean_lum=round(float(g.mean()), 1), saturated=round(sat, 4), blur_lapvar=round(blur, 1)))

idx = sorted(set(int(round(k)) for k in np.linspace(0, len(pairs) - 1, min(n, len(pairs)))))
tiles = []
for i in idx:
    c, d, _ = pairs[i]
    rgb = to_rgb(c).copy()
    dep = to_depth(d).astype(np.float32)
    dv = np.clip(dep / 3000.0, 0, 1)  # 0-3 m
    if cv2 is not None:
        dcol = cv2.applyColorMap((255 - dv * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1].copy()
        dcol[dep == 0] = 0
        dcol = cv2.resize(dcol, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        tile = np.hstack([rgb, dcol])
        tile = cv2.resize(tile, (tile.shape[1] // 2, tile.shape[0] // 2))
        p = per[i]
        cv2.putText(tile, f"#{i} t={p['t']}s valid={p['depth_valid']:.2f} blur={p['blur_lapvar']:.0f}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
if tiles:
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(out, "contact-sheet.jpg"), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])

vx = [abs(o[3]) for o in odom]
dist = sum(math.hypot(odom[k + 1][1] - odom[k][1], odom[k + 1][2] - odom[k][2]) for k in range(len(odom) - 1))
moving = [v for v in vx if v > 0.02]
summary = dict(
    pairs=len(pairs), color=len(color), depth=len(depth),
    spacing_s=dict(min=round(float(gaps.min()), 3), p50=round(float(np.median(gaps)), 3), max=round(float(gaps.max()), 3)),
    skew_ms_max=round(max(p["skew_ms"] for p in per), 1),
    depth_valid=dict(min=min(p["depth_valid"] for p in per), p50=float(np.median([p["depth_valid"] for p in per]))),
    lum=dict(min=min(p["mean_lum"] for p in per), max=max(p["mean_lum"] for p in per)),
    blur_lapvar=dict(min=min(p["blur_lapvar"] for p in per), p50=float(np.median([p["blur_lapvar"] for p in per]))),
    blurriest=sorted(per, key=lambda p: p["blur_lapvar"])[:3],
    odom=dict(max_abs_vx=round(max(vx), 3) if vx else None, p50_moving_vx=round(float(np.median(moving)), 3) if moving else None,
              distance_m=round(dist, 2), max_abs_wz=round(max(abs(o[4]) for o in odom), 3) if odom else None,
              moving_fraction=round(len(moving) / max(1, len(vx)), 2)),
    encoding=dict(color=color[0].encoding if color else None, depth=depth[0].encoding if depth else None,
                  color_wh=[color[0].width, color[0].height] if color else None, depth_wh=[depth[0].width, depth[0].height] if depth else None),
    sheet_frames=idx,
)
json.dump(dict(summary=summary, frames=per), open(os.path.join(out, "qa.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
