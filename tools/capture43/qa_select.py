#!/usr/bin/env python3
"""Mark not-useful RGB-D pairs in a #43 bag (raw bag untouched).

Writes <session>/qa/exclude.json {"pairs": [{"i", "stamp", "reasons"}], ...} and
<session>/qa/excluded-sheet.jpg (thumbnails of excluded pairs, for human review).

Reasons:
  no_specimen  - no saturated colour blob (specimens are orange/red/green/blue/yellow/wood
                 on a white-grey floor) in the floor region (rows 45-100 %), area >= MIN_BLOB px
  duplicate    - robot stationary and image ~identical to the last kept pair
                 (mean abs grey diff < DUP_DIFF and |odom v| < 0.01, |w| < 0.02)
  t_after      - pair later than the session's qa_exclude cut (seconds after first pair)
Usage: qa_select.py <session_dir> [cut_s]
"""
import json, os, sys
import numpy as np
import cv2
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry

MIN_BLOB, DUP_DIFF = 12, 4.0   # v2: small/far/pale specimens were missed at 60 px, s>90
sd = sys.argv[1]
cut = float(sys.argv[2]) if len(sys.argv) > 2 else None
out = os.path.join(sd, "qa"); os.makedirs(out, exist_ok=True)

r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=os.path.join(sd, "bag"), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
color, odom = [], []
while r.has_next():
    topic, data, t = r.read_next()
    if topic == "/capture/color/image_raw":
        color.append(deserialize_message(data, Image))
    elif topic == "/odom":
        m = deserialize_message(data, Odometry)
        odom.append((t * 1e-9, abs(m.twist.twist.linear.x), abs(m.twist.twist.angular.z)))
odom_t = np.array([o[0] for o in odom]) if odom else np.array([0.0])


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def rgb(m):
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
    return a if m.encoding == "rgb8" else a[:, :, ::-1]


def specimen_area(img):
    h = img.shape[0]
    hsv = cv2.cvtColor(img[int(h * 0.40):], cv2.COLOR_RGB2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    mask = ((s > 55) & (v > 50)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = [stats[k, cv2.CC_STAT_AREA] for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= MIN_BLOB]
    return int(sum(areas)), len(areas)


def still(ts):
    if not odom:
        return False
    k = int(np.argmin(np.abs(odom_t - ts)))
    return odom[k][1] < 0.01 and odom[k][2] < 0.02


t0 = stamp(color[0]) if color else 0.0
excl, last_kept, thumbs = [], None, []
for i, c in enumerate(color):
    img = rgb(c)
    g = cv2.cvtColor(cv2.resize(img, (160, 120)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    reasons = []
    area, nblob = specimen_area(img)
    if nblob == 0:
        reasons.append("no_specimen")
    if last_kept is not None and still(stamp(c)) and float(np.abs(g - last_kept).mean()) < DUP_DIFF:
        reasons.append("duplicate")
    if cut is not None and stamp(c) - t0 >= cut:
        reasons.append("t_after")
    if reasons:
        excl.append(dict(i=i, stamp=round(stamp(c), 6), t=round(stamp(c) - t0, 2), reasons=reasons, blob_area=area))
        th = cv2.resize(img, (160, 120))[:, :, ::-1].copy()
        cv2.putText(th, f"#{i} {','.join(x[:3] for x in reasons)}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        thumbs.append(th)
    else:
        last_kept = g
if thumbs:
    cols = 8
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[k:k + cols]) for k in range(0, len(thumbs), cols)])
    cv2.imwrite(os.path.join(out, "excluded-sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
# Operator decision (2026-12-08): drop only half of the no-specimen frames, keep the other
# half as background negatives. Duplicates and frames after a stall cut are always dropped.
only_bg = [p for p in excl if p["reasons"] == ["no_specimen"]]
keep_bg = {p["i"] for p in only_bg[1::2]}
for p in only_bg:
    p["kept_as_background"] = p["i"] in keep_bg
excl = [p for p in excl if not p.get("kept_as_background")]
res = dict(background_kept=len(keep_bg), session=os.path.basename(sd.rstrip("/")), total=len(color), excluded=len(excl), kept=len(color) - len(excl),
           params=dict(min_blob_px=MIN_BLOB, dup_diff=DUP_DIFF, cut_s=cut), pairs=excl)
json.dump(res, open(os.path.join(out, "exclude.json"), "w"), indent=1)
print(f"{res['session']}: total {res['total']} excluded {res['excluded']} kept {res['kept']}",
      {k: sum(k in p['reasons'] for p in excl) for k in ('no_specimen', 'duplicate', 't_after')})
