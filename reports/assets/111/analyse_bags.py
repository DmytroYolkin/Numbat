"""Compare a full-rate and a throttled perception bag: messages, raw bytes, disk size, MB/min, pairing (#111)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import rosbag2_py

from numbat_capture.core import cdr_stamp_ns

CAMERA = ("image_raw", "camera_info")


def read(bag: Path) -> dict:
    meta = rosbag2_py.Info().read_metadata(str(bag), "")
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=""), rosbag2_py.ConverterOptions("", ""))
    count, raw, stamps = defaultdict(int), defaultdict(int), defaultdict(list)
    while reader.has_next():
        topic, data, _t = reader.read_next()
        count[topic] += 1
        raw[topic] += len(data)
        if topic.endswith(CAMERA):
            stamps[topic].append(cdr_stamp_ns(data))
    disk = sum(f.stat().st_size for f in bag.iterdir() if f.is_file())
    duration_s = meta.duration.nanoseconds / 1e9
    return {"bag": str(bag), "duration_s": duration_s, "disk_bytes": disk, "count": dict(count),
            "raw_bytes": dict(raw), "stamps": stamps}


def summary(b: dict, minutes: float) -> dict:
    cam_raw = sum(v for k, v in b["raw_bytes"].items() if k.endswith(CAMERA))
    return {
        "duration_s": round(b["duration_s"], 2),
        "messages": b["count"],
        "camera_raw_MB": round(cam_raw / 1e6, 2),
        "disk_MB": round(b["disk_bytes"] / 1e6, 3),
        "raw_MB_per_min": round(cam_raw / 1e6 / minutes, 2),
        "disk_MB_per_min": round(b["disk_bytes"] / 1e6 / minutes, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("full", type=Path)
    ap.add_argument("frames", type=Path)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    full, frames = read(a.full), read(a.frames)
    # Same wall-clock recording window for both: normalise by the full bag's span.
    minutes = max(full["duration_s"], frames["duration_s"]) / 60.0
    color = sorted(frames["stamps"].get("/capture/color/image_raw", []))
    depth = set(frames["stamps"].get("/capture/depth/image_raw", []))
    info = set(frames["stamps"].get("/capture/color/camera_info", []))
    gaps = [(b - a) / 1e9 for a, b in zip(color, color[1:])]
    cam_color = sorted(full["stamps"].get("/camera/color/image_raw", []))
    cam_hz = (len(cam_color) - 1) / ((cam_color[-1] - cam_color[0]) / 1e9) if len(cam_color) > 1 else 0.0
    result = {
        "label": a.label,
        "camera_color_hz_in_full_bag": round(cam_hz, 2),
        "full": summary(full, minutes),
        "frames": summary(frames, minutes),
        "pairs": len(color),
        "pairs_with_depth_same_stamp": sum(s in depth for s in color),
        "pairs_with_info_same_stamp": sum(s in info for s in color),
        "pair_gap_s_min": round(min(gaps), 4) if gaps else None,
        "pair_gap_s_max": round(max(gaps), 4) if gaps else None,
        "frames_rate_hz": round(len(color) / (minutes * 60), 3),
    }
    f, t = result["full"], result["frames"]
    result["raw_reduction_x"] = round(f["camera_raw_MB"] / t["camera_raw_MB"], 1) if t["camera_raw_MB"] else None
    result["disk_reduction_x"] = round(f["disk_MB"] / t["disk_MB"], 1) if t["disk_MB"] else None
    print(json.dumps(result, indent=2))
    if a.json:
        a.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
