"""Streaming raw sensor_msgs/Image extraction from aligned rosbag2 captures."""
from collections import OrderedDict
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .dataset import write_json


def image_array(message):
    enc = message.encoding.lower()
    dtype, channels = {"rgb8": ("u1", 3), "bgr8": ("u1", 3), "16uc1": ("u2", 1), "32fc1": ("f4", 1)}.get(enc, (None, None))
    if dtype is None:
        raise ValueError(f"Unsupported image encoding: {message.encoding}")
    dtype = np.dtype(dtype).newbyteorder(">" if message.is_bigendian else "<")
    packed = message.width * channels * dtype.itemsize
    if message.width <= 0 or message.height <= 0 or message.step < packed or len(message.data) != message.step * message.height:
        raise ValueError("Invalid image dimensions/stride/data length")
    rows = np.frombuffer(bytes(message.data), dtype=np.uint8).reshape(message.height, message.step)
    array = np.ascontiguousarray(rows[:, :packed]).view(dtype).reshape(
        (message.height, message.width, channels) if channels == 3 else (message.height, message.width))
    if enc == "bgr8":
        array = array[:, :, ::-1]
    if enc == "32fc1":
        if np.any(np.isfinite(array) & (array > 65.535)):
            raise ValueError("Depth exceeds uint16 millimetre storage range")
        array = np.rint(np.where(np.isfinite(array) & (array > 0), array, 0) * 1000).astype(np.uint16)
    return array.astype(np.uint16) if enc in ("16uc1", "32fc1") else array


def extract_bag(bag, output, *, session_id, specimen_ids, lighting, depth_is_aligned,
                color_topic="/camera/color/image_raw", depth_topic="/camera/depth/image_raw", min_interval_s=1.0):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id) or not lighting:
        raise ValueError("Use a safe session_id and nonempty lighting description")
    if not depth_is_aligned or not np.isfinite(min_interval_s) or min_interval_s < 1:
        raise ValueError("Assert depth alignment and use at least 1 s between frames")
    output = Path(output)
    if output.exists():
        raise ValueError("Extraction output must be new")
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image as ROSImage

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=""), rosbag2_py.ConverterOptions("cdr", "cdr"))
    topics = {t.name: t.type for t in reader.get_all_topics_and_types()}
    for name in (color_topic, depth_topic):
        if topics.get(name) != "sensor_msgs/msg/Image":
            raise ValueError(f"Missing raw Image topic: {name}")
    pending = OrderedDict()
    frames, last, dropped = [], None, 0
    output.mkdir(parents=True)
    (output / "color").mkdir()
    (output / "depth").mkdir()
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        if topic not in (color_topic, depth_topic):
            continue
        message = deserialize_message(raw, ROSImage)
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if stamp < 0:
            raise ValueError("Negative image capture stamp")
        pair = pending.setdefault(stamp, {})
        if topic in pair:
            raise ValueError("Duplicate capture stamp on an image topic")
        pair[topic] = message
        if len(pair) == 2:
            pending.pop(stamp)
            color, depth = pair[color_topic], pair[depth_topic]
            if color.encoding.lower() not in ("rgb8", "bgr8") or depth.encoding.lower() not in ("16uc1", "32fc1"):
                raise ValueError("Colour/depth encodings do not match their topics")
            if (color.width, color.height, color.header.frame_id) != (depth.width, depth.height, depth.header.frame_id):
                raise ValueError("Aligned images need identical dimensions and optical frame")
            if last is not None and stamp < last:
                raise ValueError("Capture timestamps moved backwards")
            if last is not None and stamp - last < min_interval_s * 1e9:
                continue
            stem = f"{session_id}_{stamp}"
            Image.fromarray(image_array(color)).save(output / "color" / f"{stem}.png")
            Image.fromarray(image_array(depth)).save(output / "depth" / f"{stem}.png")
            frames.append({"frame_id": stem, "stamp_ns": stamp, "session_id": session_id,
                "specimen_ids": specimen_ids, "lighting": lighting, "color": f"color/{stem}.png",
                "depth": f"depth/{stem}.png", "reviewed": False, "reviewer": "",
                "alignment_asserted_by_operator": True, "optical_frame": color.header.frame_id})
            last = stamp
        while len(pending) > 100:
            pending.popitem(last=False)
            dropped += 1
    dropped += len(pending)
    if not frames:
        raise ValueError("No exactly timestamp-paired colour/depth frames")
    result = {"schema_version": 1, "source_bag": str(bag), "min_interval_s": min_interval_s,
              "unpaired_stamps_dropped": dropped, "frames": frames}
    write_json(output / "manifest.json", result)
    return result
