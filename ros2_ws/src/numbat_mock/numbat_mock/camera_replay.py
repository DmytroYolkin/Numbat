"""Camera replay: publish colour (+ depth) images from a synthetic pattern, a folder or a rosbag.

source "synthetic"  moving test pattern (CI, no data needed)
source "folder"     <path>/color/*.png|jpg and optional <path>/depth/*.png (16-bit, mm). Stamps from
                    <path>/stamps.csv ("file,stamp_ns"), else from numeric file names (ns), else rate_hz.
source "bag"        rosbag2 (mcap or sqlite3) with sensor_msgs/Image (+ CameraInfo) on color_topic / depth_topic;
                    played with the recorded timing (× playback_rate).

Stamps: restamp=false keeps the ORIGINAL capture stamps; restamp=true stamps with now − delay_ms.
Delayed-images scenario: delay_ms > 0 → every image is delay_ms old when it is published (VLA-04, PER-02).
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from .common import SENSOR, declare, param, time_minus

DEFAULTS = {
    "source": "synthetic",
    "path": "",
    "rate_hz": 10.0,
    "playback_rate": 1.0,
    "loop": True,
    "restamp": True,
    "delay_ms": 0.0,
    "color_topic": "camera/color/image_raw",
    "depth_topic": "camera/depth/image_raw",
    "info_topic": "camera/color/camera_info",
    "publish_depth": True,
    "frame_id": "camera_color_optical_frame",
    "width": 640,
    "height": 400,
    "hfov_deg": 67.9,                # Orbbec DaBai colour FoV (context/01 §5.1) for the synthetic camera_info
}
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def make_image(array: np.ndarray, encoding: str, frame_id: str) -> Image:
    msg = Image()
    msg.header.frame_id = frame_id
    msg.height, msg.width = int(array.shape[0]), int(array.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    channels = 1 if array.ndim == 2 else array.shape[2]
    msg.step = msg.width * channels * array.dtype.itemsize
    msg.data = np.ascontiguousarray(array).tobytes()
    return msg


def synthetic_frames(width: int, height: int, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Grey floor with a moving dark bar ('object'); depth 1.5 m floor, 1.2 m bar."""
    color = np.full((height, width, 3), 170, dtype=np.uint8)
    depth = np.full((height, width), 1500, dtype=np.uint16)
    x0 = (index * 8) % max(1, width - 40)
    color[height // 2:height // 2 + 20, x0:x0 + 40] = (40, 40, 160)
    depth[height // 2:height // 2 + 20, x0:x0 + 40] = 1200
    return color, depth


def read_folder(path: Path) -> list[dict]:
    """Frames of a folder: [{'stamp_ns': int|None, 'color': Path, 'depth': Path|None}] sorted by name."""
    color_dir = path / "color" if (path / "color").is_dir() else path
    depth_dir = path / "depth"
    stamps: dict[str, int] = {}
    if (path / "stamps.csv").is_file():
        with (path / "stamps.csv").open() as f:
            for row in csv.reader(f):
                if row and not row[0].startswith("#") and row[0] != "file":
                    stamps[Path(row[0]).stem] = int(row[1])
    frames = []
    for p in sorted(color_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        stamp = stamps.get(p.stem, int(p.stem) if p.stem.isdigit() else None)
        depth = next((d for d in (depth_dir / f"{p.stem}.png",) if d.is_file()), None)
        frames.append({"stamp_ns": stamp, "color": p, "depth": depth})
    if not frames:
        raise FileNotFoundError(f"no {IMAGE_SUFFIXES} images in {color_dir}")
    return frames


def load_image(path: Path, depth: bool = False) -> tuple[np.ndarray, str]:
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        if depth:
            return np.asarray(im, dtype=np.uint16), "16UC1"
        return np.asarray(im.convert("RGB"), dtype=np.uint8), "rgb8"


def camera_info(width: int, height: int, hfov_deg: float, frame_id: str) -> CameraInfo:
    """Pinhole intrinsics from the horizontal FoV (synthetic; real values come from calibration)."""
    fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    info = CameraInfo(width=width, height=height, distortion_model="plumb_bob")
    info.header.frame_id = frame_id
    info.d = [0.0] * 5
    info.k = [fx, 0.0, width / 2, 0.0, fx, height / 2, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [fx, 0.0, width / 2, 0.0, 0.0, fx, height / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
    return info


class CameraReplay(Node):
    def __init__(self, node_name: str = "camera_replay", **kwargs) -> None:
        super().__init__(node_name, **kwargs)
        declare(self, DEFAULTS)
        self.color_pub = self.create_publisher(Image, param(self, "color_topic"), SENSOR)
        self.depth_pub = self.create_publisher(Image, param(self, "depth_topic"), SENSOR)
        self.info_pub = self.create_publisher(CameraInfo, param(self, "info_topic"), SENSOR)
        self.index = 0
        self.published = 0
        source = param(self, "source")
        if source == "synthetic":
            self.create_timer(1.0 / param(self, "rate_hz"), self._tick_synthetic)
        elif source == "folder":
            self.frames = read_folder(Path(param(self, "path")))
            self.create_timer(1.0 / param(self, "rate_hz"), self._tick_folder)
        elif source == "bag":
            self._open_bag()
            self.create_timer(0.005, self._tick_bag)
        else:
            raise ValueError(f"source must be synthetic | folder | bag, got {source!r}")
        self.get_logger().info(f"{node_name}: source={source} → {param(self, 'color_topic')}")

    # ------------------------------------------------------------------ stamping
    def _stamp(self, original_ns: int | None):
        """Original capture stamp (restamp=false, if known) or now − delay_ms."""
        now = self.get_clock().now().to_msg()
        if not param(self, "restamp") and original_ns is not None:
            return rclpy.time.Time(nanoseconds=original_ns).to_msg()
        return time_minus(now, param(self, "delay_ms") / 1000.0)

    def _publish(self, color: Image, depth: Image | None, stamp) -> None:
        color.header.stamp = stamp
        self.color_pub.publish(color)
        if depth is not None and param(self, "publish_depth"):
            depth.header.stamp = stamp
            depth.header.frame_id = color.header.frame_id  # depth aligned to colour (docs/topics.md)
            self.depth_pub.publish(depth)
        info = camera_info(color.width, color.height, param(self, "hfov_deg"), color.header.frame_id)
        info.header.stamp = stamp
        self.info_pub.publish(info)
        self.published += 1

    # ------------------------------------------------------------------ sources
    def _tick_synthetic(self) -> None:
        c, d = synthetic_frames(param(self, "width"), param(self, "height"), self.index)
        fid = param(self, "frame_id")
        self._publish(make_image(c, "rgb8", fid), make_image(d, "16UC1", fid), self._stamp(None))
        self.index += 1

    def _tick_folder(self) -> None:
        if self.index >= len(self.frames):
            if not param(self, "loop"):
                return
            self.index = 0
        f = self.frames[self.index]
        fid = param(self, "frame_id")
        c, enc = load_image(f["color"])
        color = make_image(c, enc, fid)
        depth = None
        if f["depth"] is not None:
            d, denc = load_image(f["depth"], depth=True)
            depth = make_image(d, denc, fid)
        self._publish(color, depth, self._stamp(f["stamp_ns"]))
        self.index += 1

    def _open_bag(self) -> None:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message

        self._deserialize, self._get_message = deserialize_message, get_message
        self.reader = rosbag2_py.SequentialReader()
        self.reader.open(rosbag2_py.StorageOptions(uri=param(self, "path"), storage_id=""),
                         rosbag2_py.ConverterOptions("", ""))
        self.types = {t.name: t.type for t in self.reader.get_all_topics_and_types()}
        self._bag_t0 = None
        self._wall_t0 = None
        self._pending = None

    def _tick_bag(self) -> None:
        """Publish bag messages at their recorded timing (scaled by playback_rate)."""
        color_topic, depth_topic = param(self, "color_topic"), param(self, "depth_topic")
        wanted = {color_topic.lstrip("/"): "color", depth_topic.lstrip("/"): "depth"}
        while True:
            if self._pending is None:
                if not self.reader.has_next():
                    if param(self, "loop"):
                        self._open_bag()
                    return
                topic, data, t_ns = self.reader.read_next()
                if topic.lstrip("/") not in wanted or self.types[topic] != "sensor_msgs/msg/Image":
                    continue
                self._pending = (wanted[topic.lstrip("/")], self._deserialize(data, self._get_message(self.types[topic])), t_ns)
            kind, msg, t_ns = self._pending
            if self._bag_t0 is None:
                self._bag_t0, self._wall_t0 = t_ns, time.monotonic()
            due = self._wall_t0 + (t_ns - self._bag_t0) / 1e9 / max(param(self, "playback_rate"), 1e-6)
            if time.monotonic() < due:
                return
            original = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            msg.header.stamp = self._stamp(original)
            if kind == "color":
                self.color_pub.publish(msg)
                info = camera_info(msg.width, msg.height, param(self, "hfov_deg"), msg.header.frame_id)
                info.header.stamp = msg.header.stamp
                self.info_pub.publish(info)
                self.published += 1
            elif param(self, "publish_depth"):
                self.depth_pub.publish(msg)
            self._pending = None


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraReplay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
