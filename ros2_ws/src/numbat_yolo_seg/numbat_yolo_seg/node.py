"""yolo_seg ROS 2 node (#41, PER-02, SYS-01).

Subscribes to the base colour camera image (SENSOR QoS), runs instance segmentation
at up to ``rate_hz``, and publishes ``numbat_interfaces/msg/DetectionArray`` on
``/detections`` with ``header.stamp`` equal to the source image capture stamp.
The ``yolo_seg/set_paused`` service stops inference and unloads the backend when
paused (e.g. during VLA phases 4–5 to free GPU memory on the Jetson).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_srvs.srv import SetBool

from numbat_interfaces.msg import Detection, DetectionArray

from .backends import DetectorBackend, RawDetection, create_backend

SENSOR = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
)
REPO = Path(__file__).resolve().parents[4]

DEFAULTS = {
    "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
    "image_topic": "camera/color/image_raw",
    "detections_topic": "detections",
    "pause_service": "yolo_seg/set_paused",
    "backend": "mock",
    "model_name": "",
    "weights_path": "",
    "rate_hz": 0.0,            # <= 0 uses perception.rate_hz from config/models.yaml
    "conf_threshold": 0.25,
    "start_paused": False,
    "unload_on_pause": True,
}


def _import_config():
    try:
        return __import__("numbat_config")
    except ImportError:
        sys.path.insert(0, str(REPO / "config"))
        return __import__("numbat_config")


def image_to_rgb(msg: Image) -> np.ndarray:
    """Convert an ``rgb8`` or ``bgr8`` ROS Image message into an HxWx3 uint8 RGB array."""
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"unsupported image encoding {msg.encoding!r} (expected rgb8 or bgr8)")
    arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    arr = arr.reshape(msg.height, msg.width, 3)
    return arr[:, :, ::-1].copy() if msg.encoding == "bgr8" else arr


def mask_to_image(mask: np.ndarray, header) -> Image:
    """Pack a mono8 H_box x W_box mask into a ``sensor_msgs/Image``."""
    arr = np.ascontiguousarray(mask, dtype=np.uint8)
    out = Image()
    out.header = header
    out.height, out.width = int(arr.shape[0]), int(arr.shape[1])
    out.encoding = "mono8"
    out.is_bigendian = 0
    out.step = out.width
    out.data = arr.tobytes()
    return out


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class YoloSegNode(Node):
    """ROS 2 node wrapping a lazy YOLO-seg backend with pause/resume and rate limiting."""

    def __init__(self, backend_override: DetectorBackend | None = None, **kwargs) -> None:
        super().__init__("yolo_seg", **kwargs)
        for key, value in DEFAULTS.items():
            self.declare_parameter(key, value)
        p = lambda name: self.get_parameter(name).value  # noqa: E731

        cfg = _import_config().load_config(p("config_dir") or str(REPO / "config"))
        self.class_names = [c["name"] for c in cfg.classes]
        self.class_by_index = {int(c["yolo_class_index"]): c["name"] for c in cfg.classes}
        perception_cfg = cfg.models["perception"]
        self.input_px = int(perception_cfg["input_px"])
        configured_rate = float(p("rate_hz"))
        self.rate_hz = configured_rate if configured_rate > 0.0 else float(perception_cfg["rate_hz"])
        self._min_period_s = 1.0 / self.rate_hz if self.rate_hz > 0.0 else 0.0

        selected = perception_cfg.get("selected", "TBD")
        baseline = perception_cfg["candidates"][0]["name"]
        self.model_name = p("model_name") or (baseline if selected == "TBD" else selected)

        self._lock = threading.Lock()
        self._paused = bool(p("start_paused"))
        self._unload_on_pause = bool(p("unload_on_pause"))
        self._last_infer_mono = -math.inf
        self._backend: DetectorBackend | None = backend_override
        self._backend_kind = str(p("backend"))
        self._weights_path = str(p("weights_path"))
        self.latencies_ms: list[float] = []

        cb = ReentrantCallbackGroup()
        self.pub = self.create_publisher(DetectionArray, p("detections_topic"), SENSOR)
        self.sub = self.create_subscription(Image, p("image_topic"), self._on_image, SENSOR, callback_group=cb)
        self.pause_srv = self.create_service(SetBool, p("pause_service"), self._on_set_paused, callback_group=cb)
        self.get_logger().info(
            f"yolo_seg ready: backend={self._backend_kind}, model={self.model_name}, "
            f"rate<={self.rate_hz:.1f} Hz, paused={self._paused}"
        )

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def _ensure_backend(self) -> DetectorBackend:
        if self._backend is None:
            self._backend = create_backend(
                self._backend_kind,
                class_names=self.class_names,
                class_by_index=self.class_by_index,
                model_name=self.model_name,
                weights_path=self._weights_path,
                input_px=self.input_px,
            )
        return self._backend

    def _on_set_paused(self, req: SetBool.Request, res: SetBool.Response) -> SetBool.Response:
        with self._lock:
            self._paused = bool(req.data)
            if self._paused and self._unload_on_pause and self._backend is not None:
                self._backend.unload()
        state = "paused" if self._paused else "resumed"
        self.get_logger().info(f"yolo_seg {state}")
        res.success = True
        res.message = state
        return res

    def _on_image(self, msg: Image) -> None:
        now_mono = time.monotonic()
        with self._lock:
            if self._paused:
                return
            if self._min_period_s > 0.0 and (now_mono - self._last_infer_mono) < self._min_period_s:
                return
            self._last_infer_mono = now_mono
            backend = self._ensure_backend()
            conf = float(self.get_parameter("conf_threshold").value)

            try:
                rgb = image_to_rgb(msg)
            except ValueError as exc:
                self.get_logger().error(f"bad image: {exc}")
                return

            t0 = time.perf_counter()
            raw_dets = backend.infer(rgb, conf)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            if self._paused:
                return

        out = self._build_detection_array(msg, raw_dets, backend.model_label, infer_ms)
        capture_ns = stamp_ns(msg.header.stamp)
        now_ros_ns = self.get_clock().now().nanoseconds
        latency_ms = (now_ros_ns - capture_ns) / 1e6
        self.latencies_ms.append(latency_ms)
        self.pub.publish(out)
        self.get_logger().info(
            f"detections: {len(out.detections)} objects, infer={infer_ms:.1f} ms, "
            f"capture->detection={latency_ms:.1f} ms"
        )

    def _build_detection_array(self, msg: Image, raw_dets: list[RawDetection],
                               model_label: str, infer_ms: float) -> DetectionArray:
        out = DetectionArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = msg.header.frame_id
        out.image_width = int(msg.width)
        out.image_height = int(msg.height)
        out.model = model_label
        out.inference_ms = float(infer_ms)
        valid_classes = set(self.class_names)
        for d in raw_dets:
            if d.object_class not in valid_classes:
                continue
            x_min = max(0.0, min(float(msg.width), float(d.x_min)))
            y_min = max(0.0, min(float(msg.height), float(d.y_min)))
            x_max = max(x_min, min(float(msg.width), float(d.x_max)))
            y_max = max(y_min, min(float(msg.height), float(d.y_max)))
            det = Detection()
            det.object_class = d.object_class
            det.score = float(d.score)
            det.x_min = x_min
            det.y_min = y_min
            det.x_max = x_max
            det.y_max = y_max
            det.mask = mask_to_image(d.mask, msg.header)
            out.detections.append(det)
        return out


def main(args=None) -> None:
    rclpy.init(args=args)
    node = YoloSegNode()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if node._backend is not None:
            node._backend.unload()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
