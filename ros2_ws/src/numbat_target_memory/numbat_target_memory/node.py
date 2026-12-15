"""target_memory node (NAV-06): /detections + aligned depth + TF → remembered targets in `map`.

Subscribes  detections (DetectionArray, SENSOR), camera/depth/image_raw (16UC1 mm or 32FC1 m, aligned to
            colour, SENSOR), camera/color/camera_info (SENSOR)
Publishes   targets (TargetArray, LATCHED) on every change
Services    target_memory/update (UpdateTarget), target_memory/reset (Trigger)

Per detection: median depth under the mask (only 0.3–3 m counts, robot.yaml sensors.depth) at the mask
centroid → camera optical frame → map frame at the CAPTURE time (DetectionArray.header.stamp). A detection
without enough valid depth (e.g. inside the 0.3 m blind zone) adds nothing; the remembered target stays.
"""
from __future__ import annotations

import bisect
import math
import os
import sys
import threading
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from numbat_interfaces.msg import DetectionArray, Target as TargetMsg, TargetArray
from numbat_interfaces.srv import UpdateTarget

from . import core

SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST, depth=5)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
REPO_CONFIG = Path(__file__).resolve().parents[4] / "config"

DEFAULTS = {
    "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
    "detections_topic": "detections",
    "depth_topic": "camera/depth/image_raw",
    "info_topic": "camera/color/camera_info",
    "odom_topic": "/odom",
    "targets_topic": "targets",
    "map_frame": "map",
    "depth_sync_tolerance_s": 0.05,   # depth frame must be this close to the capture stamp (30 Hz → 33 ms apart)
    "depth_buffer": 30,
    "tf_timeout_s": 0.1,
    "min_mask_pixels": 10,
    "confirm_frames": 3,
    "confirm_window_s": 2.0,
    "confirm_min_span_s": 0.0,
    "merge_distance_m": 0.10,
    "max_merge_distance_m": 0.35,
    "range_assoc_slope": 0.12,
    "candidate_timeout_s": 3.0,
    "min_score": 0.40,                # ignore unsure detections
    "min_confirm_score": 0.50,        # require confident observations to appear on map
    "max_confirm_std_m": 0.12,
    "max_observation_range_m": 2.2,   # cap noisy far stereo depth (< 3.0 m hardware max)
    "max_confirm_range_m": 1.8,       # only confirm brand-new targets inside reliable range
    "max_turn_rate_radps": 0.25,      # gate turn-skewed projections during rotation
    "turn_settle_s": 0.60,            # settle window after turning stops
    "miss_demote_frames": 10,         # clear-view misses before forgetting an unattempted ghost
    "frustum_min_range_m": 0.45,
    "frustum_max_range_m": 1.35,
    "frustum_border_px": 40,
    "expire_period_s": 0.5,
}


def import_numbat_config():
    try:
        import numbat_config
    except ImportError:
        sys.path.insert(0, str(REPO_CONFIG))
        import numbat_config
    return numbat_config


def stamp_s(t: TimeMsg) -> float:
    return t.sec + t.nanosec * 1e-9


def depth_to_m(msg: Image) -> np.ndarray:
    if msg.encoding in ("16UC1", "mono16"):
        dtype, scale = np.uint16, 0.001
    elif msg.encoding == "32FC1":
        dtype, scale = np.float32, 1.0
    else:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    itemsize = np.dtype(dtype).itemsize
    arr = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, msg.step // itemsize)[:, :msg.width]
    if msg.is_bigendian != (sys.byteorder == "big"):
        arr = arr.byteswap()
    return arr.astype(np.float32) * scale


def mask_to_array(msg: Image) -> np.ndarray:
    if msg.encoding != "mono8":
        raise ValueError(f"mask must be mono8, got {msg.encoding!r}")
    arr = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width]
    return arr > 0


def quat_rotate(q, v):
    """Rotate vector v by quaternion q (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # t = 2 q_vec × v ; v' = v + w t + q_vec × t
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def quat_inv_rotate(q, v):
    """Rotate vector v by conjugate of unit quaternion q (x, y, z, w)."""
    return quat_rotate((-q[0], -q[1], -q[2], q[3]), v)


def camera_forward_yaw(q) -> float:
    """Planar yaw (rad) of the camera optical +z axis in the map frame."""
    fwd = quat_rotate(q, (0.0, 0.0, 1.0))
    return math.atan2(fwd[1], fwd[0])


def wrap_pi(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class TargetMemoryNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("target_memory", **kwargs)
        for k, v in DEFAULTS.items():
            self.declare_parameter(k, v)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        cfg = import_numbat_config().load_config(p("config_dir") or str(REPO_CONFIG))
        self.classes = set(cfg.class_names)
        depth_cfg = cfg.robot["sensors"]["depth"]
        self.min_depth, self.max_depth = float(depth_cfg["min_range_m"]), float(depth_cfg["max_range_m"])
        self.memory = core.TargetMemory(core.Params(
            confirm_frames=int(p("confirm_frames")),
            confirm_window_s=float(p("confirm_window_s")),
            confirm_min_span_s=float(p("confirm_min_span_s")),
            merge_distance_m=float(p("merge_distance_m")),
            max_merge_distance_m=float(p("max_merge_distance_m")),
            range_assoc_slope=float(p("range_assoc_slope")),
            candidate_timeout_s=float(p("candidate_timeout_s")),
            min_score=float(p("min_score")),
            min_confirm_score=float(p("min_confirm_score")),
            max_confirm_std_m=float(p("max_confirm_std_m")),
            max_observation_range_m=float(p("max_observation_range_m")),
            max_confirm_range_m=float(p("max_confirm_range_m")),
            max_turn_rate_radps=float(p("max_turn_rate_radps")),
            turn_settle_s=float(p("turn_settle_s")),
            miss_demote_frames=int(p("miss_demote_frames")),
        ))
        self._lock = threading.Lock()
        self._depth: list[tuple[float, Image]] = []      # sorted by stamp
        self._info: CameraInfo | None = None
        self._published_version = -1
        self._warned: set[str] = set()
        self._last_cam_yaw: tuple[float, float] | None = None  # (stamp, yaw_rad)
        self._odom_yaw_rate: tuple[float, float] | None = None # (stamp, wz_radps)
        self.stats = {"detections": 0, "observations": 0, "no_depth": 0, "no_tf": 0, "no_sync": 0,
                      "unknown_class": 0, "turn_gated": 0, "low_score": 0, "demoted": 0}
        self.tf = Buffer()
        self._tf_listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(TargetArray, p("targets_topic"), LATCHED)
        self.create_subscription(Image, p("depth_topic"), self._on_depth, SENSOR)
        self.create_subscription(CameraInfo, p("info_topic"), self._on_info, SENSOR)
        self.create_subscription(DetectionArray, p("detections_topic"), self._on_detections, SENSOR)
        odom_topic = str(p("odom_topic") or "").strip()
        if odom_topic:
            self.create_subscription(Odometry, odom_topic, self._on_odom, SENSOR)
        self.create_service(UpdateTarget, "target_memory/update", self._on_update)
        self.create_service(Trigger, "target_memory/reset", self._on_reset)
        self.create_timer(p("expire_period_s"), self._on_timer)
        self._publish(force=True)

    # ---------------------------------------------------------------- inputs
    def _on_info(self, msg: CameraInfo) -> None:
        self._info = msg

    def _on_odom(self, msg: Odometry) -> None:
        t = stamp_s(msg.header.stamp)
        if t <= 0.0:
            t = self.get_clock().now().nanoseconds * 1e-9
        wz = float(msg.twist.twist.angular.z)
        with self._lock:
            self._odom_yaw_rate = (t, wz)
            if self._last_cam_yaw is None or abs(t - self._last_cam_yaw[0]) <= 5.0:
                self.memory.record_motion(t, wz)

    def _on_depth(self, msg: Image) -> None:
        with self._lock:
            bisect.insort(self._depth, (stamp_s(msg.header.stamp), msg), key=lambda e: e[0])
            del self._depth[:-self.get_parameter("depth_buffer").value]

    def _depth_for(self, t: float) -> Image | None:
        with self._lock:
            if not self._depth:
                return None
            best = min(self._depth, key=lambda e: abs(e[0] - t))
        return best[1] if abs(best[0] - t) <= self.get_parameter("depth_sync_tolerance_s").value else None

    def _estimate_yaw_rate(self, t: float, q) -> float:
        yaw = camera_forward_yaw(q)
        tf_rate = 0.0
        with self._lock:
            if self._last_cam_yaw is not None:
                dt = t - self._last_cam_yaw[0]
                if 0.01 <= dt <= 1.0:
                    tf_rate = abs(wrap_pi(yaw - self._last_cam_yaw[1])) / dt
            self._last_cam_yaw = (t, yaw)
            odom_rate = 0.0
            if self._odom_yaw_rate is not None and abs(t - self._odom_yaw_rate[0]) <= 0.35:
                odom_rate = abs(self._odom_yaw_rate[1])
        return max(tf_rate, odom_rate)

    def _visible_confirmed_ids(self, depth: np.ndarray, q, tr, fx: float, fy: float, cx: float, cy: float) -> set[int]:
        h, w = depth.shape
        border = int(self.get_parameter("frustum_border_px").value)
        r_min = float(self.get_parameter("frustum_min_range_m").value)
        r_max = float(self.get_parameter("frustum_max_range_m").value)
        with self._lock:
            confirmed = [t for t in self.memory.targets.values() if t.state == core.CONFIRMED]
        visible: set[int] = set()
        for tgt in confirmed:
            # Project assumed floor height z=0.02 m into camera optical frame
            p_cam = quat_inv_rotate(q, (tgt.x - tr.x, tgt.y - tr.y, 0.02 - tr.z))
            zc = p_cam[2]
            if not (r_min <= zc <= r_max):
                continue
            u = int(round(fx * p_cam[0] / zc + cx))
            v = int(round(fy * p_cam[1] / zc + cy))
            if not (border <= u < w - border and border <= v < h - border):
                continue
            patch = depth[max(0, v - 3):min(h, v + 4), max(0, u - 3):min(w, u + 4)]
            valid = patch[np.isfinite(patch) & (patch >= self.min_depth) & (patch <= self.max_depth)]
            # Require valid depth at the projected pixel and skip if a foreground obstacle occludes the line of sight
            if valid.size < 3 or float(np.median(valid)) < zc - 0.15:
                continue
            visible.add(tgt.id)
        return visible

    def _on_detections(self, msg: DetectionArray) -> None:
        with self._lock:
            has_confirmed = any(tgt.state == core.CONFIRMED for tgt in self.memory.targets.values())
        if not msg.detections and not (has_confirmed and self.memory.p.miss_demote_frames > 0):
            return
        self.stats["detections"] += len(msg.detections)
        t = stamp_s(msg.header.stamp)
        info, depth_msg = self._info, self._depth_for(t)
        if info is None or depth_msg is None:
            self.stats["no_sync"] += len(msg.detections)
            return
        try:
            tf = self.tf.lookup_transform(self.get_parameter("map_frame").value, msg.header.frame_id,
                                          Time.from_msg(msg.header.stamp),
                                          Duration(seconds=self.get_parameter("tf_timeout_s").value))
        except TransformException as exc:
            self.stats["no_tf"] += len(msg.detections)
            self._warn_once("tf", f"no transform at capture time: {exc}")
            return
        q = (tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w)
        tr = tf.transform.translation
        yaw_rate = self._estimate_yaw_rate(t, q)
        with self._lock:
            gated = self.memory.record_motion(t, yaw_rate)
        if gated:
            self.stats["turn_gated"] += len(msg.detections)
            return

        depth = depth_to_m(depth_msg)
        if msg.image_width and depth.shape != (msg.image_height, msg.image_width):
            rows = (np.arange(msg.image_height) * depth.shape[0] / msg.image_height).astype(int)
            cols = (np.arange(msg.image_width) * depth.shape[1] / msg.image_width).astype(int)
            depth = depth[np.ix_(rows, cols)]
        fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
        changed = False
        seen_ids: set[int] = set()
        for det in msg.detections:
            if det.object_class not in self.classes:
                self.stats["unknown_class"] += 1
                self._warn_once(det.object_class, f"ignoring unknown class {det.object_class!r}")
                continue
            if det.score < self.memory.p.min_score:
                self.stats["low_score"] += 1
                continue
            m = core.mask_depth(mask_to_array(det.mask), depth, int(math.floor(det.x_min)), int(math.floor(det.y_min)),
                                self.min_depth, self.max_depth, self.get_parameter("min_mask_pixels").value)
            if m is None:
                self.stats["no_depth"] += 1
                continue
            u, v, z, pix = m
            pc = core.back_project(u, v, z, fx, fy, cx, cy)
            r = quat_rotate(q, pc)
            obs = core.Observation(det.object_class, tr.x + r[0], tr.y + r[1], t,
                                   core.longest_side_mm(pix, fx, fy, cx, cy), det.score, range_m=z)
            with self._lock:
                tgt = self.memory.observe(obs)
                if tgt is not None:
                    changed = True
                    seen_ids.add(tgt.id)
                    self.stats["observations"] += 1
        if self.memory.p.miss_demote_frames > 0 and has_confirmed:
            visible_ids = self._visible_confirmed_ids(depth, q, tr, fx, fy, cx, cy)
            if visible_ids:
                with self._lock:
                    removed = self.memory.apply_frustum_misses(seen_ids, visible_ids, t)
                if removed:
                    self.stats["demoted"] += len(removed)
                    changed = True
        if changed:
            self._publish()

    def _warn_once(self, key: str, text: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.get_logger().warn(text)

    # ---------------------------------------------------------------- services / timer
    def _on_update(self, req: UpdateTarget.Request, res: UpdateTarget.Response) -> UpdateTarget.Response:
        with self._lock:
            res.success, res.reason = self.memory.update(req.target_id, req.state, req.increment_attempts)
        self._publish()
        return res

    def _on_reset(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        with self._lock:
            self.memory.reset()
        self._publish()
        res.success, res.message = True, "target memory cleared"
        return res

    def _on_timer(self) -> None:
        with self._lock:
            self.memory.expire(self.get_clock().now().nanoseconds * 1e-9)
        self._publish()

    def _publish(self, force: bool = False) -> None:
        with self._lock:
            if not force and self.memory.version == self._published_version:
                return
            self._published_version = self.memory.version
            targets = self.memory.snapshot()
        msg = TargetArray()
        msg.header.frame_id = self.get_parameter("map_frame").value
        msg.header.stamp = self.get_clock().now().to_msg()
        for t in targets:
            m = TargetMsg(id=t.id, object_class=t.object_class, state=t.state, attempts=min(t.attempts, 255),
                          observations=min(t.observations, 65535), position_std_m=t.position_std_m, size_mm=t.size_mm)
            m.pose.header.frame_id = msg.header.frame_id
            m.pose.header.stamp = msg.header.stamp
            m.pose.pose.position.x, m.pose.pose.position.y = t.x, t.y
            m.pose.pose.orientation.w = 1.0
            sec = int(t.last_seen)
            m.last_seen = TimeMsg(sec=sec, nanosec=int((t.last_seen - sec) * 1e9))
            msg.targets.append(m)
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TargetMemoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
