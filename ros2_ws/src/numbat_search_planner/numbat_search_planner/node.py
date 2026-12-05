"""search_planner node: `next_lookout` service (numbat_interfaces/srv/NextLookout, NAV-05).

Inputs  /map (latched), /detections (each processed frame marks what the camera saw from the robot's
        pose at the capture time; no frames while YOLO is paused → nothing is marked), TF map → base_footprint.
Output  NextLookout response; search_planner/coverage (OccupancyGrid, latched; RViz: 0 = seen floor,
        60 = unseen floor, 100 = obstacle, -1 = unknown/unviewable) and search_planner/lookout (PoseStamped).
View    min range + horizontal FoV from robot.yaml sensors.depth; max range = smallest
        models.yaml perception.detection_range_m of the requested classes (small blocks closer).
"""
from __future__ import annotations

import math
import os
import sys
import threading
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from numbat_interfaces.msg import DetectionArray
from numbat_interfaces.srv import NextLookout

from . import core

SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST, depth=5)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
REPO_CONFIG = Path(__file__).resolve().parents[4] / "config"

DEFAULTS = {
    "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
    "map_topic": "map",
    "detections_topic": "detections",
    "map_frame": "map",
    "robot_frame": "base_footprint",
    "tf_timeout_s": 0.2,
    "mark_period_s": 0.2,          # at most 5 coverage updates per second
    "lookout_spacing_m": 0.25,
    "k_nearest": 15,
    "margin_m": 0.10,
    "camera_x_m": 0.0,             # camera ahead of base_footprint (measured in #19/#21)
    "occupied_threshold": 65,
    "fallback_range_m": 0.0,       # > 0: used where detection_range_m is TBD (mock runs only)
}


def import_numbat_config():
    try:
        import numbat_config
    except ImportError:
        sys.path.insert(0, str(REPO_CONFIG))
        import numbat_config
    return numbat_config


def quat_yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class SearchPlanner(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("search_planner", **kwargs)
        for k, v in DEFAULTS.items():
            self.declare_parameter(k, v)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        nc = import_numbat_config()
        cfg = nc.load_config(p("config_dir") or str(REPO_CONFIG))
        depth = cfg.robot["sensors"]["depth"]
        self.min_range, self.hfov = float(depth["min_range_m"]), float(depth["fov_deg"]["horizontal"])
        fp = cfg.robot["platform"]["footprint_mm"]
        self.robot_radius = min(fp["length"], fp["width"]) / 2000.0
        ranges = cfg.models["perception"].get("detection_range_m", {})
        self.ranges: dict[str, float] = {}
        fallback = float(p("fallback_range_m"))
        missing = []
        for cls in cfg.class_names:
            v = ranges.get(cls, "TBD")
            if nc.is_tbd(v):
                if fallback > 0:
                    self.ranges[cls] = fallback
                else:
                    missing.append(cls)
            else:
                self.ranges[cls] = float(v)
        if missing:
            raise nc.ConfigError([f"Value needed but still TBD: models.yaml: perception.detection_range_m.{c}"
                                  for c in missing])
        if fallback > 0 and len(self.ranges) and any(nc.is_tbd(ranges.get(c, "TBD")) for c in cfg.class_names):
            self.get_logger().warn(f"detection_range_m TBD: using fallback_range_m {fallback} m (mock only)")
        self._lock = threading.Lock()
        self.cov: core.Coverage | None = None
        self._view = core.View(self.min_range, max(self.ranges.values()), self.hfov, p("camera_x_m"))
        self._last_mark = -1e9
        self.marks = 0
        self.tf = Buffer()
        self._tf_listener = TransformListener(self.tf, self)
        self.cov_pub = self.create_publisher(OccupancyGrid, "search_planner/coverage", LATCHED)
        self.lookout_pub = self.create_publisher(PoseStamped, "search_planner/lookout", LATCHED)
        self.create_subscription(OccupancyGrid, p("map_topic"), self._on_map, LATCHED)
        self.create_subscription(DetectionArray, p("detections_topic"), self._on_frame, SENSOR)
        self.create_service(NextLookout, "next_lookout", self._on_request)
        self._map_msg: OccupancyGrid | None = None

    def _params(self) -> core.Params:
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        return core.Params(view=self._view, robot_radius_m=self.robot_radius, margin_m=p("margin_m"),
                           lookout_spacing_m=p("lookout_spacing_m"), k_nearest=p("k_nearest"))

    def view_for(self, classes: list[str]) -> core.View:
        known = [self.ranges[c] for c in classes if c in self.ranges]
        rng = min(known) if known else min(self.ranges.values())
        return core.View(self.min_range, rng, self.hfov, self.get_parameter("camera_x_m").value)

    def _on_map(self, msg: OccupancyGrid) -> None:
        data = np.asarray(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        g = core.Grid(data, msg.info.resolution, msg.info.origin.position.x, msg.info.origin.position.y,
                      self.get_parameter("occupied_threshold").value)
        with self._lock:
            self._map_msg = msg
            if self.cov is None:
                self.cov = core.Coverage(g, self._params())
            else:
                self.cov.set_grid(g)

    def _pose(self, stamp=None) -> tuple[float, float, float] | None:
        try:
            t = self.tf.lookup_transform(self.get_parameter("map_frame").value, self.get_parameter("robot_frame").value,
                                         Time.from_msg(stamp) if stamp is not None else Time(),
                                         Duration(seconds=self.get_parameter("tf_timeout_s").value))
        except TransformException:
            return None
        return t.transform.translation.x, t.transform.translation.y, quat_yaw(t.transform.rotation)

    def _on_frame(self, msg: DetectionArray) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.cov is None or now - self._last_mark < self.get_parameter("mark_period_s").value:
            return
        pose = self._pose(msg.header.stamp)
        if pose is None:
            return
        with self._lock:
            self.cov.mark(*pose)
            self._last_mark = now
            self.marks += 1
        self._publish_coverage(pose)

    def _on_request(self, req: NextLookout.Request, res: NextLookout.Response) -> NextLookout.Response:
        if self.cov is None:
            self.get_logger().error("next_lookout: no map yet")
            res.has_lookout, res.coverage_ratio = False, float("nan")
            return res
        pose = self._pose()
        if pose is None:
            self.get_logger().error("next_lookout: no robot pose")
            res.has_lookout, res.coverage_ratio = False, float("nan")
            return res
        with self._lock:
            if req.reset_coverage:
                self._view = self.view_for(list(req.object_classes))
                self.cov.p = self._params()
                self.cov.reset()
                self.cov.mark(*pose)          # what the robot sees right now counts
            nxt = self.cov.next_lookout(pose[:2])
            res.coverage_ratio = self.cov.ratio(pose[:2])
        res.has_lookout = nxt is not None
        res.pose.header.frame_id = self.get_parameter("map_frame").value
        res.pose.header.stamp = self.get_clock().now().to_msg()
        if nxt is not None:
            res.pose.pose.position.x, res.pose.pose.position.y = nxt[0], nxt[1]
            res.pose.pose.orientation = Quaternion(x=0.0, y=0.0, z=math.sin(nxt[2] / 2), w=math.cos(nxt[2] / 2))
            self.lookout_pub.publish(res.pose)
        self.get_logger().info(f"next_lookout: coverage {res.coverage_ratio:.1%}, "
                               + (f"lookout ({nxt[0]:.2f}, {nxt[1]:.2f})" if nxt else "all reachable floor checked"))
        self._publish_coverage(pose)
        return res

    def _publish_coverage(self, pose) -> None:
        with self._lock:
            if self.cov is None or self._map_msg is None:
                return
            g, seen, unv = self.cov.grid, self.cov.seen.copy(), self.cov.unviewable.copy()
            floor = self.cov.floor(pose[:2])
            info = self._map_msg.info
        out = np.full(g.data.shape, -1, dtype=np.int8)
        out[g.blocked & (g.data >= 0)] = 100
        out[floor & ~seen] = 60
        out[floor & seen] = 0
        out[unv] = -1
        msg = OccupancyGrid()
        msg.header.frame_id = self.get_parameter("map_frame").value
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info = info
        msg.data = out.ravel().tolist()
        self.cov_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SearchPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
