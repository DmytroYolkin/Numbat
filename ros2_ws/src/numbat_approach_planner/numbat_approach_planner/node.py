"""approach_planner node: `approach_pose` service (numbat_interfaces/srv/ApproachPose, NAV-11).

Inputs : /map (latched) or a Nav2 costmap topic, /targets (latched), TF map → base_footprint.
Output : the parking pose in the service response; also latched on approach_planner/pose for RViz.
Geometry: pick zone and footprint from config/robot.yaml (DEC-010); `pick_zone_override` (flat
[x0, y0, x1, y1, ...]) exists only for mock runs while the measured zone is still TBD (#21).
"""
from __future__ import annotations

import math
import os
import sys
import threading
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

from numbat_interfaces.msg import Target, TargetArray
from numbat_interfaces.srv import ApproachPose

from . import core

LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)

DEFAULTS = {
    "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
    "map_topic": "map",
    "costmap_topic": "",            # e.g. global_costmap/costmap; empty = static map only
    "targets_topic": "targets",
    "map_frame": "map",
    "robot_frame": "base_footprint",
    "tf_timeout_s": 0.3,
    "margin_m": 0.10,
    "object_margin_m": 0.05,
    "other_object_radius_m": 0.06,
    "target_clear_radius_m": 0.06,
    "clearance_cap_m": 0.30,
    "headings": 36,
    "min_side_change_deg": 90.0,
    "occupied_threshold": 65,
    "unknown_is_occupied": True,
    "footprint_x_offset_m": 0.0,    # base_footprint → centre of the base rectangle (x forward)
    "pick_zone_override": [0.0],    # [0.0] = unset → config/robot.yaml arm.pick_zone_polygon_m
}


def yaw_to_quat(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


REPO_CONFIG = Path(__file__).resolve().parents[4] / "config"   # src checkout (colcon --symlink-install)


def import_numbat_config():
    """numbat_config from the environment, else from the repo checkout (as the other numbat nodes)."""
    try:
        import numbat_config
    except ImportError:
        sys.path.insert(0, str(REPO_CONFIG))
        import numbat_config
    return numbat_config


def load_geometry(config_dir: str, override: list[float], x_offset: float) -> tuple[list, core.Footprint, int]:
    """(pick zone, footprint, max attempts) from config; raises ConfigError if a needed value is TBD."""
    load_config = import_numbat_config().load_config

    cfg = load_config(config_dir or None)
    if len(override) >= 6:
        if len(override) % 2:
            raise ValueError("pick_zone_override needs x, y pairs")
        zone = [(override[i], override[i + 1]) for i in range(0, len(override), 2)]
    else:
        zone = [tuple(p) for p in cfg.require("robot", "arm", "pick_zone_polygon_m")]
    fp_mm = cfg.robot["platform"]["footprint_mm"]
    footprint = core.Footprint.centred(fp_mm["length"] / 1000, fp_mm["width"] / 1000, x_offset)
    max_attempts = 1 + int(cfg.require("robot", "navigation", "max_repark_attempts"))
    return zone, footprint, max_attempts


class ApproachPlanner(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("approach_planner", **kwargs)
        for k, v in DEFAULTS.items():
            self.declare_parameter(k, v)
        p = self.get_parameter
        config_dir = p("config_dir").value or str(REPO_CONFIG)
        zone, footprint, max_attempts = load_geometry(config_dir, list(p("pick_zone_override").value),
                                                      p("footprint_x_offset_m").value)
        self.params = core.Params(pick_zone=zone, footprint=footprint, margin_m=p("margin_m").value,
                                  object_margin_m=p("object_margin_m").value,
                                  other_object_radius_m=p("other_object_radius_m").value,
                                  target_clear_radius_m=p("target_clear_radius_m").value,
                                  clearance_cap_m=p("clearance_cap_m").value, headings=p("headings").value,
                                  min_side_change_deg=p("min_side_change_deg").value, max_attempts=max_attempts)
        self._lock = threading.Lock()
        self._grid: core.Grid | None = None
        self._targets: dict[int, Target] = {}
        self._yaws: dict[int, list[float]] = {}   # target id → headings used by earlier attempts
        self.tf = Buffer()
        self._tf_listener = TransformListener(self.tf, self)
        topic = p("costmap_topic").value or p("map_topic").value
        self.create_subscription(OccupancyGrid, topic, self._on_grid, LATCHED)
        self.create_subscription(TargetArray, p("targets_topic").value, self._on_targets, LATCHED)
        self.pose_pub = self.create_publisher(PoseStamped, "approach_planner/pose", LATCHED)
        self.create_service(ApproachPose, "approach_pose", self._on_request)
        self.get_logger().info(f"approach_planner: grid from '{topic}', pick zone {zone}, "
                               f"max {max_attempts - 1} re-parks")

    def _on_grid(self, msg: OccupancyGrid) -> None:
        g = core.grid_from_occupancy(msg.info.width, msg.info.height, msg.info.resolution,
                                     (msg.info.origin.position.x, msg.info.origin.position.y), msg.data,
                                     occupied_threshold=self.get_parameter("occupied_threshold").value,
                                     unknown_is_occupied=self.get_parameter("unknown_is_occupied").value)
        with self._lock:
            self._grid = g

    def _on_targets(self, msg: TargetArray) -> None:
        with self._lock:
            self._targets = {t.id: t for t in msg.targets}

    def _robot_xy(self) -> tuple[float, float] | None:
        try:
            t = self.tf.lookup_transform(self.get_parameter("map_frame").value, self.get_parameter("robot_frame").value,
                                         Time(), Duration(seconds=self.get_parameter("tf_timeout_s").value))
        except TransformException as exc:
            self.get_logger().warn(f"no robot pose ({exc}); reachability not checked")
            return None
        return t.transform.translation.x, t.transform.translation.y

    def _on_request(self, req: ApproachPose.Request, res: ApproachPose.Response) -> ApproachPose.Response:
        with self._lock:
            grid, targets = self._grid, dict(self._targets)
        if grid is None:
            res.success, res.reason = False, "no map received"
            return res
        target = targets.get(req.target_id)
        if target is None:
            res.success, res.reason = False, f"unknown target {req.target_id}"
            return res
        if req.attempt == 0:
            self._yaws[req.target_id] = []
        previous = self._yaws.setdefault(req.target_id, [])
        others = [(t.pose.pose.position.x, t.pose.pose.position.y) for t in targets.values()
                  if t.id != req.target_id and t.state != Target.STATE_DONE]
        r = core.select_pose(grid, (target.pose.pose.position.x, target.pose.pose.position.y), self.params,
                             robot=self._robot_xy(), previous_yaws=previous, other_objects=others,
                             attempt=req.attempt)
        res.success, res.reason = r.success, r.reason
        if r.success:
            previous.append(r.yaw)
            res.pose.header.frame_id = self.get_parameter("map_frame").value
            res.pose.header.stamp = self.get_clock().now().to_msg()
            res.pose.pose.position.x, res.pose.pose.position.y = r.x, r.y
            res.pose.pose.orientation = yaw_to_quat(r.yaw)
            self.pose_pub.publish(res.pose)
            self.get_logger().info(f"target {req.target_id} attempt {req.attempt}: pose ({r.x:.2f}, {r.y:.2f}, "
                                   f"{math.degrees(r.yaw):.0f}°), clearance {r.clearance_m:.2f} m")
        else:
            self.get_logger().warn(f"target {req.target_id} attempt {req.attempt}: {r.reason}")
        return res


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ApproachPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
