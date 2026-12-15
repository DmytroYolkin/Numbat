"""RViz markers for the objects target_memory holds, and for the stations (#204).

Subscribes  targets (TargetArray, LATCHED)
Publishes   targets/markers (visualization_msgs/MarkerArray, LATCHED): on every targets message a DELETEALL
            followed by one body marker + one text label per target, plus one marker per station with a
            measured pose in config/arena.yaml (boxes 1–4, home).

Colour = class (fixed palette, colour is never a sorting key — it is only for people); faded = candidate,
full = confirmed, grey = done, red outline text = unresolved. Label: "screwdriver → box 1 · confirmed · 7 obs".
"""
from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from numbat_interfaces.msg import TargetArray

LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)

# RGB per class (for people only)
PALETTE = {
    "screwdriver": (1.00, 0.45, 0.10),
    "eraser": (0.90, 0.30, 0.75),
    "glue_stick": (0.15, 0.50, 1.00),
    "small_block": (0.20, 0.75, 0.25),
}
UNKNOWN_RGB = (0.7, 0.7, 0.7)
BODY = {  # marker type, scale (m): rough object size on the floor
    "screwdriver": (Marker.CYLINDER, (0.06, 0.06, 0.03)),
    "eraser": (Marker.CUBE, (0.09, 0.03, 0.015)),
    "glue_stick": (Marker.CYLINDER, (0.03, 0.03, 0.11)),
    "small_block": (Marker.CUBE, (0.03, 0.03, 0.03)),
}


def class_boxes(objects_cfg: dict | None) -> dict[str, int]:
    if not objects_cfg:
        return {}
    return {c["name"]: int(c["box"]) for c in objects_cfg.get("classes", [])}


def colour(cls: str, state: str) -> ColorRGBA:
    r, g, b = PALETTE.get(cls, UNKNOWN_RGB)
    a = 1.0
    if state == "candidate":
        a = 0.35
    elif state == "done":
        r = g = b = 0.55
        a = 0.6
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


def label(t, boxes: dict[str, int]) -> str:
    box = boxes.get(t.object_class)
    to_box = f" → box {box}" if box else ""
    extra = f" · {t.attempts} fail" if t.attempts else ""
    size = f" · {t.size_mm:.0f} mm" if t.object_class == "small_block" and math.isfinite(t.size_mm) else ""
    return f"#{t.id} {t.object_class}{to_box} · {t.state} · {t.observations} obs{extra}{size}"


def targets_to_markers(msg: TargetArray, boxes: dict[str, int], stations: list[dict] | None = None,
                       *, show_candidates: bool = True) -> MarkerArray:
    out = MarkerArray()
    clear = Marker()
    clear.header = msg.header
    clear.action = Marker.DELETEALL
    out.markers.append(clear)
    frame = msg.header.frame_id or "map"
    for t in msg.targets:
        if not show_candidates and t.state == "candidate":
            continue
        kind, (sx, sy, sz) = BODY.get(t.object_class, (Marker.SPHERE, (0.05, 0.05, 0.05)))
        body = Marker()
        body.header.frame_id, body.header.stamp = frame, msg.header.stamp
        body.ns, body.id, body.type, body.action = "targets", int(t.id), kind, Marker.ADD
        body.pose = t.pose.pose
        body.pose.position.z = sz / 2
        body.scale.x, body.scale.y, body.scale.z = sx, sy, sz
        body.color = colour(t.object_class, t.state)
        out.markers.append(body)
        if t.state != "candidate" and math.isfinite(t.position_std_m) and t.position_std_m > 0:
            ring = Marker()
            ring.header = body.header
            ring.ns, ring.id, ring.type, ring.action = "target_spread", int(t.id), Marker.CYLINDER, Marker.ADD
            ring.pose.position = Point(x=t.pose.pose.position.x, y=t.pose.pose.position.y, z=0.001)
            ring.pose.orientation.w = 1.0
            d = 2 * float(t.position_std_m)
            ring.scale.x = ring.scale.y = d
            ring.scale.z = 0.002
            ring.color = colour(t.object_class, t.state)
            ring.color.a = 0.2
            out.markers.append(ring)
        text = Marker()
        text.header = body.header
        text.ns, text.id, text.type, text.action = "target_labels", int(t.id), Marker.TEXT_VIEW_FACING, Marker.ADD
        text.pose.position = Point(x=t.pose.pose.position.x, y=t.pose.pose.position.y, z=sz + 0.08)
        text.pose.orientation.w = 1.0
        text.scale.z = 0.06
        text.text = label(t, boxes)
        text.color = ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0) if t.state == "unresolved" else ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        out.markers.append(text)
    for i, st in enumerate(stations or []):
        p = st.get("pose") or {}
        if not all(isinstance(p.get(k), (int, float)) for k in ("x_m", "y_m", "yaw_deg")):
            continue
        box = Marker()
        box.header.frame_id, box.header.stamp = "map", msg.header.stamp
        box.ns, box.id, box.type, box.action = "stations", i, Marker.CUBE, Marker.ADD
        box.pose.position = Point(x=float(p["x_m"]), y=float(p["y_m"]), z=0.04)
        yaw = math.radians(float(p["yaw_deg"]))
        box.pose.orientation.z, box.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        box.scale.x, box.scale.y, box.scale.z = (0.195, 0.142, 0.08) if st.get("box") else (0.3, 0.3, 0.01)
        box.color = ColorRGBA(r=0.15, g=0.25, b=0.8, a=0.5) if st.get("box") == 4 else ColorRGBA(r=0.85, g=0.85, b=0.85, a=0.5)
        out.markers.append(box)
        name = Marker()
        name.header = box.header
        name.ns, name.id, name.type, name.action = "station_labels", i, Marker.TEXT_VIEW_FACING, Marker.ADD
        name.pose.position = Point(x=float(p["x_m"]), y=float(p["y_m"]), z=0.15)
        name.pose.orientation.w = 1.0
        name.scale.z = 0.08
        name.text = f"box {st['box']}" if st.get("box") else st["name"]
        name.color = ColorRGBA(r=1.0, g=1.0, b=0.4, a=1.0)
        out.markers.append(name)
    return out


class TargetMarkers(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("target_markers", **kwargs)
        self.declare_parameter("show_stations", True)
        self.declare_parameter("show_candidates", False)
        self.declare_parameter("config_dir", "")
        self.boxes: dict[str, int] = {}
        self.stations: list[dict] = []
        try:
            from .node import REPO_CONFIG, import_numbat_config
            cfg = import_numbat_config().load_config(self.get_parameter("config_dir").value or str(REPO_CONFIG))
            self.boxes = class_boxes(cfg.objects)
            if self.get_parameter("show_stations").value:
                self.stations = list(cfg.arena["stations"])
        except Exception as e:     # markers still work without the config (no box numbers)
            self.get_logger().warn(f"config not loaded ({e}); labels without box numbers")
        self.pub = self.create_publisher(MarkerArray, "targets/markers", LATCHED)
        self.create_subscription(TargetArray, "targets", self._on_targets, LATCHED)
        self.get_logger().info("target_markers ready: targets → targets/markers")

    def _on_targets(self, msg: TargetArray) -> None:
        show_cands = bool(self.get_parameter("show_candidates").value)
        self.pub.publish(targets_to_markers(msg, self.boxes, self.stations, show_candidates=show_cands))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TargetMarkers()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
