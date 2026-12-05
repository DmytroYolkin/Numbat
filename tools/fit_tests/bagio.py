"""Read poses, paths and message times from rosbag2 bags (MCAP or sqlite3). Needs rosbag2_py (ROS 2).

Pose sources (``--pose`` / ``--motion`` options):
- a topic of type nav_msgs/Odometry, geometry_msgs/PoseWithCovarianceStamped or PoseStamped;
- ``tf:<parent>><child>``, e.g. ``tf:map>base_footprint``: the TF chain from /tf and /tf_static,
  composed in 2D. This is the robot's estimated pose at any time: AMCL publishes
  /amcl_pose only after it updates (every ~0.2 m of travel by default), while map→odom∘odom→base is
  continuous.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .geometry import Pose2D, compose, interpolate, yaw_from_quat

POSE_TYPES = ("nav_msgs/msg/Odometry", "geometry_msgs/msg/PoseWithCovarianceStamped",
              "geometry_msgs/msg/PoseStamped")


def _stamp(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def _pose_of(msg):
    p = msg.pose.pose if hasattr(msg.pose, "pose") else msg.pose  # Odometry / PoseWithCov vs PoseStamped
    q = p.orientation
    return p.position.x, p.position.y, yaw_from_quat(q.x, q.y, q.z, q.w)


@dataclass
class Bag:
    """All messages of the wanted topics, deserialized once."""

    path: Path
    types: dict = field(default_factory=dict)
    messages: dict = field(default_factory=lambda: defaultdict(list))  # topic -> [(bag_t, msg)]

    @classmethod
    def read(cls, path: str | Path, topics: set[str]) -> "Bag":
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message

        bag = cls(Path(path))
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id=""), rosbag2_py.ConverterOptions("", ""))
        bag.types = {t.name: t.type for t in reader.get_all_topics_and_types()}
        wanted = {t for t in topics if t in bag.types}
        classes = {t: get_message(bag.types[t]) for t in wanted}
        while reader.has_next():
            topic, data, t_ns = reader.read_next()
            if topic in wanted:
                bag.messages[topic].append((t_ns * 1e-9, deserialize_message(data, classes[topic])))
        return bag

    def require(self, topic: str) -> list:
        if topic not in self.types:
            raise SystemExit(f"error: {self.path}: topic {topic} not in the bag (has: {sorted(self.types)})")
        return self.messages[topic]

    # ------------------------------------------------------------------ poses
    def poses(self, source: str) -> list[Pose2D]:
        if source.startswith("tf:"):
            parent, _, child = source[3:].partition(">")
            return TfTree.from_bag(self).series(parent, child)
        msgs = self.require(source)
        if self.types[source] not in POSE_TYPES:
            raise SystemExit(f"error: {source} is {self.types[source]}; pose sources: {POSE_TYPES} or tf:<parent>><child>")
        out = [Pose2D(_stamp(m), *_pose_of(m)) for _, m in msgs]
        out.sort(key=lambda p: p.t)
        return out

    def paths(self, topic: str) -> list[tuple[float, list[tuple[float, float]]]]:
        """nav_msgs/Path messages as (stamp, [(x, y)]); empty paths skipped."""
        out = []
        for bag_t, m in self.require(topic):
            pts = [(ps.pose.position.x, ps.pose.position.y) for ps in m.poses]
            if pts:
                out.append((_stamp(m) or bag_t, pts))
        return sorted(out, key=lambda x: x[0])

    def times(self, topic: str) -> list[float]:
        """Receive times (Twist has no header)."""
        return [t for t, _ in self.require(topic)]


@dataclass
class TfTree:
    """2D projection of /tf + /tf_static: child -> (parent, [Pose2D of child in parent])."""

    edges: dict = field(default_factory=dict)

    @classmethod
    def from_bag(cls, bag: Bag) -> "TfTree":
        tree = cls()
        for topic in ("/tf_static", "/tf"):
            for _, m in bag.messages.get(topic, []):
                for tr in m.transforms:
                    q, v = tr.transform.rotation, tr.transform.translation
                    child, parent = tr.child_frame_id.lstrip("/"), tr.header.frame_id.lstrip("/")
                    p = Pose2D(_stamp(tr), v.x, v.y, yaw_from_quat(q.x, q.y, q.z, q.w))
                    entry = tree.edges.setdefault(child, (parent, [], topic == "/tf_static"))
                    entry[1].append(p)
        for _, series, _static in tree.edges.values():
            series.sort(key=lambda p: p.t)
        return tree

    def chain(self, parent: str, child: str) -> list[str]:
        frames = [child]
        while frames[-1] != parent:
            if frames[-1] not in self.edges:
                raise SystemExit(f"error: no TF chain {parent} -> {child} (stopped at {frames[-1]}; "
                                 f"frames: {sorted(self.edges)})")
            frames.append(self.edges[frames[-1]][0])
        return frames  # child ... parent

    def lookup(self, frames: list[str], t: float, max_gap_s: float) -> tuple[float, float, float] | None:
        acc = (0.0, 0.0, 0.0)
        for f in frames[:-1]:  # child first; compose parent-side on the left
            _parent, series, static = self.edges[f]
            p = series[-1] if static else interpolate(series, t, max_gap_s)
            if p is None:
                return None
            acc = compose((p.x, p.y, p.yaw), acc)
        return acc

    def series(self, parent: str, child: str, max_gap_s: float = 1.0) -> list[Pose2D]:
        """Pose of child in parent at every stamp of the fastest non-static edge in the chain."""
        frames = self.chain(parent, child)
        dynamic = [self.edges[f][1] for f in frames[:-1] if not self.edges[f][2]]
        if not dynamic:
            return [Pose2D(0.0, *self.lookup(frames, 0.0, max_gap_s))]
        times = [p.t for p in max(dynamic, key=len)]
        out = []
        for t in times:
            v = self.lookup(frames, t, max_gap_s)
            if v is not None:
                out.append(Pose2D(t, *v))
        return out
