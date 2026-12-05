"""Synthetic fit-test scenarios with known errors, as pose series and as rosbags (tests, demo).

Every scenario returns (series/messages, expected) so a test can compare the tool's output with
the error that was put in. Bag writing needs rosbag2_py; the series do not.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

from .geometry import Pose2D, compose, wrap

# ------------------------------------------------------------------ synthetic arena

ARENA_MARKS = [(str(i), Pose2D(0.0, 0.4 + 0.35 * i, 0.5 + 0.3 * (i % 3), math.radians(30 * i - 150)))
               for i in range(1, 11)]
ARENA_DOCKING = [("home", Pose2D(0.0, 0.5, 3.4, math.radians(90))),
                 ("box_1", Pose2D(0.0, 1.0, 3.5, math.radians(90))),
                 ("box_2", Pose2D(0.0, 1.7, 3.5, math.radians(90))),
                 ("box_3", Pose2D(0.0, 2.4, 3.5, math.radians(90))),
                 ("box_4", Pose2D(0.0, 3.1, 3.5, math.radians(90)))]


def write_arena(repo_config: Path, out_dir: Path) -> Path:
    """Copy of the repo's arena.yaml with the synthetic floor marks and docking poses filled in."""
    import yaml

    arena = yaml.safe_load((repo_config / "arena.yaml").read_text())
    pose = lambda p: {"x_m": round(p.x, 4), "y_m": round(p.y, 4), "yaw_deg": round(math.degrees(p.yaw), 3)}  # noqa: E731
    for m, (_, p) in zip(arena["floor_marks"], ARENA_MARKS):
        m["pose"] = pose(p)
    by_name = dict(ARENA_DOCKING)
    for s in arena["stations"]:
        s["docking_pose"] = pose(by_name[s["name"]])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "arena.yaml").write_text(yaml.safe_dump(arena, sort_keys=False))
    return out_dir


# ------------------------------------------------------------------ trajectories


def _drive(points: Sequence[Pose2D], *, hz: float, speed: float, dwell_s: float, t0: float = 100.0,
           offsets: Sequence[tuple[float, float, float]] | None = None) -> list[Pose2D]:
    """Drive straight between targets at `speed`, turn in place, stand dwell_s at each target.
    offsets[k] = (dx, dy, dyaw) added to the pose while standing at target k (the estimate's error)."""
    out, t = [], t0
    cur = Pose2D(t, 0.2, 0.2, 0.0)
    dt = 1.0 / hz
    for k, target in enumerate(points):
        heading = math.atan2(target.y - cur.y, target.x - cur.x)
        n = max(1, int(cur.dist(target) / speed * hz))
        for i in range(n):  # straight segment
            f = (i + 1) / n
            out.append(Pose2D(t, cur.x + f * (target.x - cur.x), cur.y + f * (target.y - cur.y), heading))
            t += dt
        m = max(1, int(abs(math.degrees(wrap(target.yaw - heading))) / 30.0 * hz))  # turn at 30 °/s
        for i in range(m):
            out.append(Pose2D(t, target.x, target.y, wrap(heading + (i + 1) / m * wrap(target.yaw - heading))))
            t += dt
        dx, dy, dyaw = offsets[k] if offsets else (0.0, 0.0, 0.0)
        for _ in range(int(dwell_s * hz)):
            out.append(Pose2D(t, target.x + dx, target.y + dy, wrap(target.yaw + dyaw)))
            t += dt
        cur = Pose2D(t, target.x + dx, target.y + dy, wrap(target.yaw + dyaw))
    return out


def stops_scenario(targets: Sequence[tuple[str, Pose2D]], errors_cm_deg: Sequence[tuple[float, float]],
                   hz: float = 50.0):
    """Robot stops at each target; the estimate there is off by (cm along +x, deg). Returns (series, expected)."""
    offsets = [(cm / 100.0, 0.0, math.radians(deg)) for cm, deg in errors_cm_deg]
    series = _drive([p for _, p in targets], hz=hz, speed=0.25, dwell_s=3.0, offsets=offsets)
    expected = [{"target": tid, "err_cm": cm, "err_deg": deg} for (tid, _), (cm, deg) in zip(targets, errors_cm_deg)]
    return series, expected


def loop_scenario(end_error_m: float, hz: float = 50.0, side_m: float = 2.5, speed: float = 0.25):
    """Closed square loop of 4 × side_m. The pose drifts linearly to end_error_m (along +y) at the end."""
    corners = [(0.5, 0.5), (0.5 + side_m, 0.5), (0.5 + side_m, 0.5 + side_m), (0.5, 0.5 + side_m), (0.5, 0.5)]
    pts = []
    for (x1, y1), (x2, y2) in zip(corners, corners[1:]):
        n = int(side_m / speed * hz)
        yaw = math.atan2(y2 - y1, x2 - x1)
        pts += [(x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n, yaw) for i in range(n)]
    pts.append((0.5, 0.5, 0.0))  # turned back to the start heading on the start mark
    total = len(pts) - 1
    series = [Pose2D(100.0 + i / hz, x, y + end_error_m * i / total, yaw) for i, (x, y, yaw) in enumerate(pts)]
    return series, {"length_m": 4 * side_m, "end_error_m": end_error_m}


def tracking_scenario(amp_m: float, offset_m: float = 0.0, hz: float = 50.0, cmd_hz: float = 20.0):
    """Plan: straight line (0.5, 1) → (3.5, 1). Robot: y = 1 + offset + amp·sin(2πx/1.5). Returns
    (poses, paths, cmd_times, expected max_cm)."""
    n = int(3.0 / 0.25 * hz)
    poses = [Pose2D(100.0 + i / hz, 0.5 + 3.0 * i / n,
                    1.0 + offset_m + amp_m * math.sin(2 * math.pi * (3.0 * i / n) / 1.5), 0.0) for i in range(n + 1)]
    paths = [(99.5, [(0.5, 1.0), (2.0, 1.0), (3.5, 1.0)])]
    cmds = [100.0 + k / cmd_hz for k in range(int(n / hz * cmd_hz) + 1)]
    return poses, paths, cmds, {"max_cm": 100 * (abs(offset_m) + amp_m)}


# ------------------------------------------------------------------ bag writing


def _stamp(msg, t: float):
    # divmod of the rounded total: rounding 103.9999999 s must give 104 s, not 103 s + 0 ns.
    msg.sec, msg.nanosec = divmod(int(round(t * 1e9)), 1_000_000_000)
    return msg


def _quat(yaw: float):
    from geometry_msgs.msg import Quaternion

    return Quaternion(z=math.sin(yaw / 2), w=math.cos(yaw / 2))


class BagWriter:
    """Tiny rosbag2 writer (MCAP) for synthetic messages."""

    def __init__(self, path: Path):
        import rosbag2_py

        self._rb = rosbag2_py
        self.w = rosbag2_py.SequentialWriter()
        self.w.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                    rosbag2_py.ConverterOptions("cdr", "cdr"))
        self.topics: dict[str, int] = {}

    def write(self, topic: str, type_name: str, msg, t: float) -> None:
        from rclpy.serialization import serialize_message

        if topic not in self.topics:
            self.topics[topic] = len(self.topics)
            self.w.create_topic(self._rb.TopicMetadata(self.topics[topic], topic, type_name, "cdr"))
        self.w.write(topic, serialize_message(msg), int(t * 1e9))

    def close(self) -> None:
        del self.w


def write_pose_bag(path: Path, est: Iterable[Pose2D], *, map_to_odom=(0.5, -0.2, math.radians(10)),
                   odom: Iterable[Pose2D] | None = None, paths=(), cmd_times=(), base="base_footprint") -> Path:
    """Bag with /tf (map→odom fixed at 10 Hz, odom→base so that map→base = est), /tf_static
    (base→laser), /odometry/filtered (= odom, default the odom-frame view of est), /plan and /cmd_vel_nav."""
    from nav_msgs.msg import Odometry, Path as PathMsg
    from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
    from tf2_msgs.msg import TFMessage

    mx, my, myaw = map_to_odom
    c, s = math.cos(-myaw), math.sin(-myaw)
    inv = (-(c * mx - s * my), -(s * mx + c * my), -myaw)  # odom→map
    est = list(est)
    w = BagWriter(path)

    def tf(parent, child, x, y, yaw, t):
        tr = TransformStamped()
        tr.header.frame_id, tr.child_frame_id = parent, child
        _stamp(tr.header.stamp, t)
        tr.transform.translation.x, tr.transform.translation.y = x, y
        tr.transform.rotation = _quat(yaw)
        return tr

    w.write("/tf_static", "tf2_msgs/msg/TFMessage", TFMessage(transforms=[tf(base, "laser", 0.1, 0.0, 0.0, est[0].t)]),
            est[0].t)
    next_map = est[0].t - 0.05
    for p in est:
        if p.t >= next_map:
            w.write("/tf", "tf2_msgs/msg/TFMessage", TFMessage(transforms=[tf("map", "odom", mx, my, myaw, p.t)]), p.t)
            next_map += 0.1
        ox, oy, oyaw = compose(inv, (p.x, p.y, p.yaw))
        w.write("/tf", "tf2_msgs/msg/TFMessage", TFMessage(transforms=[tf("odom", base, ox, oy, oyaw, p.t)]), p.t)
    for p in (odom if odom is not None else (Pose2D(q.t, *compose(inv, (q.x, q.y, q.yaw))) for q in est)):
        m = Odometry()
        m.header.frame_id, m.child_frame_id = "odom", base
        _stamp(m.header.stamp, p.t)
        m.pose.pose.position.x, m.pose.pose.position.y = p.x, p.y
        m.pose.pose.orientation = _quat(p.yaw)
        w.write("/odometry/filtered", "nav_msgs/msg/Odometry", m, p.t)
    for t, pts in paths:
        m = PathMsg()
        m.header.frame_id = "map"
        _stamp(m.header.stamp, t)
        for x, y in pts:
            ps = PoseStamped()
            ps.pose.position.x, ps.pose.position.y = x, y
            m.poses.append(ps)
        w.write("/plan", "nav_msgs/msg/Path", m, t)
    for t in cmd_times:
        w.write("/cmd_vel_nav", "geometry_msgs/msg/Twist", Twist(), t)
    w.close()
    return path
