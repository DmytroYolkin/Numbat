#!/usr/bin/env python3
"""Random Nav2 goals inside the arena floor for YOLO capture (#205, `capture_yolo --mode auto`).

Each goal is a random point inside `arena.yaml floor_polygon_m` at least --margin from every wall, with a
random yaw, so the camera sees the objects from many distances and sides. At each goal the robot waits
--look-s (≥ 2 frames at 1 Hz). Nav2 gets a /speed_limit of --speed m/s; on the robot its final command
goes through web_teleop (`nav2.launch.py cmd_vel_out:=cmd_vel_auto`, `web_teleop.py --auto-topic
/cmd_vel_auto`), so the 0.20 m/s cap, ramp, deadman and the latched E-STOP still apply.

Stops on: the time limit, E-STOP (/teleop/estop), a depth obstacle closer than --obstacle-m in the middle
band of camera/depth/image_raw, or --max-failures Nav2 failures in a row. Exit code 0 = time limit,
2 = E-STOP, 3 = obstacle, 4 = Nav2 failures, 5 = no polygon (caller falls back to auto_perimeter.py).

  python3 random_goals.py --minutes 10                       # polygon from config/arena.yaml
  python3 random_goals.py --minutes 1 --polygon "0,0 3,0 3,3 0,3"
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

EXIT_TIME, EXIT_ESTOP, EXIT_OBSTACLE, EXIT_NAV, EXIT_NO_POLYGON = 0, 2, 3, 4, 5


# ------------------------------------------------------------------------------ geometry (no ROS)
def parse_polygon(text: str) -> list[tuple[float, float]]:
    pts = [tuple(float(v) for v in p.split(",")) for p in text.split()]
    if len(pts) < 3 or any(len(p) != 2 for p in pts):
        raise ValueError("polygon needs >= 3 'x,y' points")
    return pts  # type: ignore[return-value]


def arena_polygon(arena_yaml: Path | None = None) -> list[tuple[float, float]] | None:
    """floor_polygon_m from arena.yaml (filled by `arena_from_map --write`, #203); None while TBD."""
    import yaml
    path = arena_yaml or REPO / "config" / "arena.yaml"
    poly = yaml.safe_load(path.read_text(encoding="utf-8")).get("floor_polygon_m")
    if not isinstance(poly, list):
        return None
    return [(float(x), float(y)) for x, y in poly]


def inside(poly, x: float, y: float) -> bool:
    n, hit = len(poly), False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def edge_distance(poly, x: float, y: float) -> float:
    best = math.inf
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        dx, dy = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy or 1e-12)))
        best = min(best, math.hypot(x - x1 - t * dx, y - y1 - t * dy))
    return best


def sample_goal(poly, margin: float, rng: random.Random, last=None, min_step: float = 0.5,
                tries: int = 2000) -> tuple[float, float, float]:
    """Random (x, y, yaw) ≥ margin inside the polygon and, if possible, ≥ min_step from the last goal."""
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    fallback = None
    for _ in range(tries):
        x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys))
        if not inside(poly, x, y) or edge_distance(poly, x, y) < margin:
            continue
        goal = (x, y, rng.uniform(-math.pi, math.pi))
        if last is None or math.hypot(x - last[0], y - last[1]) >= min_step:
            return goal
        fallback = fallback or goal
    if fallback:
        return fallback
    raise ValueError(f"no point ≥ {margin} m inside the polygon")


def depth_obstacle(depth_m, limit_m: float, frac: float = 0.03) -> bool:
    """True if ≥ frac of the valid pixels in the middle band (rows 35–65 %) are closer than limit_m."""
    import numpy as np
    h = depth_m.shape[0]
    band = depth_m[int(h * 0.35):int(h * 0.65)]
    valid = band[(band > 0.05) & np.isfinite(band)]
    return valid.size > 0 and float((valid < limit_m).mean()) >= frac


# ------------------------------------------------------------------------------ ROS runner
def run(args) -> int:
    import numpy as np
    import rclpy
    from action_msgs.msg import GoalStatus
    from nav2_msgs.action import NavigateToPose
    from nav2_msgs.msg import SpeedLimit
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool

    poly = parse_polygon(args.polygon) if args.polygon else arena_polygon()
    if not poly:
        print("random_goals: arena.yaml floor_polygon_m is TBD (run arena_from_map --write, #203)", flush=True)
        return EXIT_NO_POLYGON

    import signal
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node("random_goals")
    log = node.get_logger()
    state = {"estop": False, "obstacle": False, "stop": False}
    # SIGINT/SIGTERM (capture_yolo stop or the recorder's end): cancel the goal, report, exit 0
    signal.signal(signal.SIGINT, lambda *_: state.update(stop=True))
    signal.signal(signal.SIGTERM, lambda *_: state.update(stop=True))
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(Bool, "/teleop/estop", lambda m: state.update(estop=bool(m.data)), latched)

    def on_depth(m: Image) -> None:
        if m.encoding == "16UC1":
            d = np.frombuffer(m.data, np.uint16).reshape(m.height, -1)[:, :m.width].astype(np.float32) / 1000.0
        elif m.encoding == "32FC1":
            d = np.frombuffer(m.data, np.float32).reshape(m.height, -1)[:, :m.width]
        else:
            return
        state["obstacle"] = depth_obstacle(d, args.obstacle_m)
    if args.obstacle_m > 0:
        node.create_subscription(Image, args.depth_topic, on_depth, qos_profile_sensor_data)
    speed_pub = node.create_publisher(SpeedLimit, "/speed_limit", latched)
    nav = ActionClient(node, NavigateToPose, "navigate_to_pose")
    if not nav.wait_for_server(timeout_sec=20.0):
        log.error("no navigate_to_pose server")
        rclpy.shutdown()
        return EXIT_NAV
    speed_pub.publish(SpeedLimit(percentage=False, speed_limit=float(args.speed)))

    rng = random.Random(args.seed)
    t_end = time.monotonic() + args.minutes * 60.0
    failures, goals_ok, last, code = 0, 0, None, EXIT_TIME

    def spin_for(sec: float) -> None:
        end = time.monotonic() + sec
        while time.monotonic() < end and not state["stop"]:
            rclpy.spin_once(node, timeout_sec=0.05)

    while time.monotonic() < t_end and not state["stop"]:
        if state["estop"]:
            code = EXIT_ESTOP
            break
        x, y, yaw = sample_goal(poly, args.margin, rng, last)
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = node.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        log.info(f"goal {goals_ok + failures + 1}: x={x:.2f} y={y:.2f} yaw={math.degrees(yaw):.0f}°")
        fut = nav.send_goal_async(goal)
        while not fut.done():
            rclpy.spin_once(node, timeout_sec=0.05)
        handle = fut.result()
        if not handle or not handle.accepted:
            failures += 1
        else:
            res = handle.get_result_async()
            stop_reason = None
            while not res.done():
                rclpy.spin_once(node, timeout_sec=0.05)
                if state["estop"]:
                    stop_reason = EXIT_ESTOP
                elif state["obstacle"]:
                    stop_reason = EXIT_OBSTACLE
                elif time.monotonic() > t_end or state["stop"]:
                    stop_reason = EXIT_TIME
                if stop_reason is not None:
                    cf = handle.cancel_goal_async()
                    while not cf.done():
                        rclpy.spin_once(node, timeout_sec=0.05)
                    break
            if stop_reason is not None:
                code = stop_reason
                log.warn({EXIT_ESTOP: "E-STOP", EXIT_OBSTACLE: f"depth obstacle < {args.obstacle_m} m",
                          EXIT_TIME: "time limit / stop"}[stop_reason] + ": goal cancelled")
                break
            if res.result().status == GoalStatus.STATUS_SUCCEEDED:
                failures, goals_ok, last = 0, goals_ok + 1, (x, y)
                spin_for(args.look_s)
            else:
                failures += 1
                log.warn(f"goal failed (status {res.result().status}), {failures} in a row")
        if failures >= args.max_failures:
            code = EXIT_NAV
            break
    log.info(f"random_goals done: {goals_ok} goals reached, exit {code}")
    print(f"random_goals: goals_reached={goals_ok} exit={code}", flush=True)
    node.destroy_node()
    rclpy.try_shutdown()
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--polygon", default="", help="'x,y x,y ...' (map frame); default arena.yaml floor_polygon_m")
    ap.add_argument("--margin", type=float, default=0.55,
                    help="min distance of a goal from the walls (m): camera 0.1 m ahead + depth blind zone 0.3 m")
    ap.add_argument("--speed", type=float, default=0.20, help="Nav2 speed limit (m/s)")
    ap.add_argument("--look-s", type=float, default=2.5, help="wait at each goal (s)")
    ap.add_argument("--obstacle-m", type=float, default=0.40,
                    help="depth stop distance (m), above the 0.3 m blind zone; 0 = off")
    ap.add_argument("--depth-topic", default="/camera/depth/image_raw")
    ap.add_argument("--max-failures", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
