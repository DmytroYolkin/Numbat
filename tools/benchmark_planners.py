#!/usr/bin/env python3
"""Compare the Jazzy global planners using a static map and explicit start poses."""
import argparse
import csv
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import rclpy
import yaml
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import PoseStamped
from lifecycle_msgs.srv import ChangeState
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile


PLANNERS = ("GridBased", "Smac2D")


def await_result(node, future):
    rclpy.spin_until_future_complete(node, future, timeout_sec=20)
    if not future.done():
        raise TimeoutError("Nav2 request exceeded 20 s")
    return future.result()


def activate(node, name):
    client = node.create_client(ChangeState, f"/{name}/change_state")
    try:
        if not client.wait_for_service(timeout_sec=20):
            raise TimeoutError(f"{name} lifecycle service unavailable")
        for transition_id in (1, 3):  # configure, activate
            request = ChangeState.Request()
            request.transition.id = transition_id
            if not await_result(node, client.call_async(request)).success:
                raise RuntimeError(f"{name} rejected transition {transition_id}")
    finally:
        node.destroy_client(client)


def pose(xy):
    result = PoseStamped()
    result.header.frame_id = "map"
    result.pose.position.x, result.pose.position.y = map(float, xy)
    result.pose.orientation.w = 1.0
    return result


def map_cells(msg):
    info = msg.info
    origin = info.origin
    if origin.orientation.w != 1.0:
        raise ValueError("This benchmark requires an axis-aligned map")
    grid = np.asarray(msg.data).reshape(info.height, info.width)
    row, col = np.indices(grid.shape)
    xy = np.stack((col, row), axis=-1)
    xy = (xy + 0.5) * info.resolution + [origin.position.x, origin.position.y]
    # Treat unknown cells conservatively in the clearance calculation.
    return xy[grid == 0], xy[grid != 0], info.resolution


def point_clearance(points, occupied, resolution):
    nearest = []
    for batch in np.array_split(points, max(1, (len(points) + 127) // 128)):
        delta = np.maximum(np.abs(batch[:, None, :] - occupied) - resolution / 2, 0)
        nearest.extend(np.sqrt(np.min(np.sum(delta ** 2, axis=2), axis=1)))
    return np.asarray(nearest)


def path_metrics(path, occupied, resolution):
    points = np.array([(p.pose.position.x, p.pose.position.y) for p in path.poses])
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    # Sample each segment at half-cell intervals, including both endpoints.
    samples = [points[-1:]]
    for start, end, length in zip(points[:-1], points[1:], lengths):
        intervals = max(1, int(np.ceil(length / (resolution / 2))))
        samples.append(np.linspace(start, end, intervals, endpoint=False))
    clearance = point_clearance(np.concatenate(samples), occupied, resolution).min()
    return float(lengths.sum()), float(clearance)


def run_trial(node, action, planner, start, goal, occupied, resolution):
    request = ComputePathToPose.Goal()
    request.planner_id = planner
    request.use_start = True
    request.start = pose(start)
    request.goal = pose(goal)
    began = perf_counter_ns()
    handle = await_result(node, action.send_goal_async(request))
    if not handle.accepted:
        return {"outcome": "rejected"}
    response = await_result(node, handle.get_result_async())
    elapsed_ms = (perf_counter_ns() - began) / 1e6
    result = response.result
    planning_ms = result.planning_time.sec * 1000 + result.planning_time.nanosec / 1e6
    metrics = dict(
        outcome=f"status={response.status}; error={result.error_code}",
        planning_ms=planning_ms,
        action_ms=elapsed_ms,
    )
    if response.status == GoalStatus.STATUS_SUCCEEDED and result.path.poses:
        length, clearance = path_metrics(result.path, occupied, resolution)
        endpoint = result.path.poses[-1].pose.position
        metrics.update(
            outcome="success",
            length_m=length,
            clearance_m=clearance,
            goal_error_m=float(np.linalg.norm(goal - [endpoint.x, endpoint.y])),
        )
    return metrics


def start_process(stack, output, *command):
    log = stack.enter_context(output.open("w"))
    proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)

    def stop():
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    stack.callback(stop)


def benchmark(node, args, stack):
    params = yaml.safe_load(args.params.read_text())
    planner = params["planner_server"]["ros__parameters"]
    planner["planner_plugins"] = list(PLANNERS)
    planner["Smac2D"] = {
        "plugin": "nav2_smac_planner::SmacPlanner2D",
        "tolerance": planner["GridBased"]["tolerance"],
        "allow_unknown": planner["GridBased"]["allow_unknown"],
    }
    costmap = params["global_costmap"]["global_costmap"]["ros__parameters"]
    costmap["plugins"] = ["static_layer", "inflation_layer"]
    directory = Path(stack.enter_context(TemporaryDirectory()))
    param_file = directory / "nav2.yaml"
    param_file.write_text(yaml.safe_dump(params))

    maps = []
    node.create_subscription(
        OccupancyGrid, "/map", maps.append,
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
    )
    for name, pkg, executable, ros_args in [
        ("map_server", "nav2_map_server", "map_server",
         ["--ros-args", "-p", f"yaml_filename:={args.map.resolve()}"]),
        ("tf", "tf2_ros", "static_transform_publisher",
         []),
        ("planner_server", "nav2_planner", "planner_server",
         ["--ros-args", "--params-file", str(param_file)]),
    ]:
        if name == "tf":
            ros_args = ["--frame-id", "map", "--child-frame-id", costmap["robot_base_frame"]]
        binary = Path(get_package_prefix(pkg)) / "lib" / pkg / executable
        start_process(stack, args.out / f"{name}.log", str(binary), *ros_args)
    activate(node, "map_server")
    activate(node, "planner_server")
    deadline = perf_counter_ns() + 10_000_000_000
    while not maps and perf_counter_ns() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not maps:
        raise RuntimeError("Map server published no occupancy grid")

    free, occupied, resolution = map_cells(maps[0])
    # Permit the full padded footprint at the endpoints. This is a conservative
    # axis-independent radius and leaves route clearance to the planners.
    footprint = np.asarray(yaml.safe_load(costmap["footprint"]))
    radius = np.linalg.norm(footprint, axis=1).max() + costmap["footprint_padding"] * np.sqrt(2)
    endpoints = free[point_clearance(free, occupied, resolution) >= radius]
    rng = np.random.default_rng(args.seed)
    pairs = [(endpoints[a], endpoints[b]) for a, b in
             rng.choice(len(endpoints), size=2 * (args.pairs + 1), replace=False).reshape(-1, 2)]

    action = ActionClient(node, ComputePathToPose, "/compute_path_to_pose")
    if not action.wait_for_server(timeout_sec=10):
        raise TimeoutError("ComputePathToPose unavailable")
    for planner_id in PLANNERS:
        run_trial(node, action, planner_id, *pairs[0], occupied, resolution)

    fields = ("pair", "planner", "start_x", "start_y", "goal_x", "goal_y",
              "outcome", "planning_ms", "action_ms", "length_m", "clearance_m", "goal_error_m")
    with (args.out / "trials.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        for index, (start, goal) in enumerate(pairs[1:], 1):
            order = PLANNERS if index % 2 else reversed(PLANNERS)
            for planner_id in order:
                row = run_trial(node, action, planner_id, start, goal, occupied, resolution)
                writer.writerow(dict(pair=index, planner=planner_id, start_x=start[0],
                                     start_y=start[1], goal_x=goal[0], goal_y=goal[1], **row))
            output.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    nav = Path(__file__).resolve().parents[1] / "ros2_ws/src/numbat_nav"
    parser.add_argument("--map", type=Path, default=nav / "maps/test_arena.yaml")
    parser.add_argument("--params", type=Path, default=nav / "config/nav2_base.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--pairs", type=int, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    os.environ.pop("ROS_STATIC_PEERS", None)
    rclpy.init(args=[])
    node = rclpy.create_node("numbat_planner_benchmark")
    try:
        with ExitStack() as stack:
            benchmark(node, args, stack)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
