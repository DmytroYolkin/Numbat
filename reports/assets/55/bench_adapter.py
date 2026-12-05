"""#55 adapter overhead benchmark: policy server and vla_adapter as separate processes, as on the robot.

This process plays wrist camera (30 FPS, rgb8), joint states, interlock and coordinator; it sends one pick
goal to the dummy policy (N chunks of 5 × 0.02 s) and parses the adapter's per-inference log lines
("image age X ms, policy Y ms, adapter overhead Z ms").

    source /opt/ros/jazzy/setup.bash && source /group/ws/install/setup.bash
    python3 reports/assets/55/bench_adapter.py --width 640 --height 480 --chunks 100 --json out.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool

from numbat_interfaces.action import Manipulate

REPO = Path(__file__).resolve().parents[3]
LINE = re.compile(r"image age (-?\d+) ms, policy ([\d.]+) ms, adapter overhead (-?[\d.]+) ms")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--chunks", type=int, default=100)
    ap.add_argument("--socket", default="/tmp/numbat_vla_bench.sock")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    endpoint = f"unix://{a.socket}"
    if os.path.exists(a.socket):
        os.unlink(a.socket)
    pypath = os.pathsep.join([str(REPO / "vla" / "policy"), str(REPO / "config"), os.environ.get("PYTHONPATH", "")])
    env = dict(os.environ, PYTHONPATH=pypath)
    server = subprocess.Popen([sys.executable, "-m", "numbat_vla_policy.server", "--endpoint", endpoint,
                               "--dummy-chunks", str(a.chunks), "--dummy-chunk-size", "5", "--dummy-dt-s", "0.02"],
                              env=env, stdout=subprocess.DEVNULL)
    # python -m (not `ros2 run`, whose child survives terminate()) so every run starts from a clean graph
    adapter = subprocess.Popen([sys.executable, "-m", "numbat_vla_adapter.node", "--ros-args",
                                "-p", f"endpoint:={endpoint}", "-p", f"config_dir:={REPO / 'config'}",
                                "-p", "request_ahead_s:=0.05"],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    threading.Thread(target=lambda: lines.extend(adapter.stdout), daemon=True).start()

    rclpy.init()
    node = rclpy.create_node("vla_bench")
    sensor = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
    latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
    img_pub = node.create_publisher(Image, "wrist_camera/image_raw", sensor)
    js_pub = node.create_publisher(JointState, "joint_states", sensor)
    node.create_publisher(Bool, "interlock/base_stopped", latched).publish(Bool(data=True))
    data = bytes(a.width * a.height * 3)

    def publish():
        now = node.get_clock().now().to_msg()
        img = Image(height=a.height, width=a.width, encoding="rgb8", step=a.width * 3, data=data)
        img.header.stamp = now
        img_pub.publish(img)
        js = JointState(name=[f"joint{k}" for k in range(1, 7)] + ["gripper"], position=[0.0] * 7)
        js.header.stamp = now
        js_pub.publish(js)

    node.create_timer(1 / 30, publish)
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        client = ActionClient(node, Manipulate, "manipulate")
        if not client.wait_for_server(timeout_sec=20):
            sys.exit("adapter did not start")
        time.sleep(1.0)
        handle = client.send_goal_async(Manipulate.Goal(goal_id="bench", primitive="pick", object_class="eraser"))
        while not handle.done():
            time.sleep(0.01)
        result = handle.result().get_result_async()
        while not result.done():
            time.sleep(0.01)
        res = result.result().result
        time.sleep(0.5)
    finally:
        adapter.terminate()
        server.terminate()
        adapter.wait(5)
        server.wait(5)
        rclpy.try_shutdown()

    rows = [tuple(float(g) for g in m.groups()) for line in lines for m in [LINE.search(line)] if m]
    age, policy, over = zip(*rows)
    summary = {"image": f"{a.width}x{a.height} rgb8", "requests": len(rows), "outcome": res.outcome,
               "overhead_ms": {"p50": pct(over, .5), "p99": pct(over, .99), "max": max(over)},
               "image_age_ms": {"p50": pct(age, .5), "p99": pct(age, .99), "max": max(age)},
               "policy_ms": {"p50": pct(policy, .5)}}
    print(json.dumps(summary))
    if a.json:
        Path(a.json).write_text(json.dumps({**summary, "per_request": rows}, indent=1))


if __name__ == "__main__":
    main()
