"""metrics node (#69): computing + model + task metrics in one /metrics stream (DiagnosticArray, 1 Hz).

Inputs
  tegrastats (command output; `tegrastats --interval 1000` on the Jetson, numbat_mock fake_tegrastats or a
             saved log via `fake_tegrastats --replay` elsewhere) + /proc/meminfo MemAvailable
  /detections     DetectionArray  SENSOR    YOLO: capture → received latency, inference_ms, achieved Hz
  /action_chunks  ActionChunk     RELIABLE  VLA: inference_ms, image age at arrival, chunk rate, action rate
  /joint_states   JointState      SENSOR    control loop: achieved Hz, deadline misses (gap > 1.5 × period)
  /task_status    TaskStatus      LATCHED   task events: phase changes, picks, failures, retries
Output
  /metrics  diagnostic_msgs/DiagnosticArray  RELIABLE  one DiagnosticStatus per component
            (numbat/compute, numbat/yolo, numbat/vla, numbat/control, numbat/task); keys in README.md
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

from numbat_interfaces.msg import ActionChunk, DetectionArray, TaskStatus

from .core import MetricsCore

SENSOR = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST, depth=5)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)
LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
REPO = Path(__file__).resolve().parents[4]

DEFAULTS = {
    "config_dir": os.environ.get("NUMBAT_CONFIG_DIR", ""),
    "window_s": 30.0,                 # rolling p50/p99 window
    "publish_hz": 1.0,
    "tegrastats_command": [""],       # [""] = auto: `tegrastats --interval <ms>` if installed, else none
    "tegrastats_interval_ms": 1000,
    "power_rail": "VDD_IN",
}


def _import(name: str, subdir: str):
    try:
        return __import__(name, fromlist=["_"])
    except ImportError:
        sys.path.insert(0, str(REPO / subdir))
        return __import__(name, fromlist=["_"])


def ns(t) -> int:
    return int(t.sec) * 1_000_000_000 + int(t.nanosec)


def fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.2f}"
    return str(v)


class MetricsNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__("metrics", **kwargs)
        for k, v in DEFAULTS.items():
            self.declare_parameter(k, v)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        cfg = _import("numbat_config", "config").load_config(p("config_dir") or None)
        timing = cfg.robot["timing"]
        self.min_free_mb = float(timing["min_free_ram_gb"]) * 1024
        self.age_limit_ms = float(timing["image_age_reject_ms"])
        self.tegra_mod = _import("numbat_bench.tegrastats", "bench")
        self.core = MetricsCore(window_s=float(p("window_s")), control_loop_hz=float(timing["control_loop_hz"]))
        self._lock = threading.Lock()
        self.create_subscription(DetectionArray, "detections", self._on_detections, SENSOR)
        self.create_subscription(ActionChunk, "action_chunks", self._on_chunk, RELIABLE)
        self.create_subscription(JointState, "joint_states", self._on_joints, SENSOR)
        self.create_subscription(TaskStatus, "task_status", self._on_status, LATCHED)
        self.pub = self.create_publisher(DiagnosticArray, "metrics", RELIABLE)
        self.create_timer(1.0 / p("publish_hz"), self.publish)
        self._proc: subprocess.Popen | None = None
        self._start_tegrastats()

    # ------------------------------------------------------------------ inputs
    def _now_ns(self) -> int:
        return self.get_clock().now().nanoseconds

    def _on_detections(self, msg: DetectionArray) -> None:
        latency = (self._now_ns() - ns(msg.header.stamp)) / 1e6
        with self._lock:
            self.core.on_detections(time.monotonic(), latency, float(msg.inference_ms), msg.model)

    def _on_chunk(self, msg: ActionChunk) -> None:
        age = (self._now_ns() - ns(msg.image_stamp)) / 1e6
        with self._lock:
            self.core.on_chunk(time.monotonic(), age, float(msg.inference_ms), len(msg.trajectory.points))

    def _on_joints(self, _msg: JointState) -> None:
        with self._lock:
            self.core.on_joint_state(time.monotonic())

    def _on_status(self, msg: TaskStatus) -> None:
        with self._lock:
            events = self.core.on_task_status(time.monotonic(), msg.state, msg.phase, list(msg.objects_per_box),
                                              msg.retries, msg.last_error)
        for e in events:
            self.get_logger().info(f"task event {e.kind}: {e.detail}")

    def _start_tegrastats(self) -> None:
        cmd = [c for c in self.get_parameter("tegrastats_command").value if c]
        if not cmd:
            exe = shutil.which("tegrastats")
            cmd = [exe, "--interval", str(self.get_parameter("tegrastats_interval_ms").value)] if exe else []
        if not cmd:
            self.get_logger().info("tegrastats not available: compute metrics limited to MemAvailable")
            return
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._read_tegrastats, args=(self._proc.stdout,), daemon=True).start()
        self.get_logger().info(f"tegrastats: {' '.join(cmd)}")

    def _read_tegrastats(self, stream) -> None:
        rail = self.get_parameter("power_rail").value
        for line in stream:
            sample = self.tegra_mod.parse_line(line)
            if sample is None:
                continue
            mem = self.tegra_mod.read_mem_available_mb()
            with self._lock:
                self.core.on_tegrastats(time.monotonic(), sample, mem, rail)

    # ------------------------------------------------------------------ output
    def levels(self, snap: dict) -> dict[str, tuple[int, str]]:
        """Simple OK/WARN per component for the dashboard (the values carry the detail)."""
        out = {k: (DiagnosticStatus.OK, "ok") for k in snap}
        if snap["vla"].get("image_age_over_500ms"):
            out["vla"] = (DiagnosticStatus.WARN, f"chunks with image age > {self.age_limit_ms:.0f} ms")
        if snap["control"].get("deadline_misses"):
            out["control"] = (DiagnosticStatus.WARN, "control-loop deadline misses")
        mem = snap["compute"].get("mem_available_mb")
        if mem is not None and mem < self.min_free_mb:
            out["compute"] = (DiagnosticStatus.WARN, f"available RAM {mem} MB < {self.min_free_mb:.0f} MB")
        if snap["task"].get("last_event", "").startswith("failure"):
            out["task"] = (DiagnosticStatus.WARN, snap["task"]["last_event"])
        return out

    def publish(self) -> None:
        with self._lock:
            snap = self.core.snapshot(time.monotonic())
        window = snap.pop("window")
        levels = self.levels(snap)
        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        for comp, values in snap.items():
            level, text = levels[comp]
            st = DiagnosticStatus(level=level, name=f"numbat/{comp}", message=text, hardware_id="numbat")
            st.values = [KeyValue(key=k, value=fmt(v)) for k, v in {**values, **window}.items()]
            msg.status.append(st)
        self.pub.publish(msg)

    def destroy_node(self):
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MetricsNode()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
