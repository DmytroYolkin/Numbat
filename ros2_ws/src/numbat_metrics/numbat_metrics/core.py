"""Metrics core (#69, DEL-03, G-04, G-11): rolling windows over node timings, tegrastats and task events.

Pure Python, no ROS: the node feeds events with their times; `snapshot(now)` returns
{component: {key: value}}, which the node turns into one DiagnosticStatus per component on /metrics.
All latencies in ms, rates in Hz, over the last `window_s` seconds (rolling p50/p99).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .percentile import percentile


class Rolling:
    """Values with their times; statistics over the last window_s seconds."""

    def __init__(self, window_s: float) -> None:
        self.window_s = window_s
        self.items: deque[tuple[float, float]] = deque()

    def add(self, t: float, value: float = 1.0) -> None:
        self.items.append((t, value))

    def prune(self, now: float) -> None:
        while self.items and self.items[0][0] < now - self.window_s:
            self.items.popleft()

    def values(self, now: float) -> list[float]:
        self.prune(now)
        return [v for _t, v in self.items]

    def count(self, now: float) -> int:
        self.prune(now)
        return len(self.items)

    def rate_hz(self, now: float) -> float:
        """Events per second over the window (0 with fewer than 2 events)."""
        self.prune(now)
        if len(self.items) < 2:
            return 0.0
        span = self.items[-1][0] - self.items[0][0]
        return (len(self.items) - 1) / span if span > 0 else 0.0

    def stats(self, now: float, prefix: str) -> dict[str, float]:
        vals = self.values(now)
        if not vals:
            return {f"{prefix}_p50": math.nan, f"{prefix}_p99": math.nan}
        return {f"{prefix}_p50": percentile(vals, 50), f"{prefix}_p99": percentile(vals, 99)}

    def total(self, now: float) -> float:
        return sum(self.values(now))


@dataclass
class TaskEvent:
    t: float
    kind: str          # phase | pick | failure | retry | state
    detail: str


@dataclass
class MetricsCore:
    window_s: float = 30.0
    control_loop_hz: float = 20.0          # config/robot.yaml timing.control_loop_hz
    deadline_factor: float = 1.5           # a joint-state gap > factor × period counts as a missed deadline
    max_events: int = 20

    def __post_init__(self) -> None:
        w = self.window_s
        self.yolo_latency = Rolling(w)         # capture → detection received (ms)
        self.yolo_inference = Rolling(w)       # DetectionArray.inference_ms
        self.yolo_frames = Rolling(w)
        self.vla_inference = Rolling(w)        # ActionChunk.inference_ms
        self.vla_image_age = Rolling(w)        # chunk received − image capture (ms)
        self.vla_chunks = Rolling(w)
        self.vla_points = Rolling(w)           # trajectory points per chunk (action rate = points / s)
        self.joint_states = Rolling(w)
        self.deadline_misses = Rolling(w)
        self._last_joint_t: float | None = None
        self.tegra: Any = None                 # latest numbat_bench.tegrastats.TegraSample
        self.tegra_power_w = Rolling(w)
        self.tegra_samples = 0
        self.mem_available_mb: int | None = None
        self.events: deque[TaskEvent] = deque(maxlen=self.max_events)
        self.counters = {"phase_changes": 0, "picks": 0, "failures": 0, "retries": 0}
        self._task: dict | None = None
        self.yolo_model = ""

    # ------------------------------------------------------------------ inputs
    def on_detections(self, t: float, latency_ms: float, inference_ms: float, model: str = "") -> None:
        self.yolo_frames.add(t)
        self.yolo_latency.add(t, latency_ms)
        if inference_ms > 0:
            self.yolo_inference.add(t, inference_ms)
        if model:
            self.yolo_model = model

    def on_chunk(self, t: float, image_age_ms: float, inference_ms: float, points: int) -> None:
        self.vla_chunks.add(t)
        self.vla_image_age.add(t, image_age_ms)
        self.vla_inference.add(t, inference_ms)
        self.vla_points.add(t, float(points))

    def on_joint_state(self, t: float) -> None:
        if self._last_joint_t is not None and t - self._last_joint_t > self.deadline_factor / self.control_loop_hz:
            self.deadline_misses.add(t)
        self._last_joint_t = t
        self.joint_states.add(t)

    def on_tegrastats(self, t: float, sample, mem_available_mb: int | None = None, rail: str = "VDD_IN") -> None:
        self.tegra = sample
        self.tegra_samples += 1
        if rail in sample.power_mw:
            self.tegra_power_w.add(t, sample.power_mw[rail] / 1000.0)
        if mem_available_mb is not None:
            self.mem_available_mb = mem_available_mb

    def on_task_status(self, t: float, state: str, phase: int, objects_per_box: list[int], retries: int,
                       last_error: str) -> list[TaskEvent]:
        """Turn status changes into events: phase changes, picks (box count up), failures, retries."""
        new: list[TaskEvent] = []
        prev = self._task
        cur = {"state": state, "phase": int(phase), "boxes": list(objects_per_box), "retries": int(retries),
               "error": last_error}
        if prev is not None:
            if cur["state"] != prev["state"]:
                new.append(TaskEvent(t, "state", f"{prev['state']} -> {state}"))
            if cur["phase"] != prev["phase"]:
                self.counters["phase_changes"] += 1
                new.append(TaskEvent(t, "phase", f"{prev['phase']} -> {cur['phase']}"))
            placed = sum(cur["boxes"]) - sum(prev["boxes"])
            if placed > 0:
                self.counters["picks"] += placed
                new.append(TaskEvent(t, "pick", f"+{placed} (boxes {cur['boxes']})"))
            if cur["retries"] > prev["retries"]:
                self.counters["retries"] += cur["retries"] - prev["retries"]
                new.append(TaskEvent(t, "retry", f"retries {cur['retries']}"))
            if last_error and last_error != prev["error"]:
                self.counters["failures"] += 1
                new.append(TaskEvent(t, "failure", last_error))
        self._task = cur
        self.events.extend(new)
        return new

    # ------------------------------------------------------------------ output
    def snapshot(self, now: float) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        yolo = {"rate_hz": self.yolo_frames.rate_hz(now), "frames": self.yolo_frames.count(now), "model": self.yolo_model}
        yolo |= self.yolo_latency.stats(now, "latency_ms") | self.yolo_inference.stats(now, "inference_ms")
        out["yolo"] = yolo

        chunks = self.vla_chunks.count(now)
        vla = {"chunk_rate_hz": self.vla_chunks.rate_hz(now), "chunks": chunks}
        pts, span = self.vla_points.values(now), self._span(self.vla_points, now)
        # points commanded per second: the first chunk's points precede the span, so leave them out
        vla["action_rate_hz"] = (sum(pts) - pts[0]) / span if span > 0 else 0.0
        vla |= self.vla_inference.stats(now, "inference_ms") | self.vla_image_age.stats(now, "image_age_ms")
        ages = self.vla_image_age.values(now)
        vla["image_age_over_500ms"] = sum(a > 500.0 for a in ages)
        out["vla"] = vla

        out["control"] = {"joint_state_rate_hz": self.joint_states.rate_hz(now),
                          "deadline_misses": self.deadline_misses.count(now),
                          "nominal_hz": self.control_loop_hz}

        s = self.tegra
        compute: dict[str, Any] = {"tegrastats_samples": self.tegra_samples}
        if s is not None:
            compute |= {"cpu_pct": s.cpu_avg_pct, "gpu_pct": s.gpu_pct, "ram_used_mb": s.ram_used_mb,
                        "ram_total_mb": s.ram_total_mb,
                        "temp_max_c": max(s.temps_c.values()) if s.temps_c else None,
                        "power_w": self.tegra_power_w.values(now)[-1] if self.tegra_power_w.count(now) else None}
            compute |= self.tegra_power_w.stats(now, "power_w")
        compute["mem_available_mb"] = self.mem_available_mb
        out["compute"] = compute

        task: dict[str, Any] = dict(self.counters)
        if self._task is not None:
            task |= {"state": self._task["state"], "phase": self._task["phase"]}
        if self.events:
            e = self.events[-1]
            task["last_event"] = f"{e.kind}: {e.detail}"
        out["task"] = task
        out["window"] = {"window_s": self.window_s}
        return out

    @staticmethod
    def _span(r: Rolling, now: float) -> float:
        r.prune(now)
        if len(r.items) < 2:
            return 0.0
        return r.items[-1][0] - r.items[0][0] + 0.0
