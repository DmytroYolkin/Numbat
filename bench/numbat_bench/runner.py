"""Benchmark protocol (context/03 §6 "benchmark honestly"): warm-up, ≥ 100 timed runs, batch 1,
per-step and end-to-end latency, achieved Hz, tegrastats window, setup metadata."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from . import metadata as md
from .plugin import ModelPlugin
from .stats import latency_summary
from .tegrastats import TegrastatsLogger, energy_per_inference_j, summarize

MIN_RUNS = 100
STEPS = ("preprocess", "infer", "postprocess")


@dataclass
class BenchResult:
    metadata: dict
    protocol: dict
    load_time_s: float
    latencies_ms: dict[str, list[float]]          # per step + "total"
    summary: dict[str, dict]                       # latency_summary per step + "total"
    achieved_hz: float                             # timed runs / wall time of the timed loop
    system: dict = field(default_factory=dict)     # tegrastats summary over the timed window
    energy_per_inference_j: float | None = None

    def to_dict(self) -> dict:
        return {
            "metadata": self.metadata,
            "protocol": self.protocol,
            "load_time_s": self.load_time_s,
            "achieved_hz": self.achieved_hz,
            "latency": self.summary,
            "system": self.system,
            "energy_per_inference_j": self.energy_per_inference_j,
            "latencies_ms": self.latencies_ms,
        }


def run_benchmark(plugin: ModelPlugin, runs: int = MIN_RUNS, warmup: int = 10, batch: int = 1,
                  logger: TegrastatsLogger | None = None, metadata: dict | None = None,
                  allow_short: bool = False) -> BenchResult:
    """Time ``runs`` end-to-end calls of ``plugin`` after ``warmup`` untimed calls.

    ``runs`` below 100 is refused unless ``allow_short`` (then protocol.ok is False).
    Only batch 1 is supported: the robot runs every model once per control step.
    """
    if batch != 1:
        raise ValueError("Only batch 1 is benchmarked (robot control loop); got batch=%d" % batch)
    if runs < MIN_RUNS and not allow_short:
        raise ValueError(f"Protocol needs ≥ {MIN_RUNS} timed runs, got {runs} (use allow_short for a smoke test)")
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be ≥ 0 and runs ≥ 1")

    t0 = time.perf_counter()
    plugin.load()
    plugin.synchronize()
    load_time_s = time.perf_counter() - t0

    for i in range(warmup):
        plugin.postprocess(plugin.infer(plugin.preprocess(plugin.sample_input(i))))
        plugin.synchronize()

    lat: dict[str, list[float]] = {k: [] for k in (*STEPS, "total")}
    inputs = [plugin.sample_input(warmup + i) for i in range(runs)]  # prepared outside the timing
    clock = time.perf_counter_ns
    t_window0 = time.monotonic()
    t_loop0 = clock()
    for raw in inputs:
        a = clock()
        x = plugin.preprocess(raw)
        plugin.synchronize()
        b = clock()
        y = plugin.infer(x)
        plugin.synchronize()
        c = clock()
        plugin.postprocess(y)
        plugin.synchronize()
        d = clock()
        lat["preprocess"].append((b - a) / 1e6)
        lat["infer"].append((c - b) / 1e6)
        lat["postprocess"].append((d - c) / 1e6)
        lat["total"].append((d - a) / 1e6)
    loop_s = (clock() - t_loop0) / 1e9
    t_window1 = time.monotonic()
    plugin.close()

    summary = {k: latency_summary(v) for k, v in lat.items()}
    system: dict = {"tegrastats": "not available"}
    energy = None
    if logger is not None and logger.available:
        system = summarize(logger.window(t_window0, t_window1))
        energy = energy_per_inference_j(system.get("power_avg_w"), summary["total"]["mean_ms"])

    meta = md.collect(plugin.name, overrides=metadata, plugin_setup=plugin.setup())
    meta["batch"] = batch
    protocol = {"warmup_runs": warmup, "timed_runs": runs, "batch": batch, "min_runs": MIN_RUNS,
                "ok": runs >= MIN_RUNS, "clock": "time.perf_counter_ns",
                "energy_formula": "power_avg_w × total.mean_ms"}
    return BenchResult(metadata=meta, protocol=protocol, load_time_s=load_time_s, latencies_ms=lat,
                       summary=summary, achieved_hz=runs / loop_s if loop_s > 0 else float("inf"),
                       system=system, energy_per_inference_j=energy)
