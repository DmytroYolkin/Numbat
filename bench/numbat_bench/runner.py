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
MIN_POWER_SAMPLES = 3       # fewer tegrastats samples in the timed window → power flagged as unreliable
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
                  allow_short: bool = False, tegrastats_timeout_s: float = 10.0) -> BenchResult:
    """Time ``runs`` end-to-end calls of ``plugin`` after ``warmup`` untimed calls.

    ``runs`` below 100 is refused unless ``allow_short`` (then protocol.ok is False).
    Only batch 1 is supported: the robot runs every model once per control step.
    With a ``logger``, timing starts only after its first sample (waits up to ``tegrastats_timeout_s``),
    and ``system["warning"]`` explains a window with fewer than MIN_POWER_SAMPLES samples.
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

    logging = logger is not None and logger.available
    # The logger started with load/warm-up; its first line can still be pending (#96).
    logger_ready = logger.wait_for_sample(tegrastats_timeout_s) if logging else False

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
    if logging:
        system = summarize(logger.window(t_window0, t_window1))
        energy = energy_per_inference_j(system.get("power_avg_w"), summary["total"]["mean_ms"])
        window_s = t_window1 - t_window0
        if not logger_ready:
            system["warning"] = (f"tegrastats printed no parsable line within {tegrastats_timeout_s:g} s "
                                 f"({' '.join(logger.command)})")
        elif system["samples"] < MIN_POWER_SAMPLES:
            system["warning"] = (f"only {system['samples']} tegrastats sample(s) in the {window_s:.3f} s timed "
                                 f"window (< {MIN_POWER_SAMPLES}): power is not reliable; use more runs "
                                 f"or a shorter --tegrastats-interval-ms")

    meta = md.collect(plugin.name, overrides=metadata, plugin_setup=plugin.setup())
    meta["batch"] = batch
    protocol = {"warmup_runs": warmup, "timed_runs": runs, "batch": batch, "min_runs": MIN_RUNS,
                "ok": runs >= MIN_RUNS, "clock": "time.perf_counter_ns",
                "energy_formula": "power_avg_w × total.mean_ms"}
    return BenchResult(metadata=meta, protocol=protocol, load_time_s=load_time_s, latencies_ms=lat,
                       summary=summary, achieved_hz=runs / loop_s if loop_s > 0 else float("inf"),
                       system=system, energy_per_inference_j=energy)
