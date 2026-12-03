"""Numbat benchmark harness: one measurement protocol for every model and component.

    from numbat_bench import run_benchmark, wilson_ci
    from numbat_bench.dummy import DummyModel
    result = run_benchmark(DummyModel(), runs=100, warmup=10)
    result.summary["total"]["p99_ms"]
"""
from .plugin import ModelPlugin, load_plugin
from .runner import MIN_RUNS, BenchResult, run_benchmark
from .stats import latency_summary, percentile, success_table, success_table_markdown, wilson_ci
from .tegrastats import TegraSample, TegrastatsLogger, energy_per_inference_j, parse_file, parse_line, summarize

__all__ = [
    "MIN_RUNS", "BenchResult", "ModelPlugin", "TegraSample", "TegrastatsLogger", "energy_per_inference_j",
    "latency_summary", "load_plugin", "parse_file", "parse_line", "percentile", "run_benchmark",
    "success_table", "success_table_markdown", "summarize", "wilson_ci",
]
__version__ = "0.1.0"
