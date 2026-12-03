"""numbat_bench CLI.

  python -m numbat_bench run --plugin numbat_bench.dummy:DummyModel --out bench/results/dummy
  python -m numbat_bench tegrastats path/to/tegrastats.log
  python -m numbat_bench wilson 16 20
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from .output import write_all
from .plugin import load_plugin
from .runner import MIN_RUNS, run_benchmark
from .stats import success_table, success_table_markdown, wilson_ci
from .tegrastats import TegrastatsLogger, parse_file, summarize


def _option(text: str) -> tuple[str, object]:
    key, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def cmd_run(a: argparse.Namespace) -> int:
    plugin = load_plugin(a.plugin, **dict(a.option))
    overrides = {"hardware": a.hardware, "power_mode": a.power_mode, "jetpack_l4t": a.jetpack,
                 "precision": a.precision, "runtime": a.runtime, "input_size": a.input_size, "notes": a.notes}
    out = a.out or Path("bench/results") / f"{datetime.now():%Y%m%d-%H%M%S}-{plugin.name}"
    out.mkdir(parents=True, exist_ok=True)
    logger = TegrastatsLogger(interval_ms=a.tegrastats_interval_ms,
                              command=a.tegrastats_cmd.split() if a.tegrastats_cmd else None,
                              raw_log=out / "tegrastats.log")
    with logger:
        result = run_benchmark(plugin, runs=a.runs, warmup=a.warmup, logger=logger,
                               metadata=overrides, allow_short=a.allow_short)
    files = write_all(result, out, plot=not a.no_plot)
    t = result.summary["total"]
    print(f"{result.metadata['model']}: p50 {t['p50_ms']:.3f} ms | p95 {t['p95_ms']:.3f} ms | "
          f"p99 {t['p99_ms']:.3f} ms | max {t['max_ms']:.3f} ms | {result.achieved_hz:.1f} Hz "
          f"(n={t['n']}, warm-up {a.warmup})")
    power = result.system.get("power_avg_w")
    energy = result.energy_per_inference_j
    no_power = "n/a (no tegrastats)" if result.system.get("tegrastats") == "not available" else "n/a"
    print(f"power: {f'{power:.2f} W' if power is not None else no_power} | energy/inference: "
          f"{f'{energy * 1000:.2f} mJ' if energy is not None else 'n/a'}")
    if "warning" in result.system:
        print(f"WARNING: {result.system['warning']}")
    for kind, path in files.items():
        print(f"  {kind}: {path}")
    return 0


def cmd_tegrastats(a: argparse.Namespace) -> int:
    samples = parse_file(a.log)
    print(json.dumps(summarize(samples, rail=a.rail), indent=2))
    return 0 if samples else 1


def cmd_wilson(a: argparse.Namespace) -> int:
    lo, hi = wilson_ci(a.successes, a.trials)
    print(f"{a.successes}/{a.trials} = {a.successes / a.trials:.1%} | Wilson 95 % CI [{lo:.1%}, {hi:.1%}]")
    if a.markdown:
        print(success_table_markdown(success_table([("result", a.successes, a.trials)])))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="numbat_bench", description="Numbat benchmark harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="benchmark a model plug-in")
    r.add_argument("--plugin", required=True, help="package.module:ClassName (a ModelPlugin)")
    r.add_argument("--option", action="append", type=_option, default=[], help="plug-in option key=value (repeatable)")
    r.add_argument("--runs", type=int, default=MIN_RUNS)
    r.add_argument("--warmup", type=int, default=10)
    r.add_argument("--allow-short", action="store_true", help=f"allow < {MIN_RUNS} runs (smoke test; marked protocol.ok=false)")
    r.add_argument("--out", type=Path, help="output folder (default bench/results/<time>-<model>)")
    r.add_argument("--no-plot", action="store_true")
    r.add_argument("--hardware"), r.add_argument("--power-mode"), r.add_argument("--jetpack")
    r.add_argument("--precision"), r.add_argument("--runtime"), r.add_argument("--input-size"), r.add_argument("--notes")
    r.add_argument("--tegrastats-interval-ms", type=int, default=100)
    r.add_argument("--tegrastats-cmd", help="override the tegrastats command (e.g. a fake stream)")
    r.set_defaults(func=cmd_run)

    t = sub.add_parser("tegrastats", help="summarise a saved tegrastats log")
    t.add_argument("log", type=Path)
    t.add_argument("--rail", default="VDD_IN")
    t.set_defaults(func=cmd_tegrastats)

    w = sub.add_parser("wilson", help="Wilson 95 %% interval for successes/trials")
    w.add_argument("successes", type=int)
    w.add_argument("trials", type=int)
    w.add_argument("--markdown", action="store_true")
    w.set_defaults(func=cmd_wilson)

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
