"""Write results: JSON (everything), CSV (per-run latencies), PNG (latency plot), success plot."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .runner import STEPS, BenchResult


def write_json(result: BenchResult, path: Path) -> Path:
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return path


def write_csv(result: BenchResult, path: Path) -> Path:
    cols = (*STEPS, "total")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", *(f"{c}_ms" for c in cols)])
        for i in range(len(result.latencies_ms["total"])):
            w.writerow([i, *(f"{result.latencies_ms[c][i]:.4f}" for c in cols)])
    return path


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")  # headless: CI, robot over SSH
    import matplotlib.pyplot as plt

    return plt


def write_latency_plot(result: BenchResult, path: Path) -> Path:
    """Per-run trace + histogram of end-to-end latency with p50/p99 lines."""
    plt = _pyplot()
    total = result.latencies_ms["total"]
    s = result.summary["total"]
    m = result.metadata
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [2, 1]})
    ax1.plot(range(len(total)), total, lw=0.8, color="#3b6ea5")
    ax2.hist(total, bins=min(40, max(5, len(total) // 5)), color="#3b6ea5", alpha=0.8)
    for ax, horizontal in ((ax1, True), (ax2, False)):
        for q, style in (("p50_ms", "--"), ("p99_ms", ":")):
            line = ax.axhline if horizontal else ax.axvline
            line(s[q], color="#c0392b", ls=style, lw=1, label=f"{q[:3]} {s[q]:.2f} ms")
    ax1.set(xlabel="timed run", ylabel="end-to-end latency (ms)")
    ax2.set(xlabel="end-to-end latency (ms)", ylabel="runs")
    ax1.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{m['model']} · {m.get('precision')} · {m.get('hardware')} · power {m.get('power_mode')} · "
                 f"n={s['n']} · {result.achieved_hz:.1f} Hz", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def write_success_plot(table: list[dict], path: Path, title: str = "Success rate (Wilson 95 % CI)") -> Path:
    """Bar chart of success rates with Wilson 95 % interval error bars."""
    plt = _pyplot()
    names = [r["condition"] for r in table]
    rates = [100 * r["rate"] for r in table]
    err = [[100 * (r["rate"] - r["ci95_low"]) for r in table], [100 * (r["ci95_high"] - r["rate"]) for r in table]]
    fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(table) + 2), 3.6))
    ax.bar(names, rates, yerr=err, capsize=4, color="#3b6ea5", alpha=0.85)
    for i, r in enumerate(table):
        ax.text(i, 2, f"{r['successes']}/{r['trials']}", ha="center", color="white", fontsize=8)
    ax.set(ylim=(0, 100), ylabel="success (%)", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def write_all(result: BenchResult, out_dir: Path, plot: bool = True) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"json": write_json(result, out_dir / "result.json"), "csv": write_csv(result, out_dir / "latencies.csv")}
    if plot:
        files["plot"] = write_latency_plot(result, out_dir / "latency.png")
    return files
