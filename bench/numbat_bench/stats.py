"""Latency statistics and success-rate confidence intervals (context/03 §1, §6, §8, formula sheet)."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

Z_95 = 1.959963984540054  # two-sided 95 % normal quantile


def percentile(values: Sequence[float], q: float) -> float:
    """q-th percentile (0..100) with linear interpolation between closest ranks (= numpy 'linear')."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be in [0, 100], got {q}")
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    """p50/p95/p99/max/mean/std of per-run latencies, plus the rate the mean latency allows."""
    n = len(latencies_ms)
    if n == 0:
        raise ValueError("no latencies")
    mean = sum(latencies_ms) / n
    var = sum((x - mean) ** 2 for x in latencies_ms) / (n - 1) if n > 1 else 0.0
    return {
        "n": n,
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
        "max_ms": max(latencies_ms),
        "min_ms": min(latencies_ms),
        "mean_ms": mean,
        "std_ms": math.sqrt(var),
        "hz_from_mean": 1000.0 / mean if mean > 0 else float("inf"),
    }


def wilson_ci(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a success rate (default 95 %).

    centre = (p + z²/2n) / (1 + z²/n);  half-width = z·√(p(1−p)/n + z²/4n²) / (1 + z²/n)
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, n], got {successes}/{n}")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if successes == 0 else max(0.0, centre - half)   # exact bounds at the edges
    hi = 1.0 if successes == n else min(1.0, centre + half)  # (float rounding gives 0.9999…)
    return lo, hi


def success_table(rows: Iterable[tuple[str, int, int]]) -> list[dict]:
    """[(condition, successes, trials)] → rows with rate and Wilson 95 % interval."""
    table = []
    for condition, s, n in rows:
        lo, hi = wilson_ci(s, n)
        table.append({"condition": condition, "successes": s, "trials": n, "rate": s / n, "ci95_low": lo, "ci95_high": hi})
    return table


def success_table_markdown(table: list[dict]) -> str:
    """Markdown table for reports: condition · successes/trials · rate · Wilson 95 % CI."""
    lines = ["| Condition | Successes | Rate | Wilson 95 % CI |", "|---|---|---|---|"]
    for r in table:
        lines.append(f"| {r['condition']} | {r['successes']}/{r['trials']} | {r['rate']:.0%} | "
                     f"[{r['ci95_low']:.0%}, {r['ci95_high']:.0%}] |")
    return "\n".join(lines)
