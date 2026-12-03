import math

import numpy as np
import pytest

from numbat_bench.stats import latency_summary, percentile, success_table, success_table_markdown, wilson_ci


@pytest.mark.parametrize("s, n, lo_pct, hi_pct", [(16, 20, 58, 92), (7, 10, 40, 89)])
def test_wilson_acceptance_values(s, n, lo_pct, hi_pct):
    """Issue #7 acceptance: 16/20 → [58 %, 92 %]; 7/10 → [40 %, 89 %]."""
    lo, hi = wilson_ci(s, n)
    assert (round(100 * lo), round(100 * hi)) == (lo_pct, hi_pct)


def test_wilson_exact_values():
    lo, hi = wilson_ci(16, 20)
    assert lo == pytest.approx(0.5840, abs=1e-4) and hi == pytest.approx(0.9193, abs=1e-4)


def test_wilson_edges():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0.27 < hi < 0.28           # never a [0, 0] interval
    lo, hi = wilson_ci(10, 10)
    assert hi == 1.0 and 0.72 < lo < 0.73
    with pytest.raises(ValueError):
        wilson_ci(1, 0)
    with pytest.raises(ValueError):
        wilson_ci(11, 10)


def test_percentile_matches_numpy():
    rng = np.random.default_rng(1)
    xs = list(rng.lognormal(1.0, 0.4, size=257))
    for q in (0, 50, 95, 99, 100):
        assert percentile(xs, q) == pytest.approx(float(np.percentile(xs, q)))


def test_latency_summary():
    s = latency_summary([float(i) for i in range(1, 101)])  # 1..100 ms
    assert s["n"] == 100 and s["p50_ms"] == pytest.approx(50.5) and s["p99_ms"] == pytest.approx(99.01)
    assert s["max_ms"] == 100 and s["hz_from_mean"] == pytest.approx(1000 / 50.5)
    assert s["std_ms"] == pytest.approx(float(np.std(range(1, 101), ddof=1)))


def test_success_table_markdown():
    table = success_table([("pick FP16", 16, 20), ("pick INT8", 7, 10)])
    assert table[0]["rate"] == 0.8 and math.isclose(table[1]["ci95_low"], wilson_ci(7, 10)[0])
    md = success_table_markdown(table)
    assert "| pick FP16 | 16/20 | 80% | [58%, 92%] |" in md
    assert "| pick INT8 | 7/10 | 70% | [40%, 89%] |" in md
