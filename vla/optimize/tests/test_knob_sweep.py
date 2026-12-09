"""Unit tests for #80 VLA inference knob sweep."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from optimize.knob_sweep import (  # noqa: E402
    DEFAULT_SWEEP,
    FlowMatchingVLAProxy,
    KnobBenchPlugin,
    async_effective_metrics,
    run_sweep,
)


def test_proxy_shapes_across_knobs():
    model = FlowMatchingVLAProxy().eval()
    for tokens_per_cam, num_cams, flow_steps, chunk_len in (
        (64, 2, 10, 50),
        (32, 1, 5, 25),
        (16, 2, 3, 10),
    ):
        vis = torch.randn(1, tokens_per_cam * num_cams, 128)
        state = torch.randn(1, 7)
        noise = torch.randn(1, chunk_len, 7)
        out = model(vis, state, noise, flow_steps=flow_steps)
        assert out.shape == (1, chunk_len, 7)
        assert torch.isfinite(out).all()


def test_async_effective_metrics_reduces_stall():
    sync = async_effective_metrics(chunk_p95_ms=250.0, chunk_len=50, async_threshold=0.0, control_hz=20.0)
    async_half = async_effective_metrics(chunk_p95_ms=250.0, chunk_len=50, async_threshold=0.5, control_hz=20.0)
    assert sync["stall_p95_ms"] == 250.0
    assert async_half["stall_p95_ms"] == 0.0
    assert async_half["effective_hz"] > sync["effective_hz"]
    assert async_half["effective_hz"] == 20.0


def test_knob_bench_plugin_and_default_sweep():
    assert len(DEFAULT_SWEEP) >= 10
    plugin = KnobBenchPlugin(model_name="test", tokens_per_cam=32, num_cameras=2, flow_steps=3, chunk_len=25)
    plugin.load()
    raw = plugin.sample_input(0)
    x = plugin.preprocess(raw)
    y = plugin.infer(x)
    post = plugin.postprocess(y)
    assert post["shape"] == [1, 25, 7]
    assert post["finite"] is True


def test_sweep_reports_peak_rss_and_reuses_async_measurement(tmp_path):
    baseline = DEFAULT_SWEEP[0]
    async_variant = replace(baseline, name="async", async_threshold=0.5)
    shorter_chunk = replace(baseline, name="shorter", chunk_len=25)
    result = run_sweep((baseline, async_variant, shorter_chunk), tmp_path, runs=2, warmup=1)
    sync, prefetch, shorter = result["results"]

    if sys.platform in ("linux", "darwin"):
        assert all(row["peak_rss_mib"] > 0 for row in (sync, prefetch, shorter))
    for metric in ("peak_rss_mib", "p50_ms", "p95_ms", "p99_ms"):
        assert prefetch[metric] == sync[metric]
