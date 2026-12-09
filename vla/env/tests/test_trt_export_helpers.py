"""Unit tests for SmolVLA ONNX/TensorRT export and benchmark helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trt_smolvla_bench  # noqa: E402


def test_euler_schedule_matches_flow_matching():
    sched = trt_smolvla_bench.euler_schedule(10)
    assert len(sched) == 10
    assert sched[0][0] == pytest.approx(1.0)
    assert sched[-1][0] == pytest.approx(0.1)
    assert all(dt == pytest.approx(-0.1) for _t, dt in sched)


def test_summarize_latencies_ms():
    samples = [float(i) for i in range(1, 101)]
    summary = trt_smolvla_bench.summarize_latencies_ms(samples)
    assert summary["count"] == 100
    assert summary["min_ms"] == pytest.approx(1.0)
    assert summary["p50_ms"] == pytest.approx(50.5)
    assert summary["p95_ms"] == pytest.approx(95.05)
    assert summary["p99_ms"] == pytest.approx(99.01)
    assert summary["max_ms"] == pytest.approx(100.0)
    assert summary["mean_ms"] == pytest.approx(50.5)
    assert summary["hz"] == pytest.approx(1000.0 / 50.5)


def test_torch_export_helpers_match_reference():
    torch = pytest.importorskip("torch")
    import export_smolvla_onnx  # noqa: E402

    # 1. ExplicitLayerNorm matches torch.nn.LayerNorm
    ln = torch.nn.LayerNorm(16, eps=1e-6)
    with torch.no_grad():
        ln.weight.copy_(torch.linspace(0.5, 1.5, 16))
        ln.bias.copy_(torch.linspace(-0.2, 0.2, 16))
    x = torch.randn(2, 5, 16)
    seq = torch.nn.Sequential(ln)
    expected = seq(x)
    export_smolvla_onnx._replace_layernorms(seq)
    assert isinstance(seq[0], export_smolvla_onnx.ExplicitLayerNorm)
    actual = seq(x)
    assert torch.allclose(actual, expected, atol=1e-6)

    # 2. make_att_2d_masks_trt blocks padding & future blocks
    pad_masks = torch.tensor([[True, True, True, False]])
    att_masks = torch.tensor([[1, 0, 1, 0]], dtype=torch.bool)
    mask = export_smolvla_onnx.make_att_2d_masks_trt(pad_masks, att_masks)
    assert mask.shape == (1, 4, 4)
    assert mask.dtype == torch.bool
    # Prefix tokens (0, 1) have cumsum=1 and cannot attend to token 2 (cumsum=2).
    assert not bool(mask[0, 0, 2])
    assert bool(mask[0, 2, 0])
    # Padded token 3 is masked everywhere.
    assert not bool(mask[0, :, 3].any())
    assert not bool(mask[0, 3, :].any())

    # 3. StaticVisionEmbeddings produces [B, N, D]
    conv = torch.nn.Conv2d(3, 8, kernel_size=4, stride=4)
    pos = torch.zeros(1, 4, 8)
    emb = export_smolvla_onnx.StaticVisionEmbeddings(conv, pos)
    out = emb(torch.randn(1, 3, 8, 8), torch.ones(1, 2, 2, dtype=torch.bool))
    assert out.shape == (1, 4, 8)
    assert np.isfinite(out.detach().numpy()).all()
