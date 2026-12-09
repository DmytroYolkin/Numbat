"""Unit tests for #78 FFN sensitivity scan, structured pruning, and recovery fine-tuning."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from optimize.ffn_prune import (  # noqa: E402
    SwiGLUProxyVLA,
    apply_structured_pruning,
    choose_block_ratios,
    discover_ffn_blocks,
    recovery_finetune,
    sensitivity_scan,
)


def _samples(n: int = 4, seed: int = 0) -> list[dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    return [
        {"state": torch.randn((1, 7), generator=g), "noisy_actions": torch.randn((1, 50, 7), generator=g)}
        for _ in range(n)
    ]


def test_discover_and_prune_ffn_blocks():
    model = SwiGLUProxyVLA(hidden=64, intermediate=128, n_blocks=4).eval()
    specs = discover_ffn_blocks(model)
    assert len(specs) == 4
    assert all(s.gate_attr == "gate_proj" and s.intermediate_size == 128 for s in specs)

    ratios = {s.name: 0.25 for s in specs}
    pruned, stats = apply_structured_pruning(model, ratios, align_to=8)
    assert stats["params_after"] < stats["params_before"]
    for blk in pruned.blocks:
        assert blk.gate_proj.out_features == 96
        assert blk.up_proj.out_features == 96
        assert blk.down_proj.in_features == 96

    out = pruned(_samples(1)[0])
    assert out.shape == (1, 50, 7) and torch.isfinite(out).all()


def test_sensitivity_scan_and_adaptive_ratios():
    model = SwiGLUProxyVLA(hidden=64, intermediate=128, n_blocks=4).eval()
    sens = sensitivity_scan(model, _samples(3, seed=5), ratios=(0.10, 0.20), align_to=8)
    assert len(sens) == 4
    ratios = choose_block_ratios(sens, target_ratio=0.15)
    assert len(ratios) == 4
    mean_r = sum(ratios.values()) / len(ratios)
    assert 0.12 <= mean_r <= 0.18

    # Most sensitive block must receive <= ratio of least sensitive block
    ordered = sorted(sens, key=lambda r: r["ratios"]["0.20"]["mse"])
    assert ratios[ordered[-1]["block"]] <= ratios[ordered[0]["block"]]


def test_recovery_finetune_reduces_mse():
    torch.manual_seed(0)
    fp_model = SwiGLUProxyVLA(hidden=64, intermediate=128, n_blocks=3).eval()
    specs = discover_ffn_blocks(fp_model)
    pruned, _ = apply_structured_pruning(fp_model, {s.name: 0.25 for s in specs}, align_to=8)
    rec = recovery_finetune(fp_model, pruned, _samples(4, seed=7), base_lr=1e-3, lr_divisor=20.0, steps=15)
    assert rec["lr"] == 5e-5
    assert rec["mse_after"] < rec["mse_before"]
    assert rec["recovery_pct"] > 0.0
