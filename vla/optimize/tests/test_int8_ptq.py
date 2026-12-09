"""Unit tests for #77 mixed-precision INT8 PTQ pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from optimize.int8_ptq import (  # noqa: E402
    SmolVLAProxy,
    WeightOnlyInt8Linear,
    build_precision_map,
    calibrate_activation_scales,
    classify_module_precision,
    measure_ptq_drift,
    quantize_model_int8,
    verify_no_silent_fp_fallback,
)


def _sample(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "image_tokens": torch.randn((1, 16, 128), generator=g),
        "state": torch.randn((1, 7), generator=g),
        "noisy_actions": torch.randn((1, 50, 7), generator=g),
    }


def test_sensitive_layers_kept_fp16():
    model = SmolVLAProxy()
    pmap = build_precision_map(model)
    by_name = {e["name"]: e for e in pmap}

    for sensitive in (
        "action_out_proj",
        "action_in_proj",
        "state_proj",
        "action_time_mlp.0",
        "action_time_mlp.2",
        "final_norm",
        "vlm_with_expert.lm_backbone.0.norm1",
        "vlm_with_expert.lm_backbone.0.attn_softmax",
    ):
        assert by_name[sensitive]["precision"] == "fp16", sensitive

    assert by_name["vlm_with_expert.lm_backbone.0.q_proj"]["precision"] == "int8"
    assert by_name["vlm_with_expert.action_expert.0.mlp_up"]["precision"] == "int8"

    prec, _ = classify_module_precision("vlm.norm", torch.nn.LayerNorm(16))
    assert prec == "fp16"


def test_quantize_and_verify_no_silent_fp_fallback():
    fp_model = SmolVLAProxy()
    q_model, pmap = quantize_model_int8(fp_model)

    res = verify_no_silent_fp_fallback(q_model, pmap)
    assert res["silent_fp_fallbacks"] == 0
    assert res["verified_int8_layers"] > 0
    assert isinstance(q_model.vlm_with_expert.lm_backbone[0].q_proj, WeightOnlyInt8Linear)
    assert isinstance(q_model.action_out_proj, torch.nn.Linear)

    # Unquantized model checked against quantized precision map must raise RuntimeError
    with pytest.raises(RuntimeError, match="Silent FP fallback"):
        verify_no_silent_fp_fallback(fp_model, pmap)


def test_calibrate_and_measure_ptq_drift():
    fp_model = SmolVLAProxy()
    samples = [_sample(i) for i in range(6)]
    scales = calibrate_activation_scales(fp_model, samples)
    assert "vlm_with_expert.lm_backbone.0.q_proj" in scales
    assert scales["vlm_with_expert.lm_backbone.0.q_proj"]["absmax"] > 0.0
    assert scales["vlm_with_expert.lm_backbone.0.q_proj"]["int8_scale"] > 0.0

    q_model, pmap = quantize_model_int8(fp_model)
    drift = measure_ptq_drift(fp_model, q_model, samples, precision_map=pmap)
    assert drift["quant_size_mib"] < drift["fp16_size_mib"]
    assert drift["compression_ratio"] > 1.5
    assert drift["cosine_similarity_mean"] > 0.99
