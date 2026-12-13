"""Comprehensive unit tests for INT4 (W4A16) PTQ, flow-step drift, and assignment suite (#76-#83)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_VLA_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _VLA_DIR.parent
if str(_VLA_DIR) not in sys.path:
    sys.path.insert(0, str(_VLA_DIR))
if str(_REPO_ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "bench"))

from numbat_bench.stats import wilson_ci  # noqa: E402
from optimize.ffn_prune import discover_ffn_blocks  # noqa: E402
from optimize.int8_ptq import (  # noqa: E402
    SmolVLAProxy,
    WeightOnlyInt4Linear,
    calibrate_activation_scales,
    export_trt_int8_scales,
    measure_ptq_drift,
    quantize_model_int4,
    quantize_model_int8,
    verify_no_silent_fp_fallback,
)
from optimize.knob_sweep import FlowMatchingVLAProxy, measure_flow_step_drift  # noqa: E402
from optimize.run_assignment_suite import (  # noqa: E402
    estimate_params_and_gmacs,
    generate_ab_trial_sheet,
    generate_jetson_bench_script,
    render_protocol_markdown_table,
    score_ab_results,
)


def _smolvla_sample(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "image_tokens": torch.randn((1, 16, 128), generator=g),
        "state": torch.randn((1, 7), generator=g),
        "noisy_actions": torch.randn((1, 50, 7), generator=g),
    }


class _XVLAProxy(nn.Module):
    """Compact X-VLA-style proxy with soft prompts, prompt embeddings, norms, softmax, and action head."""

    def __init__(self, hidden: int = 256, ffn_dim: int = 512) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, hidden)
        self.soft_prompt_proj = nn.Linear(hidden, hidden)
        self.prompt_embed = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.attn_softmax = nn.Softmax(dim=-1)
        self.backbone_q = nn.Linear(hidden, hidden, bias=False)
        self.backbone_k = nn.Linear(hidden, hidden, bias=False)
        self.backbone_v = nn.Linear(hidden, hidden, bias=False)
        self.backbone_o = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.LayerNorm(hidden)
        self.w1 = nn.Linear(hidden, ffn_dim, bias=False)
        self.w3 = nn.Linear(hidden, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, hidden, bias=False)
        self.state_proj = nn.Linear(7, hidden)
        self.action_in_proj = nn.Linear(7, hidden)
        self.action_head = nn.Linear(hidden, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.soft_prompt_proj(x) + self.prompt_embed(x))
        q, k, v = self.backbone_q(h), self.backbone_k(h), self.backbone_v(h)
        attn = self.attn_softmax(torch.matmul(q, k.transpose(-2, -1)) / (q.shape[-1] ** 0.5))
        x = x + self.backbone_o(torch.matmul(attn, v))
        h2 = self.norm2(x)
        x = x + self.w2(torch.nn.functional.silu(self.w1(h2)) * self.w3(h2))
        return self.action_head(x)


@pytest.mark.parametrize(
    ("in_features", "out_features", "group_size"),
    [
        (128, 64, 128),   # exact multiple of group_size
        (200, 96, 128),   # even, non-multiple of group_size
        (135, 64, 128),   # odd AND non-multiple of group_size
        (65, 48, 128),    # smaller than group_size AND odd
    ],
)
def test_int4_bit_packing_roundtrip_and_non_multiple_widths(
    in_features: int, out_features: int, group_size: int
):
    g = torch.Generator().manual_seed(123)
    q_orig = torch.randint(-8, 8, (out_features, in_features), generator=g, dtype=torch.int8)
    packed = WeightOnlyInt4Linear.pack_int4(q_orig)
    assert packed.dtype == torch.uint8
    assert packed.shape == (out_features, (in_features + 1) // 2)

    unpacked = WeightOnlyInt4Linear.unpack_int4(packed, in_features)
    assert unpacked.dtype == torch.int8
    assert unpacked.shape == q_orig.shape
    assert torch.equal(unpacked, q_orig)

    # Full WeightOnlyInt4Linear from_linear + forward accuracy & compression
    for use_bias in (True, False):
        torch.manual_seed(7)
        lin = nn.Linear(in_features, out_features, bias=use_bias).eval()
        q_lin = WeightOnlyInt4Linear.from_linear(lin, group_size=group_size).eval()
        x = torch.randn(2, 5, in_features)
        with torch.no_grad():
            y_fp = lin(x)
            y_q = q_lin(x)
        assert y_q.shape == y_fp.shape
        assert torch.isfinite(y_q).all()
        cos = torch.nn.functional.cosine_similarity(y_fp.reshape(-1), y_q.reshape(-1), dim=0).item()
        assert cos > 0.97


def test_int4_compression_ratio_vs_fp16():
    torch.manual_seed(0)
    lin = nn.Linear(1024, 1024, bias=False)
    q_lin = WeightOnlyInt4Linear.from_linear(lin, group_size=128)
    fp16_bytes = lin.weight.numel() * 2
    int4_bytes = q_lin.storage_bytes()
    ratio = fp16_bytes / int4_bytes
    assert 3.5 <= ratio <= 4.0

    # Non-multiple of group_size with bias
    lin_odd = nn.Linear(300, 256, bias=True)
    q_odd = WeightOnlyInt4Linear.from_linear(lin_odd, group_size=128)
    fp16_odd = (lin_odd.weight.numel() + lin_odd.bias.numel()) * 2
    ratio_odd = fp16_odd / q_odd.storage_bytes()
    assert 3.5 <= ratio_odd <= 4.0


def test_quantize_model_int4_preserves_sensitive_layers_and_catches_fallback():
    torch.manual_seed(0)
    fp_model = _XVLAProxy(hidden=256, ffn_dim=1024).eval()
    q_model, pmap = quantize_model_int4(fp_model, group_size=128)
    by_name = {e["name"]: e for e in pmap}

    # Sensitive layers must stay FP16
    for sensitive in (
        "embed_tokens",
        "soft_prompt_proj",
        "prompt_embed",
        "norm1",
        "attn_softmax",
        "norm2",
        "state_proj",
        "action_in_proj",
        "action_head",
    ):
        assert by_name[sensitive]["precision"] == "fp16", sensitive

    assert isinstance(q_model.soft_prompt_proj, nn.Linear)
    assert isinstance(q_model.prompt_embed, nn.Linear)
    assert isinstance(q_model.action_head, nn.Linear)

    # Backbone/expert linear layers must be WeightOnlyInt4Linear
    for quantized in ("backbone_q", "backbone_k", "backbone_v", "backbone_o", "w1", "w2", "w3"):
        assert by_name[quantized]["precision"] == "int4", quantized
        assert isinstance(getattr(q_model, quantized), WeightOnlyInt4Linear)

    # Verification passes on properly quantized model
    check = verify_no_silent_fp_fallback(q_model, pmap)
    assert check["silent_fp_fallbacks"] == 0
    assert check["verified_int4_layers"] == 7

    # Unquantized FP model checked against INT4 precision map must fail loudly
    with pytest.raises(RuntimeError, match="Silent FP fallback"):
        verify_no_silent_fp_fallback(fp_model, pmap)

    # Single silently reverted layer must also fail loudly
    broken = copy.deepcopy(q_model)
    broken.w2 = nn.Linear(1024, 256, bias=False)
    with pytest.raises(RuntimeError, match="Silent FP fallback"):
        verify_no_silent_fp_fallback(broken, pmap)

    # End-to-end drift & compression check
    samples = [torch.randn(1, 8, 256) for _ in range(4)]
    drift = measure_ptq_drift(fp_model, q_model, samples, precision_map=pmap)
    assert drift["int4_layers"] == 7
    assert drift["quant_size_mib"] < drift["fp16_size_mib"]
    assert drift["compression_ratio"] > 2.5
    assert drift["cosine_similarity_mean"] > 0.95


def test_trt_int8_scales_export_and_xvla_ffn_discovery(tmp_path):
    fp_model = _XVLAProxy(hidden=128, ffn_dim=256).eval()
    wrapper = nn.Module()
    wrapper.block0 = fp_model
    specs_nested = discover_ffn_blocks(wrapper)
    assert any(s.name == "block0" and s.gate_attr == "w1" and s.up_attr == "w3" and s.down_attr == "w2" for s in specs_nested)

    scales = calibrate_activation_scales(fp_model, [torch.randn(1, 4, 128) for _ in range(3)])
    out_json = export_trt_int8_scales(scales, tmp_path / "trt_int8_scales.json", metadata={"model": "xvla_proxy"})
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["format"] == "tensorrt_int8_symmetric_v1"
    assert payload["num_layers"] == len(scales)
    assert "backbone_q" in payload["layers"]
    lo, hi = payload["layers"]["backbone_q"]["dynamic_range"]
    assert lo == pytest.approx(-hi) and hi > 0.0


def test_estimate_params_and_gmacs_across_precisions():
    torch.manual_seed(0)
    fp = SmolVLAProxy().eval()
    q8, _ = quantize_model_int8(fp)
    q4, _ = quantize_model_int4(fp, group_size=128)
    sample = _smolvla_sample(0)

    fp_dyn = estimate_params_and_gmacs(fp, sample)
    q8_dyn = estimate_params_and_gmacs(q8, sample)
    q4_dyn = estimate_params_and_gmacs(q4, sample)
    fp_static = estimate_params_and_gmacs(fp)

    assert fp_dyn["mode"] == "hooked_forward"
    assert fp_static["mode"] == "static_estimate"
    assert fp_dyn["params"] == q8_dyn["params"] == q4_dyn["params"]
    assert q4_dyn["storage_bytes"] < q8_dyn["storage_bytes"] < fp_dyn["storage_bytes"]
    assert fp_dyn["gmacs"] > 0.0
    assert fp_dyn["macs"] == q8_dyn["macs"] == q4_dyn["macs"]
    assert fp_dyn["gflops"] == pytest.approx(round(2.0 * fp_dyn["macs"] / 1e9, 4))


def test_render_protocol_markdown_table_matches_docs_section_5():
    md = render_protocol_markdown_table(
        [
            {
                "variant": "Baseline (FP16 compiled)",
                "precision": "fp16",
                "params_m": 450.0,
                "gmacs": 28.5,
                "size_gb": 0.90,
                "peak_ram_gb": 4.2,
                "p50_ms": 110.2,
                "p99_ms": 124.8,
                "rate_hz": 9.1,
                "energy_inf_mj": 1320.0,
                "energy_ep_j": 180.0,
                "successes": 18,
                "trials": 20,
                "partial_stages": {"reach": 20, "grasp": 19, "lift": 18, "place": 18},
            },
        ],
        hardware_meta="Jetson Orin Nano 8GB, 15W, JetPack 6.1",
        calibration_meta="numbat/local-demonstrations, 256 val samples",
        export_check_meta="max_abs=0.012, mean_abs=0.002, mse=1.1e-5",
    )
    lines = md.strip().splitlines()
    assert lines[0] == (
        "| Variant | Precision | Params (M) | GMACs | Size (GB) | Peak RAM (GB) | "
        "p50 / p99 (ms) | Rate (Hz) | Energy/inf (mJ) | Energy/ep (J) | "
        "Success (95% Wilson CI) | Partial (R/G/L/P) |"
    )
    assert lines[1] == "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"
    assert "Baseline (FP16 compiled)" in lines[2]
    assert "110.2 / 124.8" in lines[2]
    assert "18/20 (90%," in lines[2]
    assert "20/19/18/18" in lines[2]
    assert "- **Hardware / Power mode / JetPack:** Jetson Orin Nano 8GB, 15W, JetPack 6.1" in md
    assert "- **Calibration set:** numbat/local-demonstrations, 256 val samples" in md
    assert "- **On-device export check (vs FP16):** max_abs=0.012, mean_abs=0.002, mse=1.1e-5" in md


def test_generate_ab_trial_sheet_balanced_interleaved_and_blind(tmp_path):
    sheet = generate_ab_trial_sheet(
        "smolvla_fp16_baseline",
        "smolvla_int8_kd",
        n_trials=20,
        classes=("glue_stick", "small_block"),
        seed=42,
        out_dir=tmp_path,
    )
    assert sheet["n_trials_per_condition"] == 20
    assert sheet["total_trials"] == 40
    trials = sheet["trials"]
    assert len(trials) == 40

    # Balanced across conditions and classes
    a_trials = [t for t in trials if t["condition"] == "A"]
    b_trials = [t for t in trials if t["condition"] == "B"]
    assert len(a_trials) == 20 and len(b_trials) == 20
    for group in (a_trials, b_trials):
        assert sum(1 for t in group if t["object_class"] == "glue_stick") == 10
        assert sum(1 for t in group if t["object_class"] == "small_block") == 10

    # Strictly paired & interleaved with matched start positions
    ab_first = 0
    ba_first = 0
    for i in range(0, 40, 2):
        t1, t2 = trials[i], trials[i + 1]
        assert t1["pair_id"] == t2["pair_id"]
        assert {t1["condition"], t2["condition"]} == {"A", "B"}
        assert t1["object_class"] == t2["object_class"]
        assert t1["grid_cell"] == t2["grid_cell"]
        assert t1["orientation_deg"] == t2["orientation_deg"]
        assert t1["box_id"] == t2["box_id"]
        assert t1["blind_code"] != t2["blind_code"]
        if t1["condition"] == "A":
            ab_first += 1
        else:
            ba_first += 1
    assert ab_first == 10 and ba_first == 10

    # Blind scorer outputs must NOT reveal variant names
    scorer_md = (tmp_path / "ab_scorer_sheet.md").read_text(encoding="utf-8")
    scorer_json = (tmp_path / "ab_scorer_sheet.json").read_text(encoding="utf-8")
    assert "smolvla_fp16_baseline" not in scorer_md
    assert "smolvla_int8_kd" not in scorer_md
    assert "smolvla_fp16_baseline" not in scorer_json
    assert "smolvla_int8_kd" not in scorer_json
    assert "Policy-X" in scorer_md and "Policy-Y" in scorer_md


def _fill_ab_outcomes(sheet: dict, a_successes: int, b_successes: int) -> dict:
    filled = copy.deepcopy(sheet)
    a_seen = 0
    b_seen = 0
    for t in filled["trials"]:
        if t["condition"] == "A":
            ok = a_seen < a_successes
            a_seen += 1
        else:
            ok = b_seen < b_successes
            b_seen += 1
        t["reach"] = True
        t["grasp"] = True if ok else (a_seen % 2 == 0)
        t["lift"] = ok
        t["place"] = ok
        t["success"] = ok
    return filled


def test_score_ab_results_wilson_ci_and_vla_pass_marks(tmp_path):
    sheet = generate_ab_trial_sheet("fp16_base", "int8_cand", n_trials=20, seed=42)

    # 1. Passing case: 18/20 vs 17/20 (85% >= 80%, drop 5.0 pts <= 5.0 pts)
    pass_data = _fill_ab_outcomes(sheet, a_successes=18, b_successes=17)
    pass_path = tmp_path / "pass_trials.json"
    pass_path.write_text(json.dumps(pass_data), encoding="utf-8")
    res_pass = score_ab_results(pass_path)

    lo_a, hi_a = wilson_ci(18, 20)
    lo_b, hi_b = wilson_ci(17, 20)
    assert res_pass["baseline"]["ci95_low"] == pytest.approx(lo_a, abs=1e-5)
    assert res_pass["baseline"]["ci95_high"] == pytest.approx(hi_a, abs=1e-5)
    assert res_pass["candidate"]["ci95_low"] == pytest.approx(lo_b, abs=1e-5)
    assert res_pass["candidate"]["ci95_high"] == pytest.approx(hi_b, abs=1e-5)
    assert res_pass["comparison"]["drop_pts"] == pytest.approx(5.0)
    assert res_pass["checks"]["vla_01_candidate_pass"] is True
    assert res_pass["checks"]["vla_03_drop_pass"] is True
    assert res_pass["checks"]["overall_pass"] is True
    assert res_pass["candidate"]["partial_stages"]["reach"] == 20
    assert res_pass["candidate"]["partial_stages"]["place"] == 17

    # 2. VLA-03 failure: 19/20 vs 17/20 (candidate >= 80%, but drop is 10 pts > 5 pts)
    fail_drop = score_ab_results(_fill_ab_outcomes(sheet, a_successes=19, b_successes=17))
    assert fail_drop["comparison"]["drop_pts"] == pytest.approx(10.0)
    assert fail_drop["checks"]["vla_01_candidate_pass"] is True
    assert fail_drop["checks"]["vla_03_drop_pass"] is False
    assert fail_drop["checks"]["overall_pass"] is False

    # 3. VLA-01 failure: 16/20 vs 15/20 (drop 5 pts <= 5 pts, but candidate 75% < 80%)
    fail_vla01 = score_ab_results(_fill_ab_outcomes(sheet, a_successes=16, b_successes=15))
    lo_16, hi_16 = wilson_ci(16, 20)
    assert fail_vla01["baseline"]["ci95_low"] == pytest.approx(lo_16, abs=1e-5)
    assert fail_vla01["baseline"]["ci95_high"] == pytest.approx(hi_16, abs=1e-5)
    assert fail_vla01["checks"]["vla_01_baseline_pass"] is True
    assert fail_vla01["checks"]["vla_01_candidate_pass"] is False
    assert fail_vla01["checks"]["vla_03_drop_pass"] is True
    assert fail_vla01["checks"]["overall_pass"] is False


def test_generate_jetson_bench_script(tmp_path):
    script = generate_jetson_bench_script(tmp_path / "jetson_bench_variants.sh")
    text = script.read_text(encoding="utf-8")
    assert "nvpmodel -q" in text
    assert "tegrastats" in text
    assert "--warmup 10" in text
    assert "--runs 100" in text
    assert "numbat_bench run" in text
    assert "xvla_int4_w4a16" in text
    assert "smolvla_int8_ptq" in text


def test_knob_sweep_flow_step_drift_helper():
    torch.manual_seed(0)
    model = FlowMatchingVLAProxy().eval()
    g = torch.Generator().manual_seed(7)
    inputs = [
        (
            torch.randn((1, 128, 128), generator=g),
            torch.randn((1, 7), generator=g),
            torch.randn((1, 50, 7), generator=g),
        )
        for _ in range(4)
    ]

    drift = measure_flow_step_drift(
        lambda steps: [model(vis, state, noise, flow_steps=steps) for vis, state, noise in inputs],
        flow_steps_list=(10, 5, 3),
        reference_steps=10,
    )
    assert drift["reference_steps"] == 10
    by_s = drift["by_flow_steps"]
    assert set(by_s.keys()) == {"10", "5", "3"}

    assert by_s["10"]["max_abs_diff"] == 0.0
    assert by_s["10"]["mean_abs_diff"] == 0.0
    assert by_s["10"]["mse"] == 0.0
    assert by_s["10"]["cosine_similarity_mean"] == pytest.approx(1.0)

    for key in ("5", "3"):
        assert by_s[key]["samples"] == 4
        assert by_s[key]["max_abs_diff"] >= 0.0
        assert by_s[key]["mse"] >= 0.0
        assert -1.0 <= by_s[key]["cosine_similarity_mean"] <= 1.0
