"""Unit tests for pure-PyTorch NF4/INT4 QLoRA training and merging (no weight downloads)."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

TRAIN_DIR = Path(__file__).resolve().parents[1]
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))


def test_nf4_and_int4_quantize_dequantize_roundtrip():
    torch = pytest.importorskip("torch")
    import train_qlora  # noqa: E402

    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.float32)

    for qt in ("nf4", "int4"):
        for dq in (True, False):
            q = train_qlora.quantize_tensor_4bit(w, quant_type=qt, group_size=64, double_quant=dq)
            assert q["packed_weight"].dtype == torch.uint8
            assert q["packed_weight"].numel() == (64 * 128) // 2
            cb = train_qlora._codebook_tensor(qt)
            w_rec = train_qlora.dequantize_tensor_4bit(
                q["packed_weight"],
                out_features=64,
                in_features=128,
                group_size=64,
                codebook=cb,
                scales_fp16=q.get("scales_fp16"),
                scales_q=q.get("scales_q"),
                scales_2=q.get("scales_2"),
                dq_block_size=q.get("dq_block_size", 256),
                dtype=torch.float32,
            )
            assert w_rec.shape == w.shape
            cos = torch.nn.functional.cosine_similarity(w.reshape(1, -1), w_rec.reshape(1, -1)).item()
            # NF4 on Gaussian weights must exceed 0.99 cosine similarity
            assert cos > (0.99 if qt == "nf4" else 0.98), f"{qt} dq={dq} cos={cos}"


def test_qlora_linear_gradients_and_merge_exactness():
    torch = pytest.importorskip("torch")
    import train_qlora  # noqa: E402

    torch.manual_seed(7)
    base = torch.nn.Linear(64, 32, bias=True)
    qlin = train_qlora.QloraLinear(
        base,
        quant_type="nf4",
        group_size=32,
        double_quant=True,
        lora_r=8,
        lora_alpha=16.0,
        compute_dtype=torch.float32,
    )
    x = torch.randn(4, 64)

    # At init (lora_B == 0), output equals pure dequantized base linear
    y0 = qlin(x)
    y_base = torch.nn.functional.linear(x, qlin.dequantize_base(dtype=torch.float32), qlin.bias)
    assert torch.allclose(y0, y_base, atol=1e-5)

    # Backprop trains ONLY lora_A and lora_B (zero gradients on packed_weight / bias)
    loss = y0.pow(2).mean()
    loss.backward()
    assert qlin.lora_A is not None and qlin.lora_A.grad is not None
    assert qlin.lora_B is not None and qlin.lora_B.grad is not None
    assert qlin.packed_weight.grad is None
    assert qlin.packed_weight.requires_grad is False

    # Update lora weights and verify merge is bit-close to quantized forward
    with torch.no_grad():
        qlin.lora_B.add_(torch.randn_like(qlin.lora_B) * 0.05)
    y_qlora = qlin(x)
    merged = qlin.to_merged_linear(dtype=torch.float32)
    y_merged = merged(x)
    assert torch.allclose(y_qlora, y_merged, atol=1e-5)
    assert qlin.base_storage_bytes() < base.weight.numel() * 2


def test_apply_qlora_and_merge_respects_fp16_sensitive_layers():
    torch = pytest.importorskip("torch")
    import train_qlora  # noqa: E402

    class MockSmolVLA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.vlm_with_expert = torch.nn.Module()
            self.model.vlm_with_expert.vlm = torch.nn.Linear(64, 64)
            expert = torch.nn.Module()
            expert.q_proj = torch.nn.Linear(64, 64)
            expert.v_proj = torch.nn.Linear(64, 64)
            expert.down_proj = torch.nn.Linear(64, 64)
            self.model.vlm_with_expert.lm_expert = expert
            self.model.state_proj = torch.nn.Linear(32, 64)
            self.model.action_out_proj = torch.nn.Linear(64, 32)
            self.norm = torch.nn.LayerNorm(64)

    net = MockSmolVLA()
    info = train_qlora.apply_qlora(
        net,
        policy_type="smolvla",
        lora_r=8,
        lora_alpha=8.0,
        quant_type="nf4",
        group_size=32,
        double_quant=True,
        compute_dtype=torch.float32,
    )
    assert info["silent_fp_fallbacks"] == 0
    # vlm, q_proj, v_proj, down_proj are 4-bit quantized; state_proj & action_out_proj stay FP16 w/ LoRA
    assert info["quantized_4bit_layers"] == 4
    assert info["quantized_with_lora_layers"] == 2
    assert info["fp16_protected_with_lora_layers"] == 2
    assert isinstance(net.model.vlm_with_expert.vlm, train_qlora.QloraLinear)
    assert net.model.vlm_with_expert.vlm.lora_r == 0
    assert isinstance(net.model.vlm_with_expert.lm_expert.q_proj, train_qlora.QloraLinear)
    assert net.model.vlm_with_expert.lm_expert.q_proj.lora_r == 8
    assert isinstance(net.model.action_out_proj, train_qlora.LoraFpLinear)
    assert info["trainable_lora_params"] > 0

    merged_count = train_qlora.merge_qlora_inplace(net, dtype=torch.float32)
    assert merged_count == 6
    assert isinstance(net.model.vlm_with_expert.lm_expert.q_proj, torch.nn.Linear)
    assert isinstance(net.model.action_out_proj, torch.nn.Linear)


def test_train_models_qlora_dry_run(tmp_path):
    import train_models  # noqa: E402

    summary = train_models.train_model(
        "smolvla_1cam",
        tmp_path / "train",
        tmp_path / "out_q",
        steps=20,
        batch_size=4,
        use_qlora=True,
        qlora_quant_type="nf4",
        qlora_group_size=64,
        dry_run=True,
    )
    assert summary["status"] == "dry_run"
    assert summary["method"] == "qlora_nf4"
    assert summary["hyperparams"]["use_qlora"] is True
    assert "--quant-type" in summary["command"]
    assert "nf4" in summary["command"]
