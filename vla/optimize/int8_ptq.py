#!/usr/bin/env python3
"""Mixed-precision INT8 post-training quantization pipeline for SmolVLA (#77, VLA-07 step 2).

Linear layers in vision/VLM/action-expert blocks are quantized to symmetric
per-channel INT8, while action-output layers, state/time projections,
normalisation layers (LayerNorm/RMSNorm), and softmax layers stay in FP16.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_FP16_PATTERNS: tuple[str, ...] = (
    "action_out_proj",
    "action_in_proj",
    "state_proj",
    "action_time_mlp",
    "lm_head",
    "embed_tokens",
    "embeddings",
    "norm",
    "softmax",
)

_NORM_TYPES = (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)
_SOFTMAX_TYPES = (nn.Softmax, nn.LogSoftmax)


class WeightOnlyInt8Linear(nn.Module):
    """Per-channel symmetric INT8 weight-only linear layer (dequantizes on forward)."""

    def __init__(self, in_features: int, out_features: int, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("weight_int8", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.empty((out_features, 1), dtype=torch.float16))
        if bias is not None:
            self.register_parameter("bias", nn.Parameter(bias.detach().clone()))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "WeightOnlyInt8Linear":
        """Quantize a floating-point ``nn.Linear`` to symmetric per-channel INT8."""
        w = linear.weight.detach().float()
        max_val = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_val / 127.0).to(torch.float16)
        q = torch.clamp(torch.round(w / scale.float()), -127, 127).to(torch.int8)
        mod = cls(linear.in_features, linear.out_features, bias=linear.bias)
        mod.weight_int8.copy_(q)
        mod.scale.copy_(scale)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(x.dtype) * self.scale.to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


def _is_norm_or_softmax(module: nn.Module) -> str | None:
    if isinstance(module, _NORM_TYPES) or "norm" in type(module).__name__.lower():
        return "normalization layer kept FP16"
    if isinstance(module, _SOFTMAX_TYPES) or "softmax" in type(module).__name__.lower():
        return "softmax layer kept FP16"
    return None


def classify_module_precision(
    name: str,
    module: nn.Module,
    keep_fp16_patterns: tuple[str, ...] = DEFAULT_FP16_PATTERNS,
) -> tuple[str, str]:
    """Return ``('int8' | 'fp16', reason)`` for a named leaf/parameterized module."""
    norm_reason = _is_norm_or_softmax(module)
    if norm_reason is not None:
        return "fp16", norm_reason

    lower = name.lower()
    if isinstance(module, nn.Linear):
        for pat in keep_fp16_patterns:
            if pat.lower() in lower:
                return "fp16", f"matches FP16-sensitive pattern '{pat}'"
        return "int8", "linear layer quantized to INT8"

    if isinstance(module, nn.Embedding):
        return "fp16", "embedding table kept FP16"

    return "fp16", f"{type(module).__name__} kept FP16"


def build_precision_map(
    model: nn.Module,
    keep_fp16_patterns: tuple[str, ...] = DEFAULT_FP16_PATTERNS,
) -> list[dict[str, Any]]:
    """Build per-layer precision map for all leaf/quantizable modules in ``model``."""
    entries: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        if not name:
            continue
        is_leaf = len(list(module.children())) == 0
        if not is_leaf and not isinstance(module, (nn.Linear, WeightOnlyInt8Linear)):
            continue
        params = sum(p.numel() for p in module.parameters(recurse=False))
        buffers = sum(b.numel() for b in module.buffers(recurse=False))
        if params == 0 and buffers == 0 and _is_norm_or_softmax(module) is None:
            continue

        precision, reason = classify_module_precision(name, module, keep_fp16_patterns)
        if isinstance(module, WeightOnlyInt8Linear):
            precision = "int8"
            reason = "quantized WeightOnlyInt8Linear"

        weight_elems = module.weight_int8.numel() if isinstance(module, WeightOnlyInt8Linear) else (
            module.weight.numel() if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor) else 0
        )
        bias_elems = module.bias.numel() if getattr(module, "bias", None) is not None else 0
        fp16_bytes = (weight_elems + bias_elems) * 2
        if precision == "int8" and weight_elems > 0:
            scale_bytes = module.out_features * 2 if hasattr(module, "out_features") else 0
            quant_bytes = weight_elems * 1 + scale_bytes + bias_elems * 2
        else:
            quant_bytes = fp16_bytes

        entries.append({
            "name": name,
            "type": type(module).__name__,
            "precision": precision,
            "reason": reason,
            "params": int(weight_elems + bias_elems),
            "weight_bytes_fp16": int(fp16_bytes),
            "weight_bytes_quant": int(quant_bytes),
        })
    return entries


def calibrate_activation_scales(
    model: nn.Module,
    samples: list[Any],
    forward_fn: Callable[[nn.Module, Any], Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Collect per-layer input activation min/max/absmax and symmetric INT8 scale."""
    stats: dict[str, dict[str, float]] = {}
    hooks = []

    def _make_hook(layer_name: str):
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...], _out: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            t = inputs[0].detach().float()
            cur_min = float(t.min().item())
            cur_max = float(t.max().item())
            cur_abs = max(abs(cur_min), abs(cur_max))
            entry = stats.setdefault(layer_name, {"min": cur_min, "max": cur_max, "absmax": cur_abs, "batches": 0})
            entry["min"] = min(entry["min"], cur_min)
            entry["max"] = max(entry["max"], cur_max)
            entry["absmax"] = max(entry["absmax"], cur_abs)
            entry["batches"] += 1

        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for sample in samples:
                if forward_fn is not None:
                    forward_fn(model, sample)
                else:
                    model(sample)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    for entry in stats.values():
        absmax = max(float(entry["absmax"]), 1e-8)
        entry["int8_scale"] = absmax / 127.0
    return stats


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def quantize_model_int8(
    model: nn.Module,
    *,
    keep_fp16_patterns: tuple[str, ...] = DEFAULT_FP16_PATTERNS,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Deep-copy ``model`` and quantize eligible ``nn.Linear`` layers to INT8."""
    q_model = copy.deepcopy(model).eval()
    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in q_model.named_modules():
        if isinstance(mod, nn.Linear):
            prec, _ = classify_module_precision(name, mod, keep_fp16_patterns)
            if prec == "int8":
                targets.append((name, mod))

    for name, lin in targets:
        _set_submodule(q_model, name, WeightOnlyInt8Linear.from_linear(lin))

    pmap = build_precision_map(q_model, keep_fp16_patterns)
    return q_model, pmap


def verify_no_silent_fp_fallback(
    model: nn.Module,
    precision_map: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fail loudly if any layer marked ``int8`` in ``precision_map`` remained a float ``nn.Linear``."""
    modules = dict(model.named_modules())
    allowed_types: tuple[type[nn.Module], ...] = (WeightOnlyInt8Linear,)
    try:
        import torch.ao.nn.quantized.dynamic as qdyn  # noqa: PLC0415

        allowed_types = (WeightOnlyInt8Linear, qdyn.Linear)
    except Exception:
        pass

    fallbacks: list[str] = []
    verified_int8 = 0
    for entry in precision_map:
        if entry["precision"] != "int8":
            continue
        mod = modules.get(entry["name"])
        if mod is None or isinstance(mod, nn.Linear) or not isinstance(mod, allowed_types):
            fallbacks.append(f"{entry['name']} ({type(mod).__name__ if mod is not None else 'missing'})")
        else:
            verified_int8 += 1

    if fallbacks:
        raise RuntimeError(
            f"Silent FP fallback detected in {len(fallbacks)} INT8-marked layer(s): {', '.join(fallbacks[:10])}"
        )
    return {"verified_int8_layers": verified_int8, "silent_fp_fallbacks": 0}


def _model_storage_bytes(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return int(total)


def measure_ptq_drift(
    fp_model: nn.Module,
    quant_model: nn.Module,
    samples: list[Any],
    forward_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
    precision_map: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare FP16/FP32 baseline outputs against quantized model outputs and report sizes."""
    fp_model.eval()
    quant_model.eval()
    max_abs = 0.0
    abs_sum = 0.0
    sq_sum = 0.0
    elem_count = 0
    cos_sims: list[float] = []

    with torch.no_grad():
        for sample in samples:
            y_fp = (forward_fn(fp_model, sample) if forward_fn else fp_model(sample)).detach().float().cpu()
            y_q = (forward_fn(quant_model, sample) if forward_fn else quant_model(sample)).detach().float().cpu()
            diff = (y_fp - y_q).abs()
            max_abs = max(max_abs, float(diff.max().item()))
            abs_sum += float(diff.sum().item())
            sq_sum += float((diff * diff).sum().item())
            elem_count += diff.numel()
            fp_f = y_fp.reshape(-1)
            q_f = y_q.reshape(-1)
            denom = float(fp_f.norm().item() * q_f.norm().item())
            cos_sims.append(float(torch.dot(fp_f, q_f).item() / denom) if denom > 0.0 else 1.0)

    pmap = precision_map or build_precision_map(quant_model)
    fp16_bytes = sum(e["weight_bytes_fp16"] for e in pmap)
    quant_bytes = sum(e["weight_bytes_quant"] for e in pmap)
    int8_layers = sum(1 for e in pmap if e["precision"] == "int8")
    fp16_layers = sum(1 for e in pmap if e["precision"] == "fp16")
    total_params = sum(e["params"] for e in pmap)
    int8_params = sum(e["params"] for e in pmap if e["precision"] == "int8")

    fp16_mib = fp16_bytes / (1024 * 1024)
    quant_mib = quant_bytes / (1024 * 1024)
    return {
        "samples": len(samples),
        "max_abs_diff": max_abs,
        "mean_abs_diff": abs_sum / max(1, elem_count),
        "mse": sq_sum / max(1, elem_count),
        "cosine_similarity_mean": sum(cos_sims) / max(1, len(cos_sims)),
        "fp16_size_mib": round(fp16_mib, 4),
        "quant_size_mib": round(quant_mib, 4),
        "compression_ratio": round(fp16_mib / max(quant_mib, 1e-9), 3),
        "actual_buffer_param_mib": round(_model_storage_bytes(quant_model) / (1024 * 1024), 4),
        "int8_layers": int8_layers,
        "fp16_layers": fp16_layers,
        "int8_param_fraction": round(int8_params / max(1, total_params), 4),
    }


class _TransformerBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.attn_softmax = nn.Softmax(dim=-1)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp_up = nn.Linear(dim, ffn_dim)
        self.mlp_down = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn = self.attn_softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1]))
        x = x + self.o_proj(torch.matmul(attn, v))
        h2 = self.norm2(x)
        return x + self.mlp_down(F.gelu(self.mlp_up(h2)))


class SmolVLAProxy(nn.Module):
    """Compact proxy mirroring SmolVLA's module hierarchy and (B, 50, 7) action output."""

    def __init__(self, hidden: int = 128, ffn_dim: int = 384, n_layers: int = 4, chunk_len: int = 50, action_dim: int = 7) -> None:
        super().__init__()
        self.chunk_len = chunk_len
        self.vlm_with_expert = nn.Module()
        self.vlm_with_expert.vision_encoder = nn.ModuleList([_TransformerBlock(hidden, ffn_dim) for _ in range(2)])
        self.vlm_with_expert.lm_backbone = nn.ModuleList([_TransformerBlock(hidden, ffn_dim) for _ in range(n_layers)])
        self.vlm_with_expert.action_expert = nn.ModuleList([_TransformerBlock(hidden, ffn_dim) for _ in range(n_layers)])
        self.state_proj = nn.Linear(action_dim, hidden)
        self.action_in_proj = nn.Linear(action_dim, hidden)
        self.action_time_mlp = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.final_norm = nn.LayerNorm(hidden)
        self.action_out_proj = nn.Linear(hidden, action_dim)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        vis = obs["image_tokens"]
        for blk in self.vlm_with_expert.vision_encoder:
            vis = blk(vis)
        state_tok = self.state_proj(obs["state"]).unsqueeze(1)
        x = torch.cat([vis, state_tok], dim=1)
        for blk in self.vlm_with_expert.lm_backbone:
            x = blk(x)
        act_tok = self.action_in_proj(obs["noisy_actions"])
        ctx = x.mean(dim=1, keepdim=True).expand_as(act_tok)
        act = self.action_time_mlp(torch.cat([act_tok, ctx], dim=-1))
        for blk in self.vlm_with_expert.action_expert:
            act = blk(act)
        return self.action_out_proj(self.final_norm(act))[:, :self.chunk_len, :]


def _proxy_samples(n: int, seed: int = 0) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    return [
        {
            "image_tokens": torch.randn((1, 16, 128), generator=gen),
            "state": torch.randn((1, 7), generator=gen),
            "noisy_actions": torch.randn((1, 50, 7), generator=gen),
        }
        for _ in range(n)
    ]


def _bench_latency(model: nn.Module, sample: Any, runs: int, warmup: int = 10) -> dict[str, float]:
    model.eval()
    times_ms: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            model(sample)
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            model(sample)
            times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    times_ms.sort()
    n = len(times_ms)
    return {
        "runs": n,
        "p50_ms": round(times_ms[n // 2], 3),
        "p95_ms": round(times_ms[min(n - 1, int(0.95 * n))], 3),
        "max_ms": round(times_ms[-1], 3),
    }


def run_proxy_ptq(out_dir: Path, *, calib_samples: int = 32, runs: int = 50) -> dict[str, Any]:
    """Run the full mixed-precision INT8 PTQ pipeline end-to-end on ``SmolVLAProxy``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    fp_model = SmolVLAProxy().eval()
    calib = _proxy_samples(calib_samples, seed=10)
    eval_samples = _proxy_samples(16, seed=99)

    act_scales = calibrate_activation_scales(fp_model, calib)
    q_model, pmap = quantize_model_int8(fp_model)
    fallback_check = verify_no_silent_fp_fallback(q_model, pmap)
    drift = measure_ptq_drift(fp_model, q_model, eval_samples, precision_map=pmap)
    fp_lat = _bench_latency(fp_model, eval_samples[0], runs=runs)
    q_lat = _bench_latency(q_model, eval_samples[0], runs=runs)

    summary = {
        "mode": "proxy",
        "model": "SmolVLAProxy",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "calibrated_linear_layers": len(act_scales),
        "fallback_check": fallback_check,
        "drift": drift,
        "latency_fp32_cpu": fp_lat,
        "latency_int8_weight_cpu": q_lat,
    }
    (out_dir / "ptq_proxy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "precision_map.json").write_text(json.dumps(pmap, indent=2), encoding="utf-8")
    return summary


def run_checkpoint_ptq(checkpoint_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Load a merged LeRobot SmolVLA checkpoint, quantize eligible linears to INT8, and verify."""
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: PLC0415

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = SmolVLAPolicy.from_pretrained(str(checkpoint_dir), local_files_only=True).eval()
    q_policy, pmap = quantize_model_int8(policy)
    fallback_check = verify_no_silent_fp_fallback(q_policy, pmap)
    fp16_bytes = sum(e["weight_bytes_fp16"] for e in pmap)
    quant_bytes = sum(e["weight_bytes_quant"] for e in pmap)
    summary = {
        "mode": "checkpoint",
        "checkpoint": str(checkpoint_dir),
        "fallback_check": fallback_check,
        "fp16_size_mib": round(fp16_bytes / (1024 * 1024), 3),
        "quant_size_mib": round(quant_bytes / (1024 * 1024), 3),
        "int8_layers": sum(1 for e in pmap if e["precision"] == "int8"),
        "fp16_layers": sum(1 for e in pmap if e["precision"] == "fp16"),
    }
    (out_dir / "ptq_checkpoint_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "precision_map.json").write_text(json.dumps(pmap, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mixed-precision INT8 PTQ for SmolVLA (#77)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--proxy", action="store_true", help="Run end-to-end PTQ verification on SmolVLAProxy")
    group.add_argument("--checkpoint", type=Path, help="Merged LeRobot SmolVLA checkpoint directory")
    parser.add_argument("--calib-samples", type=int, default=32)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("outputs/77-ptq"))
    args = parser.parse_args(argv)

    if args.proxy:
        summary = run_proxy_ptq(args.out, calib_samples=args.calib_samples, runs=args.runs)
    else:
        summary = run_checkpoint_ptq(args.checkpoint, args.out)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
