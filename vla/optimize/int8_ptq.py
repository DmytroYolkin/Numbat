#!/usr/bin/env python3
"""Mixed-precision INT8 & groupwise INT4 (W4A16) post-training quantization (#77, VLA-07 step 2).

Linear layers in vision/VLM/action-expert blocks are quantized to symmetric
per-channel INT8 or groupwise symmetric INT4 (for ~900 M X-VLA on Jetson 8 GB),
while action-output layers, state/time projections, prompt embeddings,
normalisation layers (LayerNorm/RMSNorm), and softmax layers stay in FP16.
"""
from __future__ import annotations

import argparse
import copy
import inspect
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
    "action_head",
    "state_proj",
    "action_time_mlp",
    "lm_head",
    "embed_tokens",
    "embeddings",
    "soft_prompt",
    "prompt_embed",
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
        device = linear.weight.device
        w = linear.weight.detach().float()
        max_val = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_val / 127.0).to(torch.float16)
        q = torch.clamp(torch.round(w / scale.float().clamp(min=1e-8)), -127, 127).to(torch.int8)
        mod = cls(linear.in_features, linear.out_features, bias=linear.bias).to(device)
        mod.weight_int8.copy_(q)
        mod.scale.copy_(scale)
        return mod

    def storage_bytes(self) -> int:
        """Exact weight + scale + bias storage in bytes."""
        total = self.weight_int8.numel() * self.weight_int8.element_size()
        total += self.scale.numel() * self.scale.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized weight view for modules (such as nn.MultiheadAttention) that read .weight directly."""
        dtype = self.bias.dtype if self.bias is not None else torch.float32
        return self.weight_int8.to(dtype) * self.scale.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(x.dtype) * self.scale.to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


class WeightOnlyInt4Linear(nn.Module):
    """Groupwise symmetric INT4 weight-only linear layer (W4A16, 2 weights packed per uint8).

    Stores signed INT4 weights in ``[-8, 7]`` packed into ``weight_packed`` (``uint8``)
    and per-group ``float16`` scales (default ``group_size=128``). Handles arbitrary
    ``in_features`` (including odd or non-multiple-of-``group_size`` widths) cleanly.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 128,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"in_features and out_features must be positive, got ({in_features}, {out_features})")
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.num_groups = math.ceil(self.in_features / self.group_size)
        self.packed_in_features = (self.in_features + 1) // 2

        self.register_buffer(
            "weight_packed",
            torch.empty((self.out_features, self.packed_in_features), dtype=torch.uint8),
        )
        self.register_buffer(
            "scales",
            torch.empty((self.out_features, self.num_groups), dtype=torch.float16),
        )
        if bias is not None:
            self.register_parameter("bias", nn.Parameter(bias.detach().clone()))
        else:
            self.bias = None

    @staticmethod
    def pack_int4(q: torch.Tensor) -> torch.Tensor:
        """Pack signed int8 tensor in ``[-8, 7]`` of shape ``(out, in)`` into ``uint8`` ``(out, ceil(in/2))``."""
        if q.ndim != 2:
            raise ValueError(f"Expected 2D quantized weight tensor, got shape {tuple(q.shape)}")
        if q.shape[1] % 2 == 1:
            q = F.pad(q, (0, 1), value=0)
        u = (q.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
        lo = u[:, 0::2] & 0x0F
        hi = (u[:, 1::2] & 0x0F) << 4
        return lo | hi

    @staticmethod
    def unpack_int4(weight_packed: torch.Tensor, in_features: int) -> torch.Tensor:
        """Unpack ``uint8`` packed tensor back into signed ``int8`` tensor of shape ``(out, in_features)``."""
        lo = (weight_packed & 0x0F).to(torch.int8) - 8
        hi = ((weight_packed >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((lo, hi), dim=-1).reshape(weight_packed.shape[0], -1)
        return unpacked[:, :in_features]

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, group_size: int = 128) -> "WeightOnlyInt4Linear":
        """Quantize a floating-point ``nn.Linear`` to groupwise symmetric INT4 (W4A16)."""
        device = linear.weight.device
        out_features, in_features = linear.out_features, linear.in_features
        num_groups = math.ceil(in_features / group_size)
        padded_in = num_groups * group_size

        w = linear.weight.detach().float()
        if padded_in > in_features:
            w_pad = F.pad(w, (0, padded_in - in_features), value=0.0)
        else:
            w_pad = w

        w_grp = w_pad.reshape(out_features, num_groups, group_size)
        max_val = w_grp.abs().amax(dim=2, keepdim=True).clamp(min=1e-8)
        scale = (max_val / 7.0).to(torch.float16)
        scale_f = scale.float().clamp(min=1e-8)
        q_grp = torch.clamp(torch.round(w_grp / scale_f), -8, 7).to(torch.int8)
        q = q_grp.reshape(out_features, padded_in)[:, :in_features]
        packed = cls.pack_int4(q)

        mod = cls(in_features, out_features, group_size=group_size, bias=linear.bias).to(device)
        mod.weight_packed.copy_(packed)
        mod.scales.copy_(scale.squeeze(-1))
        return mod

    def storage_bytes(self) -> int:
        """Exact packed-INT4 weight + FP16 scale + optional bias storage in bytes."""
        total = self.weight_packed.numel() * self.weight_packed.element_size()
        total += self.scales.numel() * self.scales.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dequantize packed INT4 weights to ``dtype``."""
        q = self.unpack_int4(self.weight_packed, self.in_features)
        scales_exp = self.scales.repeat_interleave(self.group_size, dim=1)[:, : self.in_features]
        return q.to(dtype) * scales_exp.to(dtype)

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized weight view for modules (such as nn.MultiheadAttention) that read .weight directly."""
        dtype = self.bias.dtype if self.bias is not None else torch.float32
        return self.dequantize(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize(dtype=x.dtype)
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
    *,
    target_precision: str = "int8",
) -> tuple[str, str]:
    """Return ``('int8' | 'int4' | 'fp16', reason)`` for a named leaf/parameterized module."""
    norm_reason = _is_norm_or_softmax(module)
    if norm_reason is not None:
        return "fp16", norm_reason

    lower = name.lower()
    if isinstance(module, nn.Linear):
        for pat in keep_fp16_patterns:
            if pat.lower() in lower:
                return "fp16", f"matches FP16-sensitive pattern '{pat}'"
        prec = target_precision.lower()
        return prec, f"linear layer quantized to {prec.upper()}"

    if isinstance(module, nn.Embedding):
        return "fp16", "embedding table kept FP16"

    return "fp16", f"{type(module).__name__} kept FP16"


def build_precision_map(
    model: nn.Module,
    keep_fp16_patterns: tuple[str, ...] = DEFAULT_FP16_PATTERNS,
    *,
    target_precision: str = "int8",
    group_size: int = 128,
) -> list[dict[str, Any]]:
    """Build per-layer precision map for all leaf/quantizable modules in ``model``."""
    entries: list[dict[str, Any]] = []
    for name, module in model.named_modules():
        if not name:
            continue
        is_leaf = len(list(module.children())) == 0
        if not is_leaf and not isinstance(module, (nn.Linear, WeightOnlyInt8Linear, WeightOnlyInt4Linear)):
            continue
        params = sum(p.numel() for p in module.parameters(recurse=False))
        buffers = sum(b.numel() for b in module.buffers(recurse=False))
        if params == 0 and buffers == 0 and _is_norm_or_softmax(module) is None:
            continue

        precision, reason = classify_module_precision(
            name, module, keep_fp16_patterns, target_precision=target_precision
        )
        if isinstance(module, WeightOnlyInt8Linear):
            precision = "int8"
            reason = "quantized WeightOnlyInt8Linear"
        elif isinstance(module, WeightOnlyInt4Linear):
            precision = "int4"
            reason = f"quantized WeightOnlyInt4Linear (group_size={module.group_size})"

        if isinstance(module, WeightOnlyInt8Linear):
            weight_elems = module.weight_int8.numel()
        elif isinstance(module, WeightOnlyInt4Linear):
            weight_elems = module.out_features * module.in_features
        elif hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
            weight_elems = module.weight.numel()
        else:
            weight_elems = 0

        bias_elems = module.bias.numel() if getattr(module, "bias", None) is not None else 0
        fp16_bytes = (weight_elems + bias_elems) * 2

        if isinstance(module, WeightOnlyInt4Linear):
            quant_bytes = module.storage_bytes()
        elif precision == "int4" and weight_elems > 0 and hasattr(module, "out_features") and hasattr(module, "in_features"):
            packed_bytes = int(module.out_features) * ((int(module.in_features) + 1) // 2)
            scale_bytes = int(module.out_features) * math.ceil(int(module.in_features) / max(1, group_size)) * 2
            quant_bytes = packed_bytes + scale_bytes + bias_elems * 2
        elif precision == "int8" and weight_elems > 0:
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


def export_trt_int8_scales(
    act_scales: dict[str, dict[str, float]],
    out_path: Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export per-layer symmetric INT8 activation scales for TensorRT 8.5+ INT8 calibrator."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    layers: dict[str, dict[str, Any]] = {}
    for name, st in act_scales.items():
        absmax = max(float(st["absmax"]), 1e-8)
        layers[name] = {
            "absmax": absmax,
            "int8_scale": float(st.get("int8_scale", absmax / 127.0)),
            "dynamic_range": [-absmax, absmax],
            "min": float(st.get("min", -absmax)),
            "max": float(st.get("max", absmax)),
            "batches": int(st.get("batches", 0)),
        }
    payload = {
        "format": "tensorrt_int8_symmetric_v1",
        "num_layers": len(layers),
        "metadata": metadata or {},
        "layers": layers,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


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
            prec, _ = classify_module_precision(name, mod, keep_fp16_patterns, target_precision="int8")
            if prec == "int8":
                targets.append((name, mod))

    for name, lin in targets:
        _set_submodule(q_model, name, WeightOnlyInt8Linear.from_linear(lin))

    pmap = build_precision_map(q_model, keep_fp16_patterns, target_precision="int8")
    return q_model, pmap


def quantize_model_int4(
    model: nn.Module,
    *,
    group_size: int = 128,
    keep_fp16_patterns: tuple[str, ...] = DEFAULT_FP16_PATTERNS,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Deep-copy ``model`` and quantize eligible ``nn.Linear`` layers to groupwise INT4 (W4A16).

    Designed for making ~900 M X-VLA (and optionally SmolVLA) lightweight for Jetson 8 GB
    while preserving action heads, state/time projections, soft prompts, norms, softmax,
    and embeddings in FP16.
    """
    q_model = copy.deepcopy(model).eval()
    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in q_model.named_modules():
        if isinstance(mod, nn.Linear):
            prec, _ = classify_module_precision(name, mod, keep_fp16_patterns, target_precision="int4")
            if prec == "int4":
                targets.append((name, mod))

    for name, lin in targets:
        _set_submodule(q_model, name, WeightOnlyInt4Linear.from_linear(lin, group_size=group_size))

    pmap = build_precision_map(q_model, keep_fp16_patterns, target_precision="int4", group_size=group_size)
    return q_model, pmap


def verify_no_silent_fp_fallback(
    model: nn.Module,
    precision_map: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fail loudly if any layer marked ``int8`` or ``int4`` remained a float ``nn.Linear``."""
    modules = dict(model.named_modules())
    allowed_int8_types: tuple[type[nn.Module], ...] = (WeightOnlyInt8Linear,)
    try:
        import torch.ao.nn.quantized.dynamic as qdyn  # noqa: PLC0415

        allowed_int8_types = (WeightOnlyInt8Linear, qdyn.Linear)
    except Exception:
        pass
    allowed_int4_types: tuple[type[nn.Module], ...] = (WeightOnlyInt4Linear,)

    fallbacks: list[str] = []
    verified_int8 = 0
    verified_int4 = 0
    for entry in precision_map:
        prec = entry["precision"]
        if prec not in ("int8", "int4"):
            continue
        mod = modules.get(entry["name"])
        allowed = allowed_int8_types if prec == "int8" else allowed_int4_types
        if mod is None or isinstance(mod, nn.Linear) or not isinstance(mod, allowed):
            fallbacks.append(f"{entry['name']} [expected {prec}, got {type(mod).__name__ if mod is not None else 'missing'}]")
        elif prec == "int8":
            verified_int8 += 1
        else:
            verified_int4 += 1

    if fallbacks:
        raise RuntimeError(
            f"Silent FP fallback detected in {len(fallbacks)} quantized layer(s): {', '.join(fallbacks[:10])}"
        )
    return {
        "verified_int8_layers": verified_int8,
        "verified_int4_layers": verified_int4,
        "verified_quant_layers": verified_int8 + verified_int4,
        "silent_fp_fallbacks": 0,
    }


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
    int4_layers = sum(1 for e in pmap if e["precision"] == "int4")
    fp16_layers = sum(1 for e in pmap if e["precision"] == "fp16")
    total_params = sum(e["params"] for e in pmap)
    int8_params = sum(e["params"] for e in pmap if e["precision"] == "int8")
    int4_params = sum(e["params"] for e in pmap if e["precision"] == "int4")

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
        "int4_layers": int4_layers,
        "quant_layers": int8_layers + int4_layers,
        "fp16_layers": fp16_layers,
        "int8_param_fraction": round(int8_params / max(1, total_params), 4),
        "int4_param_fraction": round(int4_params / max(1, total_params), 4),
        "quant_param_fraction": round((int8_params + int4_params) / max(1, total_params), 4),
    }


def _detect_policy_type(checkpoint_dir: Path) -> str:
    cfg_path = Path(checkpoint_dir) / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in checkpoint directory: {checkpoint_dir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    ptype = str(raw.get("type", "")).strip().lower()
    if not ptype:
        raise ValueError(f"config.json in {checkpoint_dir} does not specify policy 'type'")
    return ptype


def _resolve_policy_class(policy_type: str):
    """Resolve LeRobot policy class by ``config.json`` ``type`` (SmolVLA, ACT, X-VLA, or generic)."""
    ptype = policy_type.lower()
    if ptype == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: PLC0415

        return SmolVLAPolicy
    if ptype == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: PLC0415

        return ACTPolicy
    if ptype in ("xvla", "x_vla", "x-vla"):
        try:
            from lerobot.policies.xvla.modeling_xvla import XVLAPolicy  # noqa: PLC0415

            return XVLAPolicy
        except ImportError:
            pass
    from lerobot.policies.factory import get_policy_class  # noqa: PLC0415

    return get_policy_class(policy_type)


def load_lerobot_policy(checkpoint_dir: Path, *, device: str = "cpu") -> tuple[nn.Module, Any, str]:
    """Auto-detect and load a merged LeRobot policy (SmolVLA / ACT / X-VLA) from ``checkpoint_dir``."""
    from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415

    checkpoint_dir = Path(checkpoint_dir)
    policy_type = _detect_policy_type(checkpoint_dir)
    policy_cls = _resolve_policy_class(policy_type)

    config = PreTrainedConfig.from_pretrained(str(checkpoint_dir))
    config.device = device
    if hasattr(config, "load_vlm_weights"):
        config.load_vlm_weights = False

    try:
        policy = policy_cls.from_pretrained(str(checkpoint_dir), config=config, local_files_only=True)
    except TypeError:
        policy = policy_cls.from_pretrained(str(checkpoint_dir), config=config)
    policy = policy.to(device).eval()
    return policy, config, policy_type


def make_policy_noise(
    config: Any,
    *,
    batch_size: int = 1,
    seed: int = 0,
    device: str = "cpu",
    chunk_len: int | None = None,
) -> torch.Tensor | None:
    """Create a deterministic noise tensor for flow-matching/diffusion policies, or None if not applicable."""
    c_len = int(chunk_len if chunk_len is not None else getattr(config, "chunk_size", 0) or 0)
    action_dim = getattr(config, "max_action_dim", None)
    if action_dim is None:
        out_feats = getattr(config, "output_features", None) or {}
        if "action" in out_feats:
            action_dim = int(out_feats["action"].shape[0])
    if c_len <= 0 or not action_dim:
        return None
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((batch_size, c_len, int(action_dim)), generator=gen).to(device)


def _supports_noise_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "noise" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def predict_action_chunk_deterministic(
    policy: nn.Module,
    batch: dict[str, Any],
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run deterministic inference on any LeRobot policy (passing fixed ``noise`` when supported)."""
    if hasattr(policy, "reset"):
        policy.reset()
    fn = getattr(policy, "predict_action_chunk", None)
    if fn is None:
        return policy(batch)
    batch_copy = dict(batch)
    if noise is not None and _supports_noise_kwarg(fn):
        return fn(batch_copy, noise=noise.clone())
    return fn(batch_copy)


def predict_action_chunk_differentiable(
    policy: nn.Module,
    batch: dict[str, Any],
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run differentiable action-chunk prediction for recovery fine-tuning & knowledge distillation.

    Bypasses ``@torch.no_grad()`` decorators on LeRobot's ``predict_action_chunk`` cleanly across
    SmolVLA, ACT, and X-VLA checkpoints.
    """
    batch_copy = dict(batch)

    # 1. SmolVLA / flow-matching style with prepare_images + prepare_state + model.sample_actions
    inner_model = getattr(policy, "model", None)
    if (
        inner_model is not None
        and hasattr(inner_model, "sample_actions")
        and hasattr(policy, "prepare_images")
        and hasattr(policy, "prepare_state")
    ):
        images, img_masks = policy.prepare_images(batch_copy)
        state = policy.prepare_state(batch_copy)
        lang_tokens = batch_copy.get("observation.language.tokens")
        lang_masks = batch_copy.get("observation.language.attention_mask")
        kwargs: dict[str, Any] = {}
        if noise is not None and _supports_noise_kwarg(inner_model.sample_actions):
            kwargs["noise"] = noise.clone()
        out = inner_model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        if isinstance(out, torch.Tensor) and out.ndim == 3:
            cfg = getattr(policy, "config", None)
            action_feat = getattr(cfg, "action_feature", None) if cfg is not None else None
            if action_feat is None and cfg is not None and getattr(cfg, "output_features", None):
                action_feat = cfg.output_features.get("action")
            if action_feat is not None and getattr(action_feat, "shape", None):
                action_dim = int(action_feat.shape[0])
                if 0 < action_dim < out.shape[-1]:
                    out = out[:, :, :action_dim]
        if isinstance(out, torch.Tensor) and out.requires_grad:
            return out

    # 2. Unwrapped predict_action_chunk (if decorated with @torch.no_grad via functools.wraps)
    pred_fn = getattr(policy, "predict_action_chunk", None)
    unwrapped = getattr(pred_fn, "__wrapped__", None) if pred_fn is not None else None
    if unwrapped is not None:
        if noise is not None and _supports_noise_kwarg(unwrapped):
            out = unwrapped(policy, batch_copy, noise=noise.clone())
        else:
            out = unwrapped(policy, batch_copy)
        if isinstance(out, tuple):
            out = out[0]
        if isinstance(out, torch.Tensor) and out.requires_grad:
            return out

    # 3. ACT / direct inner_model(batch) returning (actions, ...)
    if inner_model is not None:
        was_training = inner_model.training
        try:
            model_batch = dict(batch_copy)
            cfg = getattr(policy, "config", None)
            if cfg is not None and getattr(cfg, "image_features", None) and "observation.images" not in model_batch:
                imgs = [model_batch[k] for k in cfg.image_features if k in model_batch]
                if imgs:
                    model_batch["observation.images"] = imgs
            # ACT asserts ACTION in batch if use_vae and training; eval() runs deterministic zero-latent
            # forward while torch.enable_grad() preserves full autograd for recovery/distillation.
            if "action" not in model_batch and getattr(cfg, "use_vae", False):
                inner_model.eval()
            with torch.enable_grad():
                out = inner_model(model_batch)
            if isinstance(out, tuple):
                out = out[0]
            if isinstance(out, torch.Tensor) and out.requires_grad:
                return out
        except Exception:
            pass
        finally:
            if was_training:
                inner_model.train()

    # 4. Fallback to direct module call / predict_action_chunk
    return predict_action_chunk_deterministic(policy, batch_copy, noise=noise)


def _map_camera_keys(
    item: dict[str, Any],
    expected_cam_keys: list[str],
) -> dict[str, Any]:
    """Map dataset camera keys (e.g. base/wrist/front) onto policy-expected keys (camera1/camera2)."""
    alias_to_target = {
        "observation.images.base": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
        "observation.images.front": "observation.images.camera1",
    }
    mapped: dict[str, Any] = {}
    used_src: set[str] = set()

    # Exact matches first
    for target in expected_cam_keys:
        if target in item:
            mapped[target] = item[target]
            used_src.add(target)

    # Known aliases (base->camera1, wrist->camera2, front->camera1)
    for src, dst in alias_to_target.items():
        if dst in expected_cam_keys and dst not in mapped and src in item and src not in used_src:
            mapped[dst] = item[src]
            used_src.add(src)

    # Positional fallback for any remaining expected camera keys
    remaining_src = sorted(k for k in item if k.startswith("observation.images.") and k not in used_src)
    remaining_dst = [k for k in expected_cam_keys if k not in mapped]
    for dst, src in zip(remaining_dst, remaining_src):
        mapped[dst] = item[src]
        used_src.add(src)

    # If the policy has no explicit camera feature list, forward whatever images exist
    if not expected_cam_keys:
        for k, v in item.items():
            if k.startswith("observation.images."):
                mapped[k] = v
    return mapped


def _select_val_frame_indices(ds: Any, data_root: Path, num_samples: int) -> list[int]:
    """Select uniformly strided frame indices from held-out val episodes (excluding split='test')."""
    total_frames = len(ds)
    if total_frames == 0:
        raise ValueError(f"Dataset at {data_root} contains zero frames")

    episode_ranges: list[tuple[int, int]] = []
    episodes_meta = getattr(getattr(ds, "meta", None), "episodes", None)
    if episodes_meta is not None:
        try:
            starts = list(episodes_meta["dataset_from_index"])
            ends = list(episodes_meta["dataset_to_index"])
            episode_ranges = [(int(s), int(e)) for s, e in zip(starts, ends)]
        except Exception:
            episode_ranges = []

    candidate_indices: list[int] = []
    prov_path = Path(data_root) / "numbat-episodes.json"
    if episode_ranges and prov_path.is_file():
        try:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            val_eps = [
                int(ep["episode_index"])
                for ep in prov
                if ep.get("metadata", {}).get("split") == "val"
            ]
            non_test_eps = [
                int(ep["episode_index"])
                for ep in prov
                if ep.get("metadata", {}).get("split") != "test"
            ]
            chosen_eps = val_eps if val_eps else non_test_eps[max(0, int(len(non_test_eps) * 0.8)) :]
            for ep_idx in chosen_eps:
                if 0 <= ep_idx < len(episode_ranges):
                    s, e = episode_ranges[ep_idx]
                    candidate_indices.extend(range(s, e))
        except Exception:
            candidate_indices = []

    if not candidate_indices and episode_ranges:
        n_eps = len(episode_ranges)
        val_start = max(0, n_eps - max(1, math.ceil(n_eps * 0.2)))
        for s, e in episode_ranges[val_start:]:
            candidate_indices.extend(range(s, e))

    if not candidate_indices:
        candidate_indices = list(range(total_frames))

    k = min(max(1, int(num_samples)), len(candidate_indices))
    if k == len(candidate_indices):
        return candidate_indices
    stride = len(candidate_indices) / k
    return [candidate_indices[min(len(candidate_indices) - 1, int(i * stride))] for i in range(k)]


def build_synthetic_policy_batches(
    config: Any,
    *,
    num_samples: int = 16,
    device: str = "cpu",
    seed: int = 0,
    preprocess: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    instruction: str = "pick up the glue stick",
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    """Generate deterministic synthetic observations matching ``config.input_features``."""
    gen = torch.Generator().manual_seed(seed)
    batches: list[dict[str, Any]] = []
    input_features = getattr(config, "input_features", None) or {}
    for _ in range(max(1, int(num_samples))):
        raw: dict[str, Any] = {}
        for key, feature in input_features.items():
            shape = tuple(feature.shape)
            if key.startswith("observation.images."):
                raw[key] = torch.rand(shape, generator=gen)
            else:
                raw[key] = torch.randn(shape, generator=gen) * 0.1
        raw["task"] = instruction
        if preprocess is not None:
            batch = preprocess(raw)
        else:
            batch = {
                k: (v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in raw.items()
            }
        batches.append(batch)
    noise = make_policy_noise(config, batch_size=1, seed=seed, device=device)
    return batches, noise


def load_lerobot_calibration_batches(
    policy_dir: Path,
    data_root: Path,
    *,
    repo_id: str = "numbat/local-demonstrations",
    num_samples: int = 64,
    device: str = "cpu",
    seed: int = 0,
    include_targets: bool = False,
) -> tuple[list[dict[str, Any]], torch.Tensor | None] | tuple[list[dict[str, Any]], list[torch.Tensor | None], torch.Tensor | None]:
    """Load real held-out validation frames via ``LeRobotDataset`` + ``make_pre_post_processors``.

    Maps camera keys (``base``/``wrist`` -> ``camera1``/``camera2``, ``front`` -> ``camera1``)
    automatically to match the policy's ``input_features``, and returns preprocessed batches
    together with a fixed noise tensor for deterministic drift comparison.
    """
    from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415
    from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415

    policy_dir = Path(policy_dir)
    data_root = Path(data_root)
    config = PreTrainedConfig.from_pretrained(str(policy_dir))
    config.device = device

    preprocess, _ = make_pre_post_processors(
        config,
        pretrained_path=str(policy_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    try:
        ds = LeRobotDataset(repo_id=repo_id, root=data_root, video_backend="pyav")
    except TypeError:
        ds = LeRobotDataset(repo_id=repo_id, root=data_root)

    indices = _select_val_frame_indices(ds, data_root, num_samples=num_samples)
    expected_cam_keys = [k for k in (config.input_features or {}) if k.startswith("observation.images.")]

    batches: list[dict[str, Any]] = []
    targets: list[torch.Tensor | None] = []
    for idx in indices:
        item = ds[idx]
        raw: dict[str, Any] = _map_camera_keys(item, expected_cam_keys)
        if "observation.state" in item:
            raw["observation.state"] = item["observation.state"]
        raw["task"] = item.get("task", "pick up the glue stick")
        batches.append(preprocess(raw))
        if include_targets:
            act = item.get("action")
            if isinstance(act, torch.Tensor):
                targets.append(act.detach().float().to(device))
            else:
                targets.append(None)

    noise = make_policy_noise(config, batch_size=1, seed=seed, device=device)
    if include_targets:
        return batches, targets, noise
    return batches, noise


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


def _sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_latency(
    model: nn.Module,
    sample: Any,
    runs: int,
    warmup: int = 10,
    *,
    forward_fn: Callable[[nn.Module, Any], Any] | None = None,
    device: str = "cpu",
) -> dict[str, float]:
    model.eval()
    times_ms: list[float] = []
    call = (lambda: forward_fn(model, sample)) if forward_fn is not None else (lambda: model(sample))
    with torch.no_grad():
        for _ in range(warmup):
            call()
        _sync_device(device)
        for _ in range(runs):
            _sync_device(device)
            t0 = time.perf_counter_ns()
            call()
            _sync_device(device)
            times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    times_ms.sort()
    n = len(times_ms)
    mean_ms = sum(times_ms) / max(1, n)
    return {
        "runs": n,
        "p50_ms": round(times_ms[n // 2], 3),
        "p95_ms": round(times_ms[min(n - 1, int(0.95 * n))], 3),
        "p99_ms": round(times_ms[min(n - 1, int(0.99 * n))], 3),
        "max_ms": round(times_ms[-1], 3),
        "mean_ms": round(mean_ms, 3),
        "hz_from_mean": round(1000.0 / max(mean_ms, 1e-9), 2),
    }


def run_proxy_ptq(
    out_dir: Path,
    *,
    calib_samples: int = 32,
    runs: int = 50,
    bits: int = 8,
    group_size: int = 128,
) -> dict[str, Any]:
    """Run the full mixed-precision INT8 (or INT4) PTQ pipeline end-to-end on ``SmolVLAProxy``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    fp_model = SmolVLAProxy().eval()
    calib = _proxy_samples(calib_samples, seed=10)
    eval_samples = _proxy_samples(16, seed=99)

    act_scales = calibrate_activation_scales(fp_model, calib)
    export_trt_int8_scales(act_scales, out_dir / "trt_int8_scales.json", metadata={"model": "SmolVLAProxy", "bits": bits})

    if bits == 8:
        q_model, pmap = quantize_model_int8(fp_model)
    elif bits == 4:
        q_model, pmap = quantize_model_int4(fp_model, group_size=group_size)
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 8 or 4")

    fallback_check = verify_no_silent_fp_fallback(q_model, pmap)
    drift = measure_ptq_drift(fp_model, q_model, eval_samples, precision_map=pmap)
    fp_lat = _bench_latency(fp_model, eval_samples[0], runs=runs)
    q_lat = _bench_latency(q_model, eval_samples[0], runs=runs)

    summary = {
        "mode": "proxy",
        "model": "SmolVLAProxy",
        "bits": bits,
        "group_size": group_size if bits == 4 else None,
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


def run_checkpoint_ptq(
    checkpoint_dir: Path,
    out_dir: Path,
    *,
    bits: int = 8,
    group_size: int = 128,
    data_root: Path | None = None,
    repo_id: str = "numbat/local-demonstrations",
    calib_samples: int = 64,
    eval_samples: int = 16,
    device: str = "cpu",
    save_quantized: bool = True,
    runs: int = 20,
    warmup: int = 5,
) -> dict[str, Any]:
    """Load a merged LeRobot policy (SmolVLA / ACT / X-VLA), calibrate, quantize (INT8 or INT4), and verify."""
    if bits not in (8, 4):
        raise ValueError(f"Unsupported quantization bits={bits}; expected 8 or 4")

    checkpoint_dir = Path(checkpoint_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy, config, policy_type = load_lerobot_policy(checkpoint_dir, device=device)

    total_needed = max(1, int(calib_samples)) + max(1, int(eval_samples))
    if data_root is not None:
        all_batches, noise = load_lerobot_calibration_batches(
            checkpoint_dir,
            Path(data_root),
            repo_id=repo_id,
            num_samples=total_needed,
            device=device,
            seed=0,
        )
        calib_batches = all_batches[: max(1, min(calib_samples, len(all_batches)))]
        eval_batches = all_batches[-max(1, min(eval_samples, len(all_batches))) :]
        batch_source = f"lerobot:{data_root}"
    else:
        preprocess = None
        try:
            from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415

            preprocess, _ = make_pre_post_processors(
                config,
                pretrained_path=str(checkpoint_dir),
                preprocessor_overrides={"device_processor": {"device": device}},
                postprocessor_overrides={"device_processor": {"device": "cpu"}},
            )
        except Exception:
            preprocess = None
        calib_batches, noise = build_synthetic_policy_batches(
            config, num_samples=calib_samples, device=device, seed=10, preprocess=preprocess
        )
        eval_batches, _ = build_synthetic_policy_batches(
            config, num_samples=eval_samples, device=device, seed=99, preprocess=preprocess
        )
        batch_source = "synthetic"

    def _forward(m: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        return predict_action_chunk_deterministic(m, batch, noise=noise)

    act_scales = calibrate_activation_scales(policy, calib_batches, forward_fn=_forward)
    trt_scales_path = export_trt_int8_scales(
        act_scales,
        out_dir / "trt_int8_scales.json",
        metadata={
            "checkpoint": str(checkpoint_dir),
            "policy_type": policy_type,
            "bits": bits,
            "calib_samples": len(calib_batches),
            "batch_source": batch_source,
        },
    )

    if bits == 8:
        q_policy, pmap = quantize_model_int8(policy)
    else:
        q_policy, pmap = quantize_model_int4(policy, group_size=group_size)
    q_policy = q_policy.to(device).eval()

    fallback_check = verify_no_silent_fp_fallback(q_policy, pmap)
    drift = measure_ptq_drift(policy, q_policy, eval_batches, forward_fn=_forward, precision_map=pmap)
    fp_lat = _bench_latency(policy, eval_batches[0], runs=runs, warmup=warmup, forward_fn=_forward, device=device)
    q_lat = _bench_latency(q_policy, eval_batches[0], runs=runs, warmup=warmup, forward_fn=_forward, device=device)

    saved_state_path: str | None = None
    if save_quantized:
        state_file = out_dir / "quantized_state.pt"
        torch.save(
            {
                "format": f"numbat_weight_only_int{bits}_v1",
                "policy_type": policy_type,
                "source_checkpoint": str(checkpoint_dir),
                "bits": bits,
                "group_size": group_size if bits == 4 else None,
                "precision_map": pmap,
                "state_dict": {k: v.detach().cpu() for k, v in q_policy.state_dict().items()},
            },
            state_file,
        )
        saved_state_path = str(state_file)

    fp16_bytes = sum(e["weight_bytes_fp16"] for e in pmap)
    quant_bytes = sum(e["weight_bytes_quant"] for e in pmap)
    summary = {
        "mode": "checkpoint",
        "checkpoint": str(checkpoint_dir),
        "policy_type": policy_type,
        "bits": bits,
        "precision": "int8" if bits == 8 else f"int4_w4a16_g{group_size}",
        "group_size": group_size if bits == 4 else None,
        "device": device,
        "batch_source": batch_source,
        "calib_samples": len(calib_batches),
        "eval_samples": len(eval_batches),
        "calibrated_linear_layers": len(act_scales),
        "trt_int8_scales_path": str(trt_scales_path),
        "quantized_state_path": saved_state_path,
        "fallback_check": fallback_check,
        "fp16_size_mib": round(fp16_bytes / (1024 * 1024), 3),
        "quant_size_mib": round(quant_bytes / (1024 * 1024), 3),
        "compression_ratio": drift["compression_ratio"],
        "int8_layers": sum(1 for e in pmap if e["precision"] == "int8"),
        "int4_layers": sum(1 for e in pmap if e["precision"] == "int4"),
        "fp16_layers": sum(1 for e in pmap if e["precision"] == "fp16"),
        "drift": drift,
        "latency_fp": fp_lat,
        "latency_quant": q_lat,
    }
    (out_dir / "ptq_checkpoint_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "precision_map.json").write_text(json.dumps(pmap, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mixed-precision INT8 & INT4 (W4A16) PTQ for VLA policies (#77)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--proxy", action="store_true", help="Run end-to-end PTQ verification on SmolVLAProxy")
    group.add_argument("--checkpoint", type=Path, help="Merged LeRobot checkpoint directory (SmolVLA / ACT / X-VLA)")
    parser.add_argument("--bits", type=int, choices=[8, 4], default=8, help="Weight bit-width (8=INT8, 4=groupwise INT4 W4A16)")
    parser.add_argument("--group-size", type=int, default=128, help="Group size for INT4 weight-only quantization")
    parser.add_argument("--data-root", type=Path, default=None, help="Local LeRobot dataset root for real val calibration")
    parser.add_argument("--repo-id", default="numbat/local-demonstrations", help="LeRobot dataset repo_id")
    parser.add_argument("--device", default="cpu", help="Target device (cpu | cuda | cuda:0)")
    parser.add_argument("--calib-samples", type=int, default=32)
    parser.add_argument("--eval-samples", type=int, default=16)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--no-save", action="store_true", help="Skip saving quantized_state.pt")
    parser.add_argument("--out", type=Path, default=Path("outputs/77-ptq"))
    args = parser.parse_args(argv)

    if args.proxy:
        summary = run_proxy_ptq(
            args.out,
            calib_samples=args.calib_samples,
            runs=args.runs,
            bits=args.bits,
            group_size=args.group_size,
        )
    else:
        summary = run_checkpoint_ptq(
            args.checkpoint,
            args.out,
            bits=args.bits,
            group_size=args.group_size,
            data_root=args.data_root,
            repo_id=args.repo_id,
            calib_samples=args.calib_samples,
            eval_samples=args.eval_samples,
            device=args.device,
            save_quantized=not args.no_save,
            runs=args.runs,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
