#!/usr/bin/env python3
"""Pure-PyTorch 4-bit NF4/INT4 QLoRA fine-tuning for Numbat VLA models (SmolVLA 1-cam/2-cam & X-VLA).

Implements Dettmers et al. (NeurIPS 2023) QLoRA with zero external quantization dependencies
(keeping ``vla/env/train/uv.lock`` frozen and working identically on Windows, Linux, and Jetson):
  * 4-bit NormalFloat (NF4) or symmetric INT4 groupwise base-weight quantization (2 values per uint8 byte)
  * Optional double quantization of block absmax scales (uint8 + FP16 second-level scales)
  * Sensitive layers (norms, embeddings, convolutions, action/state heads) kept in FP16/bf16 via
    ``vla/optimize/int8_ptq.py`` precision rules
  * Trainable bf16/FP32 LoRA adapters (A/B) on frozen 4-bit base weights (quantization-aware adaptation)
  * Exports both compact 4-bit QLoRA state (``qlora_checkpoint/``) and a standard merged LeRobot
    policy (``merged_policy/``) compatible with ``eval_offline.py``, ``export_smolvla_onnx.py``,
    and Jetson TensorRT 8.5 deployment.

Examples:
    python vla/train/train_qlora.py --model smolvla_1cam --data-root datasets/pick-2cam/train \\
        --output-dir outputs/qlora/smolvla_1cam --steps 1000 --batch-size 4 --device cuda
    python vla/train/train_qlora.py --model xvla --data-root datasets/pick-2cam/train \\
        --output-dir outputs/qlora/xvla --steps 1000 --batch-size 4 --device cuda
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = Path(__file__).resolve().parent
OPT_DIR = REPO_ROOT / "vla" / "optimize"
for _p in (str(TRAIN_DIR), str(OPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import int8_ptq  # noqa: E402
import train_models  # noqa: E402

# Information-theoretically optimal 4-bit NormalFloat codebook for N(0, 1) weights (Dettmers et al., 2023).
NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# Uniform symmetric 4-bit codebook in [-1, 1] (16 levels: -8..7 normalized by 7.5 / 8.0).
INT4_CODEBOOK: tuple[float, ...] = tuple(v / 7.0 for v in (-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 7))

# Exact default LeRobot 0.7.0 LoRA target patterns per policy type (for apples-to-apples LoRA vs QLoRA).
SMOLVLA_LORA_REGEX = (
    r"(model\.vlm_with_expert\.lm_expert\.(?:.*\.)?(q|v)_proj|"
    r"model\.(state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out))"
)
XVLA_LORA_SUFFIXES: tuple[str, ...] = (
    "fc2",
    "qkv",
    "aux_visual_proj",
    "out_proj",
    "v_proj",
    "vlm_proj",
    "fc1",
    "proj",
    "q_proj",
    "image_projection",
    "k_proj",
)


def _codebook_tensor(quant_type: str, device: torch.device | str = "cpu") -> torch.Tensor:
    qt = quant_type.lower().strip()
    if qt == "nf4":
        return torch.tensor(NF4_CODEBOOK, dtype=torch.float32, device=device)
    if qt == "int4":
        return torch.tensor(INT4_CODEBOOK, dtype=torch.float32, device=device)
    raise ValueError(f"Unsupported quant_type {quant_type!r}; expected 'nf4' or 'int4'")


def quantize_tensor_4bit(
    weight: torch.Tensor,
    *,
    quant_type: str = "nf4",
    group_size: int = 64,
    double_quant: bool = True,
    dq_block_size: int = 256,
) -> dict[str, Any]:
    """Quantize a 2-D weight matrix to packed 4-bit NF4/INT4 with groupwise scales (+ optional double quant)."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2-D weight tensor, got shape {tuple(weight.shape)}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    w = weight.detach().to(dtype=torch.float32)
    flat = w.reshape(-1)
    numel = int(flat.numel())
    g = max(1, int(group_size))
    pad_elems = (g - (numel % g)) % g
    if pad_elems:
        flat_padded = F.pad(flat, (0, pad_elems), value=0.0)
    else:
        flat_padded = flat
    groups = flat_padded.view(-1, g)
    absmax = groups.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    normed = (groups / absmax).clamp(-1.0, 1.0)

    cb = _codebook_tensor(quant_type, device=w.device)
    if quant_type.lower() == "nf4":
        # Nearest-neighbor lookup into the 16-level NF4 codebook via sorted midpoints
        midpoints = 0.5 * (cb[:-1] + cb[1:])
        idx = torch.bucketize(normed.contiguous(), midpoints).to(torch.uint8)
    else:
        # Uniform symmetric INT4 indices in 0..14 (mapped into INT4_CODEBOOK)
        q = torch.clamp(torch.round(normed * 7.0), -7.0, 7.0).to(torch.int64) + 7
        idx = q.to(torch.uint8)

    flat_idx = idx.reshape(-1)[:numel]
    if flat_idx.numel() % 2 == 1:
        flat_idx = torch.cat([flat_idx, torch.zeros(1, dtype=torch.uint8, device=w.device)])
    packed = ((flat_idx[0::2] & 0x0F) << 4) | (flat_idx[1::2] & 0x0F)

    scales_1d = absmax.squeeze(1)
    out: dict[str, Any] = {
        "packed_weight": packed.contiguous(),
        "out_features": out_features,
        "in_features": in_features,
        "group_size": g,
        "quant_type": quant_type.lower(),
        "double_quant": bool(double_quant),
        "num_groups": int(scales_1d.numel()),
    }
    if double_quant and scales_1d.numel() > 0:
        dq_g = max(1, int(dq_block_size))
        s_pad = (dq_g - (scales_1d.numel() % dq_g)) % dq_g
        s_padded = F.pad(scales_1d, (0, s_pad), value=0.0) if s_pad else scales_1d
        s_blocks = s_padded.view(-1, dq_g)
        s_absmax = s_blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        s_q = torch.clamp(torch.round((s_blocks / s_absmax) * 255.0), 0.0, 255.0).to(torch.uint8)
        out["scales_q"] = s_q.reshape(-1)[: scales_1d.numel()].contiguous()
        out["scales_2"] = s_absmax.squeeze(1).to(torch.float16).contiguous()
        out["dq_block_size"] = dq_g
    else:
        out["scales_fp16"] = scales_1d.to(torch.float16).contiguous()
    return out


def dequantize_tensor_4bit(
    packed_weight: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    codebook: torch.Tensor,
    scales_fp16: torch.Tensor | None = None,
    scales_q: torch.Tensor | None = None,
    scales_2: torch.Tensor | None = None,
    dq_block_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a packed 4-bit NF4/INT4 weight tensor back to ``[out_features, in_features]``."""
    numel = out_features * in_features
    hi = (packed_weight >> 4) & 0x0F
    lo = packed_weight & 0x0F
    unpacked = torch.stack((hi, lo), dim=1).reshape(-1)[:numel].to(torch.long)

    cb = codebook.to(device=packed_weight.device, dtype=dtype)
    vals = cb[unpacked]

    if scales_q is not None and scales_2 is not None:
        num_groups = int(scales_q.numel())
        dq_g = max(1, int(dq_block_size))
        s_pad = (dq_g - (num_groups % dq_g)) % dq_g
        sq_f = scales_q.to(dtype=dtype) / 255.0
        if s_pad:
            sq_f = F.pad(sq_f, (0, s_pad), value=0.0)
        scales = (sq_f.view(-1, dq_g) * scales_2.to(dtype=dtype).unsqueeze(1)).reshape(-1)[:num_groups]
    elif scales_fp16 is not None:
        scales = scales_fp16.to(dtype=dtype)
    else:
        raise ValueError("Either scales_fp16 or (scales_q, scales_2) must be provided")

    g = max(1, int(group_size))
    pad_elems = (g - (numel % g)) % g
    if pad_elems:
        vals = F.pad(vals, (0, pad_elems), value=0.0)
    w = (vals.view(-1, g) * scales.unsqueeze(1)).reshape(-1)[:numel]
    return w.view(out_features, in_features)


class QloraLinear(nn.Module):
    """Frozen 4-bit NF4/INT4 base linear layer with optional trainable LoRA A/B adapters."""

    def __init__(
        self,
        linear: nn.Linear,
        *,
        quant_type: str = "nf4",
        group_size: int = 64,
        double_quant: bool = True,
        lora_r: int = 0,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.quant_type = quant_type.lower()
        self.group_size = max(1, int(group_size))
        self.double_quant = bool(double_quant)
        self.lora_r = max(0, int(lora_r))
        self.lora_alpha = float(lora_alpha)
        self.scaling = (self.lora_alpha / self.lora_r) if self.lora_r > 0 else 0.0
        self.compute_dtype = compute_dtype
        self.lora_dropout = nn.Dropout(p=float(lora_dropout)) if lora_dropout > 0.0 else nn.Identity()

        q = quantize_tensor_4bit(
            linear.weight,
            quant_type=self.quant_type,
            group_size=self.group_size,
            double_quant=self.double_quant,
        )
        self.register_buffer("packed_weight", q["packed_weight"])
        self.register_buffer("codebook", _codebook_tensor(self.quant_type, device=linear.weight.device))
        self.dq_block_size = int(q.get("dq_block_size", 256))
        if self.double_quant and "scales_q" in q:
            self.register_buffer("scales_q", q["scales_q"])
            self.register_buffer("scales_2", q["scales_2"])
            self.scales_fp16 = None
        else:
            self.register_buffer("scales_fp16", q["scales_fp16"])
            self.scales_q = None
            self.scales_2 = None

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(dtype=compute_dtype).clone())
        else:
            self.bias = None

        if self.lora_r > 0:
            dev = linear.weight.device
            self.lora_A = nn.Parameter(torch.empty((self.lora_r, self.in_features), device=dev, dtype=torch.float32))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.lora_r), device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.lora_A = None
            self.lora_B = None

    def dequantize_base(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        target_dtype = dtype or self.compute_dtype
        with torch.no_grad():
            return dequantize_tensor_4bit(
                self.packed_weight,
                out_features=self.out_features,
                in_features=self.in_features,
                group_size=self.group_size,
                codebook=self.codebook,
                scales_fp16=self.scales_fp16,
                scales_q=self.scales_q,
                scales_2=self.scales_2,
                dq_block_size=self.dq_block_size,
                dtype=target_dtype,
            )

    @property
    def weight(self) -> torch.Tensor:
        """Expose dequantized + LoRA effective weight for modules like ``nn.MultiheadAttention``."""
        w = self.dequantize_base(dtype=self.compute_dtype)
        if self.lora_A is not None and self.lora_B is not None:
            delta = (self.lora_B.to(w.dtype) @ self.lora_A.to(w.dtype)) * self.scaling
            return w + delta
        return w

    def base_storage_bytes(self) -> int:
        total = int(self.packed_weight.numel() * self.packed_weight.element_size())
        if self.scales_q is not None and self.scales_2 is not None:
            total += int(self.scales_q.numel() * self.scales_q.element_size())
            total += int(self.scales_2.numel() * self.scales_2.element_size())
        elif self.scales_fp16 is not None:
            total += int(self.scales_fp16.numel() * self.scales_fp16.element_size())
        if self.bias is not None:
            total += int(self.bias.numel() * self.bias.element_size())
        return total

    def lora_storage_bytes(self) -> int:
        if self.lora_A is None or self.lora_B is None:
            return 0
        # Deployment footprint in FP16/bf16 (2 bytes/param)
        return int((self.lora_A.numel() + self.lora_B.numel()) * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_base = self.dequantize_base(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        out = F.linear(x, w_base, bias)
        if self.lora_A is not None and self.lora_B is not None:
            x_d = self.lora_dropout(x)
            lora_out = F.linear(F.linear(x_d, self.lora_A.to(dtype=x.dtype)), self.lora_B.to(dtype=x.dtype))
            out = out + lora_out * self.scaling
        return out

    def to_merged_linear(self, dtype: torch.dtype | None = None) -> nn.Linear:
        """Fold the 4-bit base weight + trained LoRA delta into a standard ``nn.Linear``."""
        target_dtype = dtype or self.compute_dtype
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.packed_weight.device,
            dtype=target_dtype,
        )
        with torch.no_grad():
            w = self.dequantize_base(dtype=torch.float32)
            if self.lora_A is not None and self.lora_B is not None:
                w = w + (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
            lin.weight.copy_(w.to(dtype=target_dtype))
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.to(dtype=target_dtype))
        return lin


class LoraFpLinear(nn.Module):
    """Frozen FP16/bf16 sensitive linear layer with trainable LoRA A/B adapters (never 4-bit quantized)."""

    def __init__(
        self,
        linear: nn.Linear,
        *,
        lora_r: int = 16,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.lora_r = max(1, int(lora_r))
        self.lora_alpha = float(lora_alpha)
        self.scaling = self.lora_alpha / self.lora_r
        self.lora_dropout = nn.Dropout(p=float(lora_dropout)) if lora_dropout > 0.0 else nn.Identity()

        self.register_buffer("base_weight", linear.weight.detach().clone())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

        dev = linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.lora_r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.lora_r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        w = self.base_weight
        delta = (self.lora_B.to(w.dtype) @ self.lora_A.to(w.dtype)) * self.scaling
        return w + delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_base = self.base_weight.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        out = F.linear(x, w_base, bias)
        x_d = self.lora_dropout(x)
        lora_out = F.linear(F.linear(x_d, self.lora_A.to(dtype=x.dtype)), self.lora_B.to(dtype=x.dtype))
        return out + lora_out * self.scaling

    def to_merged_linear(self, dtype: torch.dtype | None = None) -> nn.Linear:
        target_dtype = dtype or self.base_weight.dtype
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.base_weight.device,
            dtype=target_dtype,
        )
        with torch.no_grad():
            w = self.base_weight.float() + (self.lora_B.detach().float() @ self.lora_A.detach().float()) * self.scaling
            lin.weight.copy_(w.to(dtype=target_dtype))
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.to(dtype=target_dtype))
        return lin


def _matches_lora_target(name: str, policy_type: str, target_regex: str | None = None) -> bool:
    if target_regex:
        return re.search(target_regex, name) is not None
    if policy_type == "smolvla":
        return re.search(SMOLVLA_LORA_REGEX, name) is not None
    if policy_type == "xvla":
        leaf = name.rsplit(".", 1)[-1]
        return leaf in XVLA_LORA_SUFFIXES
    return True


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def apply_qlora(
    model: nn.Module,
    *,
    policy_type: str,
    lora_r: int = 16,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    quant_type: str = "nf4",
    group_size: int = 64,
    double_quant: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
    target_regex: str | None = None,
    keep_fp16_patterns: tuple[str, ...] = int8_ptq.DEFAULT_FP16_PATTERNS,
) -> dict[str, Any]:
    """Convert ``model`` in-place to 4-bit NF4/INT4 QLoRA and freeze all non-LoRA parameters."""
    # Freeze everything first; LoRA parameters created below default to requires_grad=True.
    for p in model.parameters():
        p.requires_grad_(False)

    targets: list[tuple[str, nn.Linear]] = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, nn.Linear)
    ]

    quantized_layers = 0
    quantized_with_lora = 0
    fp16_protected_with_lora = 0
    fp16_protected_frozen = 0
    fp16_base_bytes = 0
    quant_base_bytes = 0
    lora_bytes = 0

    for name, mod in targets:
        prec, _reason = int8_ptq.classify_module_precision(
            name, mod, keep_fp16_patterns, target_precision="int4"
        )
        is_lora = _matches_lora_target(name, policy_type, target_regex=target_regex)
        w_bytes = int(mod.weight.numel() * 2 + (mod.bias.numel() * 2 if mod.bias is not None else 0))
        fp16_base_bytes += w_bytes

        if prec == "int4":
            qmod = QloraLinear(
                mod,
                quant_type=quant_type,
                group_size=group_size,
                double_quant=double_quant,
                lora_r=(lora_r if is_lora else 0),
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                compute_dtype=compute_dtype,
            )
            _set_submodule(model, name, qmod)
            quantized_layers += 1
            if is_lora:
                quantized_with_lora += 1
            quant_base_bytes += qmod.base_storage_bytes()
            lora_bytes += qmod.lora_storage_bytes()
        elif is_lora:
            lmod = LoraFpLinear(
                mod,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
            _set_submodule(model, name, lmod)
            fp16_protected_with_lora += 1
            quant_base_bytes += w_bytes
            lora_bytes += int((lmod.lora_A.numel() + lmod.lora_B.numel()) * 2)
        else:
            fp16_protected_frozen += 1
            quant_base_bytes += w_bytes

    # Verify zero silent FP fallbacks on quantized layers
    silent_fallbacks = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            prec, _ = int8_ptq.classify_module_precision(name, mod, keep_fp16_patterns, target_precision="int4")
            if prec == "int4":
                silent_fallbacks += 1

    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return {
        "quant_type": quant_type.lower(),
        "group_size": int(group_size),
        "double_quant": bool(double_quant),
        "lora_r": int(lora_r),
        "lora_alpha": float(lora_alpha),
        "quantized_4bit_layers": quantized_layers,
        "quantized_with_lora_layers": quantized_with_lora,
        "fp16_protected_with_lora_layers": fp16_protected_with_lora,
        "fp16_protected_frozen_layers": fp16_protected_frozen,
        "silent_fp_fallbacks": silent_fallbacks,
        "trainable_lora_params": trainable_params,
        "linear_fp16_mib": round(fp16_base_bytes / 2**20, 2),
        "linear_qlora_base_mib": round(quant_base_bytes / 2**20, 2),
        "lora_adapter_fp16_mib": round(lora_bytes / 2**20, 2),
        "linear_total_qlora_mib": round((quant_base_bytes + lora_bytes) / 2**20, 2),
        "linear_compression_ratio": round(fp16_base_bytes / max(1, quant_base_bytes + lora_bytes), 3),
    }


def merge_qlora_inplace(model: nn.Module, *, dtype: torch.dtype | None = None) -> int:
    """Fold every ``QloraLinear`` and ``LoraFpLinear`` back into standard ``nn.Linear`` layers."""
    to_replace: list[tuple[str, QloraLinear | LoraFpLinear]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, (QloraLinear, LoraFpLinear))
    ]
    for name, mod in to_replace:
        _set_submodule(model, name, mod.to_merged_linear(dtype=dtype))
    return len(to_replace)


def _apply_rename_map(batch: dict[str, Any], rename_map: dict[str, str]) -> dict[str, Any]:
    if not rename_map:
        return batch
    out: dict[str, Any] = {}
    for k, v in batch.items():
        new_k = rename_map.get(k, k)
        out[new_k] = v
    # Drop unused camera keys that weren't in rename_map values when camera renaming is active
    renamed_cam_targets = {v for k, v in rename_map.items() if k.startswith("observation.images.")}
    if renamed_cam_targets:
        for k in list(out.keys()):
            if k.startswith("observation.images.") and k not in renamed_cam_targets:
                out.pop(k, None)
    return out


def _collate_samples(items: list[dict[str, Any]]) -> dict[str, Any]:
    batch: dict[str, Any] = {}
    keys = items[0].keys()
    for k in keys:
        vals = [it[k] for it in items]
        if isinstance(vals[0], torch.Tensor):
            batch[k] = torch.stack(vals, dim=0)
        else:
            batch[k] = vals
    return batch


def _probe_lora_bf16_vram(
    model_name: str,
    policy_path: str,
    sample_batch: dict[str, Any],
    *,
    lora_r: int,
    lora_alpha: float,
    device: str,
) -> float | None:
    """Run a 1-step standard bf16 PEFT LoRA forward+backward probe to measure apples-to-apples peak VRAM."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    preset = train_models.MODEL_PRESETS[model_name]
    mod_path, cls_name, _, _ = train_models._policy_spec_for(preset.policy_type)
    policy_cls = getattr(importlib.import_module(mod_path), cls_name)
    from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    cfg = PreTrainedConfig.from_pretrained(policy_path)
    cfg.device = device
    if hasattr(cfg, "load_vlm_weights") and preset.load_vlm_weights is not None:
        cfg.load_vlm_weights = preset.load_vlm_weights
    if hasattr(cfg, "empty_cameras") and preset.empty_cameras is not None:
        cfg.empty_cameras = preset.empty_cameras
    for k, v in preset.policy_kwargs.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    policy = policy_cls.from_pretrained(policy_path, config=cfg, strict=True).to(device=device, dtype=torch.bfloat16)
    # Apply FP16/bf16 LoRA adapters only (no 4-bit base quantization) for exact VRAM comparison
    for p in policy.parameters():
        p.requires_grad_(False)
    for name, mod in [(n, m) for n, m in policy.named_modules() if isinstance(m, nn.Linear)]:
        if _matches_lora_target(name, preset.policy_type):
            _set_submodule(policy, name, LoraFpLinear(mod, lora_r=lora_r, lora_alpha=lora_alpha))
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    policy.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = policy.forward(dict(sample_batch))
    loss.backward()
    opt.step()
    torch.cuda.synchronize(device)
    peak_mib = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    del opt, policy, loss
    torch.cuda.empty_cache()
    return peak_mib


def train_qlora_model(
    model_name: str,
    data_root: Path | str,
    output_dir: Path | str,
    *,
    steps: int = 10,
    batch_size: int | None = None,
    lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.0,
    quant_type: str = "nf4",
    group_size: int = 64,
    double_quant: bool = True,
    device: str = "cuda",
    seed: int = 1000,
    repo_id: str | None = None,
    policy_path: str | None = None,
    compare_lora_vram: bool = True,
) -> dict[str, Any]:
    """Train a Numbat VLA policy (``smolvla_1cam``, ``smolvla_2cam``, or ``xvla``) with 4-bit NF4/INT4 QLoRA."""
    if model_name not in train_models.MODEL_PRESETS:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {sorted(train_models.MODEL_PRESETS)}")
    preset = train_models.MODEL_PRESETS[model_name]
    if not preset.use_lora:
        raise ValueError(f"Model {model_name!r} does not use LoRA (QLoRA applies to smolvla_1cam, smolvla_2cam, xvla)")

    from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415
    from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415

    torch.manual_seed(seed)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    data_path = Path(data_root)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    eff_repo_id = repo_id or train_models.detect_dataset_repo_id(data_path)
    eff_batch = preset.default_batch_size if batch_size is None else int(batch_size)
    resolved_policy_path = train_models._resolve_pinned_policy_path(preset, policy_path)
    if not resolved_policy_path:
        raise ValueError(f"QLoRA requires a pretrained checkpoint path for {model_name!r}")

    cfg = PreTrainedConfig.from_pretrained(resolved_policy_path)
    cfg.device = device
    if hasattr(cfg, "load_vlm_weights") and preset.load_vlm_weights is not None:
        cfg.load_vlm_weights = preset.load_vlm_weights
    if hasattr(cfg, "empty_cameras") and preset.empty_cameras is not None:
        cfg.empty_cameras = preset.empty_cameras
    for k, v in preset.policy_kwargs.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    # Load dataset with matching action horizon delta_timestamps
    info = json.loads((data_path / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info.get("fps", 10.0))
    chunk_size = int(getattr(cfg, "chunk_size", 50))
    delta_ts = {"action": [i / fps for i in range(chunk_size)]}
    ds = LeRobotDataset(eff_repo_id, root=data_path, delta_timestamps=delta_ts, video_backend="pyav")

    # Build preprocessor/postprocessor fitted to dataset stats (matches lerobot-train normalization)
    preprocess, postprocess = make_pre_post_processors(
        cfg,
        pretrained_path=resolved_policy_path,
        dataset_stats=ds.meta.stats,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": dict(preset.rename_map)},
        },
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    # Prepare one sample batch for optional bf16 LoRA VRAM probe
    first_items = [ds[i % len(ds)] for i in range(eff_batch)]
    first_raw = _apply_rename_map(_collate_samples(first_items), dict(preset.rename_map))
    sample_batch = preprocess(first_raw)
    bf16_lora_peak_vram_mib: float | None = None
    if compare_lora_vram:
        bf16_lora_peak_vram_mib = _probe_lora_bf16_vram(
            model_name,
            resolved_policy_path,
            sample_batch,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            device=device,
        )

    # Load base policy and quantize to 4-bit NF4/INT4 QLoRA
    mod_path, cls_name, _, _ = train_models._policy_spec_for(preset.policy_type)
    policy_cls = getattr(importlib.import_module(mod_path), cls_name)

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    compute_dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t_load0 = time.perf_counter()
    policy = policy_cls.from_pretrained(resolved_policy_path, config=cfg, strict=True)
    total_params_before = int(sum(p.numel() for p in policy.parameters()))
    qlora_info = apply_qlora(
        policy,
        policy_type=preset.policy_type,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        quant_type=quant_type,
        group_size=group_size,
        double_quant=double_quant,
        compute_dtype=compute_dtype,
    )
    policy = policy.to(device=device)
    # Cast remaining frozen FP32 parameters/buffers (embeddings/norms/etc.) to compute_dtype on CUDA
    if use_cuda:
        for mod in policy.modules():
            if not isinstance(mod, (QloraLinear, LoraFpLinear)):
                for p in mod.parameters(recurse=False):
                    if p.is_floating_point() and not p.requires_grad:
                        p.data = p.data.to(dtype=compute_dtype)
        torch.cuda.synchronize(device)
    load_s = round(time.perf_counter() - t_load0, 2)
    resident_model_mib = round(
        sum(t.numel() * t.element_size() for t in [*policy.parameters(), *policy.buffers()]) / 2**20, 2
    )

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError(f"No trainable QLoRA parameters found for {model_name!r}")

    optimizer = torch.optim.AdamW(trainable_params, lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(steps)), eta_min=float(lr) * 0.05)

    # Training loop
    rng = torch.Generator().manual_seed(seed)
    loss_curve: list[dict[str, Any]] = []
    step_times: list[float] = []
    policy.train()
    t_train0 = time.perf_counter()

    for step in range(1, int(steps) + 1):
        t_step0 = time.perf_counter()
        idxs = torch.randint(0, len(ds), (eff_batch,), generator=rng).tolist()
        raw_batch = _apply_rename_map(_collate_samples([ds[int(i)] for i in idxs]), dict(preset.rename_map))
        batch = preprocess(raw_batch)

        optimizer.zero_grad(set_to_none=True)
        if use_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = policy.forward(batch)
        else:
            loss, _ = policy.forward(batch)

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 10.0).item())
        optimizer.step()
        scheduler.step()
        if use_cuda:
            torch.cuda.synchronize(device)

        dt = time.perf_counter() - t_step0
        step_times.append(dt)
        loss_curve.append({
            "step": step,
            "loss": round(float(loss.detach().float().item()), 6),
            "grad_norm": round(grad_norm, 4),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "step_s": round(dt, 4),
        })

    train_wall_s = round(time.perf_counter() - t_train0, 2)
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if use_cuda else None

    # Save compact 4-bit QLoRA state before folding into merged_policy
    qlora_dir = out_path / "qlora_checkpoint"
    qlora_dir.mkdir(parents=True, exist_ok=True)
    qlora_state = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
    torch.save(qlora_state, qlora_dir / "qlora_state.pt")
    (qlora_dir / "qlora_config.json").write_text(
        json.dumps({"model_name": model_name, "policy_type": preset.policy_type, **qlora_info}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Measure QLoRA-4bit vs merged-bf16 fidelity on fixed deterministic sample
    policy.eval()
    eval_item = _apply_rename_map(_collate_samples([ds[0]]), dict(preset.rename_map))
    eval_batch = preprocess(eval_item)
    noise = torch.randn(
        (1, int(getattr(cfg, "chunk_size", 50)), int(getattr(cfg, "max_action_dim", 32))),
        generator=torch.Generator().manual_seed(0),
        dtype=torch.float32,
    ).to(device)
    with torch.no_grad():
        if use_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_qlora = int8_ptq.predict_action_chunk_deterministic(policy, eval_batch, noise=noise).float().cpu()
        else:
            out_qlora = int8_ptq.predict_action_chunk_deterministic(policy, eval_batch, noise=noise).float().cpu()

    # Merge QLoRA into standard LeRobot PreTrainedPolicy for downstream ONNX/TRT/eval_offline
    merged_layers = merge_qlora_inplace(policy, dtype=compute_dtype)
    policy.eval()
    with torch.no_grad():
        if use_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_merged = int8_ptq.predict_action_chunk_deterministic(policy, eval_batch, noise=noise).float().cpu()
        else:
            out_merged = int8_ptq.predict_action_chunk_deterministic(policy, eval_batch, noise=noise).float().cpu()

    diff = (out_qlora - out_merged).abs()
    merge_fidelity = {
        "merged_layers": merged_layers,
        "max_abs_diff": float(diff.max().item()),
        "mean_abs_diff": float(diff.mean().item()),
        "mse": float(((out_qlora - out_merged) ** 2).mean().item()),
        "cosine_similarity": float(
            F.cosine_similarity(out_qlora.reshape(1, -1), out_merged.reshape(1, -1)).item()
        ),
        "finite": bool(torch.isfinite(out_qlora).all() and torch.isfinite(out_merged).all()),
    }

    # Declare real dataset state/action shapes & prune unused visual keys (matches train_models.merge_lora_checkpoint)
    feats = info.get("features", {})
    if hasattr(policy.config, "use_peft"):
        policy.config.use_peft = False
    if "observation.state" in feats and "observation.state" in policy.config.input_features:
        policy.config.input_features["observation.state"].shape = tuple(feats["observation.state"]["shape"])
    if "action" in feats and "action" in policy.config.output_features:
        policy.config.output_features["action"].shape = tuple(feats["action"]["shape"])
    if preset.rename_map and getattr(policy.config, "input_features", None):
        active_model_cams = set(preset.rename_map.values())
        for feat_key in list(policy.config.input_features.keys()):
            if feat_key.startswith("observation.images.") and feat_key not in active_model_cams:
                policy.config.input_features.pop(feat_key, None)

    merged_dir = out_path / "merged_policy"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    policy.save_pretrained(merged_dir)
    preprocess.save_pretrained(merged_dir, config_filename="policy_preprocessor.json")
    postprocess.save_pretrained(merged_dir, config_filename="policy_postprocessor.json")
    (merged_dir / "numbat_cameras.json").write_text(
        json.dumps(
            {
                "model_name": model_name,
                "cameras": list(preset.cameras),
                "rename_map": dict(preset.rename_map),
                "empty_cameras": int(preset.empty_cameras or 0),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    merged_size_mb = round(sum(p.stat().st_size for p in merged_dir.rglob("*") if p.is_file()) / 2**20, 2)
    qlora_disk_mb = round((qlora_dir / "qlora_state.pt").stat().st_size / 2**20, 2)
    losses = [pt["loss"] for pt in loss_curve]
    warm_times = step_times[1:] if len(step_times) > 1 else step_times
    vram_saved_mib = (
        round(bf16_lora_peak_vram_mib - peak_vram_mib, 1)
        if (bf16_lora_peak_vram_mib is not None and peak_vram_mib is not None)
        else None
    )

    summary = {
        "method": f"qlora_{quant_type.lower()}",
        "model_name": model_name,
        "policy_type": preset.policy_type,
        "base_policy": resolved_policy_path,
        "git_commit": train_models.read_git_commit(),
        "dataset_sha256": train_models.read_dataset_sha256(data_path),
        "data_root": str(data_path),
        "device": device,
        "gpu_name": train_models._gpu_name(device),
        "steps": int(steps),
        "batch_size": eff_batch,
        "lr": float(lr),
        "seed": int(seed),
        "total_params": total_params_before,
        "total_params_m": round(total_params_before / 1e6, 2),
        "qlora": qlora_info,
        "memory": {
            "resident_qlora_model_mib": resident_model_mib,
            "qlora_peak_cuda_mib": peak_vram_mib,
            "bf16_lora_peak_cuda_mib": bf16_lora_peak_vram_mib,
            "peak_vram_saved_mib": vram_saved_mib,
            "qlora_checkpoint_disk_mb": qlora_disk_mb,
            "merged_policy_disk_mb": merged_size_mb,
        },
        "training": {
            "load_and_quantize_s": load_s,
            "train_wall_s": train_wall_s,
            "mean_step_s": round(statistics.mean(step_times), 4),
            "warm_mean_step_s": round(statistics.mean(warm_times), 4),
            "warm_steps_per_s": round(1.0 / max(statistics.mean(warm_times), 1e-9), 2),
            "start_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "min_loss": min(losses) if losses else None,
            "loss_curve": loss_curve,
        },
        "merge_fidelity": merge_fidelity,
        "qlora_dir": str(qlora_dir),
        "merged_dir": str(merged_dir),
        "status": "ok",
    }
    (out_path / "qlora_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["smolvla_1cam", "smolvla_2cam", "xvla"])
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--quant-type", choices=["nf4", "int4"], default="nf4")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--no-double-quant", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--repo-id", default=None)
    ap.add_argument("--policy-path", default=None)
    ap.add_argument("--no-compare-vram", action="store_true")
    args = ap.parse_args(argv)

    summary = train_qlora_model(
        args.model,
        args.data_root,
        args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        quant_type=args.quant_type,
        group_size=args.group_size,
        double_quant=not args.no_double_quant,
        device=args.device,
        seed=args.seed,
        repo_id=args.repo_id,
        policy_path=args.policy_path,
        compare_lora_vram=not args.no_compare_vram,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
