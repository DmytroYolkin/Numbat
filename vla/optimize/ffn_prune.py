#!/usr/bin/env python3
"""Per-block FFN sensitivity scan, structured channel pruning, and recovery fine-tune (#78, VLA-07 step 3)."""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import platform
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_FFN_PATTERNS: tuple[tuple[str | None, str, str], ...] = (
    ("gate_proj", "up_proj", "down_proj"),
    ("w1", "w3", "w2"),
    (None, "mlp_up", "mlp_down"),
    (None, "fc1", "fc2"),
    (None, "linear1", "linear2"),
)


def _import_int8_ptq():
    if __package__:
        return importlib.import_module(".int8_ptq", package=__package__)
    return importlib.import_module("int8_ptq")


@dataclass(frozen=True)
class FfnBlockSpec:
    """Identifies one prunable FFN sub-module in a transformer."""

    name: str
    up_attr: str
    down_attr: str
    gate_attr: str | None
    intermediate_size: int


_EXCLUDED_BLOCK_SUBSTRINGS: tuple[str, ...] = ("vae_encoder",)


def discover_ffn_blocks(model: nn.Module) -> list[FfnBlockSpec]:
    """Find all inference-active SwiGLU or 2-layer MLP FFN blocks in ``model``."""
    specs: list[FfnBlockSpec] = []
    for name, mod in model.named_modules():
        if not name or any(excl in name for excl in _EXCLUDED_BLOCK_SUBSTRINGS):
            continue
        for gate_attr, up_attr, down_attr in _FFN_PATTERNS:
            up = getattr(mod, up_attr, None)
            down = getattr(mod, down_attr, None)
            gate = getattr(mod, gate_attr, None) if gate_attr else None
            if not (isinstance(up, nn.Linear) and isinstance(down, nn.Linear)):
                continue
            if gate_attr and not isinstance(gate, nn.Linear):
                continue
            if up.out_features == down.in_features and (gate is None or gate.out_features == up.out_features):
                specs.append(FfnBlockSpec(
                    name=name,
                    up_attr=up_attr,
                    down_attr=down_attr,
                    gate_attr=gate_attr,
                    intermediate_size=int(up.out_features),
                ))
                break
    return specs


def _get_submodule(root: nn.Module, dotted_name: str) -> nn.Module:
    cur = root
    for part in dotted_name.split("."):
        cur = getattr(cur, part)
    return cur


def score_ffn_channels(block_module: nn.Module, spec: FfnBlockSpec) -> torch.Tensor:
    """Score each FFN intermediate channel by structured L2 weight-product importance."""
    up: nn.Linear = getattr(block_module, spec.up_attr)
    down: nn.Linear = getattr(block_module, spec.down_attr)
    score = up.weight.detach().float().norm(dim=1) * down.weight.detach().float().norm(dim=0)
    if spec.gate_attr is not None:
        gate: nn.Linear = getattr(block_module, spec.gate_attr)
        score = score * gate.weight.detach().float().norm(dim=1)
    return score


def _slice_out_linear(lin: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    new_lin = nn.Linear(
        lin.in_features,
        len(keep_idx),
        bias=lin.bias is not None,
        device=lin.weight.device,
        dtype=lin.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(lin.weight[keep_idx])
        if lin.bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(lin.bias[keep_idx])
    return new_lin


def _slice_in_linear(lin: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    new_lin = nn.Linear(
        len(keep_idx),
        lin.out_features,
        bias=lin.bias is not None,
        device=lin.weight.device,
        dtype=lin.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(lin.weight[:, keep_idx])
        if lin.bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(lin.bias)
    return new_lin


def prune_ffn_block_inplace(
    block_module: nn.Module,
    spec: FfnBlockSpec,
    ratio: float,
    align_to: int = 8,
) -> dict[str, Any]:
    """Physically prune ``ratio`` of intermediate FFN channels in ``block_module``."""
    ratio = max(0.0, min(0.9, float(ratio)))
    orig_dim = spec.intermediate_size
    if ratio <= 0.0:
        return {
            "name": spec.name,
            "up_attr": spec.up_attr,
            "down_attr": spec.down_attr,
            "gate_attr": spec.gate_attr,
            "before": orig_dim,
            "after": orig_dim,
            "actual_ratio": 0.0,
        }

    raw_keep = max(1, int(round(orig_dim * (1.0 - ratio))))
    if align_to > 1 and orig_dim >= align_to:
        keep = max(align_to, min(orig_dim, int(round(raw_keep / align_to)) * align_to))
    else:
        keep = raw_keep
    if keep >= orig_dim:
        return {
            "name": spec.name,
            "up_attr": spec.up_attr,
            "down_attr": spec.down_attr,
            "gate_attr": spec.gate_attr,
            "before": orig_dim,
            "after": orig_dim,
            "actual_ratio": 0.0,
        }

    scores = score_ffn_channels(block_module, spec)
    keep_idx = torch.topk(scores, k=keep, largest=True, sorted=False).indices
    keep_idx, _ = torch.sort(keep_idx)

    up: nn.Linear = getattr(block_module, spec.up_attr)
    down: nn.Linear = getattr(block_module, spec.down_attr)
    setattr(block_module, spec.up_attr, _slice_out_linear(up, keep_idx))
    setattr(block_module, spec.down_attr, _slice_in_linear(down, keep_idx))
    if spec.gate_attr is not None:
        gate: nn.Linear = getattr(block_module, spec.gate_attr)
        setattr(block_module, spec.gate_attr, _slice_out_linear(gate, keep_idx))

    return {
        "name": spec.name,
        "up_attr": spec.up_attr,
        "down_attr": spec.down_attr,
        "gate_attr": spec.gate_attr,
        "before": orig_dim,
        "after": keep,
        "actual_ratio": round(1.0 - keep / orig_dim, 4),
    }


def _eval_mse(
    model: nn.Module,
    baselines: list[torch.Tensor],
    samples: list[Any],
    forward_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
) -> tuple[float, float]:
    model.eval()
    sq_sum = 0.0
    elems = 0
    max_abs = 0.0
    with torch.no_grad():
        for sample, base_out in zip(samples, baselines):
            out = (forward_fn(model, sample) if forward_fn else model(sample)).detach().float().cpu()
            diff = (out - base_out).abs()
            sq_sum += float((diff * diff).sum().item())
            elems += diff.numel()
            max_abs = max(max_abs, float(diff.max().item()))
    return sq_sum / max(1, elems), max_abs


def sensitivity_scan(
    model: nn.Module,
    eval_samples: list[Any],
    ratios: tuple[float, ...] = (0.10, 0.20),
    *,
    forward_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
    align_to: int = 8,
) -> list[dict[str, Any]]:
    """Measure output MSE when pruning one FFN block at a time across ``ratios``.

    Temporarily swaps only the single tested FFN block's linear submodules and restores
    the originals afterward, avoiding full-model deep copies on 450 M–900 M checkpoints.
    """
    model.eval()
    specs = discover_ffn_blocks(model)
    with torch.no_grad():
        baselines = [
            (forward_fn(model, s) if forward_fn else model(s)).detach().float().cpu()
            for s in eval_samples
        ]

    records: list[dict[str, Any]] = []
    for spec in specs:
        blk = _get_submodule(model, spec.name)
        orig_up = getattr(blk, spec.up_attr)
        orig_down = getattr(blk, spec.down_attr)
        orig_gate = getattr(blk, spec.gate_attr) if spec.gate_attr is not None else None

        entry: dict[str, Any] = {"block": spec.name, "intermediate_size": spec.intermediate_size, "ratios": {}}
        for r in ratios:
            try:
                info = prune_ffn_block_inplace(blk, spec, r, align_to=align_to)
                mse, max_abs = _eval_mse(model, baselines, eval_samples, forward_fn)
                entry["ratios"][f"{r:.2f}"] = {
                    "mse": mse,
                    "max_abs_diff": max_abs,
                    "kept_channels": info["after"],
                }
            finally:
                setattr(blk, spec.up_attr, orig_up)
                setattr(blk, spec.down_attr, orig_down)
                if spec.gate_attr is not None:
                    setattr(blk, spec.gate_attr, orig_gate)
        records.append(entry)
    return records


def choose_block_ratios(
    sensitivity: list[dict[str, Any]],
    target_ratio: float,
    *,
    min_ratio: float = 0.0,
    max_ratio: float = 0.35,
) -> dict[str, float]:
    """Allocate higher pruning ratios to less-sensitive blocks while hitting ``target_ratio`` on average."""
    if not sensitivity:
        return {}
    # Rank by sensitivity at the highest scanned ratio (or first available).
    scores: list[tuple[str, float]] = []
    for rec in sensitivity:
        ratio_keys = sorted(rec["ratios"].keys())
        mse = float(rec["ratios"][ratio_keys[-1]]["mse"]) if ratio_keys else 1.0
        scores.append((rec["block"], max(mse, 0.0)))

    # Floor near-zero sensitivity blocks relative to the median positive MSE so a single
    # low-sensitivity layer cannot starve all remaining blocks of their pruning budget.
    pos = sorted(s for _, s in scores if s > 0.0)
    median_pos = pos[len(pos) // 2] if pos else 1.0
    floor = max(median_pos * 0.05, 1e-12)
    inv = [1.0 / math.sqrt(max(s, floor)) for _, s in scores]

    # Iterative water-filling capped at [min_ratio, max_ratio] so mean(ratios) hits target_ratio.
    clamped_target = max(min_ratio, min(max_ratio, float(target_ratio)))
    total_budget = clamped_target * len(inv)
    raw = [0.0] * len(inv)
    fixed = [False] * len(inv)
    for _ in range(len(inv) + 1):
        rem_budget = total_budget - sum(raw[i] for i, is_f in enumerate(fixed) if is_f)
        free_idx = [i for i, is_f in enumerate(fixed) if not is_f]
        if not free_idx:
            break
        free_w = sum(inv[i] for i in free_idx)
        changed = False
        for i in free_idx:
            val = rem_budget * (inv[i] / free_w) if free_w > 0.0 else (rem_budget / len(free_idx))
            if val >= max_ratio:
                raw[i] = max_ratio
                fixed[i] = True
                changed = True
            elif val <= min_ratio:
                raw[i] = min_ratio
                fixed[i] = True
                changed = True
            else:
                raw[i] = val
        if not changed:
            break
    raw = [round(max(min_ratio, min(max_ratio, r)), 4) for r in raw]

    return {name: r for (name, _), r in zip(scores, raw)}


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def apply_structured_pruning(
    model: nn.Module,
    block_ratios: dict[str, float],
    *,
    align_to: int = 8,
) -> tuple[nn.Module, dict[str, Any]]:
    """Deep-copy ``model`` and structurally prune FFN channels per ``block_ratios``."""
    pruned = copy.deepcopy(model).eval()
    specs = {s.name: s for s in discover_ffn_blocks(pruned)}
    params_before = _count_params(model)
    blocks_info: list[dict[str, Any]] = []

    for name, ratio in block_ratios.items():
        if name not in specs:
            raise KeyError(f"Unknown FFN block {name!r}; discovered: {sorted(specs)}")
        blk = _get_submodule(pruned, name)
        blocks_info.append(prune_ffn_block_inplace(blk, specs[name], ratio, align_to=align_to))

    params_after = _count_params(pruned)
    return pruned, {
        "params_before": params_before,
        "params_after": params_after,
        "param_reduction_pct": round(100.0 * (params_before - params_after) / max(1, params_before), 2),
        "fp16_mib_before": round((params_before * 2) / (1024 * 1024), 4),
        "fp16_mib_after": round((params_after * 2) / (1024 * 1024), 4),
        "blocks": blocks_info,
    }


def recovery_finetune(
    fp_model: nn.Module,
    pruned_model: nn.Module,
    train_samples: list[Any],
    *,
    base_lr: float = 1e-3,
    lr_divisor: float = 50.0,
    steps: int = 30,
    forward_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
    eval_forward_fn: Callable[[nn.Module, Any], torch.Tensor] | None = None,
    trainable_blocks: list[str] | None = None,
    max_grad_norm: float | None = None,
) -> dict[str, Any]:
    """Run teacher-output MSE recovery fine-tuning at ``base_lr / lr_divisor`` (1/10–1/100)."""
    eval_fn = eval_forward_fn or forward_fn
    fp_model.eval()
    with torch.no_grad():
        targets = [(eval_fn(fp_model, s) if eval_fn else fp_model(s)).detach() for s in train_samples]

    cpu_targets = [t.float().cpu() for t in targets]
    mse_before, max_abs_before = _eval_mse(pruned_model, cpu_targets, train_samples, eval_fn)

    saved_grad_flags: dict[str, bool] = {}
    if trainable_blocks is not None:
        for name, p in pruned_model.named_parameters():
            saved_grad_flags[name] = p.requires_grad
            p.requires_grad_(False)
        train_params: list[nn.Parameter] = []
        for blk_name in trainable_blocks:
            blk = _get_submodule(pruned_model, blk_name)
            for p in blk.parameters():
                p.requires_grad_(True)
                train_params.append(p)
        if not train_params:
            for p in pruned_model.parameters():
                p.requires_grad_(True)
            train_params = list(pruned_model.parameters())
    else:
        train_params = [p for p in pruned_model.parameters() if p.requires_grad]
        if not train_params:
            for p in pruned_model.parameters():
                p.requires_grad_(True)
            train_params = list(pruned_model.parameters())

    lr = float(base_lr) / float(lr_divisor)
    pruned_model.train()
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
    n = len(train_samples)
    try:
        for _ in range(steps):
            opt.zero_grad()
            for idx in range(n):
                pred = forward_fn(pruned_model, train_samples[idx]) if forward_fn else pruned_model(train_samples[idx])
                loss = F.mse_loss(pred.float(), targets[idx].float().to(pred.device)) / n
                loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(train_params, max_grad_norm)
            opt.step()
    finally:
        if saved_grad_flags:
            for name, p in pruned_model.named_parameters():
                if name in saved_grad_flags:
                    p.requires_grad_(saved_grad_flags[name])
        pruned_model.eval()

    mse_after, max_abs_after = _eval_mse(pruned_model, cpu_targets, train_samples, eval_fn)
    recovery_pct = round(100.0 * (mse_before - mse_after) / max(mse_before, 1e-12), 2)
    return {
        "lr": lr,
        "base_lr": float(base_lr),
        "lr_divisor": float(lr_divisor),
        "lr_rule_1_10_to_1_100_ok": 10.0 <= float(lr_divisor) <= 100.0,
        "steps": steps,
        "trainable_params": int(sum(p.numel() for p in train_params)),
        "mse_before": mse_before,
        "mse_after": mse_after,
        "max_abs_before": max_abs_before,
        "max_abs_after": max_abs_after,
        "recovery_pct": recovery_pct,
    }


def save_pruned_checkpoint(
    pruned_model: nn.Module,
    out_dir: Path,
    *,
    source_checkpoint: Path | None,
    policy_type: str,
    pruning_manifest: dict[str, Any],
) -> Path:
    """Save structurally pruned policy weights + config/processors + ``pruning_manifest.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if source_checkpoint is not None:
        src = Path(source_checkpoint)
        for item_name in ("config.json", "train_config.json"):
            src_f = src / item_name
            if src_f.is_file():
                shutil.copy2(src_f, out_dir / item_name)
        for f in [*src.glob("policy_*processor*"), src / "tokenizer"]:
            dst = out_dir / f.name
            if f.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(f, dst)
            elif f.is_file():
                shutil.copy2(f, dst)

    state_cpu = {k: v.detach().cpu() for k, v in pruned_model.state_dict().items()}
    torch.save(state_cpu, out_dir / "pruned_state.pt")
    weights_file = "pruned_state.pt"
    try:
        from safetensors.torch import save_file as save_safetensors  # noqa: PLC0415

        save_safetensors(state_cpu, str(out_dir / "model.safetensors"))
        weights_file = "model.safetensors"
    except Exception:
        pass

    manifest_out = {
        "schema_version": 1,
        "policy_type": policy_type,
        "source_checkpoint": str(source_checkpoint) if source_checkpoint is not None else None,
        "weights_file": weights_file,
        **pruning_manifest,
    }
    (out_dir / "pruning_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    return out_dir


def _reshape_module_from_manifest(model: nn.Module, blocks: list[dict[str, Any]]) -> None:
    """Resize FFN linear layers in ``model`` to match saved ``pruning_manifest.json`` widths."""
    for entry in blocks:
        after = int(entry["after"])
        before = int(entry.get("before", after))
        if after == before:
            continue
        blk = _get_submodule(model, entry["name"])
        up_attr = entry.get("up_attr", "up_proj")
        down_attr = entry.get("down_attr", "down_proj")
        gate_attr = entry.get("gate_attr")

        up: nn.Linear = getattr(blk, up_attr)
        down: nn.Linear = getattr(blk, down_attr)
        setattr(
            blk,
            up_attr,
            nn.Linear(up.in_features, after, bias=up.bias is not None, device=up.weight.device, dtype=up.weight.dtype),
        )
        setattr(
            blk,
            down_attr,
            nn.Linear(after, down.out_features, bias=down.bias is not None, device=down.weight.device, dtype=down.weight.dtype),
        )
        if gate_attr is not None:
            gate: nn.Linear = getattr(blk, gate_attr)
            setattr(
                blk,
                gate_attr,
                nn.Linear(gate.in_features, after, bias=gate.bias is not None, device=gate.weight.device, dtype=gate.weight.dtype),
            )


def load_pruned_checkpoint(
    checkpoint_dir: Path,
    *,
    device: str = "cpu",
) -> tuple[nn.Module, Any, str, dict[str, Any] | None]:
    """Load either a structurally pruned checkpoint (via ``pruning_manifest.json``) or a standard LeRobot checkpoint."""
    int8_mod = _import_int8_ptq()
    checkpoint_dir = Path(checkpoint_dir)
    manifest_path = checkpoint_dir / "pruning_manifest.json"
    if not manifest_path.is_file():
        policy, config, policy_type = int8_mod.load_lerobot_policy(checkpoint_dir, device=device)
        return policy, config, policy_type, None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    policy_type = str(manifest.get("policy_type") or int8_mod._detect_policy_type(checkpoint_dir))
    from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415

    config = PreTrainedConfig.from_pretrained(str(checkpoint_dir))
    config.device = device
    if hasattr(config, "load_vlm_weights"):
        config.load_vlm_weights = False

    policy_cls = int8_mod._resolve_policy_class(policy_type)
    try:
        policy = policy_cls(config)
    except Exception:
        src = manifest.get("source_checkpoint")
        if src and Path(src).is_dir():
            policy, config, policy_type = int8_mod.load_lerobot_policy(Path(src), device="cpu")
        else:
            raise

    _reshape_module_from_manifest(policy, manifest.get("blocks", []))

    state_pt = checkpoint_dir / "pruned_state.pt"
    safetensors_path = checkpoint_dir / "model.safetensors"
    if state_pt.is_file():
        state = torch.load(state_pt, map_location="cpu", weights_only=True)
    elif safetensors_path.is_file():
        from safetensors.torch import load_file as load_safetensors  # noqa: PLC0415

        state = load_safetensors(str(safetensors_path), device="cpu")
    else:
        raise FileNotFoundError(f"No pruned_state.pt or model.safetensors found in {checkpoint_dir}")

    policy.load_state_dict(state, strict=True)
    policy = policy.to(device).eval()
    return policy, config, policy_type, manifest


class SwiGLUBlock(nn.Module):
    """SwiGLU transformer block mirroring SmolVLM / SmolVLA FFN structure."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.gate_proj = nn.Linear(hidden, intermediate)
        self.up_proj = nn.Linear(hidden, intermediate)
        self.down_proj = nn.Linear(intermediate, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1]), dim=-1)
        x = x + self.o_proj(torch.matmul(attn, v))
        h2 = self.norm2(x)
        ffn = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + ffn


class SwiGLUProxyVLA(nn.Module):
    """Proxy VLA with 6 SwiGLU FFN blocks outputting ``(B, 50, 7)`` action chunks."""

    def __init__(self, hidden: int = 256, intermediate: int = 1024, n_blocks: int = 6) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([SwiGLUBlock(hidden, intermediate) for _ in range(n_blocks)])
        self.state_proj = nn.Linear(7, hidden)
        self.action_in_proj = nn.Linear(7, hidden)
        self.norm_out = nn.LayerNorm(hidden)
        self.action_out_proj = nn.Linear(hidden, 7)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.action_in_proj(obs["noisy_actions"]) + self.state_proj(obs["state"]).unsqueeze(1)
        for blk in self.blocks:
            x = blk(x)
        return self.action_out_proj(self.norm_out(x))


def _proxy_samples(n: int, seed: int = 0) -> list[dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    return [
        {"state": torch.randn((1, 7), generator=g), "noisy_actions": torch.randn((1, 50, 7), generator=g)}
        for _ in range(n)
    ]


def _sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_cpu(
    model: nn.Module,
    sample: Any,
    runs: int = 100,
    warmup: int = 10,
    *,
    forward_fn: Callable[[nn.Module, Any], Any] | None = None,
    device: str = "cpu",
) -> dict[str, float]:
    model.eval()
    times: list[float] = []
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
            times.append((time.perf_counter_ns() - t0) / 1e6)
    times.sort()
    n = len(times)
    mean_ms = sum(times) / max(1, n)
    return {
        "runs": n,
        "p50_ms": round(times[n // 2], 3),
        "p95_ms": round(times[min(n - 1, int(0.95 * n))], 3),
        "p99_ms": round(times[min(n - 1, int(0.99 * n))], 3),
        "max_ms": round(times[-1], 3),
        "mean_ms": round(mean_ms, 3),
        "hz_from_mean": round(1000.0 / max(mean_ms, 1e-9), 2),
    }


def plot_sensitivity_curves(
    sensitivity: list[dict[str, Any]],
    out_png: Path,
    *,
    title: str = "Per-block FFN pruning sensitivity (#78 proxy)",
) -> None:
    """Save per-block FFN pruning sensitivity curve plot."""
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        return

    blocks = [r["block"].replace("blocks.", "block ") for r in sensitivity]
    ratio_keys = sorted(sensitivity[0]["ratios"].keys()) if sensitivity else []
    width = max(7.5, min(16.0, 0.45 * max(len(blocks), 1)))
    fig, ax = plt.subplots(figsize=(width, 4.5), dpi=150)
    x = list(range(len(blocks)))
    for rk in ratio_keys:
        vals = [r["ratios"][rk]["mse"] for r in sensitivity]
        ax.plot(x, vals, marker="o", label=f"prune {int(float(rk) * 100)}%")
    ax.set_xticks(x)
    if len(blocks) > 8:
        short_labels = [b.split(".")[-2] + "." + b.split(".")[-1] if "." in b else b for b in blocks]
        ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=7)
    else:
        ax.set_xticklabels(blocks)
    ax.set_ylabel("Output MSE vs unpruned baseline")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def run_proxy_pruning(out_dir: Path, *, steps: int = 30, runs: int = 100) -> dict[str, Any]:
    """Run sensitivity scan, 10%/20% adaptive pruning, recovery fine-tune, and timing on ``SwiGLUProxyVLA``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    fp_model = SwiGLUProxyVLA().eval()
    eval_samples = _proxy_samples(8, seed=11)
    train_samples = _proxy_samples(8, seed=22)

    sens = sensitivity_scan(fp_model, eval_samples, ratios=(0.10, 0.20))
    plot_sensitivity_curves(sens, out_dir / "sensitivity_curve.png")

    base_lat = _bench_cpu(fp_model, eval_samples[0], runs=runs, warmup=10)
    variants: dict[str, Any] = {}
    for target in (0.10, 0.20):
        ratios = choose_block_ratios(sens, target)
        pruned, prune_stats = apply_structured_pruning(fp_model, ratios)
        rec = recovery_finetune(fp_model, pruned, train_samples, base_lr=1e-3, lr_divisor=20.0, steps=steps)
        lat = _bench_cpu(pruned, eval_samples[0], runs=runs, warmup=10)
        speedup = round(base_lat["p50_ms"] / max(lat["p50_ms"], 1e-9), 3)
        variants[f"prune_{int(target * 100)}pct"] = {
            "chosen_ratios": ratios,
            "pruning": prune_stats,
            "recovery": rec,
            "latency_cpu": lat,
            "p50_speedup": speedup,
        }

    summary = {
        "mode": "proxy",
        "model": "SwiGLUProxyVLA",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "baseline_params": _count_params(fp_model),
        "baseline_fp16_mib": round((_count_params(fp_model) * 2) / (1024 * 1024), 4),
        "baseline_latency_cpu": base_lat,
        "sensitivity": sens,
        "variants": variants,
    }
    (out_dir / "pruning_proxy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_checkpoint_inspect(checkpoint_dir: Path, out_dir: Path, *, device: str = "cpu") -> dict[str, Any]:
    """Discover FFN blocks in a merged LeRobot checkpoint and report prunable parameter counts."""
    int8_mod = _import_int8_ptq()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy, _config, policy_type = int8_mod.load_lerobot_policy(Path(checkpoint_dir), device=device)
    specs = discover_ffn_blocks(policy)
    summary = {
        "mode": "checkpoint_inspect",
        "checkpoint": str(checkpoint_dir),
        "policy_type": policy_type,
        "total_params": _count_params(policy),
        "ffn_blocks": len(specs),
        "blocks": [vars(s) for s in specs],
    }
    (out_dir / "ffn_blocks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_checkpoint_pruning(
    checkpoint_dir: Path,
    out_dir: Path,
    *,
    data_root: Path | None = None,
    repo_id: str = "numbat/local-demonstrations",
    target_ratios: tuple[float, ...] = (0.10, 0.20),
    calib_samples: int = 16,
    recovery_steps: int = 20,
    base_lr: float = 1e-4,
    lr_divisor: float = 20.0,
    device: str = "cpu",
    save_pruned: bool = True,
    runs: int = 20,
    warmup: int = 5,
    align_to: int = 8,
) -> dict[str, Any]:
    """Run sensitivity scan, adaptive 8-aligned FFN pruning, recovery fine-tune, and export on a real checkpoint."""
    int8_mod = _import_int8_ptq()
    checkpoint_dir = Path(checkpoint_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy, config, policy_type = int8_mod.load_lerobot_policy(checkpoint_dir, device=device)
    specs = discover_ffn_blocks(policy)
    if not specs:
        raise RuntimeError(f"No prunable FFN blocks discovered in {checkpoint_dir} (policy_type={policy_type})")

    if data_root is not None:
        all_batches, noise = int8_mod.load_lerobot_calibration_batches(
            checkpoint_dir,
            Path(data_root),
            repo_id=repo_id,
            num_samples=max(4, calib_samples * 2),
            device=device,
            seed=0,
        )
        mid = max(1, len(all_batches) // 2)
        eval_batches = all_batches[:mid]
        train_batches = all_batches[mid:] or all_batches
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
        eval_batches, noise = int8_mod.build_synthetic_policy_batches(
            config, num_samples=calib_samples, device=device, seed=11, preprocess=preprocess
        )
        train_batches, _ = int8_mod.build_synthetic_policy_batches(
            config, num_samples=calib_samples, device=device, seed=22, preprocess=preprocess
        )
        batch_source = "synthetic"

    def _eval_fwd(m: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        return int8_mod.predict_action_chunk_deterministic(m, batch, noise=noise)

    def _train_fwd(m: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        return int8_mod.predict_action_chunk_differentiable(m, batch, noise=noise)

    sens = sensitivity_scan(policy, eval_batches, ratios=tuple(target_ratios), forward_fn=_eval_fwd, align_to=align_to)
    plot_sensitivity_curves(
        sens,
        out_dir / "sensitivity_curve.png",
        title=f"Per-block FFN pruning sensitivity ({policy_type}, #78)",
    )

    with torch.no_grad():
        eval_baselines = [_eval_fwd(policy, b).detach().float().cpu() for b in eval_batches]

    base_params = _count_params(policy)
    base_lat = _bench_cpu(policy, eval_batches[0], runs=runs, warmup=warmup, forward_fn=_eval_fwd, device=device)

    variants: dict[str, Any] = {}
    for target in target_ratios:
        pct = int(round(target * 100))
        tag = f"pruned_{pct}pct"
        ratios = choose_block_ratios(sens, target)
        pruned, prune_stats = apply_structured_pruning(policy, ratios, align_to=align_to)
        pruned = pruned.to(device).eval()

        eval_mse_before, eval_max_before = _eval_mse(pruned, eval_baselines, eval_batches, _eval_fwd)
        pruned_block_names = [b["name"] for b in prune_stats["blocks"] if b["after"] < b["before"]]
        rec = recovery_finetune(
            policy,
            pruned,
            train_batches,
            base_lr=base_lr,
            lr_divisor=lr_divisor,
            steps=recovery_steps,
            forward_fn=_train_fwd,
            eval_forward_fn=_eval_fwd,
            trainable_blocks=pruned_block_names,
            max_grad_norm=1.0,
        )
        eval_mse_after, eval_max_after = _eval_mse(pruned, eval_baselines, eval_batches, _eval_fwd)
        lat = _bench_cpu(pruned, eval_batches[0], runs=runs, warmup=warmup, forward_fn=_eval_fwd, device=device)
        speedup = round(base_lat["p50_ms"] / max(lat["p50_ms"], 1e-9), 3)

        saved_dir: str | None = None
        if save_pruned:
            variant_dir = out_dir / tag
            save_pruned_checkpoint(
                pruned,
                variant_dir,
                source_checkpoint=checkpoint_dir,
                policy_type=policy_type,
                pruning_manifest={
                    "target_ratio": target,
                    "align_to": align_to,
                    "chosen_ratios": ratios,
                    **prune_stats,
                    "recovery": rec,
                    "eval_drift_before": {"mse": eval_mse_before, "max_abs_diff": eval_max_before},
                    "eval_drift_after": {"mse": eval_mse_after, "max_abs_diff": eval_max_after},
                },
            )
            saved_dir = str(variant_dir)

        variants[tag] = {
            "target_ratio": target,
            "chosen_ratios": ratios,
            "pruning": prune_stats,
            "recovery": rec,
            "eval_drift_before": {"mse": eval_mse_before, "max_abs_diff": eval_max_before},
            "eval_drift_after": {"mse": eval_mse_after, "max_abs_diff": eval_max_after},
            "latency": lat,
            "p50_speedup": speedup,
            "saved_checkpoint": saved_dir,
        }

    summary = {
        "mode": "checkpoint",
        "checkpoint": str(checkpoint_dir),
        "policy_type": policy_type,
        "device": device,
        "batch_source": batch_source,
        "ffn_blocks": len(specs),
        "baseline_params": base_params,
        "baseline_fp16_mib": round((base_params * 2) / (1024 * 1024), 4),
        "baseline_latency": base_lat,
        "sensitivity": sens,
        "variants": variants,
    }
    (out_dir / "pruning_checkpoint_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FFN sensitivity scan, structured pruning, and recovery (#78)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--proxy", action="store_true", help="Run full scan/prune/recovery/timing on SwiGLUProxyVLA")
    group.add_argument("--checkpoint", type=Path, help="Merged LeRobot checkpoint directory (SmolVLA / ACT / X-VLA)")
    parser.add_argument("--inspect-only", action="store_true", help="Only discover and list FFN blocks without pruning")
    parser.add_argument("--data-root", type=Path, default=None, help="Local LeRobot dataset root for calibration/recovery")
    parser.add_argument("--repo-id", default="numbat/local-demonstrations", help="LeRobot dataset repo_id")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.10, 0.20], help="Target FFN pruning ratios")
    parser.add_argument("--calib-samples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=30, help="Recovery fine-tuning steps")
    parser.add_argument("--base-lr", type=float, default=1e-4)
    parser.add_argument("--lr-divisor", type=float, default=20.0, help="Recovery LR divisor (10..100 rule)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--no-save", action="store_true", help="Skip saving pruned checkpoint folders")
    parser.add_argument("--out", type=Path, default=Path("outputs/78-prune"))
    args = parser.parse_args(argv)

    if args.proxy:
        summary = run_proxy_pruning(args.out, steps=args.steps, runs=args.runs)
    elif args.inspect_only:
        summary = run_checkpoint_inspect(args.checkpoint, args.out, device=args.device)
    else:
        summary = run_checkpoint_pruning(
            args.checkpoint,
            args.out,
            data_root=args.data_root,
            repo_id=args.repo_id,
            target_ratios=tuple(args.ratios),
            calib_samples=args.calib_samples,
            recovery_steps=args.steps,
            base_lr=args.base_lr,
            lr_divisor=args.lr_divisor,
            device=args.device,
            save_pruned=not args.no_save,
            runs=args.runs,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
