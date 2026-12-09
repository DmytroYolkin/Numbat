#!/usr/bin/env python3
"""Per-block FFN sensitivity scan, structured channel pruning, and recovery fine-tune (#78, VLA-07 step 3)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_FFN_PATTERNS: tuple[tuple[str | None, str, str], ...] = (
    ("gate_proj", "up_proj", "down_proj"),
    (None, "mlp_up", "mlp_down"),
    (None, "fc1", "fc2"),
)


@dataclass(frozen=True)
class FfnBlockSpec:
    """Identifies one prunable FFN sub-module in a transformer."""

    name: str
    up_attr: str
    down_attr: str
    gate_attr: str | None
    intermediate_size: int


def discover_ffn_blocks(model: nn.Module) -> list[FfnBlockSpec]:
    """Find all SwiGLU or 2-layer MLP FFN blocks in ``model``."""
    specs: list[FfnBlockSpec] = []
    for name, mod in model.named_modules():
        if not name:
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
        return {"name": spec.name, "before": orig_dim, "after": orig_dim, "actual_ratio": 0.0}

    raw_keep = max(1, int(round(orig_dim * (1.0 - ratio))))
    if align_to > 1 and orig_dim >= align_to:
        keep = max(align_to, min(orig_dim, int(round(raw_keep / align_to)) * align_to))
    else:
        keep = raw_keep
    if keep >= orig_dim:
        return {"name": spec.name, "before": orig_dim, "after": orig_dim, "actual_ratio": 0.0}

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
    """Measure output MSE when pruning one FFN block at a time across ``ratios``."""
    model.eval()
    specs = discover_ffn_blocks(model)
    with torch.no_grad():
        baselines = [
            (forward_fn(model, s) if forward_fn else model(s)).detach().float().cpu()
            for s in eval_samples
        ]

    records: list[dict[str, Any]] = []
    for spec in specs:
        entry: dict[str, Any] = {"block": spec.name, "intermediate_size": spec.intermediate_size, "ratios": {}}
        for r in ratios:
            cand = copy.deepcopy(model).eval()
            blk = _get_submodule(cand, spec.name)
            info = prune_ffn_block_inplace(blk, spec, r, align_to=align_to)
            mse, max_abs = _eval_mse(cand, baselines, eval_samples, forward_fn)
            entry["ratios"][f"{r:.2f}"] = {
                "mse": mse,
                "max_abs_diff": max_abs,
                "kept_channels": info["after"],
            }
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
        scores.append((rec["block"], max(mse, 1e-12)))

    inv = [1.0 / math.sqrt(s) for _, s in scores]
    mean_inv = sum(inv) / len(inv)
    raw = [max(min_ratio, min(max_ratio, target_ratio * (w / mean_inv))) for w in inv]

    # Rescale non-clamped ratios once to match target_ratio closely.
    current_mean = sum(raw) / len(raw)
    if current_mean > 0.0:
        scale = target_ratio / current_mean
        raw = [round(max(min_ratio, min(max_ratio, r * scale)), 4) for r in raw]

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
) -> dict[str, Any]:
    """Run teacher-output MSE recovery fine-tuning at ``base_lr / lr_divisor`` (1/10–1/100)."""
    fp_model.eval()
    with torch.no_grad():
        targets = [(forward_fn(fp_model, s) if forward_fn else fp_model(s)).detach() for s in train_samples]

    mse_before, max_abs_before = _eval_mse(pruned_model, [t.float().cpu() for t in targets], train_samples, forward_fn)

    lr = float(base_lr) / float(lr_divisor)
    pruned_model.train()
    opt = torch.optim.AdamW(pruned_model.parameters(), lr=lr, weight_decay=0.0)
    n = len(train_samples)
    for _ in range(steps):
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for idx in range(n):
            pred = forward_fn(pruned_model, train_samples[idx]) if forward_fn else pruned_model(train_samples[idx])
            loss = F.mse_loss(pred, targets[idx]) / n
            loss.backward()
            total_loss = total_loss + loss.detach()
        opt.step()

    pruned_model.eval()
    mse_after, max_abs_after = _eval_mse(pruned_model, [t.float().cpu() for t in targets], train_samples, forward_fn)
    recovery_pct = round(100.0 * (mse_before - mse_after) / max(mse_before, 1e-12), 2)
    return {
        "lr": lr,
        "lr_divisor": lr_divisor,
        "steps": steps,
        "mse_before": mse_before,
        "mse_after": mse_after,
        "max_abs_before": max_abs_before,
        "max_abs_after": max_abs_after,
        "recovery_pct": recovery_pct,
    }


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


def _bench_cpu(model: nn.Module, sample: Any, runs: int = 100, warmup: int = 10) -> dict[str, float]:
    model.eval()
    times: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            model(sample)
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            model(sample)
            times.append((time.perf_counter_ns() - t0) / 1e6)
    times.sort()
    n = len(times)
    mean_ms = sum(times) / n
    return {
        "runs": n,
        "p50_ms": round(times[n // 2], 3),
        "p95_ms": round(times[min(n - 1, int(0.95 * n))], 3),
        "p99_ms": round(times[min(n - 1, int(0.99 * n))], 3),
        "max_ms": round(times[-1], 3),
        "hz_from_mean": round(1000.0 / max(mean_ms, 1e-9), 2),
    }


def plot_sensitivity_curves(sensitivity: list[dict[str, Any]], out_png: Path) -> None:
    """Save per-block FFN pruning sensitivity curve plot."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    blocks = [r["block"].replace("blocks.", "block ") for r in sensitivity]
    ratio_keys = sorted(sensitivity[0]["ratios"].keys()) if sensitivity else []
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for rk in ratio_keys:
        vals = [r["ratios"][rk]["mse"] for r in sensitivity]
        ax.plot(blocks, vals, marker="o", label=f"prune {int(float(rk) * 100)}%")
    ax.set_ylabel("Output MSE vs unpruned baseline")
    ax.set_title("Per-block FFN pruning sensitivity (#78 proxy)")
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


def run_checkpoint_inspect(checkpoint_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Discover FFN blocks in a merged SmolVLA checkpoint and report prunable parameter counts."""
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: PLC0415

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = SmolVLAPolicy.from_pretrained(str(checkpoint_dir), local_files_only=True).eval()
    specs = discover_ffn_blocks(policy)
    summary = {
        "mode": "checkpoint_inspect",
        "checkpoint": str(checkpoint_dir),
        "ffn_blocks": len(specs),
        "blocks": [vars(s) for s in specs],
    }
    (out_dir / "ffn_blocks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FFN sensitivity scan, structured pruning, and recovery (#78)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--proxy", action="store_true", help="Run full scan/prune/recovery/timing on SwiGLUProxyVLA")
    group.add_argument("--checkpoint", type=Path, help="Merged LeRobot SmolVLA checkpoint directory")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("outputs/78-prune"))
    args = parser.parse_args(argv)

    if args.proxy:
        summary = run_proxy_pruning(args.out, steps=args.steps, runs=args.runs)
    else:
        summary = run_checkpoint_inspect(args.checkpoint, args.out)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
