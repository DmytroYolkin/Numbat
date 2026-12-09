#!/usr/bin/env python3
"""Sweep VLA inference knobs (visual tokens, cameras, flow steps, chunk length, async) (#80, G-07)."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from numbat_bench.plugin import ModelPlugin
from numbat_bench.runner import run_benchmark


@dataclass(frozen=True)
class KnobConfig:
    """Single VLA inference knob configuration."""

    name: str
    tokens_per_cam: int = 64
    num_cameras: int = 2
    flow_steps: int = 10
    chunk_len: int = 50
    async_threshold: float = 0.0
    control_hz: float = 20.0

    def model_key(self) -> tuple[int, int, int, int]:
        return (self.tokens_per_cam, self.num_cameras, self.flow_steps, self.chunk_len)


DEFAULT_SWEEP: tuple[KnobConfig, ...] = (
    KnobConfig("baseline_sync", tokens_per_cam=64, num_cameras=2, flow_steps=10, chunk_len=50, async_threshold=0.0),
    KnobConfig("tokens_32", tokens_per_cam=32, num_cameras=2, flow_steps=10, chunk_len=50, async_threshold=0.0),
    KnobConfig("tokens_16", tokens_per_cam=16, num_cameras=2, flow_steps=10, chunk_len=50, async_threshold=0.0),
    KnobConfig("cams_1", tokens_per_cam=64, num_cameras=1, flow_steps=10, chunk_len=50, async_threshold=0.0),
    KnobConfig("flow_5", tokens_per_cam=64, num_cameras=2, flow_steps=5, chunk_len=50, async_threshold=0.0),
    KnobConfig("flow_3", tokens_per_cam=64, num_cameras=2, flow_steps=3, chunk_len=50, async_threshold=0.0),
    KnobConfig("chunk_25", tokens_per_cam=64, num_cameras=2, flow_steps=10, chunk_len=25, async_threshold=0.0),
    KnobConfig("chunk_10", tokens_per_cam=64, num_cameras=2, flow_steps=10, chunk_len=10, async_threshold=0.0),
    KnobConfig("async_0.5", tokens_per_cam=64, num_cameras=2, flow_steps=10, chunk_len=50, async_threshold=0.5),
    KnobConfig("async_0.7", tokens_per_cam=64, num_cameras=2, flow_steps=10, chunk_len=50, async_threshold=0.7),
    KnobConfig("shortlist_a", tokens_per_cam=64, num_cameras=2, flow_steps=5, chunk_len=50, async_threshold=0.5),
    KnobConfig("shortlist_b", tokens_per_cam=32, num_cameras=2, flow_steps=5, chunk_len=25, async_threshold=0.5),
)


class _AttnFfnBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1]), dim=-1)
        x = x + self.proj(torch.matmul(attn, v))
        h2 = self.norm2(x)
        return x + self.fc2(F.gelu(self.fc1(h2)))


class FlowMatchingVLAProxy(nn.Module):
    """Proxy SmolVLA model with configurable visual tokens, cameras, flow steps, and chunk length."""

    def __init__(self, hidden: int = 128, ffn_dim: int = 256) -> None:
        super().__init__()
        self.hidden = hidden
        self.state_proj = nn.Linear(7, hidden)
        self.action_in_proj = nn.Linear(7, hidden)
        self.prefix_blocks = nn.ModuleList([_AttnFfnBlock(hidden, ffn_dim) for _ in range(2)])
        self.expert_blocks = nn.ModuleList([_AttnFfnBlock(hidden, ffn_dim) for _ in range(2)])
        self.action_out_proj = nn.Linear(hidden, 7)

    def forward(
        self,
        vis_tokens: torch.Tensor,
        state: torch.Tensor,
        noise: torch.Tensor,
        flow_steps: int,
    ) -> torch.Tensor:
        prefix = torch.cat([vis_tokens, self.state_proj(state).unsqueeze(1)], dim=1)
        for blk in self.prefix_blocks:
            prefix = blk(prefix)
        ctx = prefix.mean(dim=1, keepdim=True)

        x_t = noise
        dt = 1.0 / max(1, flow_steps)
        for _ in range(flow_steps):
            h = self.action_in_proj(x_t) + ctx
            for blk in self.expert_blocks:
                h = blk(h)
            v_t = self.action_out_proj(h)
            x_t = x_t + dt * v_t
        return x_t


def async_effective_metrics(
    chunk_p95_ms: float,
    chunk_len: int,
    async_threshold: float,
    control_hz: float = 20.0,
) -> dict[str, float]:
    """Model chunk-boundary stall and effective control rate for sync vs async prefetch."""
    step_ms = 1000.0 / float(control_hz)
    chunk_exec_ms = chunk_len * step_ms
    if async_threshold <= 0.0:
        stall_ms = float(chunk_p95_ms)
        prefetch_at_step = chunk_len
    else:
        prefetch_at_step = int(math.floor(chunk_len * float(async_threshold)))
        remaining_steps = max(0, chunk_len - prefetch_at_step)
        overlap_budget_ms = remaining_steps * step_ms
        stall_ms = max(0.0, float(chunk_p95_ms) - overlap_budget_ms)
    cycle_ms = chunk_exec_ms + stall_ms
    effective_hz = (chunk_len / (cycle_ms / 1000.0)) if cycle_ms > 0.0 else 0.0
    return {
        "prefetch_at_step": prefetch_at_step,
        "chunk_exec_ms": round(chunk_exec_ms, 2),
        "stall_p95_ms": round(stall_ms, 2),
        "effective_hz": round(effective_hz, 2),
    }


def _peak_rss_mib() -> float | None:
    try:
        import resource
    except ImportError:
        try:
            import psutil
        except ImportError:
            return None
        peak_bytes = getattr(psutil.Process().memory_info(), "peak_wset", None)
        return None if peak_bytes is None else round(peak_bytes / 2**20, 2)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 2)


class KnobBenchPlugin(ModelPlugin):
    """``numbat_bench`` plug-in benchmarking one ``KnobConfig`` on ``FlowMatchingVLAProxy``."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.name = str(options.get("model_name", "vla-knob"))
        self.tokens_per_cam = int(options.get("tokens_per_cam", 64))
        self.num_cameras = int(options.get("num_cameras", 2))
        self.flow_steps = int(options.get("flow_steps", 10))
        self.chunk_len = int(options.get("chunk_len", 50))
        self.model: FlowMatchingVLAProxy | None = None

    def load(self) -> None:
        torch.manual_seed(0)
        self.model = FlowMatchingVLAProxy().eval()

    def sample_input(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(index)
        total_vis = self.num_cameras * self.tokens_per_cam
        vis = torch.randn((1, total_vis, 128), generator=g)
        state = torch.randn((1, 7), generator=g)
        noise = torch.randn((1, self.chunk_len, 7), generator=g)
        return (vis, state, noise)

    def preprocess(self, raw: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return raw

    def infer(self, x: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("KnobBenchPlugin.load() must be called before infer()")
        vis, state, noise = x
        with torch.no_grad():
            return self.model(vis, state, noise, self.flow_steps)

    def postprocess(self, y: torch.Tensor) -> dict[str, Any]:
        return {"shape": list(y.shape), "finite": bool(torch.isfinite(y).all().item())}

    def setup(self) -> dict[str, Any]:
        return {
            "tokens_per_cam": self.tokens_per_cam,
            "num_cameras": self.num_cameras,
            "flow_steps": self.flow_steps,
            "chunk_len": self.chunk_len,
            "runtime": "pytorch-cpu-proxy",
        }


def _plot_sweep(rows: list[dict[str, Any]], out_png: Path) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    names = [r["name"] for r in rows][::-1]
    p50s = [r["p50_ms"] for r in rows][::-1]
    p95s = [r["p95_ms"] for r in rows][::-1]

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    y = range(len(names))
    ax.barh([i - 0.18 for i in y], p50s, height=0.34, label="chunk p50 (ms)")
    ax.barh([i + 0.18 for i in y], p95s, height=0.34, label="chunk p95 (ms)")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Chunk latency (ms, CPU proxy)")
    ax.set_title("VLA inference knob sweep (#80)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _measure_proxy(cfg: KnobConfig, runs: int, warmup: int) -> dict[str, Any]:
    plugin = KnobBenchPlugin(
        model_name=cfg.name,
        tokens_per_cam=cfg.tokens_per_cam,
        num_cameras=cfg.num_cameras,
        flow_steps=cfg.flow_steps,
        chunk_len=cfg.chunk_len,
    )
    result = run_benchmark(plugin, runs=runs, warmup=warmup, allow_short=(runs < 100))
    total = result.summary["total"]
    return {
        "p50_ms": round(total["p50_ms"], 3),
        "p95_ms": round(total["p95_ms"], 3),
        "p99_ms": round(total["p99_ms"], 3),
        "max_ms": round(total["max_ms"], 3),
        "achieved_hz": round(result.achieved_hz, 2),
        "peak_rss_mib": _peak_rss_mib(),
    }


def run_sweep(
    configs: tuple[KnobConfig, ...] = DEFAULT_SWEEP,
    out_dir: Path = Path("reports/assets/80"),
    *,
    runs: int = 100,
    warmup: int = 10,
) -> dict[str, Any]:
    """Run ``numbat_bench`` across ``configs`` (reusing timings when only ``async_threshold`` changes)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_bench: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    spawn = get_context("spawn")

    for cfg in configs:
        key = cfg.model_key()
        if key not in cached_bench:
            # A process high-water mark cannot be reset between settings.
            with ProcessPoolExecutor(max_workers=1, mp_context=spawn) as worker:
                cached_bench[key] = worker.submit(_measure_proxy, cfg, runs, warmup).result()

        b = cached_bench[key]
        async_stats = async_effective_metrics(b["p95_ms"], cfg.chunk_len, cfg.async_threshold, cfg.control_hz)
        rows.append({**asdict(cfg), **b, **async_stats})

    _plot_sweep(rows, out_dir / "knob_sweep_latency.png")
    summary = {
        "mode": "proxy",
        "model": "FlowMatchingVLAProxy",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "runs": runs,
        "warmup": warmup,
        "results": rows,
        "shortlist_for_83": ["shortlist_a", "shortlist_b"],
    }
    (out_dir / "knob_sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VLA inference knob sweep (#80)")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("reports/assets/80"))
    args = parser.parse_args(argv)
    summary = run_sweep(out_dir=args.out, runs=args.runs, warmup=args.warmup)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
