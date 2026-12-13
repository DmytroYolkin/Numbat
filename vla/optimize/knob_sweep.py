#!/usr/bin/env python3
"""Sweep VLA inference knobs (visual tokens, cameras, flow steps, chunk length, async) (#80, G-07)."""
from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numbat_bench.plugin import ModelPlugin
    from numbat_bench.runner import run_benchmark
except ModuleNotFoundError:  # allow running directly from vla/env/train without editable bench install
    _bench_dir = str(Path(__file__).resolve().parents[2] / "bench")
    if _bench_dir not in sys.path:
        sys.path.insert(0, _bench_dir)
    from numbat_bench.plugin import ModelPlugin
    from numbat_bench.runner import run_benchmark


def _import_sibling(module_name: str):
    if __package__:
        return importlib.import_module(f".{module_name}", package=__package__)
    return importlib.import_module(module_name)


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


def _normalize_tensor_list(val: torch.Tensor | list[torch.Tensor]) -> list[torch.Tensor]:
    if isinstance(val, torch.Tensor):
        return [val.detach().float().cpu()]
    return [t.detach().float().cpu() for t in val]


def measure_flow_step_drift(
    predict_for_steps: Callable[[int], torch.Tensor | list[torch.Tensor]],
    *,
    flow_steps_list: tuple[int, ...] = (10, 5, 3),
    reference_steps: int = 10,
) -> dict[str, Any]:
    """Compare action-chunk outputs at each ``flow_steps`` setting against ``reference_steps``."""
    with torch.no_grad():
        ref_outputs = _normalize_tensor_list(predict_for_steps(int(reference_steps)))
        by_steps: dict[str, dict[str, Any]] = {}
        for steps in flow_steps_list:
            steps_i = int(steps)
            cand_outputs = ref_outputs if steps_i == int(reference_steps) else _normalize_tensor_list(predict_for_steps(steps_i))
            max_abs = 0.0
            abs_sum = 0.0
            sq_sum = 0.0
            elems = 0
            cos_sims: list[float] = []
            for y_ref, y_cand in zip(ref_outputs, cand_outputs):
                diff = (y_ref - y_cand).abs()
                max_abs = max(max_abs, float(diff.max().item()))
                abs_sum += float(diff.sum().item())
                sq_sum += float((diff * diff).sum().item())
                elems += diff.numel()
                r_f = y_ref.reshape(-1)
                c_f = y_cand.reshape(-1)
                denom = float(r_f.norm().item() * c_f.norm().item())
                cos_sims.append(float(torch.dot(r_f, c_f).item() / denom) if denom > 0.0 else 1.0)
            by_steps[str(steps_i)] = {
                "flow_steps": steps_i,
                "samples": len(ref_outputs),
                "max_abs_diff": max_abs,
                "mean_abs_diff": abs_sum / max(1, elems),
                "mse": sq_sum / max(1, elems),
                "cosine_similarity_mean": sum(cos_sims) / max(1, len(cos_sims)),
            }
    return {
        "reference_steps": int(reference_steps),
        "by_flow_steps": by_steps,
    }


def _peak_rss_mib() -> float | None:
    try:
        import resource
    except ImportError:
        resource = None
    if resource is not None and hasattr(resource, "getrusage"):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(peak / (2**20 if sys.platform == "darwin" else 2**10), 2)
    try:
        import psutil
    except ImportError:
        return None
    peak_bytes = getattr(psutil.Process().memory_info(), "peak_wset", None)
    return None if peak_bytes is None else round(peak_bytes / 2**20, 2)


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


def _apply_camera_count_to_batch(
    batch: dict[str, Any],
    num_cameras: int | None,
    *,
    drop_extra: bool = True,
) -> dict[str, Any]:
    if num_cameras is None:
        return dict(batch)
    cam_keys = sorted(k for k in batch if k.startswith("observation.images."))
    if len(cam_keys) <= num_cameras:
        return dict(batch)
    out = dict(batch)
    for k in cam_keys[num_cameras:]:
        if drop_extra:
            out.pop(k, None)
        elif isinstance(out[k], torch.Tensor):
            out[k] = torch.zeros_like(out[k])
    return out


class CheckpointKnobBenchPlugin(ModelPlugin):
    """``numbat_bench`` plug-in for real LeRobot checkpoints (SmolVLA / ACT / X-VLA, FP16 / INT8 / INT4 / pruned)."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.checkpoint_dir = Path(str(options["checkpoint_dir"]))
        self.quantized_state = Path(str(options["quantized_state"])) if options.get("quantized_state") else None
        self.data_root = Path(str(options["data_root"])) if options.get("data_root") else None
        self.repo_id = str(options.get("repo_id", "numbat/local-demonstrations"))
        self.device = str(options.get("device", "cpu"))
        self.flow_steps = int(options.get("flow_steps", 10))
        self.chunk_len = int(options.get("chunk_len", 50))
        self.num_cameras = int(options["num_cameras"]) if options.get("num_cameras") is not None else None
        self.precision_label = str(options.get("precision", "fp16"))
        self.seed = int(options.get("seed", 0))
        self.name = str(options.get("model_name", self.checkpoint_dir.name))

        self.policy: nn.Module | None = None
        self.config: Any = None
        self.policy_type: str = "unknown"
        self.batches: list[dict[str, Any]] = []
        self.noise: torch.Tensor | None = None
        self._drop_extra_cams: bool = True

    def load(self) -> None:
        int8_mod = _import_sibling("int8_ptq")
        prune_mod = _import_sibling("ffn_prune")

        policy, config, policy_type, _manifest = prune_mod.load_pruned_checkpoint(
            self.checkpoint_dir, device=self.device
        )
        if self.quantized_state is not None and self.quantized_state.is_file():
            payload = torch.load(self.quantized_state, map_location="cpu", weights_only=False)
            bits = int(payload.get("bits", 8))
            group_size = int(payload.get("group_size") or 128)
            if bits == 4:
                policy, _ = int8_mod.quantize_model_int4(policy, group_size=group_size)
                self.precision_label = f"int4_w4a16_g{group_size}"
            else:
                policy, _ = int8_mod.quantize_model_int8(policy)
                self.precision_label = "int8"
            policy.load_state_dict(payload["state_dict"], strict=True)
            policy = policy.to(self.device).eval()

        if hasattr(config, "num_steps"):
            config.num_steps = self.flow_steps
        if hasattr(policy, "config") and hasattr(policy.config, "num_steps"):
            policy.config.num_steps = self.flow_steps
        inner = getattr(policy, "model", None)
        if inner is not None and hasattr(inner, "config") and hasattr(inner.config, "num_steps"):
            inner.config.num_steps = self.flow_steps
        if hasattr(policy, "config") and hasattr(policy.config, "n_action_steps"):
            base_chunk = int(getattr(policy.config, "chunk_size", self.chunk_len))
            policy.config.n_action_steps = min(self.chunk_len, base_chunk)

        self.policy = policy
        self.config = config
        self.policy_type = policy_type

        if self.data_root is not None:
            self.batches, self.noise = int8_mod.load_lerobot_calibration_batches(
                self.checkpoint_dir,
                self.data_root,
                repo_id=self.repo_id,
                num_samples=8,
                device=self.device,
                seed=self.seed,
            )
        else:
            preprocess = None
            try:
                from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415

                preprocess, _ = make_pre_post_processors(
                    config,
                    pretrained_path=str(self.checkpoint_dir),
                    preprocessor_overrides={"device_processor": {"device": self.device}},
                    postprocessor_overrides={"device_processor": {"device": "cpu"}},
                )
            except Exception:
                preprocess = None
            self.batches, self.noise = int8_mod.build_synthetic_policy_batches(
                config, num_samples=4, device=self.device, seed=self.seed, preprocess=preprocess
            )

        # Probe whether dropping extra cameras works natively; otherwise zero inactive camera tensor.
        if self.num_cameras is not None and self.batches:
            probe = _apply_camera_count_to_batch(self.batches[0], self.num_cameras, drop_extra=True)
            try:
                with torch.inference_mode():
                    int8_mod.predict_action_chunk_deterministic(self.policy, probe, noise=self.noise)
                self._drop_extra_cams = True
            except Exception:
                self._drop_extra_cams = False

    def sample_input(self, index: int) -> dict[str, Any]:
        base = self.batches[index % len(self.batches)]
        return _apply_camera_count_to_batch(base, self.num_cameras, drop_extra=self._drop_extra_cams)

    def preprocess(self, raw: dict[str, Any]) -> dict[str, Any]:
        return raw

    def infer(self, x: dict[str, Any]) -> torch.Tensor:
        if self.policy is None:
            raise RuntimeError("CheckpointKnobBenchPlugin.load() must be called before infer()")
        int8_mod = _import_sibling("int8_ptq")
        with torch.inference_mode():
            out = int8_mod.predict_action_chunk_deterministic(self.policy, x, noise=self.noise)
        if out.ndim == 3 and out.shape[1] > self.chunk_len:
            out = out[:, : self.chunk_len, :]
        return out

    def postprocess(self, y: torch.Tensor) -> dict[str, Any]:
        return {"shape": list(y.shape), "finite": bool(torch.isfinite(y).all().item())}

    def synchronize(self) -> None:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def setup(self) -> dict[str, Any]:
        return {
            "checkpoint": str(self.checkpoint_dir),
            "policy_type": self.policy_type,
            "precision": self.precision_label,
            "flow_steps": self.flow_steps,
            "chunk_len": self.chunk_len,
            "num_cameras": self.num_cameras,
            "device": self.device,
            "runtime": f"pytorch-{self.device}",
        }


def _plot_sweep(
    rows: list[dict[str, Any]],
    out_png: Path,
    *,
    xlabel: str = "Chunk latency (ms, CPU proxy)",
    title: str = "VLA inference knob sweep (#80)",
) -> None:
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        return

    names = [r["name"] for r in rows][::-1]
    p50s = [r["p50_ms"] for r in rows][::-1]
    p95s = [r["p95_ms"] for r in rows][::-1]

    height = max(5.0, min(14.0, 0.38 * max(len(names), 1)))
    fig, ax = plt.subplots(figsize=(8.5, height), dpi=150)
    y = range(len(names))
    ax.barh([i - 0.18 for i in y], p50s, height=0.34, label="chunk p50 (ms)")
    ax.barh([i + 0.18 for i in y], p95s, height=0.34, label="chunk p95 (ms)")
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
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


def run_checkpoint_knob_sweep(
    checkpoint_dir: Path,
    out_dir: Path = Path("reports/assets/80-checkpoint"),
    *,
    data_root: Path | None = None,
    repo_id: str = "numbat/local-demonstrations",
    flow_steps_list: tuple[int, ...] = (10, 5, 3),
    chunk_lens: tuple[int, ...] = (50, 25),
    async_thresholds: tuple[float, ...] = (0.0, 0.5, 0.7),
    camera_counts: tuple[int, ...] | None = None,
    control_hz_list: tuple[float, ...] = (10.0, 20.0),
    runs: int = 20,
    warmup: int = 5,
    device: str = "cpu",
    eval_samples: int = 8,
) -> dict[str, Any]:
    """Benchmark a real LeRobot checkpoint via ``numbat_bench`` across flow steps, chunks, cameras, and async prefetch."""
    int8_mod = _import_sibling("int8_ptq")
    prune_mod = _import_sibling("ffn_prune")
    checkpoint_dir = Path(checkpoint_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy, config, policy_type, _manifest = prune_mod.load_pruned_checkpoint(checkpoint_dir, device=device)
    active_cam_keys = [k for k in (getattr(config, "input_features", None) or {}) if k.startswith("observation.images.")]
    max_cams = max(1, len(active_cam_keys))
    if camera_counts is None:
        cam_sweep = (1, 2) if max_cams >= 2 else (1,)
    else:
        cam_sweep = tuple(sorted({max(1, min(max_cams, int(c))) for c in camera_counts}))

    # 1. Measure flow-step numerical drift against flow_steps=10 reference
    if data_root is not None:
        drift_batches, noise = int8_mod.load_lerobot_calibration_batches(
            checkpoint_dir,
            Path(data_root),
            repo_id=repo_id,
            num_samples=eval_samples,
            device=device,
            seed=0,
        )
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
        drift_batches, noise = int8_mod.build_synthetic_policy_batches(
            config, num_samples=eval_samples, device=device, seed=0, preprocess=preprocess
        )
        batch_source = "synthetic"

    ref_steps = 10 if 10 in flow_steps_list else max(flow_steps_list)

    def _predict_steps(steps: int) -> list[torch.Tensor]:
        if hasattr(policy, "config") and hasattr(policy.config, "num_steps"):
            policy.config.num_steps = steps
        inner = getattr(policy, "model", None)
        if inner is not None and hasattr(inner, "config") and hasattr(inner.config, "num_steps"):
            inner.config.num_steps = steps
        return [
            int8_mod.predict_action_chunk_deterministic(policy, b, noise=noise)
            for b in drift_batches
        ]

    flow_drift = measure_flow_step_drift(
        _predict_steps,
        flow_steps_list=flow_steps_list,
        reference_steps=ref_steps,
    )
    del policy
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Benchmark each unique (num_cameras, flow_steps, chunk_len) via numbat_bench
    cached_bench: dict[tuple[int, int, int], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for n_cams in cam_sweep:
        for f_steps in flow_steps_list:
            for c_len in chunk_lens:
                key = (n_cams, int(f_steps), int(c_len))
                if key not in cached_bench:
                    plugin = CheckpointKnobBenchPlugin(
                        checkpoint_dir=str(checkpoint_dir),
                        model_name=f"{policy_type}_c{n_cams}_f{f_steps}_k{c_len}",
                        flow_steps=int(f_steps),
                        chunk_len=int(c_len),
                        num_cameras=n_cams,
                        device=device,
                        data_root=str(data_root) if data_root is not None else None,
                        repo_id=repo_id,
                    )
                    res = run_benchmark(plugin, runs=runs, warmup=warmup, allow_short=(runs < 100))
                    tot = res.summary["total"]
                    cached_bench[key] = {
                        "p50_ms": round(tot["p50_ms"], 3),
                        "p95_ms": round(tot["p95_ms"], 3),
                        "p99_ms": round(tot["p99_ms"], 3),
                        "max_ms": round(tot["max_ms"], 3),
                        "mean_ms": round(tot["mean_ms"], 3),
                        "achieved_hz": round(res.achieved_hz, 2),
                        "peak_rss_mib": _peak_rss_mib(),
                    }
                    if device.startswith("cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                bench = cached_bench[key]
                drift_info = flow_drift["by_flow_steps"].get(str(int(f_steps)), {})
                for async_thr in async_thresholds:
                    name = f"cam{n_cams}_flow{f_steps}_chunk{c_len}_async{async_thr:g}"
                    hz_metrics = {
                        f"ctrl_{int(hz)}hz": async_effective_metrics(bench["p95_ms"], int(c_len), async_thr, hz)
                        for hz in control_hz_list
                    }
                    primary_async = hz_metrics.get("ctrl_20hz") or next(iter(hz_metrics.values()))
                    rows.append({
                        "name": name,
                        "num_cameras": n_cams,
                        "flow_steps": int(f_steps),
                        "chunk_len": int(c_len),
                        "async_threshold": float(async_thr),
                        **bench,
                        **primary_async,
                        "async_by_control_hz": hz_metrics,
                        "drift_vs_ref_flow": drift_info,
                    })

    # Plot unique synchronous latency configurations for readable bar chart
    sync_rows = [r for r in rows if r["async_threshold"] == 0.0] or rows
    _plot_sweep(
        sync_rows,
        out_dir / "knob_sweep_latency.png",
        xlabel=f"Chunk latency (ms, {device})",
        title=f"VLA checkpoint knob sweep ({policy_type}, #80)",
    )

    # Shortlist for #83: baseline + fastest low-drift async candidates (cosine >= 0.98)
    async_rows = [r for r in rows if r["async_threshold"] > 0.0]
    low_drift = [
        r
        for r in async_rows
        if r["drift_vs_ref_flow"].get("cosine_similarity_mean", 1.0) >= 0.98
    ]
    ranked = sorted(
        low_drift or async_rows or rows,
        key=lambda r: (r["stall_p95_ms"], r["p95_ms"], -r["drift_vs_ref_flow"].get("cosine_similarity_mean", 1.0)),
    )
    shortlist = [r["name"] for r in ranked[:3]]

    summary = {
        "mode": "checkpoint",
        "checkpoint": str(checkpoint_dir),
        "policy_type": policy_type,
        "device": device,
        "batch_source": batch_source,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "runs": runs,
        "warmup": warmup,
        "flow_step_drift": flow_drift,
        "results": rows,
        "shortlist_for_83": shortlist,
    }
    (out_dir / "knob_sweep_checkpoint_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VLA inference knob sweep (#80)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Merged LeRobot checkpoint directory")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional LeRobot dataset root")
    parser.add_argument("--repo-id", default="numbat/local-demonstrations", help="LeRobot dataset repo_id")
    parser.add_argument("--device", default="cpu", help="Target device for checkpoint sweep")
    parser.add_argument("--flow-steps", type=int, nargs="+", default=[10, 5, 3])
    parser.add_argument("--chunk-lens", type=int, nargs="+", default=[50, 25])
    parser.add_argument("--async-thresholds", type=float, nargs="+", default=[0.0, 0.5, 0.7])
    parser.add_argument("--cameras", type=int, nargs="+", default=None)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("reports/assets/80"))
    args = parser.parse_args(argv)

    if args.checkpoint is not None:
        summary = run_checkpoint_knob_sweep(
            args.checkpoint,
            out_dir=args.out,
            data_root=args.data_root,
            repo_id=args.repo_id,
            flow_steps_list=tuple(args.flow_steps),
            chunk_lens=tuple(args.chunk_lens),
            async_thresholds=tuple(args.async_thresholds),
            camera_counts=tuple(args.cameras) if args.cameras is not None else None,
            runs=args.runs,
            warmup=args.warmup,
            device=args.device,
        )
    else:
        summary = run_sweep(out_dir=args.out, runs=args.runs, warmup=args.warmup)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
