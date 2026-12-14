"""Validate and benchmark 3-stage TensorRT SmolVLA inference on Jetson Orin Nano."""

from __future__ import annotations

import argparse
import json
try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def euler_schedule(num_steps: int) -> List[Tuple[float, float]]:
    """Return ``(timestep, dt)`` pairs matching LeRobot VLAFlowMatching."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    dt = -1.0 / float(num_steps)
    return [(1.0 + i * dt, dt) for i in range(num_steps)]


def summarize_latencies_ms(latencies_ms: List[float]) -> Dict[str, float]:
    """Compute latency percentiles and throughput from millisecond samples."""
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty")
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "count": int(arr.size),
        "min_ms": float(np.min(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
        "mean_ms": mean_ms,
        "hz": float(1000.0 / mean_ms) if mean_ms > 0.0 else 0.0,
    }


def _diff_metrics(actual: np.ndarray, expected: np.ndarray) -> Dict[str, Any]:
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    return {
        "finite": bool(np.isfinite(actual).all()),
        "max_abs_diff": float(np.max(diff)),
        "mean_abs_diff": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
    }


def _peak_rss_mb() -> float:
    # Linux ru_maxrss is in KiB.
    if resource is None or not hasattr(resource, "getrusage"):
        return 0.0
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


class TrtEngineRunner:
    """Thin TensorRT 8.5 execution wrapper backed by CUDA torch.Tensors."""

    def __init__(self, engine_path: Path, runtime: Any, torch_mod: Any, trt_mod: Any) -> None:
        self.path = engine_path
        engine_bytes = engine_path.read_bytes()
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Failed to create execution context: {engine_path}")

        self.inputs: Dict[str, Any] = {}
        self.outputs: Dict[str, Any] = {}
        self.binding_ptrs: List[int] = [0] * self.engine.num_bindings

        for idx in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(idx)
            shape = tuple(self.engine.get_binding_shape(idx))
            np_dtype = trt_mod.nptype(self.engine.get_binding_dtype(idx))
            host_empty = np.empty(shape, dtype=np_dtype)
            tensor = torch_mod.from_numpy(host_empty).cuda()
            self.binding_ptrs[idx] = int(tensor.data_ptr())
            if self.engine.binding_is_input(idx):
                self.inputs[name] = tensor
            else:
                self.outputs[name] = tensor

    def set_input(self, name: str, array: np.ndarray) -> None:
        tensor = self.inputs[name]
        src = np.ascontiguousarray(array, dtype=tensor.cpu().numpy().dtype)
        import torch  # local import to keep module importable without torch

        tensor.copy_(torch.from_numpy(src).to(device=tensor.device))

    def run(self, stream_handle: int) -> None:
        ok = self.context.execute_async_v2(
            bindings=self.binding_ptrs,
            stream_handle=stream_handle,
        )
        if not ok:
            raise RuntimeError(f"execute_async_v2 failed for {self.path.name}")


def _run_pipeline_once(
    vision: TrtEngineRunner,
    prefix: TrtEngineRunner,
    denoise: TrtEngineRunner,
    cam_inputs: List[Any],
    noise_cuda: Any,
    x_t_buf: Any,
    t_bufs: List[Any],
    schedule: List[Tuple[float, float]],
    num_layers: int,
    action_dim: int,
    action_scale: Any,
    action_bias: Any,
    stream_handle: int,
    record_stages: bool = False,
) -> Tuple[Any, Optional[Dict[str, float]]]:
    t0 = time.perf_counter()
    for cam_idx, cam_tensor in enumerate(cam_inputs):
        vision.inputs["image"].copy_(cam_tensor)
        vision.run(stream_handle)
        prefix.inputs[f"img_emb_{cam_idx}"].copy_(vision.outputs["img_emb"])
    if record_stages:
        import torch

        torch.cuda.synchronize()
        t_vis = time.perf_counter()

    prefix.run(stream_handle)
    denoise.inputs["prefix_pad_masks"].copy_(prefix.outputs["prefix_pad_masks"])
    for layer_idx in range(num_layers):
        denoise.inputs[f"past_k_{layer_idx}"].copy_(prefix.outputs[f"past_k_{layer_idx}"])
        denoise.inputs[f"past_v_{layer_idx}"].copy_(prefix.outputs[f"past_v_{layer_idx}"])
    if record_stages:
        import torch

        torch.cuda.synchronize()
        t_pref = time.perf_counter()

    x_t_buf.copy_(noise_cuda)
    for step_idx, (_t_val, dt) in enumerate(schedule):
        denoise.inputs["x_t"].copy_(x_t_buf)
        denoise.inputs["timestep"].copy_(t_bufs[step_idx])
        denoise.run(stream_handle)
        x_t_buf.add_(denoise.outputs["v_t"], alpha=dt)

    actions = x_t_buf[:, :, :action_dim] * action_scale + action_bias
    if record_stages:
        import torch

        torch.cuda.synchronize()
        t_den = time.perf_counter()
        return actions, {
            "vision_ms": (t_vis - t0) * 1000.0,
            "prefix_ms": (t_pref - t_vis) * 1000.0,
            "denoise_total_ms": (t_den - t_pref) * 1000.0,
        }
    return actions, None


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate and benchmark 3-stage TensorRT SmolVLA.")
    ap.add_argument("--engines-dir", type=Path, required=True)
    ap.add_argument("--ref-npz", type=Path, required=True)
    ap.add_argument("--meta-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--vision-engine", type=str, default="vision_encoder_fp16.engine")
    ap.add_argument("--prefix-engine", type=str, default="vlm_prefix_fp16.engine")
    ap.add_argument("--denoise-engine", type=str, default="denoise_step_fp16.engine")
    args = ap.parse_args()

    import tensorrt as trt
    import torch

    meta = json.loads(args.meta_json.read_text())
    ref = np.load(args.ref_npz)

    num_cams = int(meta["num_cams"])
    num_layers = int(meta["num_layers"])
    num_steps = int(meta["num_steps"])
    action_dim = int(meta["action_dim"])
    schedule = euler_schedule(num_steps)

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    vision_path = args.engines_dir / args.vision_engine
    prefix_path = args.engines_dir / args.prefix_engine
    denoise_path = args.engines_dir / args.denoise_engine

    t_load0 = time.perf_counter()
    vision = TrtEngineRunner(vision_path, runtime, torch, trt)
    prefix = TrtEngineRunner(prefix_path, runtime, torch, trt)
    denoise = TrtEngineRunner(denoise_path, runtime, torch, trt)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0

    stream_handle = int(torch.cuda.current_stream().cuda_stream)

    # Static inputs on CUDA.
    cam_inputs = [
        torch.from_numpy(np.ascontiguousarray(ref[f"image_{c}"], dtype=np.float32)).cuda()
        for c in range(num_cams)
    ]
    for c in range(num_cams):
        prefix.set_input(f"img_mask_{c}", ref[f"img_mask_{c}"])
    prefix.set_input("lang_tokens", ref["lang_tokens"])
    prefix.set_input("lang_masks", ref["lang_masks"])
    prefix.set_input("state", ref["state"])

    noise_cuda = torch.from_numpy(np.ascontiguousarray(ref["noise"], dtype=np.float32)).cuda()
    x_t_buf = torch.empty_like(noise_cuda)
    t_bufs = [
        torch.tensor([t_val], dtype=torch.float32, device="cuda")
        for t_val, _dt in schedule
    ]
    action_scale = torch.tensor(meta["action_scale"], dtype=torch.float32, device="cuda").view(1, 1, action_dim)
    action_bias = torch.tensor(meta["action_bias"], dtype=torch.float32, device="cuda").view(1, 1, action_dim)

    # 1. Stage-by-stage accuracy check vs CPU FP32 reference.
    vision_diffs: Dict[str, Any] = {}
    for c in range(num_cams):
        vision.inputs["image"].copy_(cam_inputs[c])
        vision.run(stream_handle)
        torch.cuda.synchronize()
        out_np = vision.outputs["img_emb"].detach().cpu().numpy()
        vision_diffs[f"cam_{c}"] = _diff_metrics(out_np, ref[f"img_emb_{c}_ref"])
        prefix.inputs[f"img_emb_{c}"].copy_(vision.outputs["img_emb"])

    prefix.run(stream_handle)
    torch.cuda.synchronize()
    mask_actual = prefix.outputs["prefix_pad_masks"].detach().cpu().numpy()
    mask_ref = ref["prefix_pad_masks_ref"]
    kv_max_diffs = []
    kv_mean_diffs = []
    kv_finite = True
    for l_idx in range(num_layers):
        k_np = prefix.outputs[f"past_k_{l_idx}"].detach().cpu().numpy()
        v_np = prefix.outputs[f"past_v_{l_idx}"].detach().cpu().numpy()
        km = _diff_metrics(k_np, ref[f"past_k_{l_idx}_ref"])
        vm = _diff_metrics(v_np, ref[f"past_v_{l_idx}_ref"])
        kv_max_diffs.extend([km["max_abs_diff"], vm["max_abs_diff"]])
        kv_mean_diffs.extend([km["mean_abs_diff"], vm["mean_abs_diff"]])
        kv_finite = kv_finite and km["finite"] and vm["finite"]
        denoise.inputs[f"past_k_{l_idx}"].copy_(prefix.outputs[f"past_k_{l_idx}"])
        denoise.inputs[f"past_v_{l_idx}"].copy_(prefix.outputs[f"past_v_{l_idx}"])
    denoise.inputs["prefix_pad_masks"].copy_(prefix.outputs["prefix_pad_masks"])

    prefix_diffs = {
        "prefix_pad_masks_exact": bool(np.array_equal(mask_actual, mask_ref)),
        "kv_finite": kv_finite,
        "kv_max_abs_diff": float(max(kv_max_diffs)),
        "kv_mean_abs_diff": float(np.mean(kv_mean_diffs)),
    }

    # Step 0 denoise check.
    denoise.inputs["x_t"].copy_(noise_cuda)
    denoise.inputs["timestep"].copy_(t_bufs[0])
    denoise.run(stream_handle)
    torch.cuda.synchronize()
    v_t0_np = denoise.outputs["v_t"].detach().cpu().numpy()
    step0_diff = _diff_metrics(v_t0_np, ref["v_t_step0_ref"])

    # Full 10-step Euler check.
    actions_trt, _ = _run_pipeline_once(
        vision, prefix, denoise, cam_inputs, noise_cuda, x_t_buf, t_bufs,
        schedule, num_layers, action_dim, action_scale, action_bias, stream_handle,
        record_stages=False,
    )
    torch.cuda.synchronize()
    x_t_final_diff = _diff_metrics(x_t_buf.detach().cpu().numpy(), ref["x_t_final_ref"])
    actions_diff = _diff_metrics(actions_trt.detach().cpu().numpy(), ref["actions_ref"])

    accuracy = {
        "vision": vision_diffs,
        "prefix": prefix_diffs,
        "denoise_step0": step0_diff,
        "x_t_final": x_t_final_diff,
        "actions": actions_diff,
    }
    print("ACCURACY:", json.dumps(accuracy, indent=2))

    # 2. Warmup + timed runs.
    torch.cuda.reset_peak_memory_stats()
    for _ in range(args.warmup):
        _run_pipeline_once(
            vision, prefix, denoise, cam_inputs, noise_cuda, x_t_buf, t_bufs,
            schedule, num_layers, action_dim, action_scale, action_bias, stream_handle,
            record_stages=False,
        )
    torch.cuda.synchronize()

    total_latencies_ms: List[float] = []
    vision_ms_list: List[float] = []
    prefix_ms_list: List[float] = []
    denoise_ms_list: List[float] = []

    for run_idx in range(args.runs):
        # Record per-stage breakdown on every 10th run to avoid extra sync overhead on all runs.
        record_stages = (run_idx % 10 == 0)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        _actions, stages = _run_pipeline_once(
            vision, prefix, denoise, cam_inputs, noise_cuda, x_t_buf, t_bufs,
            schedule, num_layers, action_dim, action_scale, action_bias, stream_handle,
            record_stages=record_stages,
        )
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        total_latencies_ms.append((t_end - t_start) * 1000.0)
        if stages is not None:
            vision_ms_list.append(stages["vision_ms"])
            prefix_ms_list.append(stages["prefix_ms"])
            denoise_ms_list.append(stages["denoise_total_ms"])

    summary = {
        "model_repo": meta.get("repo") or meta.get("model_repo"),
        "model_revision": meta.get("revision") or meta.get("model_revision"),
        "trt_version": trt.__version__,
        "torch_version": torch.__version__,
        "engines": {
            "vision": {"file": vision_path.name, "size_mb": round(vision_path.stat().st_size / (1024 ** 2), 2)},
            "prefix": {"file": prefix_path.name, "size_mb": round(prefix_path.stat().st_size / (1024 ** 2), 2)},
            "denoise": {"file": denoise_path.name, "size_mb": round(denoise_path.stat().st_size / (1024 ** 2), 2)},
        },
        "engine_load_s": round(load_s, 4),
        "warmup": args.warmup,
        "runs": args.runs,
        "accuracy_vs_cpu_fp32": accuracy,
        "total_latency": summarize_latencies_ms(total_latencies_ms),
        "stage_latency_sample": {
            "vision_3cams_mean_ms": float(np.mean(vision_ms_list)),
            "prefix_mean_ms": float(np.mean(prefix_ms_list)),
            "denoise_10steps_mean_ms": float(np.mean(denoise_ms_list)),
        },
        "peak_rss_mb": round(_peak_rss_mb(), 2),
        "peak_cuda_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "peak_cuda_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2),
        "raw_latencies_ms": [round(x, 3) for x in total_latencies_ms],
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "raw_latencies_ms"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
