#!/usr/bin/env python3
"""Export a trained LeRobot ACTPolicy checkpoint to static opset-17 ONNX for Jetson TensorRT 8.5 (DEC-020).

Emits into ``--out``:
  - act_policy.onnx       : static-shape opset-17 graph (state, image_0, ...) -> actions [1, chunk_size, action_dim]
  - ref_io.npz            : CPU FP32 reference inputs/outputs for Jetson TensorRT parity checks
  - export_meta.json      : normalization stats (state, action, image), camera keys, image size, class names, ORT diff
  - build_trt_engines.sh  : ready-to-run Jetson TensorRT 8.5 trtexec script (FP16 + FP32 fallback)
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_smolvla_onnx import (  # noqa: E402
    _default_objects_yaml,
    _replace_layernorms,
    extract_camera_metadata,
    probe_affine_transform,
)


class ActStaticWrapper(torch.nn.Module):
    """Static-shape ONNX wrapper around a LeRobot ACT model (or mock ACT-like module).

    Inputs: ``(state [B, state_dim], image_0 [B, 3, H, W], ...)``
    Output: ``actions [B, chunk_size, action_dim]``
    """

    def __init__(self, model: torch.nn.Module, num_cams: int) -> None:
        super().__init__()
        if num_cams <= 0:
            raise ValueError(f"num_cams must be positive, got {num_cams}")
        self.model = model
        self.num_cams = int(num_cams)

    def forward(self, state: torch.Tensor, *images: torch.Tensor) -> torch.Tensor:
        if len(images) != self.num_cams:
            raise ValueError(f"Expected {self.num_cams} camera tensors, got {len(images)}")
        batch = {
            "observation.state": state,
            "observation.images": list(images),
        }
        out = self.model(batch)
        if isinstance(out, (tuple, list)):
            return out[0]
        return out


def verify_onnx_with_ort(
    onnx_path: Path,
    feeds: dict[str, np.ndarray],
    ref_output: np.ndarray,
) -> dict[str, Any]:
    """Run exported ONNX graph with ONNX Runtime (CPU) and compare with PyTorch FP32 reference."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_feeds = {
        inp.name: np.ascontiguousarray(feeds[inp.name])
        for inp in session.get_inputs()
    }
    ort_out = session.run(None, ort_feeds)[0]
    diff = np.abs(ort_out.astype(np.float64) - ref_output.astype(np.float64))
    return {
        "ort_finite": bool(np.isfinite(ort_out).all()),
        "ort_vs_torch_max_abs_diff": float(np.max(diff)),
        "ort_vs_torch_mean_abs_diff": float(np.mean(diff)),
        "ort_vs_torch_rmse": float(np.sqrt(np.mean(diff**2))),
        "output_shape": [int(d) for d in ort_out.shape],
    }


def export_act_module_to_onnx(
    wrapper: torch.nn.Module,
    state: torch.Tensor,
    images: Sequence[torch.Tensor],
    out_path: Path,
    opset: int = 17,
    replace_layernorms: bool = True,
) -> dict[str, Any]:
    """Export an ``ActStaticWrapper`` to static opset-17 ONNX and verify CPU parity with ONNX Runtime.

    Note: replaces ``nn.LayerNorm`` modules in-place on ``wrapper`` (after capturing the PyTorch reference)
    for TensorRT 8.5 opset-17 compatibility.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = wrapper.float().cpu().eval()
    state_f = state.float().cpu().contiguous()
    images_f = tuple(img.float().cpu().contiguous() for img in images)
    args = (state_f, *images_f)
    input_names = ["state"] + [f"image_{i}" for i in range(len(images_f))]
    output_names = ["actions"]

    with torch.no_grad():
        ref_out = wrapper(*args).detach().cpu().numpy()

    if replace_layernorms:
        _replace_layernorms(wrapper)

    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            args,
            str(out_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamo=False,
        )
    export_s = time.perf_counter() - t0

    feeds = {name: tensor.numpy() for name, tensor in zip(input_names, args)}
    ort_metrics = verify_onnx_with_ort(out_path, feeds, ref_out)
    size_mb = round(out_path.stat().st_size / 2**20, 2)
    return {
        "file": out_path.name,
        "input_names": input_names,
        "output_names": output_names,
        "export_s": round(export_s, 2),
        "size_mb": size_mb,
        **ort_metrics,
    }


def probe_image_channel_affine(
    preprocess: Callable[[dict[str, Any]], dict[str, Any]],
    raw_batch: dict[str, Any],
    feature_key: str,
) -> tuple[list[float], list[float]]:
    """Probe per-channel ``y = x * scale + bias`` image normalization applied by ``preprocess``."""
    ref_tensor = raw_batch[feature_key]
    shape = tuple(ref_tensor.shape)

    def _run_const(val: float) -> np.ndarray:
        sample = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in raw_batch.items()
        }
        sample[feature_key] = torch.full(shape, val, dtype=torch.float32)
        with torch.no_grad():
            out = preprocess(sample)[feature_key]
        arr = out.detach().cpu().numpy().astype(np.float64, copy=False)
        if arr.ndim == 4:
            return arr[0, :, 0, 0]
        if arr.ndim == 3:
            return arr[:, 0, 0]
        raise ValueError(f"Unexpected preprocessed image shape {arr.shape} for {feature_key!r}")

    bias = _run_const(0.0)
    val1 = _run_const(1.0)
    scale = val1 - bias
    if bias.shape != (3,) or not (np.isfinite(bias).all() and np.isfinite(scale).all()):
        raise ValueError(f"Invalid channel affine stats for {feature_key!r}: scale={scale}, bias={bias}")
    return scale.tolist(), bias.tolist()


def load_class_names_from_objects_yaml(path: Path) -> list[str]:
    """Return ordered class names from ``config/objects.yaml`` (DEC-010)."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [str(entry["name"]) for entry in data.get("classes", []) if entry.get("name")]


def detect_class_names(
    checkpoint: Path,
    state_dim: int,
    explicit_class_names: Sequence[str] | None = None,
    objects_yaml: Path | str | None = None,
    base_robot_state_dim: int = 7,
) -> list[str]:
    """Determine class-conditioning order for ACT checkpoints with one-hot class state."""
    if explicit_class_names:
        return [str(name).strip() for name in explicit_class_names if str(name).strip()]

    class_file = Path(checkpoint) / "class_names.json"
    if class_file.is_file():
        payload = json.loads(class_file.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [str(x) for x in payload]
        if isinstance(payload, dict) and isinstance(payload.get("class_names"), list):
            return [str(x) for x in payload["class_names"]]

    extra_dim = state_dim - base_robot_state_dim
    if extra_dim > 0:
        if objects_yaml is not None:
            obj_path: Path | None = Path(objects_yaml)
            if not obj_path.is_file():
                raise FileNotFoundError(f"objects_yaml not found: {obj_path}")
        else:
            obj_path = _default_objects_yaml()
        if obj_path is not None and obj_path.is_file():
            yaml_classes = load_class_names_from_objects_yaml(obj_path)
            if len(yaml_classes) == extra_dim:
                return yaml_classes
    return []


def render_act_trt_build_script() -> str:
    """Render a ready-to-run Jetson TensorRT 8.5 engine build script for ACT (FP16 + FP32 fallback)."""
    return """#!/usr/bin/env bash
# Build Jetson Orin Nano TensorRT 8.5 engines from exported ACT static ONNX graph (DEC-020).
# Usage:
#   bash build_trt_engines.sh          # FP16 (default)
#   bash build_trt_engines.sh fp32     # FP32 fallback
#   bash build_trt_engines.sh all      # Build both FP16 and FP32 engines
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
PROFILE="${1:-fp16}"
WORKSPACE_MB="${WORKSPACE_MB:-1024}"

if [ ! -x "$TRTEXEC" ]; then
  echo "ERROR: trtexec not found at $TRTEXEC (run on Jetson Orin Nano or set TRTEXEC=...)" >&2
  exit 1
fi

if [ "$PROFILE" != "fp16" ] && [ "$PROFILE" != "fp32" ] && [ "$PROFILE" != "all" ]; then
  echo "Usage: $0 [fp16|fp32|all]" >&2
  exit 2
fi

cd "$SCRIPT_DIR"

if [ "$PROFILE" = "fp16" ] || [ "$PROFILE" = "all" ]; then
  echo "Building act_policy_fp16.engine (FP16)..."
  "$TRTEXEC" --onnx=act_policy.onnx --saveEngine=act_policy_fp16.engine \\
    --fp16 --memPoolSize=workspace:"${WORKSPACE_MB}"
fi

if [ "$PROFILE" = "fp32" ] || [ "$PROFILE" = "all" ]; then
  echo "Building act_policy_fp32.engine (FP32 fallback)..."
  "$TRTEXEC" --onnx=act_policy.onnx --saveEngine=act_policy_fp32.engine \\
    --memPoolSize=workspace:"${WORKSPACE_MB}"
fi

echo "Done. ACT engine(s) built in $SCRIPT_DIR (profile=$PROFILE)."
"""


def _synthetic_act_batch(cfg: Any, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    batch: dict[str, torch.Tensor] = {}
    for key, feature in cfg.input_features.items():
        shape = tuple(feature.shape)
        if key.startswith("observation.images."):
            batch[key] = torch.rand(shape, generator=gen, dtype=torch.float32)
        else:
            batch[key] = torch.zeros(shape, dtype=torch.float32)
    return batch


def run_export(
    checkpoint: Path | str,
    out_dir: Path | str,
    opset: int = 17,
    seed: int = 42,
    class_names: Sequence[str] | None = None,
    objects_yaml: Path | str | None = None,
) -> dict[str, Any]:
    """Export a LeRobot ACTPolicy checkpoint to static opset-17 ONNX with ORT CPU parity verification."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    ckpt_path = Path(checkpoint)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = PreTrainedConfig.from_pretrained(ckpt_path)
    cfg.device = "cpu"
    policy = ACTPolicy.from_pretrained(ckpt_path, config=cfg, strict=True).float().eval()
    preprocess, postprocess = make_pre_post_processors(
        cfg,
        pretrained_path=str(ckpt_path),
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )

    cam_meta = extract_camera_metadata(cfg)
    feature_camera_keys: list[str] = cam_meta["feature_camera_keys"]
    camera_keys: list[str] = cam_meta["camera_keys"]
    if not feature_camera_keys:
        raise RuntimeError(f"ACT checkpoint {ckpt_path} has no observation.images.* input_features")

    raw_batch = _synthetic_act_batch(cfg, seed=seed)
    batch = preprocess({k: v.clone() for k, v in raw_batch.items()})

    state = batch["observation.state"].float()
    if state.ndim == 1:
        state = state.unsqueeze(0)
    images: list[torch.Tensor] = []
    for key in feature_camera_keys:
        img = batch[key].float()
        if img.ndim == 3:
            img = img.unsqueeze(0)
        images.append(img)

    state_shape = tuple(cfg.input_features["observation.state"].shape)
    state_dim = int(state_shape[0])
    action_dim = int(cfg.output_features["action"].shape[0])
    chunk_size = int(cfg.chunk_size)
    n_action_steps = int(getattr(cfg, "n_action_steps", chunk_size))
    im_h, im_w = int(images[0].shape[-2]), int(images[0].shape[-1])

    wrapper = ActStaticWrapper(policy.model, num_cams=len(images)).eval()
    with torch.no_grad():
        actions_norm_ref = wrapper(state, *images)
        actions_ref = postprocess(actions_norm_ref)

    # Probe affine normalization transforms
    def _probe_state(vec: torch.Tensor) -> torch.Tensor:
        sample = {k: v.clone() for k, v in raw_batch.items()}
        sample["observation.state"] = vec.reshape(state_shape)
        return preprocess(sample)["observation.state"]

    def _probe_action(vec: torch.Tensor) -> torch.Tensor:
        x = vec.view(1, 1, action_dim).expand(1, chunk_size, action_dim).clone()
        return postprocess(x)

    state_scale, state_bias = probe_affine_transform(_probe_state, state_dim)
    action_scale, action_bias = probe_affine_transform(_probe_action, action_dim)
    image_norm: dict[str, dict[str, list[float]]] = {}
    for cam_key, feat_key in zip(camera_keys, feature_camera_keys):
        img_scale, img_bias = probe_image_channel_affine(preprocess, raw_batch, feat_key)
        image_norm[cam_key] = {"scale": img_scale, "bias": img_bias}

    # Save reference IO before export
    npz_dict: dict[str, np.ndarray] = {
        "state": state.detach().cpu().numpy(),
        "actions_norm_ref": actions_norm_ref.detach().cpu().numpy(),
        "actions_ref": actions_ref.detach().cpu().numpy(),
    }
    for i, img in enumerate(images):
        npz_dict[f"image_{i}"] = img.detach().cpu().numpy()
    np.savez(out_path / "ref_io.npz", **npz_dict)

    # Export static ONNX + ORT CPU parity verification
    export_report = export_act_module_to_onnx(
        wrapper,
        state,
        images,
        out_path / "act_policy.onnx",
        opset=opset,
        replace_layernorms=True,
    )

    # Emit Jetson TRT 8.5 build script
    build_script_path = out_path / "build_trt_engines.sh"
    build_script_path.write_text(render_act_trt_build_script(), encoding="utf-8", newline="\n")
    try:
        os.chmod(build_script_path, 0o755)
    except OSError:
        pass

    resolved_classes = detect_class_names(
        ckpt_path,
        state_dim=state_dim,
        explicit_class_names=class_names,
        objects_yaml=objects_yaml,
    )

    meta = {
        "policy_type": "act",
        "checkpoint": str(ckpt_path),
        "opset": opset,
        "seed": seed,
        "num_cams": len(images),
        "camera_keys": camera_keys,
        "feature_camera_keys": feature_camera_keys,
        "image_size": [im_h, im_w],
        "image_norm": image_norm,
        "state_dim": state_dim,
        "state_scale": state_scale,
        "state_bias": state_bias,
        "action_dim": action_dim,
        "action_scale": action_scale,
        "action_bias": action_bias,
        "chunk_size": chunk_size,
        "n_action_steps": n_action_steps,
        "class_names": resolved_classes,
        "onnx_file": "act_policy.onnx",
        "input_names": export_report["input_names"],
        "output_names": export_report["output_names"],
        "ort_finite": export_report["ort_finite"],
        "ort_vs_torch_max_abs_diff": export_report["ort_vs_torch_max_abs_diff"],
        "ort_vs_torch_mean_abs_diff": export_report["ort_vs_torch_mean_abs_diff"],
        "ort_vs_torch_rmse": export_report["ort_vs_torch_rmse"],
        "export_s": export_report["export_s"],
        "size_mb": export_report["size_mb"],
        "build_script": "build_trt_engines.sh",
    }
    (out_path / "export_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True, help="Trained LeRobot ACTPolicy checkpoint directory")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for ONNX, ref_io, meta, and TRT script")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--class-names",
        nargs="*",
        default=None,
        help="Optional ordered class names when state includes class one-hot conditioning",
    )
    ap.add_argument(
        "--objects-yaml",
        type=Path,
        default=None,
        help="Optional path to config/objects.yaml for auto-detecting class_names",
    )
    args = ap.parse_args(argv)
    meta = run_export(
        args.checkpoint,
        args.out,
        opset=args.opset,
        seed=args.seed,
        class_names=args.class_names,
        objects_yaml=args.objects_yaml,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
