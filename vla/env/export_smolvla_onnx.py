#!/usr/bin/env python3
"""Export pinned SmolVLA into 3 static-shape opset-17 ONNX graphs for TensorRT 8.5 (#157).

Stages:
  1. vision_encoder.onnx : image [1, 3, 512, 512] -> img_emb [1, 64, 960]
  2. vlm_prefix.onnx     : img_embs (N_cam), img_masks (N_cam), lang_tokens, lang_masks, state
                           -> prefix_pad_masks, past_k_0, past_v_0, ..., past_k_{L-1}, past_v_{L-1}
  3. denoise_step.onnx   : x_t [1, chunk, max_action_dim], timestep [1], prefix_pad_masks, past_k/v
                           -> v_t [1, chunk, max_action_dim]

Also runs the full CPU FP32 reference forward (same synthetic observation and fixed noise)
and saves ref_io.npz + export_meta.json for stage-by-stage and end-to-end verification.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

try:
    from transformers.cache_utils import DynamicCache
except ImportError:  # pragma: no cover - torch-only unit test environments
    DynamicCache = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parent))
import smoke  # noqa: E402


def make_att_2d_masks_trt(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    """TensorRT 8.5-safe make_att_2d_masks using int32 CumSum (avoids bool/int64 CumSum)."""
    cumsum = torch.cumsum(att_masks.to(torch.int32), dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_b = pad_masks.to(torch.bool)
    pad_2d_masks = pad_b[:, None, :] & pad_b[:, :, None]
    return att_2d_masks & pad_2d_masks


class StaticVisionEmbeddings(torch.nn.Module):
    """Static-shape vision embeddings with precomputed positional embedding (no ScatterND)."""

    def __init__(self, patch_embedding: torch.nn.Module, pos_embed: torch.Tensor) -> None:
        super().__init__()
        self.patch_embedding = patch_embedding
        self.register_buffer("pos_embed", pos_embed.detach().clone())

    def forward(self, pixel_values: torch.Tensor, patch_attention_mask: torch.Tensor) -> torch.Tensor:
        del patch_attention_mask
        patch_embeds = self.patch_embedding(pixel_values)
        embeddings = patch_embeds.flatten(2).transpose(1, 2)
        return embeddings + self.pos_embed


class ExplicitLayerNorm(torch.nn.Module):
    """ONNX/TensorRT 8.5-safe LayerNorm (avoids opset-17 LayerNormalization plugin error)."""

    def __init__(self, orig: torch.nn.LayerNorm) -> None:
        super().__init__()
        self.eps = float(orig.eps)
        self.weight = orig.weight
        self.bias = orig.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
        y = (x - mean) * torch.rsqrt(var + self.eps)
        if self.weight is not None:
            y = y * self.weight
        if self.bias is not None:
            y = y + self.bias
        return y.contiguous()


def _replace_layernorms(module: torch.nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.LayerNorm):
            setattr(module, name, ExplicitLayerNorm(child))
        else:
            _replace_layernorms(child)


class VisionStage(torch.nn.Module):
    """SigLIP image encoder + connector."""

    def __init__(self, vlm_with_expert: torch.nn.Module) -> None:
        super().__init__()
        self.vlm_with_expert = vlm_with_expert

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.vlm_with_expert.embed_image(image)


class PrefixStage(torch.nn.Module):
    """Embed precomputed vision tokens + language + state and prefill VLM prefix KV cache."""

    def __init__(self, model: torch.nn.Module, num_cams: int, num_layers: int) -> None:
        super().__init__()
        self.model = model
        self.num_cams = num_cams
        self.num_layers = num_layers

    def forward(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        from lerobot.policies.smolvla.modeling_smolvla import pad_tensor

        img_embs = list(args[: self.num_cams])
        img_masks = list(args[self.num_cams : 2 * self.num_cams])
        lang_tokens, lang_masks, state = args[2 * self.num_cams :]

        embs = []
        pad_masks = []
        att_masks = []
        for img_emb, img_mask in zip(img_embs, img_masks):
            img_emb_dim = img_emb.shape[-1]
            norm_emb = img_emb * math.sqrt(float(img_emb_dim))
            bsize, num_img_embs = norm_emb.shape[:2]
            expanded_mask = img_mask[:, None].expand(bsize, num_img_embs)
            embs.append(norm_emb)
            pad_masks.append(expanded_mask)
            att_masks += [0] * num_img_embs

        lang_emb = self.model.vlm_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(float(lang_emb.shape[-1]))
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        state_emb = self.model.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=state_emb.device)
        pad_masks.append(state_mask)
        att_masks += [1] * states_seq_len

        prefix_embs = torch.cat(embs, dim=1)
        prefix_pad_masks = torch.cat(pad_masks, dim=1)
        att_tensor = torch.tensor(att_masks, dtype=torch.bool, device=prefix_pad_masks.device)[None, :]

        if self.model.prefix_length > 0 and prefix_pad_masks.shape[1] < self.model.prefix_length:
            prefix_embs = pad_tensor(prefix_embs, self.model.prefix_length, pad_value=0)
            prefix_pad_masks = pad_tensor(prefix_pad_masks, self.model.prefix_length, pad_value=0)
            att_tensor = pad_tensor(att_tensor, self.model.prefix_length, pad_value=0)

        att_tensor = att_tensor.expand(bsize, -1)
        prefix_att_2d_masks = make_att_2d_masks_trt(prefix_pad_masks, att_tensor)
        prefix_position_ids = torch.cumsum(prefix_pad_masks.to(torch.int32), dim=1) - 1

        _, past_key_values = self.model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids.to(torch.int64),
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        flat_kv: list[torch.Tensor] = []
        for idx in range(self.num_layers):
            layer = past_key_values.layers[idx]
            flat_kv.append(layer.keys)
            flat_kv.append(layer.values)
        return (prefix_pad_masks, *flat_kv)


class DenoiseStage(torch.nn.Module):
    """Single flow-matching denoising step using precomputed prefix KV cache."""

    def __init__(self, model: torch.nn.Module, num_layers: int) -> None:
        super().__init__()
        self.model = model
        self.num_layers = num_layers

    def forward(
        self,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        *flat_kv: torch.Tensor,
    ) -> torch.Tensor:
        cache = DynamicCache()
        for idx in range(self.num_layers):
            k = flat_kv[2 * idx]
            v = flat_kv[2 * idx + 1]
            cache.update(k, v, idx)

        suffix_embs, suffix_pad_masks, suffix_att_masks = self.model.embed_suffix(x_t, timestep)
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks_trt(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks.to(torch.int32), dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks.to(torch.int32), dim=1) - 1

        outputs_embeds, _ = self.model.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids.to(torch.int64),
            past_key_values=cache,
            inputs_embeds=[None, suffix_embs],
            use_cache=True,
        )
        suffix_out = outputs_embeds[1][:, -self.model.config.chunk_size :].to(dtype=torch.float32)
        return self.model.action_out_proj(suffix_out)


def _export_onnx(
    module: torch.nn.Module,
    args: tuple[torch.Tensor, ...],
    path: Path,
    input_names: list[str],
    output_names: list[str],
    opset: int = 17,
) -> float:
    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            module,
            args,
            str(path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamo=False,
        )
    return time.perf_counter() - t0


def _to_1d_float64(val: Any, dim: int) -> np.ndarray:
    if isinstance(val, torch.Tensor):
        arr = val.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == dim:
        return arr
    if arr.ndim >= 2 and arr.shape[-1] == dim:
        return arr.reshape(-1, dim)[0]
    raise ValueError(f"Expected output trailing dim {dim}, got shape {arr.shape}")


def probe_affine_transform(fn: Callable[[torch.Tensor], Any], dim: int) -> tuple[list[float], list[float]]:
    """Probe an elementwise affine transform ``y = x * scale + bias`` with 0 and 1 vectors.

    Returns ``(scale, bias)`` as Python float lists of length ``dim``.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    with torch.no_grad():
        zeros = torch.zeros((dim,), dtype=torch.float32)
        ones = torch.ones((dim,), dtype=torch.float32)
        out0 = fn(zeros)
        out1 = fn(ones)
    bias = _to_1d_float64(out0, dim)
    val1 = _to_1d_float64(out1, dim)
    scale = val1 - bias
    if not (np.isfinite(bias).all() and np.isfinite(scale).all()):
        raise ValueError("probe_affine_transform produced non-finite values")
    return scale.tolist(), bias.tolist()


def extract_camera_metadata(cfg: Any) -> dict[str, Any]:
    """Extract ordered real camera keys, empty camera count, total cameras, and image size from policy config."""
    image_features = getattr(cfg, "image_features", None)
    if image_features:
        all_feature_camera_keys = list(image_features.keys())
        feature_map = image_features
    else:
        input_features = getattr(cfg, "input_features", None) or {}
        all_feature_camera_keys = [k for k in input_features if k.startswith("observation.images.")]
        feature_map = input_features

    prefix = "observation.images."
    feature_camera_keys = [
        k for k in all_feature_camera_keys if not k[len(prefix) :].startswith("empty_camera_")
    ]
    camera_keys = [k[len(prefix) :] if k.startswith(prefix) else k for k in feature_camera_keys]
    empty_cameras = int(getattr(cfg, "empty_cameras", 0))
    num_cams = len(camera_keys) + empty_cameras

    resize = getattr(cfg, "resize_imgs_with_padding", None)
    if resize is not None and len(resize) == 2:
        image_size = [int(resize[0]), int(resize[1])]
    elif feature_camera_keys:
        feat = feature_map[feature_camera_keys[0]]
        shape = tuple(feat.shape if hasattr(feat, "shape") else feat)
        if len(shape) == 3 and shape[0] in (1, 3, 4):
            image_size = [int(shape[1]), int(shape[2])]
        elif len(shape) == 3:
            image_size = [int(shape[0]), int(shape[1])]
        else:
            image_size = [512, 512]
    else:
        image_size = [512, 512]

    return {
        "feature_camera_keys": feature_camera_keys,
        "camera_keys": camera_keys,
        "empty_cameras": empty_cameras,
        "num_cams": num_cams,
        "image_size": image_size,
    }


def _default_objects_yaml() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "config" / "objects.yaml"
    return candidate if candidate.is_file() else None


def load_instructions_from_objects_yaml(path: Path) -> list[str]:
    """Read every ``pick_instruction`` and ``place_instruction`` from ``config/objects.yaml`` (DEC-010)."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    instructions: list[str] = []
    seen: set[str] = set()
    for entry in data.get("classes", []):
        for key in ("pick_instruction", "place_instruction"):
            text = str(entry.get(key, "")).strip()
            if text and text not in seen:
                seen.add(text)
                instructions.append(text)
    return instructions


def build_prompt_table(
    preprocess: Callable[[dict[str, Any]], dict[str, Any]],
    cfg: Any,
    instructions: Sequence[str],
) -> dict[str, Any]:
    """Pre-tokenize instructions via the checkpoint's own preprocessor for zero-tokenizer Jetson runtime (DEC-020)."""
    unique: list[str] = []
    seen: set[str] = set()
    for raw_text in instructions:
        text = str(raw_text).strip()
        if text and text not in seen:
            seen.add(text)
            unique.append(text)

    if cfg is not None and getattr(cfg, "input_features", None):
        base_raw = smoke.synthetic_batch(cfg, torch)
    else:
        base_raw = {}

    prompts: dict[str, dict[str, list[Any]]] = {}
    seq_len = 0
    with torch.no_grad():
        for text in unique:
            sample = {
                k: (v.clone() if isinstance(v, torch.Tensor) else v)
                for k, v in base_raw.items()
            }
            sample["task"] = text
            out = preprocess(sample)
            tokens = out["observation.language.tokens"]
            masks = out["observation.language.attention_mask"]
            tok_np = (
                tokens.detach().cpu().numpy() if isinstance(tokens, torch.Tensor) else np.asarray(tokens)
            ).astype(np.int64).reshape(-1)
            msk_np = (
                masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
            ).astype(np.bool_).reshape(-1)
            if tok_np.size == 0 or tok_np.shape != msk_np.shape:
                raise ValueError(
                    f"Invalid tokenized prompt for {text!r}: tokens shape {tok_np.shape}, masks shape {msk_np.shape}"
                )
            seq_len = int(tok_np.size)
            prompts[text] = {
                "lang_tokens": [int(v) for v in tok_np.tolist()],
                "lang_masks": [bool(v) for v in msk_np.tolist()],
            }

    return {
        "schema_version": 1,
        "tokenizer_max_length": seq_len,
        "prompts": prompts,
    }


def render_trt_build_script() -> str:
    """Render a ready-to-run Jetson TensorRT 8.5 engine build script (DEC-020 Hybrid + All-FP32 fallback)."""
    return """#!/usr/bin/env bash
# Build Jetson Orin Nano TensorRT 8.5 engines from exported SmolVLA static ONNX graphs (DEC-020).
# Usage:
#   bash build_trt_engines.sh          # DEC-020 Hybrid profile (default): vision FP32, prefix FP32, denoise FP16
#   bash build_trt_engines.sh fp32     # All-FP32 fallback
#   bash build_trt_engines.sh all      # Build both hybrid and FP32 denoise engines
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
PROFILE="${1:-hybrid}"
WORKSPACE_MB="${WORKSPACE_MB:-1024}"

if [ ! -x "$TRTEXEC" ]; then
  echo "ERROR: trtexec not found at $TRTEXEC (run on Jetson Orin Nano or set TRTEXEC=...)" >&2
  exit 1
fi

if [ "$PROFILE" != "hybrid" ] && [ "$PROFILE" != "fp32" ] && [ "$PROFILE" != "all" ]; then
  echo "Usage: $0 [hybrid|fp32|all]" >&2
  exit 2
fi

cd "$SCRIPT_DIR"

echo "[1/3] Building vision_encoder_fp32.engine (FP32)..."
"$TRTEXEC" --onnx=vision_encoder.onnx --saveEngine=vision_encoder_fp32.engine \\
  --memPoolSize=workspace:"${WORKSPACE_MB}"

echo "[2/3] Building vlm_prefix_fp32.engine (FP32)..."
"$TRTEXEC" --onnx=vlm_prefix.onnx --saveEngine=vlm_prefix_fp32.engine \\
  --memPoolSize=workspace:"${WORKSPACE_MB}"

if [ "$PROFILE" = "hybrid" ] || [ "$PROFILE" = "all" ]; then
  echo "[3/3] Building denoise_step_fp16.engine (FP16 - DEC-020 Hybrid profile)..."
  "$TRTEXEC" --onnx=denoise_step.onnx --saveEngine=denoise_step_fp16.engine \\
    --fp16 --memPoolSize=workspace:"${WORKSPACE_MB}"
fi

if [ "$PROFILE" = "fp32" ] || [ "$PROFILE" = "all" ]; then
  echo "[3/3] Building denoise_step_fp32.engine (FP32 fallback)..."
  "$TRTEXEC" --onnx=denoise_step.onnx --saveEngine=denoise_step_fp32.engine \\
    --memPoolSize=workspace:"${WORKSPACE_MB}"
fi

echo "Done. Engines built in $SCRIPT_DIR (profile=$PROFILE)."
"""


def run_export(
    out_dir: Path,
    opset: int = 17,
    seed: int = 42,
    checkpoint: Path | str | None = None,
    num_steps: int | None = None,
    objects_yaml: Path | str | None = None,
    extra_prompts: Sequence[str] | None = None,
    cameras: Sequence[str] | None = None,
    empty_cameras: int | None = None,
) -> dict:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if num_steps is not None and int(num_steps) <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if empty_cameras is not None and int(empty_cameras) < 0:
        raise ValueError(f"empty_cameras must be >= 0, got {empty_cameras}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_cam_meta: dict[str, Any] = {}
    if checkpoint is None:
        cfg = PreTrainedConfig.from_pretrained(smoke.MODEL_REPO, revision=smoke.MODEL_REVISION)
        cfg.device = "cpu"
        cfg.load_vlm_weights = False
        policy = SmolVLAPolicy.from_pretrained(
            smoke.MODEL_REPO, config=cfg, revision=smoke.MODEL_REVISION, strict=True
        ).float().eval()
        preprocess, postprocess = make_pre_post_processors(
            cfg,
            pretrained_path=smoke.MODEL_REPO,
            pretrained_revision=smoke.MODEL_REVISION,
            preprocessor_overrides={"device_processor": {"device": "cpu"}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        repo_value = smoke.MODEL_REPO
        revision_value = smoke.MODEL_REVISION
        checkpoint_value: str | None = None
    else:
        ckpt_path = Path(checkpoint)
        cfg = PreTrainedConfig.from_pretrained(ckpt_path)
        cfg.device = "cpu"
        cfg.load_vlm_weights = False
        policy = SmolVLAPolicy.from_pretrained(ckpt_path, config=cfg, strict=True).float().eval()
        preprocess, postprocess = make_pre_post_processors(
            cfg,
            pretrained_path=str(ckpt_path),
            preprocessor_overrides={"device_processor": {"device": "cpu"}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        repo_value = str(ckpt_path)
        revision_value = "local"
        checkpoint_value = str(ckpt_path)
        cam_meta_file = ckpt_path / "numbat_cameras.json"
        if cam_meta_file.is_file():
            ckpt_cam_meta = json.loads(cam_meta_file.read_text(encoding="utf-8"))

    if num_steps is not None:
        cfg.num_steps = int(num_steps)
        policy.config.num_steps = int(num_steps)
        policy.model.config.num_steps = int(num_steps)
    if empty_cameras is not None:
        cfg.empty_cameras = int(empty_cameras)
        policy.config.empty_cameras = int(empty_cameras)
        policy.model.config.empty_cameras = int(empty_cameras)

    cam_meta = extract_camera_metadata(cfg)
    active_robot_cams = [c.strip() for c in cameras if c.strip()] if cameras else list(ckpt_cam_meta.get("cameras") or [])
    rename_map: dict[str, str] = dict(ckpt_cam_meta.get("rename_map") or {})

    # Determine which model visual feature keys are active (never feed synthetic images for empty_camera_* slots).
    if active_robot_cams:
        active_feature_keys: list[str] = []
        for idx, cam_name in enumerate(active_robot_cams):
            full_key = cam_name if cam_name.startswith("observation.images.") else f"observation.images.{cam_name}"
            mapped_key = rename_map.get(full_key, full_key)
            if mapped_key in cfg.input_features:
                active_feature_keys.append(mapped_key)
            elif f"observation.images.camera{idx + 1}" in cfg.input_features:
                active_feature_keys.append(f"observation.images.camera{idx + 1}")
            elif idx < len(cam_meta["feature_camera_keys"]):
                active_feature_keys.append(cam_meta["feature_camera_keys"][idx])
        robot_camera_keys = [
            c[len("observation.images.") :] if c.startswith("observation.images.") else c for c in active_robot_cams
        ]
    else:
        active_feature_keys = list(cam_meta["feature_camera_keys"])
        robot_camera_keys = list(cam_meta["camera_keys"])

    # Build synthetic observation containing ONLY active real cameras so prepare_images handles empty_cameras cleanly.
    raw_batch = smoke.synthetic_batch(cfg, torch)
    active_set = set(active_feature_keys)
    for k in list(raw_batch.keys()):
        if k.startswith("observation.images.") and k not in active_set:
            raw_batch.pop(k)
    batch = preprocess({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in raw_batch.items()})
    model = policy.model
    if model.add_image_special_tokens:
        raise RuntimeError("add_image_special_tokens=True is not handled by PrefixStage")

    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch["observation.language.tokens"]
    lang_masks = batch["observation.language.attention_mask"]

    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=gen, dtype=torch.float32)

    num_cams = len(images)
    actual_empty_cameras = max(0, num_cams - len(active_feature_keys))
    num_layers = int(cfg.num_vlm_layers)
    action_dim = int(cfg.output_features["action"].shape[0])
    state_shape = tuple(cfg.input_features["observation.state"].shape)
    state_dim = int(state_shape[0])
    im_h, im_w = int(images[0].shape[-2]), int(images[0].shape[-1])

    vision_mod = VisionStage(model.vlm_with_expert).eval()
    prefix_mod = PrefixStage(model, num_cams=num_cams, num_layers=num_layers).eval()
    denoise_mod = DenoiseStage(model, num_layers=num_layers).eval()

    with torch.no_grad():
        # Reference full PyTorch sample_actions + postprocess
        x_t_final_ref = model.sample_actions(
            images, img_masks, lang_tokens, lang_masks, state, noise=noise.clone()
        )
        actions_ref = postprocess(x_t_final_ref[:, :, :action_dim])

        # Per-stage reference tensors
        img_embs_ref = [vision_mod(img) for img in images]
        prefix_out_ref = prefix_mod(*img_embs_ref, *img_masks, lang_tokens, lang_masks, state)
        prefix_pad_masks_ref = prefix_out_ref[0]
        kv_ref = prefix_out_ref[1:]
        t0_tensor = torch.tensor([1.0], dtype=torch.float32)
        v_t_step0_ref = denoise_mod(noise.clone(), t0_tensor, prefix_pad_masks_ref, *kv_ref)

    # Save ref_io.npz
    npz_dict: dict[str, np.ndarray] = {
        "lang_tokens": lang_tokens.numpy(),
        "lang_masks": lang_masks.numpy(),
        "state": state.numpy(),
        "noise": noise.numpy(),
        "prefix_pad_masks_ref": prefix_pad_masks_ref.numpy(),
        "v_t_step0_ref": v_t_step0_ref.numpy(),
        "x_t_final_ref": x_t_final_ref.numpy(),
        "actions_ref": actions_ref.numpy(),
    }
    for i in range(num_cams):
        npz_dict[f"image_{i}"] = images[i].numpy()
        npz_dict[f"img_mask_{i}"] = img_masks[i].numpy()
        npz_dict[f"img_emb_{i}_ref"] = img_embs_ref[i].numpy()
    for l in range(num_layers):
        npz_dict[f"past_k_{l}_ref"] = kv_ref[2 * l].numpy()
        npz_dict[f"past_v_{l}_ref"] = kv_ref[2 * l + 1].numpy()
    np.savez(out_dir / "ref_io.npz", **npz_dict)

    # Precompute static vision positional embedding for TRT 8.5 (avoids ScatterND)
    vision_model = model.vlm_with_expert.get_vlm_model().vision_model
    orig_vis_emb = vision_model.embeddings
    with torch.no_grad():
        b_sz = images[0].shape[0]
        p_sz = orig_vis_emb.patch_size
        full_mask = torch.ones((b_sz, im_h // p_sz, im_w // p_sz), dtype=torch.bool)
        full_vis_out = orig_vis_emb(images[0], full_mask)
        patch_only = orig_vis_emb.patch_embedding(images[0]).flatten(2).transpose(1, 2)
        static_pos_embed = full_vis_out - patch_only
    vision_model.embeddings = StaticVisionEmbeddings(orig_vis_emb.patch_embedding, static_pos_embed).eval()
    _replace_layernorms(vision_model)

    # Export 3 static ONNX graphs
    t_vis = _export_onnx(
        vision_mod,
        (images[0],),
        out_dir / "vision_encoder.onnx",
        ["image"],
        ["img_emb"],
        opset=opset,
    )

    prefix_in_names = (
        [f"img_emb_{i}" for i in range(num_cams)]
        + [f"img_mask_{i}" for i in range(num_cams)]
        + ["lang_tokens", "lang_masks", "state"]
    )
    prefix_out_names = ["prefix_pad_masks"] + [
        name for l in range(num_layers) for name in (f"past_k_{l}", f"past_v_{l}")
    ]
    t_pref = _export_onnx(
        prefix_mod,
        (*img_embs_ref, *img_masks, lang_tokens, lang_masks, state),
        out_dir / "vlm_prefix.onnx",
        prefix_in_names,
        prefix_out_names,
        opset=opset,
    )

    denoise_in_names = ["x_t", "timestep", "prefix_pad_masks"] + [
        name for l in range(num_layers) for name in (f"past_k_{l}", f"past_v_{l}")
    ]
    t_den = _export_onnx(
        denoise_mod,
        (noise, t0_tensor, prefix_pad_masks_ref, *kv_ref),
        out_dir / "denoise_step.onnx",
        denoise_in_names,
        ["v_t"],
        opset=opset,
    )

    # Probe state normalize & action unnormalize affine transforms
    def _probe_state(vec: torch.Tensor) -> torch.Tensor:
        sample = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in raw_batch.items()}
        sample["observation.state"] = vec.reshape(state_shape)
        return preprocess(sample)["observation.state"]

    def _probe_action(vec: torch.Tensor) -> torch.Tensor:
        x = vec.view(1, 1, action_dim).expand(1, cfg.chunk_size, action_dim).clone()
        return postprocess(x)

    state_scale, state_bias = probe_affine_transform(_probe_state, state_dim)
    action_scale, action_bias = probe_affine_transform(_probe_action, action_dim)

    # Build pre-tokenized prompt table (DEC-020: zero transformers/lerobot on Jetson)
    instructions: list[str] = []
    if objects_yaml is not None:
        obj_yaml_path: Path | None = Path(objects_yaml)
        if not obj_yaml_path.is_file():
            raise FileNotFoundError(f"objects_yaml not found: {obj_yaml_path}")
    else:
        obj_yaml_path = _default_objects_yaml()
    if obj_yaml_path is not None and obj_yaml_path.is_file():
        instructions.extend(load_instructions_from_objects_yaml(obj_yaml_path))
    if extra_prompts:
        instructions.extend(extra_prompts)
    instructions.append(smoke.INSTRUCTION)
    prompt_table = build_prompt_table(preprocess, cfg, instructions)
    (out_dir / "prompts.json").write_text(json.dumps(prompt_table, indent=2) + "\n", encoding="utf-8")

    # Emit Jetson TRT 8.5 engine build script
    build_script_path = out_dir / "build_trt_engines.sh"
    build_script_path.write_text(render_trt_build_script(), encoding="utf-8", newline="\n")
    try:
        os.chmod(build_script_path, 0o755)
    except OSError:
        pass

    meta = {
        "policy_type": "smolvla",
        "repo": repo_value,
        "revision": revision_value,
        "checkpoint": checkpoint_value,
        "opset": opset,
        "seed": seed,
        "num_cams": num_cams,
        "camera_keys": robot_camera_keys,
        "feature_camera_keys": active_feature_keys,
        "empty_cameras": int(actual_empty_cameras),
        "image_size": [im_h, im_w],
        "img_emb_shape": [int(d) for d in img_embs_ref[0].shape],
        "num_layers": num_layers,
        "num_steps": int(cfg.num_steps),
        "chunk_size": int(cfg.chunk_size),
        "state_dim": state_dim,
        "max_state_dim": int(cfg.max_state_dim),
        "state_scale": state_scale,
        "state_bias": state_bias,
        "action_dim": action_dim,
        "max_action_dim": int(cfg.max_action_dim),
        "action_bias": action_bias,
        "action_scale": action_scale,
        "prompts_file": "prompts.json",
        "prompts_count": len(prompt_table["prompts"]),
        "build_script": "build_trt_engines.sh",
        "export_s": {
            "vision_encoder": round(t_vis, 2),
            "vlm_prefix": round(t_pref, 2),
            "denoise_step": round(t_den, 2),
        },
        "sizes_mb": {
            fn: round((out_dir / fn).stat().st_size / 2**20, 2)
            for fn in ("vision_encoder.onnx", "vlm_prefix.onnx", "denoise_step.onnx")
        },
    }
    (out_dir / "export_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Merged fine-tuned SmolVLA checkpoint directory (default: pinned lerobot/smolvla_base)",
    )
    ap.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Optional override for flow-matching denoising steps in export metadata (e.g. 5 or 10)",
    )
    ap.add_argument(
        "--objects-yaml",
        type=Path,
        default=None,
        help="Path to config/objects.yaml for pre-tokenized prompts.json (defaults to repo config/objects.yaml if present)",
    )
    ap.add_argument(
        "--extra-prompts",
        nargs="*",
        default=[],
        help="Additional prompt strings to pre-tokenize into prompts.json",
    )
    ap.add_argument(
        "--cameras",
        default=None,
        help="Comma-separated active robot cameras (e.g. 'wrist' or 'base,wrist'); auto-detected from numbat_cameras.json if present",
    )
    ap.add_argument(
        "--empty-cameras",
        type=int,
        default=None,
        help="Optional override for empty padded camera slots (e.g. 0 for 1-cam fast prefix on Jetson)",
    )
    args = ap.parse_args(argv)
    cam_list = [c.strip() for c in args.cameras.split(",") if c.strip()] if args.cameras else None
    meta = run_export(
        args.out,
        opset=args.opset,
        seed=args.seed,
        checkpoint=args.checkpoint,
        num_steps=args.num_steps,
        objects_yaml=args.objects_yaml,
        extra_prompts=args.extra_prompts,
        cameras=cam_list,
        empty_cameras=args.empty_cameras,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
