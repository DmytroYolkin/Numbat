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
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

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


def run_export(out_dir: Path, opset: int = 17, seed: int = 42) -> dict:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    out_dir.mkdir(parents=True, exist_ok=True)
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

    batch = preprocess(smoke.synthetic_batch(cfg, torch))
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
    num_layers = int(cfg.num_vlm_layers)

    vision_mod = VisionStage(model.vlm_with_expert).eval()
    prefix_mod = PrefixStage(model, num_cams=num_cams, num_layers=num_layers).eval()
    denoise_mod = DenoiseStage(model, num_layers=num_layers).eval()

    with torch.no_grad():
        # Reference full PyTorch sample_actions + postprocess
        x_t_final_ref = model.sample_actions(
            images, img_masks, lang_tokens, lang_masks, state, noise=noise.clone()
        )
        actions_ref = postprocess(x_t_final_ref[:, :, : cfg.output_features["action"].shape[0]])

        # Per-stage reference tensors
        img_embs_ref = [vision_mod(img) for img in images]
        prefix_out_ref = prefix_mod(*img_embs_ref, *img_masks, lang_tokens, lang_masks, state)
        prefix_pad_masks_ref = prefix_out_ref[0]
        kv_ref = prefix_out_ref[1:]
        t0_tensor = torch.tensor([1.0], dtype=torch.float32)
        v_t_step0_ref = denoise_mod(noise.clone(), t0_tensor, prefix_pad_masks_ref, *kv_ref)

    # Save ref_io.npz (also include postprocess scale/offset if extractable, or save actions_ref)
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
        b_sz, _, im_h, im_w = images[0].shape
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

    # Compute unnormalize stats from postprocess by probing 0 and 1 tensors
    with torch.no_grad():
        zeros = torch.zeros((1, cfg.chunk_size, cfg.output_features["action"].shape[0]), dtype=torch.float32)
        ones = torch.ones_like(zeros)
        out0 = postprocess(zeros).numpy()[0, 0]
        out1 = postprocess(ones).numpy()[0, 0]
        action_bias = out0.tolist()
        action_scale = (out1 - out0).tolist()

    meta = {
        "repo": smoke.MODEL_REPO,
        "revision": smoke.MODEL_REVISION,
        "opset": opset,
        "seed": seed,
        "num_cams": num_cams,
        "num_layers": num_layers,
        "num_steps": int(cfg.num_steps),
        "chunk_size": int(cfg.chunk_size),
        "action_dim": int(cfg.output_features["action"].shape[0]),
        "max_action_dim": int(cfg.max_action_dim),
        "action_bias": action_bias,
        "action_scale": action_scale,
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
    args = ap.parse_args(argv)
    meta = run_export(args.out, opset=args.opset, seed=args.seed)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
