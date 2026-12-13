#!/usr/bin/env python3
"""Export check of a LoRA-fine-tuned SmolVLA checkpoint (#16, EC-08).

    uv run --project vla/env/train python vla/train/export_check.py \
        --checkpoint outputs/dry1/checkpoints/last/pretrained_model --data datasets/mycobot280-pick-place \
        --out outputs/dry1/export --device cuda

Steps, each recorded in <out>/export_check.json:
  1. load base SmolVLA (pinned commit) + the LoRA adapter, predict one action chunk;
  2. merge the adapter into the weights (deployment form, no PEFT at runtime), compare with the
     action scale and with the fine-tuning effect (base vs adapter): SmolVLA keeps most weights in
     bf16, so merging rounds the LoRA delta;
  3. save the merged policy and reload it with strict loading, compare;
  4. torch.compile of the chunk prediction vs eager: compile time, warm latency, output difference;
  5. ONNX export (dynamo exporter) of the vision encoder and of the whole chunk prediction
     (`--onnx`), verified with ONNX Runtime (CPU) where the export succeeds.
Latencies here are a dry-run indication on the training machine, not robot numbers (EC-07, #23).
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "env"))
import smoke  # noqa: E402  (pinned base model)


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def timed(fn, device: str, runs: int) -> tuple[object, list[float]]:
    times, out = [], None
    for _ in range(runs):
        sync(device)
        t0 = time.perf_counter()
        out = fn()
        sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    return out, times


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float().cpu() - b.float().cpu()).abs().max())


def first_line(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}".strip()
    return text.splitlines()[0][:300]


def detect_dataset_repo_id(data_root: Path, repo_id: str | None = None) -> str:
    """Resolve LeRobot ``repo_id`` from an explicit override or ``meta/info.json`` camera schema."""
    if repo_id:
        return repo_id
    info_path = Path(data_root) / "meta" / "info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        features = info.get("features", {})
        is_numbat_cams = (
            ("observation.images.wrist" in features or "observation.images.base" in features)
            and "observation.images.front" not in features
        )
        if is_numbat_cams or str(info.get("robot_type", "")).startswith("numbat"):
            return str(info.get("repo_id") or "numbat/local-demonstrations")
    return "isYes/mycobot280-pick-place"


def map_dataset_item_to_batch(item: dict, input_features: dict) -> dict:
    """Map dataset observation keys (Numbat ``base``/``wrist`` or public ``front``) to ``config.input_features``."""
    batch: dict = {"observation.state": item["observation.state"], "task": item["task"]}
    expected_cams = sorted(k for k in input_features if k.startswith("observation.images."))
    avail_cams = sorted(k for k in item if k.startswith("observation.images."))
    if not expected_cams:
        for k in avail_cams:
            batch[k] = item[k]
        return batch

    # Exact matches first (e.g. native keys or pre-renamed datasets)
    unmapped: list[str] = []
    for key in expected_cams:
        if key in item:
            batch[key] = item[key]
        else:
            unmapped.append(key)

    if unmapped:
        has_front = "observation.images.front" in item
        has_base = "observation.images.base" in item
        has_wrist = "observation.images.wrist" in item

        if has_front and not (has_base or has_wrist) and "observation.images.camera1" in unmapped:
            batch["observation.images.camera1"] = item["observation.images.front"]
        elif has_base or has_wrist:
            smol_cams = [k for k in expected_cams if k.startswith("observation.images.camera")]
            if smol_cams == ["observation.images.camera1"] and "observation.images.camera1" in unmapped:
                # 1-cam SmolVLA (empty_cameras=2): wrist -> camera1
                batch["observation.images.camera1"] = (
                    item["observation.images.wrist"] if has_wrist else item["observation.images.base"]
                )
            elif "observation.images.camera1" in smol_cams and "observation.images.camera2" in smol_cams:
                # 2-cam SmolVLA (empty_cameras=1): base -> camera1, wrist -> camera2
                if "observation.images.camera1" in unmapped:
                    batch["observation.images.camera1"] = (
                        item["observation.images.base"] if has_base else item["observation.images.wrist"]
                    )
                if "observation.images.camera2" in unmapped and has_wrist and has_base:
                    batch["observation.images.camera2"] = item["observation.images.wrist"]
            elif "observation.images.camera1" in unmapped:
                batch["observation.images.camera1"] = (
                    item["observation.images.wrist"] if has_wrist else item["observation.images.base"]
                )

    mapped_cams = [k for k in batch if k.startswith("observation.images.")]
    if not mapped_cams:
        raise KeyError(
            f"Could not map dataset cameras {avail_cams} to policy input_features {expected_cams}"
        )
    return batch


def real_batch(config, data_root: Path | None, torch_mod, repo_id: str | None = None) -> tuple[dict, str]:
    """One held-out frame of the dataset (last episode), or a synthetic observation."""
    if data_root is None:
        return smoke.synthetic_batch(config, torch_mod), "synthetic"
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    eff_repo = detect_dataset_repo_id(data_root, repo_id)
    ds = LeRobotDataset(eff_repo, root=data_root, video_backend="pyav")
    ep_from = int(ds.meta.episodes["dataset_from_index"][-1])
    ep_to = int(ds.meta.episodes["dataset_to_index"][-1])
    offset = min(100, max(0, (ep_to - ep_from) // 2))
    index = ep_from + offset
    item = ds[index]
    batch = map_dataset_item_to_batch(item, config.input_features)
    return batch, f"dataset frame {index} (episode {int(item['episode_index'])}, {eff_repo}, held out)"


class VisionEncoder(torch.nn.Module):
    """SigLIP image encoder + connector of SmolVLA: image [B,3,512,512] in [-1, 1] -> image tokens."""

    def __init__(self, vlm_with_expert):
        super().__init__()
        self.inner = vlm_with_expert

    def forward(self, image):
        return self.inner.embed_image(image)


class ChunkPredictor(torch.nn.Module):
    """Whole inference from preprocessed tensors to one (noise-fixed) action chunk."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, img_masks, lang_tokens, lang_masks, state, noise):
        return self.model.sample_actions(list(images), list(img_masks), lang_tokens, lang_masks, state, noise=noise)


def onnx_check(module: torch.nn.Module, args: tuple, path: Path, names: list[str]) -> dict:
    """Export with the dynamo exporter, then compare ONNX Runtime (CPU, FP32) with PyTorch (CPU, FP32)."""
    result: dict = {"file": path.name}
    module = module.float().cpu().eval()
    args = tuple(a.float().cpu() if a.is_floating_point() else a.cpu() for a in args)
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            torch.onnx.export(module, args, path, dynamo=True, input_names=names, external_data=True)
    except Exception as exc:  # noqa: BLE001 - the outcome is the result
        result.update(exported=False, error=first_line(exc), export_s=round(time.perf_counter() - t0, 1))
        traceback.print_exc()
        return result
    result.update(exported=True, export_s=round(time.perf_counter() - t0, 1),
                  size_mb=round(sum(p.stat().st_size for p in path.parent.glob(path.name + "*")) / 2**20, 1))
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        feeds = {i.name: a.numpy() for i, a in zip(session.get_inputs(), args)}
        onnx_out = session.run(None, feeds)[0]
        with torch.no_grad():
            torch_out = module(*args)
        result["ort_vs_torch_max_abs_diff"] = max_diff(torch.from_numpy(onnx_out), torch_out)
    except Exception as exc:  # noqa: BLE001
        result["ort_error"] = first_line(exc)
        traceback.print_exc()
    return result


def run(
    checkpoint: Path,
    out: Path,
    device: str,
    data_root: Path | None,
    runs: int,
    onnx: str = "all",
    repo_id: str | None = None,
) -> dict:
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from peft import PeftModel

    out.mkdir(parents=True, exist_ok=True)
    res: dict = {"checkpoint": str(checkpoint), "device": device, "versions": smoke.versions()}

    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = device
    config.load_vlm_weights = False
    t0 = time.perf_counter()
    base = SmolVLAPolicy.from_pretrained(smoke.MODEL_REPO, config=config, revision=smoke.MODEL_REVISION, strict=True)
    base.eval()
    preprocess, postprocess = make_pre_post_processors(
        config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    raw, res["input"] = real_batch(config, data_root, torch, repo_id=repo_id)
    batch = preprocess(raw)
    action_dim = config.output_features["action"].shape[0]
    noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=torch.Generator().manual_seed(0))

    def predict(p):
        p.reset()
        with torch.inference_mode():
            return p.predict_action_chunk(dict(batch), noise=noise.clone())

    base_chunk = predict(base)  # pretrained SmolVLA, before the adapter is attached
    policy = PeftModel.from_pretrained(base, str(checkpoint))
    policy.eval()
    res["load_s"] = round(time.perf_counter() - t0, 1)
    adapter_chunk = predict(policy)
    # Scale for judging the merge: SmolVLA keeps most VLM / expert weights in bf16, so merging the LoRA delta
    # into them rounds it; the difference is compared with the action scale and with the fine-tuning effect.
    res["chunk_abs_max"] = float(adapter_chunk.float().abs().max())
    res["finetune_effect_max_abs_diff"] = max_diff(base_chunk, adapter_chunk)
    res["action_chunk_shape"] = list(postprocess(adapter_chunk).shape)
    if "action" in raw:
        res["note"] = "ground-truth action not compared (one frame)"

    # 2. merge
    merged = policy.merge_and_unload()
    merged.eval()
    merged_chunk = predict(merged)
    res["merge_max_abs_diff"] = max_diff(adapter_chunk, merged_chunk)
    res["params_m"] = round(sum(p.numel() for p in merged.parameters()) / 1e6, 1)

    # 3. save + strict reload
    merged_dir = out / "merged_policy"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged.config.use_peft = False
    if data_root is not None:
        # LeRobot keeps smolvla_base's declared state/action shape ([6]) when fine-tuning on other data, although the
        # model and the normalizer were trained on the dataset's shapes. Declare the real ones: they are the I/O
        # contract the ROS adapter (#55) reads.
        info = json.loads((data_root / "meta" / "info.json").read_text(encoding="utf-8"))
        features = info.get("features", {})
        if "observation.state" in features and "observation.state" in merged.config.input_features:
            state_shape = tuple(features["observation.state"]["shape"])
            res["declared_state_shape"] = {
                "checkpoint": list(merged.config.input_features["observation.state"].shape),
                "merged": list(state_shape),
            }
            merged.config.input_features["observation.state"].shape = state_shape
        if "action" in features and "action" in merged.config.output_features:
            action_shape = tuple(features["action"]["shape"])
            res["declared_action_shape"] = {
                "checkpoint": list(merged.config.output_features["action"].shape),
                "merged": list(action_shape),
            }
            merged.config.output_features["action"].shape = action_shape
            action_dim = int(action_shape[0])
    merged.save_pretrained(merged_dir)
    for f in [*checkpoint.glob("policy_*processor*"), checkpoint / "tokenizer"]:  # processors + their artifacts
        if f.is_dir():
            shutil.copytree(f, merged_dir / f.name)
        elif f.exists():
            shutil.copy2(f, merged_dir / f.name)
    res["merged_size_mb"] = round(sum(p.stat().st_size for p in merged_dir.iterdir()) / 2**20, 1)
    del policy, base
    reloaded = SmolVLAPolicy.from_pretrained(merged_dir, config=merged.config, strict=True)
    reloaded.eval()
    res["reload_max_abs_diff"] = max_diff(merged_chunk, predict(reloaded))
    del reloaded

    # 4. torch.compile vs eager
    _, eager_ms = timed(lambda: predict(merged), device, runs)
    compiled_model = merged.model
    eager_sample = compiled_model.sample_actions
    try:
        compiled_model.sample_actions = torch.compile(eager_sample)
        first, first_ms = timed(lambda: predict(merged), device, 1)
        compiled_chunk, compiled_ms = timed(lambda: predict(merged), device, runs)
        res["torch_compile"] = {
            "ok": True, "first_call_ms": round(first_ms[0]), "warm_median_ms": round(statistics.median(compiled_ms), 1),
            "eager_median_ms": round(statistics.median(eager_ms), 1), "runs": runs,
            "max_abs_diff_vs_eager": max_diff(merged_chunk, compiled_chunk),
        }
    except Exception as exc:  # noqa: BLE001
        res["torch_compile"] = {"ok": False, "error": first_line(exc),
                                "eager_median_ms": round(statistics.median(eager_ms), 1)}
        traceback.print_exc()
    finally:
        compiled_model.sample_actions = eager_sample
    torch._dynamo.reset()

    # 5. ONNX (CPU, FP32)
    res["action_dim"] = action_dim
    if onnx == "none":
        return res
    model = merged.model
    images, img_masks = merged.prepare_images(dict(batch))
    state = merged.prepare_state(dict(batch))
    res["onnx_vision_encoder"] = onnx_check(VisionEncoder(model.vlm_with_expert), (images[0],),
                                            out / "vision_encoder.onnx", ["image"])
    if onnx != "all":
        return res
    res["onnx_full_chunk"] = onnx_check(
        ChunkPredictor(model),
        (torch.stack(images), torch.stack(img_masks), batch["observation.language.tokens"],
         batch["observation.language.attention_mask"], state, noise),
        out / "smolvla_chunk.onnx", ["images", "img_masks", "lang_tokens", "lang_masks", "state", "noise"])
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help=".../checkpoints/<step>/pretrained_model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="prepared dataset root (a held-out frame is used as input)")
    parser.add_argument("--repo-id", default=None, help="optional LeRobot repo_id (auto-detected from meta/info.json if omitted)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs", type=int, default=20, help="timed calls for eager / compiled")
    parser.add_argument("--onnx", choices=["all", "vision", "none"], default="all",
                        help="ONNX exports: vision encoder + full chunk, vision encoder only, or none. The full "
                             "chunk did not finish within 28 min on the laptop CPU in #16")
    parser.add_argument("--json-name", default="export_check.json")
    args = parser.parse_args(argv)
    res = run(args.checkpoint, args.out, args.device, args.data, args.runs, onnx=args.onnx, repo_id=args.repo_id)
    text = json.dumps(res, indent=2)
    (args.out / args.json_name).write_text(text + "\n", encoding="utf-8")
    print(text)
    # Merge: rounding into bf16 weights only (≤ 2 % of the action scale and ≤ 10 % of what fine-tuning changed);
    # reload: bit-exact up to float noise.
    ok = (res["merge_max_abs_diff"] <= 0.02 * res["chunk_abs_max"]
          and res["merge_max_abs_diff"] <= 0.1 * res["finetune_effect_max_abs_diff"]
          and res["reload_max_abs_diff"] < 1e-4)
    print("PASS (merge + reload)" if ok else "FAIL: merged or reloaded policy differs")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
