"""Unit tests for fine-tuned SmolVLA & ACT checkpoint ONNX/TensorRT export helpers (no weight downloads)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
REPO_ROOT = Path(__file__).resolve().parents[3]


def test_probe_affine_transform_mean_std_minmax_and_validation():
    torch = pytest.importorskip("torch")
    import export_smolvla_onnx  # noqa: E402

    # 1. MEAN_STD on 7-D robot state
    mean = torch.tensor([0.1, -0.3, 0.5, -0.2, 0.05, -1.2, 0.45], dtype=torch.float32)
    std = torch.tensor([0.5, 0.8, 0.4, 0.6, 0.3, 1.1, 0.25], dtype=torch.float32)
    fn_ms = lambda x: (x - mean) / std  # noqa: E731
    scale, bias = export_smolvla_onnx.probe_affine_transform(fn_ms, dim=7)
    assert len(scale) == 7 and len(bias) == 7
    probe = torch.randn(7)
    recon = probe * torch.tensor(scale) + torch.tensor(bias)
    assert torch.allclose(recon, fn_ms(probe), atol=1e-5)

    # 2. MIN_MAX on 6-D batched action chunk [1, 10, 6]
    lo = torch.tensor([-2.8, -2.5, -2.0, -2.8, -2.8, -3.1], dtype=torch.float32)
    hi = torch.tensor([2.8, 2.5, 2.0, 2.8, 2.8, 3.1], dtype=torch.float32)
    fn_mm = lambda x: ((x.view(1, 1, 6).expand(1, 10, 6) - lo) / (hi - lo)) * 2.0 - 1.0  # noqa: E731
    scale_mm, bias_mm = export_smolvla_onnx.probe_affine_transform(fn_mm, dim=6)
    probe6 = torch.randn(6)
    expected6 = ((probe6 - lo) / (hi - lo)) * 2.0 - 1.0
    recon6 = probe6 * torch.tensor(scale_mm) + torch.tensor(bias_mm)
    assert torch.allclose(recon6, expected6, atol=1e-5)

    # 3. Invalid dimension rejected
    with pytest.raises(ValueError, match="positive"):
        export_smolvla_onnx.probe_affine_transform(fn_ms, dim=0)


def test_load_instructions_and_build_prompt_table():
    torch = pytest.importorskip("torch")
    pytest.importorskip("yaml")
    import export_smolvla_onnx  # noqa: E402

    objects_yaml = REPO_ROOT / "config" / "objects.yaml"
    instructions = export_smolvla_onnx.load_instructions_from_objects_yaml(objects_yaml)
    assert len(instructions) == 8
    assert "pick up the screwdriver" in instructions
    assert "put the screwdriver in box 1" in instructions
    assert "pick up the eraser" in instructions
    assert "put the eraser in box 2" in instructions
    assert "pick up the glue stick" in instructions
    assert "put the glue stick in box 3" in instructions
    assert "pick up the small block" in instructions
    assert "put the small block in box 4" in instructions

    seq_len = 16

    def mock_preprocess(batch: dict) -> dict:
        words = batch["task"].split()
        toks = [101] + [1000 + (sum(ord(ch) for ch in w) % 500) for w in words]
        toks = toks[:seq_len]
        mask = [True] * len(toks) + [False] * (seq_len - len(toks))
        toks = toks + [0] * (seq_len - len(toks))
        return {
            **batch,
            "observation.language.tokens": torch.tensor([toks], dtype=torch.int64),
            "observation.language.attention_mask": torch.tensor([mask], dtype=torch.bool),
        }

    cfg = SimpleNamespace(
        input_features={
            "observation.state": SimpleNamespace(shape=(7,)),
            "observation.images.wrist": SimpleNamespace(shape=(3, 16, 16)),
        }
    )
    table = export_smolvla_onnx.build_prompt_table(
        mock_preprocess,
        cfg,
        [*instructions, "pick up the cube", "pick up the eraser"],
    )
    # Must be cleanly JSON-serializable
    roundtrip = json.loads(json.dumps(table))
    assert roundtrip["schema_version"] == 1
    assert roundtrip["tokenizer_max_length"] == seq_len
    assert len(roundtrip["prompts"]) == 9
    assert "pick up the cube" in roundtrip["prompts"]

    entry = roundtrip["prompts"]["pick up the small block"]
    assert len(entry["lang_tokens"]) == seq_len
    assert len(entry["lang_masks"]) == seq_len
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in entry["lang_tokens"])
    assert all(isinstance(v, bool) for v in entry["lang_masks"])
    assert sum(entry["lang_masks"]) == 6  # BOS + 5 words


def test_extract_camera_metadata_1cam_2cam_and_3cam():
    pytest.importorskip("torch")
    import export_smolvla_onnx  # noqa: E402

    # 1-cam wrist + 2 empty cameras
    cfg_1cam = SimpleNamespace(
        input_features={
            "observation.state": SimpleNamespace(shape=(7,)),
            "observation.images.wrist": SimpleNamespace(shape=(3, 480, 640)),
        },
        empty_cameras=2,
        resize_imgs_with_padding=(512, 512),
    )
    meta_1 = export_smolvla_onnx.extract_camera_metadata(cfg_1cam)
    assert meta_1["camera_keys"] == ["wrist"]
    assert meta_1["feature_camera_keys"] == ["observation.images.wrist"]
    assert meta_1["empty_cameras"] == 2
    assert meta_1["num_cams"] == 3
    assert meta_1["image_size"] == [512, 512]

    # 2-cam base + wrist + 1 empty camera
    cfg_2cam = SimpleNamespace(
        input_features={
            "observation.state": SimpleNamespace(shape=(7,)),
            "observation.images.base": SimpleNamespace(shape=(3, 480, 640)),
            "observation.images.wrist": SimpleNamespace(shape=(3, 480, 640)),
        },
        empty_cameras=1,
        resize_imgs_with_padding=(512, 512),
    )
    meta_2 = export_smolvla_onnx.extract_camera_metadata(cfg_2cam)
    assert meta_2["camera_keys"] == ["base", "wrist"]
    assert meta_2["empty_cameras"] == 1
    assert meta_2["num_cams"] == 3
    assert meta_2["image_size"] == [512, 512]

    # ACT-like config without resize_imgs_with_padding
    cfg_act = SimpleNamespace(
        input_features={
            "observation.state": SimpleNamespace(shape=(11,)),
            "observation.images.base": SimpleNamespace(shape=(3, 480, 640)),
            "observation.images.wrist": SimpleNamespace(shape=(3, 480, 640)),
        },
        empty_cameras=0,
    )
    meta_act = export_smolvla_onnx.extract_camera_metadata(cfg_act)
    assert meta_act["camera_keys"] == ["base", "wrist"]
    assert meta_act["num_cams"] == 2
    assert meta_act["image_size"] == [480, 640]

    # LeRobot 0.7.0 validate_features() injects empty_camera_* into input_features — must NOT double-count!
    cfg_lerobot_1cam = SimpleNamespace(
        input_features={
            "observation.state": SimpleNamespace(shape=(7,)),
            "observation.images.camera1": SimpleNamespace(shape=(3, 256, 256)),
            "observation.images.empty_camera_0": SimpleNamespace(shape=(3, 480, 640)),
            "observation.images.empty_camera_1": SimpleNamespace(shape=(3, 480, 640)),
        },
        empty_cameras=2,
        resize_imgs_with_padding=(512, 512),
    )
    meta_lr1 = export_smolvla_onnx.extract_camera_metadata(cfg_lerobot_1cam)
    assert meta_lr1["camera_keys"] == ["camera1"]
    assert meta_lr1["empty_cameras"] == 2
    assert meta_lr1["num_cams"] == 3


def test_smolvla_trt_build_script_contract():
    pytest.importorskip("torch")
    import export_smolvla_onnx  # noqa: E402

    script = export_smolvla_onnx.render_trt_build_script()
    assert "/usr/src/tensorrt/bin/trtexec" in script
    assert 'PROFILE="${1:-hybrid}"' in script
    assert "--onnx=vision_encoder.onnx --saveEngine=vision_encoder_fp32.engine" in script
    assert "--onnx=vlm_prefix.onnx --saveEngine=vlm_prefix_fp32.engine" in script
    assert "--onnx=denoise_step.onnx --saveEngine=denoise_step_fp16.engine" in script
    assert "--onnx=denoise_step.onnx --saveEngine=denoise_step_fp32.engine" in script
    # DEC-020 Hybrid rule: vision and prefix must NOT pass --fp16
    for line in script.splitlines():
        if "vision_encoder_fp32.engine" in line or "vlm_prefix_fp32.engine" in line:
            assert "--fp16" not in line


def test_act_static_onnx_export_and_ort_parity(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    import export_act_onnx  # noqa: E402
    import export_smolvla_onnx  # noqa: E402

    class TinyMockActModel(torch.nn.Module):
        """Tiny deterministic ACT-like module with Conv2d + LayerNorm + chunk MLP."""

        def __init__(self, state_dim: int = 7, num_cams: int = 2, chunk_size: int = 10, action_dim: int = 7) -> None:
            super().__init__()
            self.chunk_size = chunk_size
            self.action_dim = action_dim
            self.backbone = torch.nn.Sequential(
                torch.nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
                torch.nn.ReLU(),
            )
            in_dim = state_dim + 8 * num_cams
            self.norm = torch.nn.LayerNorm(in_dim)
            self.head = torch.nn.Linear(in_dim, chunk_size * action_dim)

        def forward(self, batch: dict) -> tuple[torch.Tensor, tuple[None, None]]:
            state = batch["observation.state"]
            imgs = batch["observation.images"]
            feats = [self.backbone(im).mean(dim=(2, 3)) for im in imgs]
            fused = torch.cat([state, *feats], dim=-1)
            out = self.head(self.norm(fused)).view(state.shape[0], self.chunk_size, self.action_dim)
            return out, (None, None)

    torch.manual_seed(0)
    mock_act = TinyMockActModel(state_dim=7, num_cams=2, chunk_size=10, action_dim=7).eval()
    wrapper = export_act_onnx.ActStaticWrapper(mock_act, num_cams=2).eval()

    state = torch.randn(1, 7, dtype=torch.float32)
    img0 = torch.randn(1, 3, 32, 32, dtype=torch.float32)
    img1 = torch.randn(1, 3, 32, 32, dtype=torch.float32)

    onnx_path = tmp_path / "act_policy.onnx"
    report = export_act_onnx.export_act_module_to_onnx(
        wrapper,
        state,
        [img0, img1],
        onnx_path,
        opset=17,
        replace_layernorms=True,
    )

    assert onnx_path.is_file()
    assert isinstance(mock_act.norm, export_smolvla_onnx.ExplicitLayerNorm)
    assert report["file"] == "act_policy.onnx"
    assert report["input_names"] == ["state", "image_0", "image_1"]
    assert report["output_names"] == ["actions"]
    assert report["output_shape"] == [1, 10, 7]
    assert report["ort_finite"] is True
    assert report["ort_vs_torch_max_abs_diff"] < 1e-4


def test_act_helpers_class_names_image_norm_and_build_script(tmp_path: Path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("yaml")
    import export_act_onnx  # noqa: E402

    # 1. Auto-detect class names from config/objects.yaml when state_dim = 7 + 4 = 11
    detected = export_act_onnx.detect_class_names(
        tmp_path,
        state_dim=11,
        objects_yaml=REPO_ROOT / "config" / "objects.yaml",
    )
    assert detected == ["screwdriver", "eraser", "glue_stick", "small_block"]

    # 2. No classes when unconditioned 7-D state
    assert export_act_onnx.detect_class_names(tmp_path, state_dim=7) == []

    # 3. class_names.json in checkpoint directory takes precedence
    (tmp_path / "class_names.json").write_text(json.dumps(["eraser", "screwdriver"]), encoding="utf-8")
    assert export_act_onnx.detect_class_names(tmp_path, state_dim=9) == ["eraser", "screwdriver"]

    # 4. Explicit override beats class_names.json
    assert export_act_onnx.detect_class_names(
        tmp_path, state_dim=9, explicit_class_names=["small_block", "glue_stick"]
    ) == ["small_block", "glue_stick"]

    # 5. Image per-channel affine normalization probe
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    raw_batch = {"observation.images.wrist": torch.zeros((3, 8, 8), dtype=torch.float32)}

    def mock_img_preprocess(b: dict) -> dict:
        im = b["observation.images.wrist"].unsqueeze(0)
        return {"observation.images.wrist": (im - mean) / std}

    img_scale, img_bias = export_act_onnx.probe_image_channel_affine(
        mock_img_preprocess, raw_batch, "observation.images.wrist"
    )
    assert np.allclose(img_scale, (1.0 / std).reshape(3).numpy(), atol=1e-5)
    assert np.allclose(img_bias, (-mean / std).reshape(3).numpy(), atol=1e-5)

    # 6. ACT TensorRT build script contract
    script = export_act_onnx.render_act_trt_build_script()
    assert "/usr/src/tensorrt/bin/trtexec" in script
    assert "--onnx=act_policy.onnx --saveEngine=act_policy_fp16.engine" in script
    assert "--fp16" in script
    assert "--onnx=act_policy.onnx --saveEngine=act_policy_fp32.engine" in script
