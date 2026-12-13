"""Pure stdlib + numpy tests for SmolVlaTrtPolicy, ActTrtPolicy, PromptTable, and DoneDetector (DEC-020)."""
from __future__ import annotations

import ast
import json
import socket
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pytest

from numbat_vla_policy import ipc, smolvla_trt
from numbat_vla_policy.server import PolicyServer
from numbat_vla_policy.smolvla_trt import (
    PICK,
    PLACE,
    ActTrtPolicy,
    DoneDetector,
    PromptTable,
    SmolVlaTrtPolicy,
    instruction_to_class_onehot,
    load_carry_pose_rad,
    prepare_state,
    preprocess_image_512,
)


def _endpoint() -> str:
    if hasattr(socket, "AF_UNIX") and sys.platform != "win32":
        return f"unix://{tempfile.gettempdir()}/numbat_trt_test_{uuid.uuid4().hex[:8]}.sock"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"tcp://127.0.0.1:{port}"


def _write_smolvla_bundle(
    model_dir: Path,
    camera_keys: list[str],
    *,
    num_cams: int = 3,
    num_layers: int = 2,
    num_steps: int = 10,
    chunk_size: int = 50,
    state_dim: int = 7,
    action_dim: int = 7,
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "policy_type": "smolvla",
        "num_cams": num_cams,
        "camera_keys": camera_keys,
        "empty_cameras": num_cams - len(camera_keys),
        "image_size": [512, 512],
        "num_layers": num_layers,
        "num_steps": num_steps,
        "chunk_size": chunk_size,
        "state_dim": state_dim,
        "max_state_dim": 32,
        "state_scale": [2.0] * state_dim,
        "state_bias": [-0.5] * state_dim,
        "action_dim": action_dim,
        "max_action_dim": 32,
        "action_scale": [0.5] * 6 + ([0.25] if action_dim >= 7 else []),
        "action_bias": [0.1, -0.2, -0.5, -0.1, 0.05, -1.0] + ([0.35] if action_dim >= 7 else []),
        "prompts_file": "prompts.json",
    }
    prompts = {
        "schema_version": 1,
        "tokenizer_max_length": 8,
        "prompts": {
            "pick up the screwdriver": {"lang_tokens": [1, 10, 11, 12, 0, 0, 0, 0], "lang_masks": [True, True, True, True, False, False, False, False]},
            "pick up the eraser": {"lang_tokens": [1, 20, 21, 22, 0, 0, 0, 0], "lang_masks": [True, True, True, True, False, False, False, False]},
            "put the glue stick in box 3": {"lang_tokens": [1, 30, 31, 32, 33, 34, 0, 0], "lang_masks": [True, True, True, True, True, True, False, False]},
            "pick up the small block": {"lang_tokens": [1, 40, 41, 42, 43, 0, 0, 0], "lang_masks": [True, True, True, True, True, False, False, False]},
        },
    }
    (model_dir / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (model_dir / "prompts.json").write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    return model_dir


def test_no_ml_libraries_imported_at_top_level():
    """SYS-03: smolvla_trt must only import stdlib + numpy at module top level."""
    forbidden = {"torch", "tensorrt", "onnxruntime", "lerobot", "transformers", "peft", "PIL", "yaml"}
    source = Path(smolvla_trt.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_imports = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])
    assert not (top_imports & forbidden), f"Forbidden top-level imports: {top_imports & forbidden}"


def test_preprocess_image_512_letterbox_shape_dtype_range():
    # 1. Landscape 480x640 -> resized 384x512, top 128 rows padded to -1.0
    rgb = np.full((480, 640, 3), 255, dtype=np.uint8)
    out = preprocess_image_512(rgb, size=512)
    assert out.shape == (1, 3, 512, 512)
    assert out.dtype == np.float32
    assert float(out.min()) >= -1.0 and float(out.max()) <= 1.0
    assert np.allclose(out[:, :, :128, :], -1.0, atol=1e-6)
    assert np.allclose(out[:, :, 128:, :], 1.0, atol=1e-6)

    # 2. Portrait 640x480 -> resized 512x384, left 128 cols padded to -1.0
    tall = np.full((640, 480, 3), 255, dtype=np.uint8)
    out_tall = preprocess_image_512(tall, size=512)
    assert out_tall.shape == (1, 3, 512, 512)
    assert np.allclose(out_tall[:, :, :, :128], -1.0, atol=1e-6)
    assert np.allclose(out_tall[:, :, :, 128:], 1.0, atol=1e-6)

    # 3. Square black image -> all -1.0; channel values preserved
    rgb_grad = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb_grad[:, :, 0] = 255  # red -> +1.0
    rgb_grad[:, :, 1] = 0    # green -> -1.0
    out_grad = preprocess_image_512(rgb_grad, size=64)
    assert np.allclose(out_grad[0, 0], 1.0, atol=1e-6)
    assert np.allclose(out_grad[0, 1], -1.0, atol=1e-6)

    # 4. Invalid shapes rejected
    with pytest.raises(ValueError, match="HxWx3"):
        preprocess_image_512(np.zeros((64, 64), dtype=np.uint8))


def test_prepare_state_normalizes_and_pads():
    meta = {
        "state_dim": 7,
        "max_state_dim": 32,
        "state_scale": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 10.0],
        "state_bias": [1.0, -1.0, 0.0, 0.5, -0.5, 0.25, -5.0],
    }
    joints = [0.5, -0.5, 0.25, 0.0, 1.0, -0.25]
    state = prepare_state(joints, 0.6, meta)
    assert state.shape == (1, 32)
    assert state.dtype == np.float32
    expected = np.array([2.0, -2.0, 0.5, 0.5, 1.5, -0.25, 1.0], dtype=np.float32)
    assert np.allclose(state[0, :7], expected, atol=1e-6)
    assert np.all(state[0, 7:] == 0.0)

    with pytest.raises(ValueError, match="6 finite"):
        prepare_state([0.0] * 5, 0.5, meta)
    with pytest.raises(ValueError, match="gripper"):
        prepare_state([0.0] * 6, float("nan"), meta)


def test_prompt_lookup_exact_normalized_alias_and_unknown(tmp_path: Path):
    _write_smolvla_bundle(tmp_path, ["wrist"])
    table = PromptTable.from_file(tmp_path / "prompts.json")

    # Exact match
    assert table.resolve_key("pick up the small block") == "pick up the small block"
    toks, masks = table.lookup("pick up the small block")
    assert toks.shape == (1, 8) and toks.dtype == np.int64
    assert masks.shape == (1, 8) and masks.dtype == np.bool_
    assert toks[0, 1] == 40

    # Normalized case/whitespace/punctuation match
    assert table.resolve_key("  Pick Up The   Eraser! ") == "pick up the eraser"

    # Synonym/alias normalization ("cube" -> "small block", "gluestick" -> "glue stick")
    assert table.resolve_key("pick up the cube") == "pick up the small block"
    assert table.resolve_key("Pick up the wooden cube.") == "pick up the small block"
    assert table.resolve_key("put the gluestick in box 3") == "put the glue stick in box 3"

    # Unknown prompt raises KeyError
    with pytest.raises(KeyError, match="Unknown prompt"):
        table.lookup("fly to the moon")


def test_smolvla_trt_policy_1cam_and_2cam_and_num_steps(tmp_path: Path):
    # --- 1-cam wrist mode with num_steps=5 and chunk_steps=25 ---
    dir_1cam = _write_smolvla_bundle(tmp_path / "m1", ["wrist"], num_cams=3, num_layers=2, num_steps=10, chunk_size=50)
    calls_1: dict[str, list] = {"vision": [], "prefix_masks": [], "timesteps": []}

    def vision_fn(img: np.ndarray) -> np.ndarray:
        assert img.shape == (1, 3, 512, 512) and img.dtype == np.float32
        calls_1["vision"].append(img)
        return np.ones((1, 4, 8), dtype=np.float32) * float(img.mean())

    def prefix_fn(img_embs, img_masks, lang_tokens, lang_masks, state):
        assert len(img_embs) == 3 and len(img_masks) == 3
        assert state.shape == (1, 32)
        calls_1["prefix_masks"].append([bool(m[0]) for m in img_masks])
        # Empty camera embeddings must be zeroed
        assert np.all(img_embs[1] == 0.0) and np.all(img_embs[2] == 0.0)
        return np.ones((1, 20), dtype=np.bool_), [np.zeros((1, 1, 20, 4), dtype=np.float32)] * 4

    def denoise_fn(x_t, timestep, prefix_pad_masks, past_kv):
        assert x_t.shape == (1, 50, 32)
        assert len(past_kv) == 4
        calls_1["timesteps"].append(float(timestep[0]))
        # Constant velocity 2.0 -> 5 Euler steps of dt=-0.2 shift x_t by -2.0
        return np.full_like(x_t, 2.0)

    policy_1 = SmolVlaTrtPolicy(
        dir_1cam,
        engines=(vision_fn, prefix_fn, denoise_fn),
        num_steps=5,
        chunk_steps=25,
        seed=7,
        carry_pose_rad=[0.0] * 6,
    )
    assert policy_1.info() == {"policy": "smolvla_trt", "chunk_size": 25, "dt_s": 0.1, "units": "rad"}

    obs_1 = {
        "goal_id": "g1",
        "phase": PICK,
        "instruction": "pick up the cube",
        "joints": [0.0] * 6,
        "gripper": 1.0,
        "images": {"wrist": np.full((120, 160, 3), 128, dtype=np.uint8)},
    }
    out_1 = policy_1.infer(obs_1)
    assert len(calls_1["vision"]) == 1
    assert calls_1["prefix_masks"] == [[True, False, False]]
    assert calls_1["timesteps"] == pytest.approx([1.0, 0.8, 0.6, 0.4, 0.2])
    assert len(out_1["positions"]) == 25 and len(out_1["positions"][0]) == 6
    assert len(out_1["gripper"]) == 25
    assert all(0.0 <= g <= 1.0 for g in out_1["gripper"])
    assert out_1["done"] is False

    # Check exact Euler math: x_final = noise + 5 * (-0.2) * 2.0 = noise - 2.0
    expected_noise = np.random.default_rng(7).standard_normal((1, 50, 32)).astype(np.float32)
    expected_raw = (expected_noise - 2.0)[0, :25, :7]
    expected_pos = expected_raw[:, :6] * 0.5 + np.array([0.1, -0.2, -0.5, -0.1, 0.05, -1.0])
    assert np.allclose(np.asarray(out_1["positions"]), expected_pos, atol=1e-5)

    # --- 2-cam base + wrist mode with num_steps=10 ---
    dir_2cam = _write_smolvla_bundle(tmp_path / "m2", ["base", "wrist"], num_cams=3, num_layers=2, num_steps=10)
    calls_2: dict[str, list] = {"vision": [], "prefix_masks": [], "timesteps": []}

    def vision_fn2(img: np.ndarray) -> np.ndarray:
        calls_2["vision"].append(float(img.mean()))
        return np.ones((1, 4, 8), dtype=np.float32)

    def prefix_fn2(img_embs, img_masks, lang_tokens, lang_masks, state):
        calls_2["prefix_masks"].append([bool(m[0]) for m in img_masks])
        assert np.all(img_embs[2] == 0.0)
        return np.ones((1, 20), dtype=np.bool_), [np.zeros((1, 1, 20, 4), dtype=np.float32)] * 4

    def denoise_fn2(x_t, timestep, prefix_pad_masks, past_kv):
        calls_2["timesteps"].append(float(timestep[0]))
        return np.zeros_like(x_t)

    policy_2 = SmolVlaTrtPolicy(
        dir_2cam,
        engines=(vision_fn2, prefix_fn2, denoise_fn2),
        num_steps=10,
        seed=0,
        carry_pose_rad=[0.0] * 6,
    )
    # Missing base image must fail clearly
    with pytest.raises(ValueError, match="missing required 'base'"):
        policy_2.infer(obs_1)

    obs_2 = {
        **obs_1,
        "images": {
            "base": np.zeros((120, 160, 3), dtype=np.uint8),
            "wrist": np.full((120, 160, 3), 255, dtype=np.uint8),
        },
    }
    out_2 = policy_2.infer(obs_2)
    assert len(calls_2["vision"]) == 2
    assert calls_2["prefix_masks"] == [[True, True, False]]
    assert len(calls_2["timesteps"]) == 10
    assert calls_2["timesteps"][0] == pytest.approx(1.0)
    assert calls_2["timesteps"][-1] == pytest.approx(0.1)
    assert len(out_2["positions"]) == 50


def test_done_detector_pick_place_and_max_chunks():
    # Loads real carry_pose_deg from config/robot.yaml (DEC-010)
    carry = load_carry_pose_rad()
    assert np.allclose(carry, np.radians([9.9, -15, -56, -10, 4, -126.7]), atol=1e-6)

    det = DoneDetector(max_chunks=5, min_hold_grip=0.05, max_hold_grip=0.85, carry_tol_rad=0.15, hold_steps=2)
    far = carry + 0.5

    # Open gripper near carry -> not holding
    assert det.update(carry, gripper=0.95, phase=PICK)[:2] == (False, "")
    # Closed empty gripper (< min_hold_grip) -> missed object
    assert det.update(carry, gripper=0.01, phase=PICK)[:2] == (False, "")
    # Holding gripper + near carry (1st chunk) -> streak=1, not done yet
    assert det.update(carry + 0.05, gripper=0.40, phase=PICK)[:2] == (False, "")
    # Interrupted by pose far from carry -> streak resets
    assert det.update(far, gripper=0.40, phase=PICK)[:2] == (False, "")
    # Max chunks reached without success -> done=True, outcome="uncertain"
    done, outcome, reason = det.update(far, gripper=0.40, phase=PICK)
    assert done is True and outcome == "uncertain" and "max_chunks" in reason

    # Reset and verify 2 consecutive hold steps -> success
    det.reset()
    assert det.update(carry + 0.05, gripper=0.45, phase=PICK)[:2] == (False, "")
    done, outcome, _ = det.update(carry - 0.05, gripper=0.42, phase=PICK)
    assert done is True and outcome == "success"

    # Place completion: near carry + gripper open for 2 consecutive chunks -> success
    det.reset()
    assert det.update(carry, gripper=0.95, phase=PLACE)[:2] == (False, "")
    done, outcome, _ = det.update(carry, gripper=0.98, phase=PLACE)
    assert done is True and outcome == "success"


def test_policy_server_ipc_roundtrip_smolvla_and_act(tmp_path: Path):
    # --- 1. PolicyServer + SmolVlaTrtPolicy roundtrip ---
    carry = load_carry_pose_rad()
    smol_dir = _write_smolvla_bundle(tmp_path / "smol", ["wrist"], num_cams=3, num_layers=1, num_steps=5, chunk_size=10)
    # Configure scale/bias so zero x_t maps directly to carry pose + gripper 0.4
    meta_path = smol_dir / "export_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["action_scale"] = [0.0] * 7
    meta["action_bias"] = [*carry.tolist(), 0.4]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    smol_policy = SmolVlaTrtPolicy(
        smol_dir,
        engines=(
            lambda img: np.zeros((1, 4, 8), dtype=np.float32),
            lambda embs, masks, tok, lmask, st: (np.ones((1, 16), dtype=np.bool_), [np.zeros((1, 1, 16, 4), dtype=np.float32)] * 2),
            lambda x_t, t, pmask, kv: np.zeros_like(x_t),
        ),
        num_steps=5,
        hold_steps=2,
        seed=0,
    )
    srv = PolicyServer(smol_policy, _endpoint())
    srv.start()
    try:
        client = ipc.Client(srv.endpoint)
        info, _ = client.request({"type": "info"})
        assert info["policy"] == "smolvla_trt" and info["chunk_size"] == 10 and info["units"] == "rad"
        assert client.request({"type": "reset", "goal_id": "g1", "instruction": "pick up the cube"})[0]["type"] == "ok"

        wrist = np.full((60, 80, 3), 100, dtype=np.uint8)
        header = {
            "type": "infer",
            "goal_id": "g1",
            "phase": PICK,
            "instruction": "pick up the cube",
            "joints": carry.tolist(),
            "gripper": 0.4,
            "image_stamps_ns": {"wrist": 1000},
        }
        r1, _ = client.request(header, {"wrist": wrist})
        assert r1["type"] == "chunk" and len(r1["positions"]) == 10 and r1["done"] is False
        assert np.allclose(r1["positions"][-1], carry, atol=1e-5)

        r2, _ = client.request(header, {"wrist": wrist})
        assert r2["done"] is True and r2["outcome"] == "success"

        # Unknown prompt returns IPCError without killing server
        with pytest.raises(ipc.IPCError, match="Unknown prompt"):
            client.request({**header, "goal_id": "g2", "instruction": "launch rocket"}, {"wrist": wrist})
        assert client.request({"type": "info"})[0]["policy"] == "smolvla_trt"
        client.close()
    finally:
        srv.stop()

    # --- 2. PolicyServer + class-conditioned ActTrtPolicy roundtrip ---
    act_dir = tmp_path / "act"
    act_dir.mkdir()
    classes = ["screwdriver", "eraser", "glue_stick", "small_block"]
    assert np.array_equal(instruction_to_class_onehot("pick up the cube", classes), np.array([0, 0, 0, 1], dtype=np.float32))
    act_meta = {
        "policy_type": "act",
        "num_cams": 2,
        "camera_keys": ["base", "wrist"],
        "image_size": [64, 64],
        "image_norm": {
            "base": {"scale": [1.0, 1.0, 1.0], "bias": [0.0, 0.0, 0.0]},
            "wrist": {"scale": [2.0, 2.0, 2.0], "bias": [-1.0, -1.0, -1.0]},
        },
        "state_dim": 11,
        "state_scale": [1.0] * 11,
        "state_bias": [0.0] * 11,
        "action_dim": 7,
        "action_scale": [1.0] * 7,
        "action_bias": [0.0] * 7,
        "chunk_size": 20,
        "n_action_steps": 12,
        "class_names": classes,
    }
    (act_dir / "export_meta.json").write_text(json.dumps(act_meta, indent=2), encoding="utf-8")

    seen_states: list[np.ndarray] = []

    def mock_act_engine(state: np.ndarray, base_img: np.ndarray, wrist_img: np.ndarray) -> np.ndarray:
        assert state.shape == (1, 11)
        assert base_img.shape == (1, 3, 64, 64) and wrist_img.shape == (1, 3, 64, 64)
        seen_states.append(state.copy())
        chunk = np.zeros((1, 20, 7), dtype=np.float32)
        chunk[0, :, :6] = carry.astype(np.float32)
        chunk[0, :, 6] = 0.5
        return chunk

    act_policy = ActTrtPolicy(act_dir, engine=mock_act_engine, hold_steps=1)
    srv_act = PolicyServer(act_policy, _endpoint())
    srv_act.start()
    try:
        client = ipc.Client(srv_act.endpoint)
        info, _ = client.request({"type": "info"})
        assert info["policy"] == "act_trt" and info["chunk_size"] == 12 and info["units"] == "rad"
        r, _ = client.request(
            {
                "type": "infer",
                "goal_id": "a1",
                "phase": PICK,
                "instruction": "pick up the cube",
                "joints": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                "gripper": 0.4,
                "image_stamps_ns": {"base": 1, "wrist": 2},
            },
            {
                "base": np.zeros((48, 64, 3), dtype=np.uint8),
                "wrist": np.full((48, 64, 3), 255, dtype=np.uint8),
            },
        )
        assert r["type"] == "chunk" and len(r["positions"]) == 12
        assert r["done"] is True and r["outcome"] == "success"
        # Verify class one-hot for "small_block" ("cube") is [0, 0, 0, 1] at indices 7..11
        assert np.allclose(seen_states[0][0, 7:11], [0.0, 0.0, 0.0, 1.0])
        client.close()
    finally:
        srv_act.stop()
