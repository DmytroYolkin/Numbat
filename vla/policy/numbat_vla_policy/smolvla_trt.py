"""Jetson TensorRT 8.5 / ONNX / callable policy wrappers for SmolVLA and ACT (DEC-020, SYS-03).

Top-level imports are strictly Python stdlib + numpy so this module is importable inside the ROS
container and CI (`tools/ci/pytest_packages.sh`) without torch, tensorrt, onnxruntime, or PIL.
ML/runtime libraries are lazy-imported only when the corresponding execution backend is selected.
Compatible with both Jetson host Python 3.8.10 and Python 3.12+.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

PICK, PLACE = 4, 5  # TaskStatus.PHASE_PICK / PHASE_PLACE

_DEFAULT_PHRASE_ALIASES: Dict[str, str] = {
    "cube": "small block",
    "cubes": "small block",
    "wooden cube": "small block",
    "wooden cubes": "small block",
    "wooden block": "small block",
    "wooden blocks": "small block",
    "block": "small block",
    "blocks": "small block",
    "small blocks": "small block",
    "screw driver": "screwdriver",
    "screw drivers": "screwdriver",
    "screwdrivers": "screwdriver",
    "erasers": "eraser",
    "gluestick": "glue stick",
    "gluesticks": "glue stick",
    "glue sticks": "glue stick",
}


# --------------------------------------------------------------------------- config helpers (DEC-010)


def _find_config_dir(config_dir: Path | str | None = None) -> Path | None:
    if config_dir is not None and str(config_dir):
        p = Path(config_dir)
        return p if p.is_dir() else None
    env = os.environ.get("NUMBAT_CONFIG_DIR", "").strip()
    if env:
        p = Path(env)
        return p if p.is_dir() else None
    repo_cfg = Path(__file__).resolve().parents[3] / "config"
    return repo_cfg if (repo_cfg / "robot.yaml").is_file() else None


def load_carry_pose_rad(config_dir: Path | str | None = None) -> np.ndarray:
    """Load ``arm.carry_pose_deg`` from ``config/robot.yaml`` and return 6 joint angles in radians (DEC-010)."""
    cfg_dir = _find_config_dir(config_dir)
    if cfg_dir is None or not (cfg_dir / "robot.yaml").is_file():
        raise FileNotFoundError(
            "config/robot.yaml not found; pass carry_pose_rad or config_dir (or set NUMBAT_CONFIG_DIR)"
        )
    text = (cfg_dir / "robot.yaml").read_text(encoding="utf-8")
    deg: Any = None
    try:
        import yaml  # optional; lazy so stdlib+numpy-only environments still work

        data = yaml.safe_load(text) or {}
        deg = data.get("arm", {}).get("carry_pose_deg")
    except ImportError:
        m = re.search(r"^\s*carry_pose_deg\s*:\s*\[([^\]]+)\]", text, flags=re.MULTILINE)
        if m:
            deg = [float(part.strip()) for part in m.group(1).split(",") if part.strip()]
    if not isinstance(deg, (list, tuple)) or len(deg) != 6:
        raise ValueError(f"Invalid or TBD arm.carry_pose_deg in {cfg_dir / 'robot.yaml'}: {deg!r}")
    arr = np.radians(np.asarray(deg, dtype=np.float64))
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite arm.carry_pose_deg in {cfg_dir / 'robot.yaml'}")
    return arr


def load_object_synonyms(config_dir: Path | str | None = None) -> Dict[str, List[str]]:
    """Load class name -> synonym phrases from ``config/objects.yaml`` (stdlib-safe fallback if no PyYAML)."""
    cfg_dir = _find_config_dir(config_dir)
    if cfg_dir is None or not (cfg_dir / "objects.yaml").is_file():
        return {}
    text = (cfg_dir / "objects.yaml").read_text(encoding="utf-8")
    out: Dict[str, List[str]] = {}
    try:
        import yaml

        data = yaml.safe_load(text) or {}
        for entry in data.get("classes", []):
            name = str(entry.get("name", "")).strip()
            if not name:
                continue
            terms = [name.replace("_", " ")] + [str(s).strip() for s in entry.get("synonyms", []) if str(s).strip()]
            out[name] = terms
        return out
    except ImportError:
        current_name: Optional[str] = None
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0]
            m_name = re.match(r"^\s*name\s*:\s*([A-Za-z0-9_]+)\s*$", line)
            if m_name:
                current_name = m_name.group(1)
                out.setdefault(current_name, [current_name.replace("_", " ")])
                continue
            m_syn = re.match(r"^\s*synonyms\s*:\s*\[([^\]]*)\]", line)
            if m_syn and current_name is not None:
                syns = [s.strip().strip("\"'") for s in m_syn.group(1).split(",") if s.strip()]
                out[current_name].extend(syns)
        return out


# --------------------------------------------------------------------------- pure-NumPy pre/post helpers


def euler_schedule(num_steps: int) -> List[Tuple[float, float]]:
    """Return ``(timestep, dt)`` pairs matching LeRobot VLAFlowMatching."""
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    dt = -1.0 / float(num_steps)
    return [(1.0 + i * dt, dt) for i in range(num_steps)]


def _resize_rgb_bilinear(img_f32: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize aligning pixel centers (matches PyTorch align_corners=False)."""
    in_h, in_w, _ = img_f32.shape
    if in_h == out_h and in_w == out_w:
        return img_f32.copy()
    y = (np.arange(out_h, dtype=np.float32) + 0.5) * (in_h / float(out_h)) - 0.5
    x = (np.arange(out_w, dtype=np.float32) + 0.5) * (in_w / float(out_w)) - 0.5
    y = np.clip(y, 0.0, float(in_h - 1))
    x = np.clip(x, 0.0, float(in_w - 1))
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]
    row0 = img_f32[y0]
    row1 = img_f32[y1]
    top = row0[:, x0] * (1.0 - wx) + row0[:, x1] * wx
    bot = row1[:, x0] * (1.0 - wx) + row1[:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32, copy=False)


def _validate_rgb_hwc(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected HxWx3 RGB image with positive dims, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) * (1.0 / 255.0)
    if np.issubdtype(arr.dtype, np.floating):
        arr_f = arr.astype(np.float32, copy=False)
        if not np.isfinite(arr_f).all():
            raise ValueError("RGB image contains non-finite values")
        return np.clip(arr_f, 0.0, 1.0)
    raise ValueError(f"Expected uint8 or float RGB image, got dtype {arr.dtype}")


def preprocess_image_512(
    rgb_hwc_uint8: np.ndarray,
    size: int | Tuple[int, int] | Sequence[int] = 512,
) -> np.ndarray:
    """Aspect-preserving pad-to-square preprocessing matching SmolVLA ``resize_with_pad``.

    Pads top/left with black (0 in [0, 1], mapped to -1.0 in [-1, 1]) and returns a contiguous
    ``float32`` tensor of shape ``[1, 3, target_h, target_w]`` scaled to ``[-1.0, 1.0]``.
    """
    if isinstance(size, int):
        target_h, target_w = int(size), int(size)
    else:
        if len(size) != 2:
            raise ValueError(f"size must be an int or (h, w) pair, got {size!r}")
        target_h, target_w = int(size[0]), int(size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"size must be positive, got ({target_h}, {target_w})")

    img_01 = _validate_rgb_hwc(rgb_hwc_uint8)
    cur_h, cur_w, _ = img_01.shape
    ratio = max(cur_w / float(target_w), cur_h / float(target_h))
    resized_h = max(1, min(target_h, int(cur_h / ratio)))
    resized_w = max(1, min(target_w, int(cur_w / ratio)))

    resized = _resize_rgb_bilinear(img_01, resized_h, resized_w)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
    pad_h = target_h - resized_h
    pad_w = target_w - resized_w
    canvas[pad_h : pad_h + resized_h, pad_w : pad_w + resized_w, :] = resized
    chw = np.transpose(canvas, (2, 0, 1))
    scaled = chw * 2.0 - 1.0
    return np.ascontiguousarray(scaled[None, :, :, :], dtype=np.float32)


def preprocess_image_act(
    rgb_hwc_uint8: np.ndarray,
    image_size: Tuple[int, int] | Sequence[int],
    scale: Sequence[float] | None = None,
    bias: Sequence[float] | None = None,
) -> np.ndarray:
    """Resize HxWx3 RGB image to ``image_size`` ``(H, W)`` and apply channel-wise affine normalization."""
    target_h, target_w = int(image_size[0]), int(image_size[1])
    img_01 = _validate_rgb_hwc(rgb_hwc_uint8)
    resized = _resize_rgb_bilinear(img_01, target_h, target_w)
    chw = np.transpose(resized, (2, 0, 1))
    if scale is not None and bias is not None:
        s = np.asarray(scale, dtype=np.float32).reshape(3, 1, 1)
        b = np.asarray(bias, dtype=np.float32).reshape(3, 1, 1)
        chw = chw * s + b
    return np.ascontiguousarray(chw[None, :, :, :], dtype=np.float32)


def prepare_state(
    joints_6: Sequence[float],
    gripper_0_1: float | None,
    meta: Dict[str, Any],
    extra_state: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Build normalized robot state vector and zero-pad to ``max_state_dim`` (default 32 for SmolVLA)."""
    joints = np.asarray(joints_6, dtype=np.float32).reshape(-1)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError(f"Expected 6 finite joint angles, got shape {joints.shape}")

    state_dim = int(meta.get("state_dim", 7))
    max_state_dim = int(meta.get("max_state_dim", state_dim))
    if max_state_dim < state_dim:
        raise ValueError(f"max_state_dim ({max_state_dim}) < state_dim ({state_dim})")

    if state_dim == 6:
        raw = joints
    else:
        if gripper_0_1 is None or not math.isfinite(float(gripper_0_1)):
            raise ValueError(f"Expected finite gripper value in [0, 1], got {gripper_0_1!r}")
        parts = [joints, np.array([float(gripper_0_1)], dtype=np.float32)]
        if extra_state is not None:
            parts.append(np.asarray(extra_state, dtype=np.float32).reshape(-1))
        raw = np.concatenate(parts, axis=0)
        if raw.shape != (state_dim,):
            raise ValueError(f"State vector length {raw.shape[0]} != expected state_dim {state_dim}")

    if "state_scale" in meta and "state_bias" in meta:
        scale = np.asarray(meta["state_scale"], dtype=np.float32).reshape(state_dim)
        bias = np.asarray(meta["state_bias"], dtype=np.float32).reshape(state_dim)
        norm = raw * scale + bias
    else:
        norm = raw

    out = np.zeros((1, max_state_dim), dtype=np.float32)
    out[0, :state_dim] = norm
    return out


# --------------------------------------------------------------------------- prompt & class lookup


def normalize_prompt_text(text: str) -> str:
    """Lowercase, strip surrounding whitespace and trailing punctuation, collapse internal spaces."""
    cleaned = " ".join(str(text).strip().lower().split())
    return cleaned.rstrip(".!?").strip()


def _build_phrase_aliases(
    config_dir: Path | str | None = None,
    extra_aliases: Dict[str, str] | None = None,
) -> Dict[str, str]:
    aliases: Dict[str, str] = dict(_DEFAULT_PHRASE_ALIASES)
    for cls_name, terms in load_object_synonyms(config_dir).items():
        canonical = cls_name.replace("_", " ").lower()
        for term in terms:
            t = normalize_prompt_text(term)
            if t and t != canonical:
                aliases[t] = canonical
    if extra_aliases:
        for k, v in extra_aliases.items():
            aliases[normalize_prompt_text(k)] = normalize_prompt_text(v)
    return aliases


class PromptTable:
    """Pre-tokenized prompt lookup table for zero-tokenizer Jetson runtime (DEC-020)."""

    def __init__(
        self,
        prompts: Dict[str, Dict[str, Any]],
        aliases: Dict[str, str] | None = None,
        config_dir: Path | str | None = None,
    ) -> None:
        if not prompts:
            raise ValueError("PromptTable requires at least one pre-tokenized prompt")
        self._entries: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._normalized: Dict[str, str] = {}
        for key, val in prompts.items():
            toks = np.asarray(val["lang_tokens"], dtype=np.int64).reshape(1, -1)
            masks = np.asarray(val["lang_masks"], dtype=np.bool_).reshape(1, -1)
            if toks.size == 0 or toks.shape != masks.shape:
                raise ValueError(f"Invalid prompt tokens/masks for {key!r}: {toks.shape} vs {masks.shape}")
            self._entries[key] = (np.ascontiguousarray(toks), np.ascontiguousarray(masks))
            self._normalized[normalize_prompt_text(key)] = key

        phrase_aliases = _build_phrase_aliases(config_dir=config_dir, extra_aliases=aliases)
        alias_map: Dict[str, str] = {}
        for src, dst in phrase_aliases.items():
            alias_map[src] = dst
            alias_map.setdefault(dst, dst)
        self._alias_map = alias_map
        if alias_map:
            sorted_keys = sorted(alias_map.keys(), key=len, reverse=True)
            self._alias_regex: Optional[re.Pattern] = re.compile(
                r"\b(?:" + "|".join(re.escape(k) for k in sorted_keys) + r")\b"
            )
        else:
            self._alias_regex = None

    @classmethod
    def from_file(cls, path: Path | str, config_dir: Path | str | None = None) -> "PromptTable":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "prompts" in data and isinstance(data["prompts"], dict):
            prompts = data["prompts"]
            aliases = data.get("aliases")
        elif isinstance(data, dict):
            prompts = data
            aliases = None
        else:
            raise ValueError(f"Invalid prompts.json structure in {path}")
        return cls(prompts, aliases=aliases, config_dir=config_dir)

    @property
    def keys(self) -> List[str]:
        return list(self._entries.keys())

    def resolve_key(self, instruction: str) -> str:
        if instruction in self._entries:
            return instruction
        norm = normalize_prompt_text(instruction)
        if norm in self._normalized:
            return self._normalized[norm]
        if self._alias_regex is not None:
            rewritten = self._alias_regex.sub(lambda m: self._alias_map[m.group(0)], norm)
            if rewritten in self._normalized:
                return self._normalized[rewritten]
        raise KeyError(
            f"Unknown prompt {instruction!r}; available prompts: {sorted(self._entries.keys())}"
        )

    def lookup(self, instruction: str) -> Tuple[np.ndarray, np.ndarray]:
        key = self.resolve_key(instruction)
        toks, masks = self._entries[key]
        return toks.copy(), masks.copy()


def instruction_to_class_onehot(
    instruction: str,
    class_names: Sequence[str],
    config_dir: Path | str | None = None,
) -> np.ndarray:
    """Map an instruction string to a float32 one-hot vector matching ``class_names``."""
    if not class_names:
        return np.zeros((0,), dtype=np.float32)
    norm = normalize_prompt_text(instruction)
    yaml_syns = load_object_synonyms(config_dir)
    # Collect (phrase, class_index) sorted longest phrase first.
    candidates: List[Tuple[str, int]] = []
    for idx, cls_name in enumerate(class_names):
        canonical = cls_name.replace("_", " ").lower()
        phrases = {canonical, cls_name.lower()}
        for term in yaml_syns.get(cls_name, []):
            phrases.add(normalize_prompt_text(term))
        for alias_src, alias_dst in _DEFAULT_PHRASE_ALIASES.items():
            if alias_dst == canonical:
                phrases.add(alias_src)
        for p in phrases:
            if p:
                candidates.append((p, idx))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    for phrase, idx in candidates:
        if re.search(r"\b" + re.escape(phrase) + r"\b", norm):
            vec = np.zeros((len(class_names),), dtype=np.float32)
            vec[idx] = 1.0
            return vec
    raise ValueError(
        f"Instruction {instruction!r} did not match any class in {list(class_names)}"
    )


# --------------------------------------------------------------------------- DoneDetector


class DoneDetector:
    """Episode termination detector for VLA pick/place chunks.

    Tracks executed chunks up to ``max_chunks`` and signals ``done=True, outcome='success'``
    when ``hold_steps`` consecutive chunk endpoints satisfy:
      - PICK: ``min_hold_grip <= gripper <= max_hold_grip`` AND joints within ``carry_tol_rad`` of ``carry_pose_rad``
      - PLACE: ``gripper >= place_open_grip`` AND joints within ``carry_tol_rad`` of ``carry_pose_rad``
    """

    def __init__(
        self,
        carry_pose_rad: Sequence[float] | None = None,
        max_chunks: int = 30,
        min_hold_grip: float = 0.05,
        max_hold_grip: float = 0.85,
        carry_tol_rad: float = 0.15,
        hold_steps: int = 2,
        place_open_grip: float = 0.85,
        config_dir: Path | str | None = None,
    ) -> None:
        if max_chunks <= 0:
            raise ValueError(f"max_chunks must be positive, got {max_chunks}")
        if hold_steps <= 0:
            raise ValueError(f"hold_steps must be positive, got {hold_steps}")
        if carry_pose_rad is None:
            pose = load_carry_pose_rad(config_dir)
        else:
            pose = np.asarray(carry_pose_rad, dtype=np.float64).reshape(-1)
            if pose.shape != (6,) or not np.isfinite(pose).all():
                raise ValueError(f"carry_pose_rad must have 6 finite values, got {carry_pose_rad!r}")
        self.carry_pose_rad = pose
        self.max_chunks = int(max_chunks)
        self.min_hold_grip = float(min_hold_grip)
        self.max_hold_grip = float(max_hold_grip)
        self.carry_tol_rad = float(carry_tol_rad)
        self.hold_steps = int(hold_steps)
        self.place_open_grip = float(place_open_grip)
        self.chunks = 0
        self._hold_streak = 0

    def reset(self) -> None:
        self.chunks = 0
        self._hold_streak = 0

    def update(
        self,
        joints: Sequence[float],
        gripper: float | None,
        phase: int = PICK,
        chunk_positions: np.ndarray | None = None,
        chunk_gripper: np.ndarray | None = None,
    ) -> Tuple[bool, str, str]:
        self.chunks += 1
        if chunk_positions is not None and len(chunk_positions) > 0:
            end_joints = np.asarray(chunk_positions[-1], dtype=np.float64).reshape(6)
        else:
            end_joints = np.asarray(joints, dtype=np.float64).reshape(6)

        if gripper is not None and math.isfinite(float(gripper)):
            grip_val = float(gripper)
        elif chunk_gripper is not None and len(chunk_gripper) > 0:
            grip_val = float(chunk_gripper[-1])
        else:
            grip_val = float("nan")

        max_err = float(np.max(np.abs(end_joints - self.carry_pose_rad)))
        near_carry = max_err <= self.carry_tol_rad
        if phase == PLACE:
            grip_ok = math.isfinite(grip_val) and grip_val >= self.place_open_grip
        else:
            grip_ok = math.isfinite(grip_val) and (self.min_hold_grip <= grip_val <= self.max_hold_grip)

        if near_carry and grip_ok:
            self._hold_streak += 1
        else:
            self._hold_streak = 0

        if self._hold_streak >= self.hold_steps:
            return (
                True,
                "success",
                f"carry hold {self._hold_streak}/{self.hold_steps} (grip={grip_val:.2f}, err={max_err:.3f} rad)",
            )
        if self.chunks >= self.max_chunks:
            return True, "uncertain", f"max_chunks ({self.max_chunks}) reached"
        return False, "", f"chunk {self.chunks}/{self.max_chunks}"


# --------------------------------------------------------------------------- execution backends (lazy ML imports)


def _cast_for_ort(arr: np.ndarray, ort_type: str) -> np.ndarray:
    if "bool" in ort_type:
        return np.ascontiguousarray(arr, dtype=np.bool_)
    if "int64" in ort_type:
        return np.ascontiguousarray(arr, dtype=np.int64)
    if "int32" in ort_type:
        return np.ascontiguousarray(arr, dtype=np.int32)
    if "float16" in ort_type:
        return np.ascontiguousarray(arr, dtype=np.float16)
    return np.ascontiguousarray(arr, dtype=np.float32)


class _TrtRunner:
    """TensorRT 8.5 engine execution wrapper using CUDA torch.Tensor bindings (lazy torch/trt)."""

    def __init__(self, engine_path: Path, runtime: Any, torch_mod: Any, trt_mod: Any) -> None:
        self.path = Path(engine_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {self.path}")
        self._torch = torch_mod
        self.engine = runtime.deserialize_cuda_engine(self.path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Failed to create TensorRT execution context: {self.path}")

        self.inputs: Dict[str, Any] = {}
        self.outputs: Dict[str, Any] = {}
        self._np_dtypes: Dict[str, np.dtype] = {}
        self.binding_ptrs: List[int] = [0] * self.engine.num_bindings

        for idx in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(idx)
            shape = tuple(self.engine.get_binding_shape(idx))
            np_dtype = np.dtype(trt_mod.nptype(self.engine.get_binding_dtype(idx)))
            self._np_dtypes[name] = np_dtype
            host_empty = np.empty(shape, dtype=np_dtype)
            tensor = torch_mod.from_numpy(host_empty).cuda()
            self.binding_ptrs[idx] = int(tensor.data_ptr())
            if self.engine.binding_is_input(idx):
                self.inputs[name] = tensor
            else:
                self.outputs[name] = tensor

    def set_input(self, name: str, array: np.ndarray) -> None:
        tensor = self.inputs[name]
        src = np.ascontiguousarray(array, dtype=self._np_dtypes[name])
        tensor.copy_(self._torch.from_numpy(src).to(device=tensor.device))

    def run(self, stream_handle: int) -> None:
        ok = self.context.execute_async_v2(
            bindings=self.binding_ptrs,
            stream_handle=stream_handle,
        )
        if not ok:
            raise RuntimeError(f"TensorRT execute_async_v2 failed for {self.path.name}")


class _CallableSmolVlaBackend:
    """Injected pure-Python/NumPy stage callables for unit tests."""

    def __init__(self, vision_fn: Callable, prefix_fn: Callable, denoise_fn: Callable) -> None:
        self._vision_fn = vision_fn
        self._prefix_fn = prefix_fn
        self._denoise_fn = denoise_fn

    def run_vision(self, image: np.ndarray) -> np.ndarray:
        return np.asarray(self._vision_fn(image), dtype=np.float32)

    def run_prefix(
        self,
        img_embs: List[np.ndarray],
        img_masks: List[np.ndarray],
        lang_tokens: np.ndarray,
        lang_masks: np.ndarray,
        state: np.ndarray,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        return self._prefix_fn(img_embs, img_masks, lang_tokens, lang_masks, state)

    def run_denoise(
        self,
        x_t: np.ndarray,
        timestep: np.ndarray,
        prefix_pad_masks: np.ndarray,
        past_kv: List[np.ndarray],
    ) -> np.ndarray:
        return np.asarray(self._denoise_fn(x_t, timestep, prefix_pad_masks, past_kv), dtype=np.float32)


class _OnnxSmolVlaBackend:
    """3-stage ONNX Runtime backend for laptop/CI verification (lazy onnxruntime import)."""

    def __init__(
        self,
        model_dir: Path,
        num_cams: int,
        num_layers: int,
        providers: Sequence[str] | None = None,
    ) -> None:
        import onnxruntime as ort  # lazy import (SYS-03)

        provs = list(providers) if providers else ["CPUExecutionProvider"]
        self.num_cams = int(num_cams)
        self.num_layers = int(num_layers)
        self._vision = ort.InferenceSession(str(model_dir / "vision_encoder.onnx"), providers=provs)
        self._prefix = ort.InferenceSession(str(model_dir / "vlm_prefix.onnx"), providers=provs)
        self._denoise = ort.InferenceSession(str(model_dir / "denoise_step.onnx"), providers=provs)
        self._vision_types = {i.name: i.type for i in self._vision.get_inputs()}
        self._prefix_types = {i.name: i.type for i in self._prefix.get_inputs()}
        self._denoise_types = {i.name: i.type for i in self._denoise.get_inputs()}

    def run_vision(self, image: np.ndarray) -> np.ndarray:
        feeds = {"image": _cast_for_ort(image, self._vision_types["image"])}
        return np.asarray(self._vision.run(None, feeds)[0], dtype=np.float32)

    def run_prefix(
        self,
        img_embs: List[np.ndarray],
        img_masks: List[np.ndarray],
        lang_tokens: np.ndarray,
        lang_masks: np.ndarray,
        state: np.ndarray,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        raw: Dict[str, np.ndarray] = {
            "lang_tokens": lang_tokens,
            "lang_masks": lang_masks,
            "state": state,
        }
        for i in range(self.num_cams):
            raw[f"img_emb_{i}"] = img_embs[i]
            raw[f"img_mask_{i}"] = img_masks[i]
        feeds = {name: _cast_for_ort(raw[name], typ) for name, typ in self._prefix_types.items()}
        outputs = self._prefix.run(None, feeds)
        return outputs[0], list(outputs[1:])

    def run_denoise(
        self,
        x_t: np.ndarray,
        timestep: np.ndarray,
        prefix_pad_masks: np.ndarray,
        past_kv: List[np.ndarray],
    ) -> np.ndarray:
        raw: Dict[str, np.ndarray] = {
            "x_t": x_t,
            "timestep": timestep,
            "prefix_pad_masks": prefix_pad_masks,
        }
        for l_idx in range(self.num_layers):
            raw[f"past_k_{l_idx}"] = past_kv[2 * l_idx]
            raw[f"past_v_{l_idx}"] = past_kv[2 * l_idx + 1]
        feeds = {name: _cast_for_ort(raw[name], typ) for name, typ in self._denoise_types.items()}
        return np.asarray(self._denoise.run(None, feeds)[0], dtype=np.float32)


class _TrtSmolVlaBackend:
    """3-stage Jetson TensorRT 8.5 backend (DEC-020 Hybrid default: vision FP32, prefix FP32, denoise FP16)."""

    def __init__(
        self,
        model_dir: Path,
        num_cams: int,
        num_layers: int,
        precision: str = "hybrid",
        engine_files: Dict[str, str] | None = None,
    ) -> None:
        import tensorrt as trt  # lazy import (SYS-03)
        import torch  # lazy import (SYS-03)

        self._torch = torch
        self.num_cams = int(num_cams)
        self.num_layers = int(num_layers)
        denoise_default = "denoise_step_fp16.engine" if precision == "hybrid" else "denoise_step_fp32.engine"
        files = {
            "vision": "vision_encoder_fp32.engine",
            "prefix": "vlm_prefix_fp32.engine",
            "denoise": denoise_default,
        }
        if engine_files:
            files.update(engine_files)

        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self.vision = _TrtRunner(model_dir / files["vision"], self._runtime, torch, trt)
        self.prefix = _TrtRunner(model_dir / files["prefix"], self._runtime, torch, trt)
        self.denoise = _TrtRunner(model_dir / files["denoise"], self._runtime, torch, trt)
        self._x_t_buf = torch.empty(
            tuple(self.denoise.inputs["x_t"].shape), dtype=torch.float32, device="cuda"
        )
        self._t_buf = torch.empty_like(self.denoise.inputs["timestep"])
        torch.cuda.synchronize()

    def run_pipeline(
        self,
        active_images: List[np.ndarray],
        lang_tokens: np.ndarray,
        lang_masks: np.ndarray,
        state: np.ndarray,
        noise: np.ndarray,
        num_steps: int,
    ) -> np.ndarray:
        """Execute full vision -> prefix -> Euler denoise loop resident on GPU without host KV copies."""
        torch = self._torch
        stream = int(torch.cuda.current_stream().cuda_stream)

        for idx, img in enumerate(active_images):
            self.vision.set_input("image", img)
            self.vision.run(stream)
            self.prefix.inputs[f"img_emb_{idx}"].copy_(self.vision.outputs["img_emb"])
            self.prefix.set_input(f"img_mask_{idx}", np.array([True], dtype=np.bool_))

        for idx in range(len(active_images), self.num_cams):
            self.prefix.inputs[f"img_emb_{idx}"].zero_()
            self.prefix.set_input(f"img_mask_{idx}", np.array([False], dtype=np.bool_))

        self.prefix.set_input("lang_tokens", lang_tokens)
        self.prefix.set_input("lang_masks", lang_masks)
        self.prefix.set_input("state", state)
        self.prefix.run(stream)

        self.denoise.inputs["prefix_pad_masks"].copy_(self.prefix.outputs["prefix_pad_masks"])
        for l_idx in range(self.num_layers):
            self.denoise.inputs[f"past_k_{l_idx}"].copy_(self.prefix.outputs[f"past_k_{l_idx}"])
            self.denoise.inputs[f"past_v_{l_idx}"].copy_(self.prefix.outputs[f"past_v_{l_idx}"])

        self._x_t_buf.copy_(torch.from_numpy(np.ascontiguousarray(noise, dtype=np.float32)).cuda())
        for t_val, dt in euler_schedule(num_steps):
            self.denoise.inputs["x_t"].copy_(self._x_t_buf)
            self._t_buf.fill_(float(t_val))
            self.denoise.inputs["timestep"].copy_(self._t_buf)
            self.denoise.run(stream)
            self._x_t_buf.add_(self.denoise.outputs["v_t"].float(), alpha=dt)

        torch.cuda.synchronize()
        return self._x_t_buf.detach().cpu().numpy().astype(np.float32, copy=False)


class _CallableActBackend:
    def __init__(self, fn: Callable) -> None:
        self._fn = fn

    def run(self, state: np.ndarray, images: List[np.ndarray]) -> np.ndarray:
        return np.asarray(self._fn(state, *images), dtype=np.float32)


class _OnnxActBackend:
    def __init__(self, model_dir: Path, num_cams: int, onnx_file: str = "act_policy.onnx", providers: Sequence[str] | None = None) -> None:
        import onnxruntime as ort  # lazy import (SYS-03)

        provs = list(providers) if providers else ["CPUExecutionProvider"]
        self.num_cams = int(num_cams)
        self._session = ort.InferenceSession(str(model_dir / onnx_file), providers=provs)
        self._input_types = {i.name: i.type for i in self._session.get_inputs()}

    def run(self, state: np.ndarray, images: List[np.ndarray]) -> np.ndarray:
        raw: Dict[str, np.ndarray] = {"state": state}
        for i, img in enumerate(images):
            raw[f"image_{i}"] = img
        feeds = {name: _cast_for_ort(raw[name], typ) for name, typ in self._input_types.items()}
        return np.asarray(self._session.run(None, feeds)[0], dtype=np.float32)


class _TrtActBackend:
    def __init__(
        self,
        model_dir: Path,
        num_cams: int,
        precision: str = "fp16",
        engine_file: str | None = None,
    ) -> None:
        import tensorrt as trt  # lazy import (SYS-03)
        import torch  # lazy import (SYS-03)

        self._torch = torch
        self.num_cams = int(num_cams)
        fname = engine_file or ("act_policy_fp16.engine" if precision == "fp16" else "act_policy_fp32.engine")
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._runner = _TrtRunner(model_dir / fname, self._runtime, torch, trt)
        torch.cuda.synchronize()

    def run(self, state: np.ndarray, images: List[np.ndarray]) -> np.ndarray:
        torch = self._torch
        stream = int(torch.cuda.current_stream().cuda_stream)
        self._runner.set_input("state", state)
        for i, img in enumerate(images):
            self._runner.set_input(f"image_{i}", img)
        self._runner.run(stream)
        torch.cuda.synchronize()
        return self._runner.outputs["actions"].detach().cpu().numpy().astype(np.float32, copy=False)


# --------------------------------------------------------------------------- SmolVlaTrtPolicy


def _resolve_model_dir(model_dir: Path | str | None) -> Path:
    if model_dir is not None and str(model_dir):
        return Path(model_dir)
    env = os.environ.get("NUMBAT_VLA_MODEL_DIR", "").strip()
    if env:
        return Path(env)
    raise ValueError("model_dir is required (pass model_dir=... or set NUMBAT_VLA_MODEL_DIR)")


class SmolVlaTrtPolicy:
    """Real PolicyServer wrapper for exported 3-stage SmolVLA TensorRT/ONNX models (DEC-020).

    Conforms to ``numbat_vla_policy.server.PolicyServer``:
      - ``info()``
      - ``reset(goal_id, instruction)``
      - ``infer(obs)``
    """

    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        backend: str | None = None,
        engines: Tuple[Callable, Callable, Callable] | None = None,
        num_steps: int | None = None,
        chunk_steps: int | None = None,
        stride: int = 1,
        dt_s: float | None = None,
        precision: str | None = None,
        seed: int | None = None,
        done_detector: DoneDetector | None = None,
        max_chunks: int = 30,
        carry_pose_rad: Sequence[float] | None = None,
        carry_tol_rad: float = 0.15,
        min_hold_grip: float = 0.05,
        max_hold_grip: float = 0.85,
        hold_steps: int = 2,
        config_dir: Path | str | None = None,
        engine_files: Dict[str, str] | None = None,
        ort_providers: Sequence[str] | None = None,
    ) -> None:
        self.model_dir = _resolve_model_dir(model_dir)
        meta_path = self.model_dir / "export_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"export_meta.json not found in {self.model_dir}")
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

        prompts_name = str(self.meta.get("prompts_file", "prompts.json"))
        prompts_path = self.model_dir / prompts_name
        if not prompts_path.is_file():
            raise FileNotFoundError(f"{prompts_name} not found in {self.model_dir}")
        self.prompt_table = PromptTable.from_file(prompts_path, config_dir=config_dir)

        self.num_cams = int(self.meta["num_cams"])
        self.camera_keys: List[str] = list(self.meta.get("camera_keys") or ["wrist"])
        self.empty_cameras = int(self.meta.get("empty_cameras", max(0, self.num_cams - len(self.camera_keys))))
        if len(self.camera_keys) + self.empty_cameras != self.num_cams:
            self.empty_cameras = self.num_cams - len(self.camera_keys)
        if len(self.camera_keys) <= 0 or len(self.camera_keys) > self.num_cams:
            raise ValueError(
                f"Invalid camera_keys {self.camera_keys!r} for num_cams={self.num_cams}"
            )

        raw_img_size = self.meta.get("image_size", [512, 512])
        self.image_size: Tuple[int, int] = (int(raw_img_size[0]), int(raw_img_size[1]))
        self.num_layers = int(self.meta["num_layers"])
        self.model_chunk_size = int(self.meta["chunk_size"])
        self.action_dim = int(self.meta["action_dim"])
        self.max_action_dim = int(self.meta["max_action_dim"])

        self._action_scale = np.asarray(self.meta["action_scale"], dtype=np.float32).reshape(1, self.action_dim)
        self._action_bias = np.asarray(self.meta["action_bias"], dtype=np.float32).reshape(1, self.action_dim)

        env_num_steps = os.environ.get("NUMBAT_VLA_NUM_STEPS", "").strip()
        resolved_steps = num_steps if num_steps is not None else (int(env_num_steps) if env_num_steps else int(self.meta["num_steps"]))
        if resolved_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {resolved_steps}")
        self.num_steps = int(resolved_steps)

        env_chunk_steps = os.environ.get("NUMBAT_VLA_CHUNK_STEPS", "").strip()
        resolved_chunk = chunk_steps if chunk_steps is not None else (int(env_chunk_steps) if env_chunk_steps else self.model_chunk_size)
        if resolved_chunk <= 0 or resolved_chunk > self.model_chunk_size:
            raise ValueError(f"chunk_steps must be in 1..{self.model_chunk_size}, got {resolved_chunk}")
        self.chunk_steps = int(resolved_chunk)
        self.stride = max(1, int(stride))

        env_dt = os.environ.get("NUMBAT_VLA_DT_S", "").strip()
        self.dt_s = float(dt_s if dt_s is not None else (float(env_dt) if env_dt else 0.1))

        env_seed = os.environ.get("NUMBAT_VLA_SEED", "").strip()
        self._seed: Optional[int] = seed if seed is not None else (int(env_seed) if env_seed else None)
        self._rng = np.random.default_rng(self._seed)

        if done_detector is not None:
            self.done_detector = done_detector
        else:
            self.done_detector = DoneDetector(
                carry_pose_rad=carry_pose_rad,
                max_chunks=max_chunks,
                min_hold_grip=min_hold_grip,
                max_hold_grip=max_hold_grip,
                carry_tol_rad=carry_tol_rad,
                hold_steps=hold_steps,
                config_dir=config_dir,
            )

        resolved_backend = backend or ("callable" if engines is not None else os.environ.get("NUMBAT_VLA_BACKEND", "trt"))
        resolved_precision = precision or os.environ.get("NUMBAT_VLA_PRECISION", "hybrid")
        self.backend_name = resolved_backend

        if resolved_backend == "callable":
            if engines is None or len(engines) != 3:
                raise ValueError("backend='callable' requires engines=(vision_fn, prefix_fn, denoise_fn)")
            self._backend: Any = _CallableSmolVlaBackend(engines[0], engines[1], engines[2])
        elif resolved_backend == "onnx":
            self._backend = _OnnxSmolVlaBackend(
                self.model_dir, num_cams=self.num_cams, num_layers=self.num_layers, providers=ort_providers
            )
        elif resolved_backend == "trt":
            self._backend = _TrtSmolVlaBackend(
                self.model_dir,
                num_cams=self.num_cams,
                num_layers=self.num_layers,
                precision=resolved_precision,
                engine_files=engine_files,
            )
        else:
            raise ValueError(f"Unknown backend {resolved_backend!r}; expected 'trt', 'onnx', or 'callable'")

        self._goal_id = ""
        self._instruction = ""

    @property
    def chunk_size(self) -> int:
        return self.chunk_steps

    @chunk_size.setter
    def chunk_size(self, value: int) -> None:
        v = int(value)
        if v <= 0 or v > self.model_chunk_size:
            raise ValueError(f"chunk_steps must be in 1..{self.model_chunk_size}, got {v}")
        self.chunk_steps = v

    @property
    def max_chunks(self) -> int:
        return self.done_detector.max_chunks

    @max_chunks.setter
    def max_chunks(self, value: int) -> None:
        self.done_detector.max_chunks = max(1, int(value))

    def info(self) -> Dict[str, Any]:
        return {
            "policy": "smolvla_trt",
            "chunk_size": self.chunk_steps,
            "dt_s": self.dt_s,
            "units": "rad",
        }

    def reset(self, goal_id: str, instruction: str) -> None:
        self._goal_id = str(goal_id)
        self._instruction = str(instruction)
        self.done_detector.reset()
        self._rng = np.random.default_rng(self._seed)

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        goal_id = str(obs.get("goal_id", ""))
        instruction = str(obs.get("instruction") or self._instruction)
        if goal_id != self._goal_id:
            self.reset(goal_id, instruction)
        elif instruction and instruction != self._instruction:
            self._instruction = instruction

        if not instruction:
            raise ValueError("observation requires a non-empty instruction")
        lang_tokens, lang_masks = self.prompt_table.lookup(instruction)

        images_dict = obs.get("images") or {}
        active_images: List[np.ndarray] = []
        for idx, cam_key in enumerate(self.camera_keys):
            raw_img = images_dict.get(cam_key)
            if raw_img is None and cam_key.startswith("camera"):
                if len(self.camera_keys) == 1 and "wrist" in images_dict:
                    raw_img = images_dict["wrist"]
                elif len(self.camera_keys) >= 2:
                    fallback_order = ("base", "wrist")
                    if idx < len(fallback_order) and fallback_order[idx] in images_dict:
                        raw_img = images_dict[fallback_order[idx]]
            if raw_img is None:
                raise ValueError(
                    f"observation missing required {cam_key!r} image; provided: {sorted(images_dict.keys())}"
                )
            active_images.append(preprocess_image_512(raw_img, size=self.image_size))

        state = prepare_state(obs["joints"], obs.get("gripper"), self.meta)
        noise = self._rng.standard_normal((1, self.model_chunk_size, self.max_action_dim)).astype(np.float32)

        if hasattr(self._backend, "run_pipeline"):
            x_t = self._backend.run_pipeline(
                active_images=active_images,
                lang_tokens=lang_tokens,
                lang_masks=lang_masks,
                state=state,
                noise=noise,
                num_steps=self.num_steps,
            )
        else:
            img_embs: List[np.ndarray] = []
            img_masks: List[np.ndarray] = []
            for img in active_images:
                img_embs.append(self._backend.run_vision(img))
                img_masks.append(np.array([True], dtype=np.bool_))
            empty_shape = img_embs[0].shape
            for _ in range(self.num_cams - len(active_images)):
                img_embs.append(np.zeros(empty_shape, dtype=np.float32))
                img_masks.append(np.array([False], dtype=np.bool_))

            prefix_pad_masks, past_kv = self._backend.run_prefix(
                img_embs, img_masks, lang_tokens, lang_masks, state
            )
            x_t = noise.copy()
            for t_val, dt in euler_schedule(self.num_steps):
                timestep = np.array([t_val], dtype=np.float32)
                v_t = self._backend.run_denoise(x_t, timestep, prefix_pad_masks, past_kv)
                x_t = (x_t + np.float32(dt) * v_t).astype(np.float32, copy=False)

        raw_actions = x_t[0, : self.chunk_steps, : self.action_dim]
        actions = raw_actions * self._action_scale + self._action_bias
        if not np.isfinite(actions).all():
            raise RuntimeError("SmolVlaTrtPolicy produced non-finite actions")
        if self.stride > 1 and len(actions) > 1:
            sub = actions[:: self.stride]
            if (len(actions) - 1) % self.stride != 0:
                sub = np.vstack([sub, actions[-1:]])
            actions = sub

        positions = actions[:, :6].astype(np.float64)
        if self.action_dim >= 7:
            gripper_seq = np.clip(actions[:, 6], 0.0, 1.0).astype(np.float64)
        else:
            obs_g = obs.get("gripper")
            g_val = float(np.clip(obs_g, 0.0, 1.0)) if (obs_g is not None and math.isfinite(float(obs_g))) else 1.0
            gripper_seq = np.full((len(positions),), g_val, dtype=np.float64)

        phase = int(obs.get("phase") or PICK)
        done, outcome, reason = self.done_detector.update(
            joints=obs["joints"],
            gripper=obs.get("gripper"),
            phase=phase,
            chunk_positions=positions,
            chunk_gripper=gripper_seq,
        )
        return {
            "positions": positions.tolist(),
            "gripper": gripper_seq.tolist(),
            "done": done,
            "outcome": outcome,
            "reason": reason,
        }


# --------------------------------------------------------------------------- ActTrtPolicy


class ActTrtPolicy:
    """Real PolicyServer wrapper for exported ACT TensorRT/ONNX models (with optional class one-hot state)."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        backend: str | None = None,
        engine: Callable | None = None,
        chunk_steps: int | None = None,
        stride: int = 1,
        dt_s: float | None = None,
        precision: str | None = None,
        done_detector: DoneDetector | None = None,
        max_chunks: int = 30,
        carry_pose_rad: Sequence[float] | None = None,
        carry_tol_rad: float = 0.15,
        min_hold_grip: float = 0.05,
        max_hold_grip: float = 0.85,
        hold_steps: int = 2,
        config_dir: Path | str | None = None,
        engine_file: str | None = None,
        ort_providers: Sequence[str] | None = None,
    ) -> None:
        self.model_dir = _resolve_model_dir(model_dir)
        meta_path = self.model_dir / "export_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"export_meta.json not found in {self.model_dir}")
        self.meta: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self._config_dir = config_dir

        self.camera_keys: List[str] = list(self.meta.get("camera_keys") or ["wrist"])
        self.num_cams = len(self.camera_keys)
        raw_img_size = self.meta.get("image_size", [480, 640])
        self.image_size: Tuple[int, int] = (int(raw_img_size[0]), int(raw_img_size[1]))
        self.image_norm: Dict[str, Dict[str, List[float]]] = dict(self.meta.get("image_norm") or {})

        self.model_chunk_size = int(self.meta["chunk_size"])
        self.action_dim = int(self.meta["action_dim"])
        self.class_names: List[str] = list(self.meta.get("class_names") or [])

        self._action_scale = np.asarray(self.meta["action_scale"], dtype=np.float32).reshape(1, self.action_dim)
        self._action_bias = np.asarray(self.meta["action_bias"], dtype=np.float32).reshape(1, self.action_dim)

        env_chunk = os.environ.get("NUMBAT_VLA_CHUNK_STEPS", "").strip()
        default_steps = int(self.meta.get("n_action_steps", self.model_chunk_size))
        resolved_chunk = chunk_steps if chunk_steps is not None else (int(env_chunk) if env_chunk else default_steps)
        if resolved_chunk <= 0 or resolved_chunk > self.model_chunk_size:
            raise ValueError(f"chunk_steps must be in 1..{self.model_chunk_size}, got {resolved_chunk}")
        self.chunk_steps = int(resolved_chunk)
        self.stride = max(1, int(stride))

        env_dt = os.environ.get("NUMBAT_VLA_DT_S", "").strip()
        self.dt_s = float(dt_s if dt_s is not None else (float(env_dt) if env_dt else 0.1))

        if done_detector is not None:
            self.done_detector = done_detector
        else:
            self.done_detector = DoneDetector(
                carry_pose_rad=carry_pose_rad,
                max_chunks=max_chunks,
                min_hold_grip=min_hold_grip,
                max_hold_grip=max_hold_grip,
                carry_tol_rad=carry_tol_rad,
                hold_steps=hold_steps,
                config_dir=config_dir,
            )

        resolved_backend = backend or ("callable" if engine is not None else os.environ.get("NUMBAT_VLA_BACKEND", "trt"))
        resolved_precision = precision or os.environ.get("NUMBAT_VLA_PRECISION", "fp16")
        self.backend_name = resolved_backend

        if resolved_backend == "callable":
            if engine is None:
                raise ValueError("backend='callable' requires engine=callable(state, *images)")
            self._backend: Any = _CallableActBackend(engine)
        elif resolved_backend == "onnx":
            onnx_file = str(self.meta.get("onnx_file", "act_policy.onnx"))
            self._backend = _OnnxActBackend(
                self.model_dir, num_cams=self.num_cams, onnx_file=onnx_file, providers=ort_providers
            )
        elif resolved_backend == "trt":
            self._backend = _TrtActBackend(
                self.model_dir, num_cams=self.num_cams, precision=resolved_precision, engine_file=engine_file
            )
        else:
            raise ValueError(f"Unknown backend {resolved_backend!r}; expected 'trt', 'onnx', or 'callable'")

        self._goal_id = ""
        self._instruction = ""

    @property
    def chunk_size(self) -> int:
        return self.chunk_steps

    @chunk_size.setter
    def chunk_size(self, value: int) -> None:
        v = int(value)
        if v <= 0 or v > self.model_chunk_size:
            raise ValueError(f"chunk_steps must be in 1..{self.model_chunk_size}, got {v}")
        self.chunk_steps = v

    @property
    def max_chunks(self) -> int:
        return self.done_detector.max_chunks

    @max_chunks.setter
    def max_chunks(self, value: int) -> None:
        self.done_detector.max_chunks = max(1, int(value))

    def info(self) -> Dict[str, Any]:
        return {
            "policy": "act_trt",
            "chunk_size": self.chunk_steps,
            "dt_s": self.dt_s,
            "units": "rad",
        }

    def reset(self, goal_id: str, instruction: str) -> None:
        self._goal_id = str(goal_id)
        self._instruction = str(instruction)
        self.done_detector.reset()

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        goal_id = str(obs.get("goal_id", ""))
        instruction = str(obs.get("instruction") or self._instruction)
        if goal_id != self._goal_id:
            self.reset(goal_id, instruction)
        elif instruction and instruction != self._instruction:
            self._instruction = instruction

        extra_state: Optional[np.ndarray] = None
        if self.class_names:
            if not instruction:
                raise ValueError("Class-conditioned ActTrtPolicy requires a non-empty instruction")
            extra_state = instruction_to_class_onehot(instruction, self.class_names, config_dir=self._config_dir)

        state = prepare_state(obs["joints"], obs.get("gripper"), self.meta, extra_state=extra_state)

        images_dict = obs.get("images") or {}
        images: List[np.ndarray] = []
        for cam_key in self.camera_keys:
            raw_img = images_dict.get(cam_key)
            if raw_img is None:
                raise ValueError(
                    f"observation missing required {cam_key!r} image; provided: {sorted(images_dict.keys())}"
                )
            norm_cfg = self.image_norm.get(cam_key) or {}
            images.append(
                preprocess_image_act(
                    raw_img,
                    self.image_size,
                    scale=norm_cfg.get("scale"),
                    bias=norm_cfg.get("bias"),
                )
            )

        actions_norm = self._backend.run(state, images)
        raw_actions = actions_norm[0, : self.chunk_steps, : self.action_dim]
        actions = raw_actions * self._action_scale + self._action_bias
        if not np.isfinite(actions).all():
            raise RuntimeError("ActTrtPolicy produced non-finite actions")
        if self.stride > 1 and len(actions) > 1:
            sub = actions[:: self.stride]
            if (len(actions) - 1) % self.stride != 0:
                sub = np.vstack([sub, actions[-1:]])
            actions = sub

        positions = actions[:, :6].astype(np.float64)
        if self.action_dim >= 7:
            gripper_seq = np.clip(actions[:, 6], 0.0, 1.0).astype(np.float64)
        else:
            obs_g = obs.get("gripper")
            g_val = float(np.clip(obs_g, 0.0, 1.0)) if (obs_g is not None and math.isfinite(float(obs_g))) else 1.0
            gripper_seq = np.full((len(positions),), g_val, dtype=np.float64)

        phase = int(obs.get("phase") or PICK)
        done, outcome, reason = self.done_detector.update(
            joints=obs["joints"],
            gripper=obs.get("gripper"),
            phase=phase,
            chunk_positions=positions,
            chunk_gripper=gripper_seq,
        )
        return {
            "positions": positions.tolist(),
            "gripper": gripper_seq.tolist(),
            "done": done,
            "outcome": outcome,
            "reason": reason,
        }
