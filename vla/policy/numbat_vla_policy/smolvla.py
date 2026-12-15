"""SmolVLA policy wrapper for numbat_vla_policy.server (SYS-03).

Keeps ML dependencies (torch, lerobot) lazy-imported so ``numbat_vla_policy`` stays importable
in ROS/CPU-only environments without PyTorch installed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch Tensor or array-like to a detached float numpy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value, dtype=float)


def _format_image(img: np.ndarray) -> np.ndarray:
    """Validate HxWx3 uint8 RGB image and convert to CHW float32 in [0, 1]."""
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"expected HxWx3 uint8 image, got shape={arr.shape} dtype={arr.dtype}")
    return np.transpose(arr, (2, 0, 1)).astype(np.float32) / 255.0


class SmolVlaPolicy:
    """Loads a LeRobot 0.7.0 SmolVLA (full or LoRA) checkpoint and serves action chunks."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        *,
        device: str | None = None,
        dt_s: float = 0.1,
        max_chunks: int = 20,
        chunk_steps: int | None = None,
        stride: int = 1,
        _policy: Any = None,
        _preprocessor: Any = None,
        _postprocessor: Any = None,
    ) -> None:
        self.dt_s = float(dt_s)
        self.max_chunks = int(max_chunks)
        self.stride = max(1, int(stride))
        self.goal_id = ""
        self.instruction = ""
        self.count = 0
        self._torch = None

        if _policy is not None:
            self._policy = _policy
            self._preprocessor = _preprocessor if _preprocessor is not None else (lambda batch: batch)
            self._postprocessor = _postprocessor if _postprocessor is not None else (lambda act: act)
            self.checkpoint_path = str(checkpoint_path or "injected")
            self.device = device or "cpu"
        else:
            raw_path = checkpoint_path or os.environ.get("NUMBAT_VLA_CHECKPOINT")
            if not raw_path:
                raise ValueError(
                    "SmolVlaPolicy requires --checkpoint <pretrained_model_dir> or NUMBAT_VLA_CHECKPOINT"
                )
            ckpt = Path(raw_path).expanduser().resolve()
            if not ckpt.is_dir():
                raise FileNotFoundError(f"Checkpoint directory not found: {ckpt}")
            self.checkpoint_path = str(ckpt)
            self._policy, self._preprocessor, self._postprocessor, self.device, self._torch = (
                self._load_lerobot(ckpt, device)
            )

        base = self._policy.get_base_model() if hasattr(self._policy, "get_base_model") else self._policy
        cfg = getattr(base, "config", None)
        default_steps = getattr(cfg, "n_action_steps", None) or getattr(cfg, "chunk_size", None) or 50
        self.chunk_size = int(chunk_steps if chunk_steps is not None else default_steps)

    @staticmethod
    def _load_lerobot(ckpt: Path, device: str | None):
        import torch  # noqa: PLC0415
        from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: PLC0415

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        policy_cfg = PreTrainedConfig.from_pretrained(str(ckpt))
        policy_cfg.device = dev
        policy_cls = get_policy_class(policy_cfg.type)

        if (ckpt / "adapter_config.json").is_file():
            from peft import PeftConfig, PeftModel  # noqa: PLC0415

            peft_cfg = PeftConfig.from_pretrained(str(ckpt))
            base_path = peft_cfg.base_model_name_or_path or policy_cfg.pretrained_path
            if not base_path:
                raise ValueError(f"No base_model_name_or_path found in {ckpt / 'adapter_config.json'}")
            base_policy = policy_cls.from_pretrained(str(base_path), config=policy_cfg)
            policy = PeftModel.from_pretrained(base_policy, str(ckpt), config=peft_cfg, is_trainable=False)
            if hasattr(policy, "merge_and_unload"):
                policy = policy.merge_and_unload()
        else:
            policy = policy_cls.from_pretrained(str(ckpt), config=policy_cfg)

        policy.to(dev)
        policy.eval()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=str(ckpt),
            preprocessor_overrides={"device_processor": {"device": dev}},
        )
        return policy, preprocessor, postprocessor, dev, torch

    def info(self) -> dict[str, Any]:
        return {
            "policy": "smolvla",
            "chunk_size": self.chunk_size,
            "dt_s": self.dt_s,
            "units": "rad",
        }

    def reset(self, goal_id: str, instruction: str) -> None:
        self.goal_id = goal_id
        self.instruction = instruction
        self.count = 0
        if hasattr(self._policy, "reset"):
            self._policy.reset()

    def _build_batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        joints = np.asarray(obs["joints"], dtype=np.float32)
        if joints.shape != (6,):
            raise ValueError(f"observation needs 6 joint angles, got shape={joints.shape}")
        gripper = float(obs["gripper"])
        state = np.concatenate([joints, np.array([gripper], dtype=np.float32)])

        images = obs.get("images") or {}
        if "wrist" not in images or images["wrist"] is None:
            raise ValueError("observation needs a 'wrist' image HxWx3 uint8")
        wrist_chw = _format_image(images["wrist"])

        batch: dict[str, Any] = {
            "observation.state": state,
            "observation.images.wrist": wrist_chw,
            "task": obs.get("instruction") or self.instruction or "",
        }
        if images.get("base") is not None:
            batch["observation.images.base"] = _format_image(images["base"])

        if self._torch is not None:
            for k in ("observation.state", "observation.images.wrist", "observation.images.base"):
                if k in batch:
                    batch[k] = self._torch.from_numpy(batch[k]).unsqueeze(0).to(self.device)
        return batch

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        if obs.get("goal_id") != self.goal_id:
            self.reset(obs.get("goal_id", ""), obs.get("instruction", ""))

        batch = self._build_batch(obs)
        batch = self._preprocessor(batch)

        if self._torch is not None:
            with self._torch.inference_mode():
                if self.device.startswith("cuda"):
                    with self._torch.autocast("cuda", dtype=self._torch.bfloat16):
                        chunk = self._policy.predict_action_chunk(batch)
                else:
                    chunk = self._policy.predict_action_chunk(batch)
        else:
            chunk = self._policy.predict_action_chunk(batch)

        chunk = self._postprocessor(chunk)
        arr = _to_numpy(chunk)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != 7:
            raise ValueError(f"expected action chunk shape (N, 7), got {arr.shape}")

        arr = arr[: self.chunk_size]
        if self.stride > 1:
            sub = arr[:: self.stride]
            if len(arr) > 1 and (len(arr) - 1) % self.stride != 0:
                sub = np.vstack([sub, arr[-1:]])
            arr = sub
        positions = arr[:, :6].tolist()
        gripper = np.clip(arr[:, 6], 0.0, 1.0).tolist()

        self.count += 1
        done = self.max_chunks > 0 and self.count >= self.max_chunks
        return {
            "positions": positions,
            "gripper": gripper,
            "done": done,
            "outcome": "success" if done else "",
            "reason": f"smolvla chunk {self.count}",
        }
