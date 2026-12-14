#!/usr/bin/env python3
"""Multi-model pick training suite for Numbat (SmolVLA 1-cam, SmolVLA 2-cam, ACT, X-VLA).

Runs inside the pinned VLA training environment (``vla/env/train``, ``--extra cu126`` on GPU).

Supported model presets:
  * ``smolvla_1cam``: ``lerobot/smolvla_base`` (pinned commit from ``vla/env/smoke.py``), LoRA r=16/alpha=16,
    wrist -> camera1, ``empty_cameras=2``, batch 16, bf16, ``load_vlm_weights=False``, pyav.
  * ``smolvla_2cam``: ``lerobot/smolvla_base`` (pinned commit), LoRA r=16/alpha=16,
    base -> camera1 & wrist -> camera2, ``empty_cameras=1``, batch 16, bf16, ``load_vlm_weights=False``, pyav.
  * ``act`` (plus ``act_1cam`` / ``act_2cam``): LeRobot ``ACTPolicy`` (``chunk_size=50``, ``n_action_steps=50``,
    ``dim_model=512``, ``vision_backbone=resnet18``, batch 16), with automatic class-conditioned state preparation
    (appending a normalized one-hot class vector to ``observation.state`` while keeping 7-D ``action`` intact).
  * ``xvla``: LeRobot ``XVLAPolicy`` (configurable ``--xvla-path``, LoRA r=16, batch 4, bf16 to fit 8 GB VRAM)
    with capability probing and optional post-train quantization handoff (``--quantize-xvla-bits 4``).

Examples:
    python vla/train/train_models.py --models all --data-root datasets/pick-train --val-root datasets/pick-val \\
        --output-dir outputs/pick-suite --dry-run
    python vla/train/train_models.py --models smolvla_1cam,act --data-root datasets/pick-train \\
        --val-root datasets/pick-val --output-dir outputs/pick-suite --steps 3000
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_MODELS: tuple[str, ...] = ("smolvla_1cam", "smolvla_2cam", "act", "xvla")
DEFAULT_REPO_ID = "numbat/local-demonstrations"
DEFAULT_XVLA_PATH = "lerobot/xvla-base"


def _load_smoke_pins() -> tuple[str, str]:
    """Read pinned SmolVLA repo and revision from ``vla/env/smoke.py`` without importing ML libraries."""
    smoke_path = REPO_ROOT / "vla" / "env" / "smoke.py"
    if smoke_path.is_file():
        spec = importlib.util.spec_from_file_location("_numbat_env_smoke", smoke_path)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return str(mod.MODEL_REPO), str(mod.MODEL_REVISION)
    return "lerobot/smolvla_base", "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"


SMOLVLA_REPO, SMOLVLA_REVISION = _load_smoke_pins()


def _resolve_config_dir(config_dir: Path | str | None = None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    env_dir = os.environ.get("NUMBAT_CONFIG_DIR")
    if env_dir:
        return Path(env_dir)
    return REPO_ROOT / "config"


def load_model_registry(config_dir: Path | str | None = None) -> dict[str, Any]:
    """Load ``config/models.yaml`` (DEC-010)."""
    path = _resolve_config_dir(config_dir) / "models.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_object_classes(config_dir: Path | str | None = None) -> list[str]:
    """Load canonical object class names from ``config/objects.yaml`` (DEC-010)."""
    path = _resolve_config_dir(config_dir) / "objects.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [str(entry["name"]) for entry in data["classes"]]


def _load_objects_catalog(config_dir: Path | str | None = None) -> list[dict[str, Any]]:
    path = _resolve_config_dir(config_dir) / "objects.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return list(data["classes"])


def _configured_hf_id(model_key: str, default: str, config_dir: Path | str | None = None) -> str:
    try:
        models_cfg = load_model_registry(config_dir)
        for cand in models_cfg.get("vla", {}).get("candidates", []):
            if cand.get("name") == model_key:
                hf_id = cand.get("hf_id")
                if isinstance(hf_id, str) and hf_id and hf_id != "TBD":
                    return hf_id
    except (OSError, KeyError, TypeError):
        pass
    return default


@dataclass(frozen=True)
class ModelPreset:
    """Declarative training preset for a Numbat manipulation policy."""

    name: str
    policy_type: str
    policy_repo: str | None
    policy_revision: str | None
    use_lora: bool
    default_batch_size: int
    mixed_precision: str | None
    rename_map: dict[str, str] = field(default_factory=dict)
    empty_cameras: int | None = None
    load_vlm_weights: bool | None = None
    cameras: tuple[str, ...] = ("wrist",)
    policy_kwargs: dict[str, Any] = field(default_factory=dict)
    requires_class_conditioning: bool = False
    lora_target_modules: str | None = None
    notes: str = ""


def _build_presets() -> dict[str, ModelPreset]:
    smol_repo = _configured_hf_id("smolvla", SMOLVLA_REPO)
    xvla_repo = _configured_hf_id("xvla", DEFAULT_XVLA_PATH)
    act_common = {
        "chunk_size": 50,
        "n_action_steps": 50,
        "dim_model": 512,
        "vision_backbone": "resnet18",
    }
    return {
        "smolvla_1cam": ModelPreset(
            name="smolvla_1cam",
            policy_type="smolvla",
            policy_repo=smol_repo,
            policy_revision=SMOLVLA_REVISION,
            use_lora=True,
            default_batch_size=16,
            mixed_precision="bf16",
            rename_map={"observation.images.wrist": "observation.images.camera1"},
            empty_cameras=2,
            load_vlm_weights=False,
            cameras=("wrist",),
            notes="SmolVLA 450M LoRA fine-tuning with wrist camera only (camera1) and 2 empty cameras.",
        ),
        "smolvla_2cam": ModelPreset(
            name="smolvla_2cam",
            policy_type="smolvla",
            policy_repo=smol_repo,
            policy_revision=SMOLVLA_REVISION,
            use_lora=True,
            default_batch_size=16,
            mixed_precision="bf16",
            rename_map={
                "observation.images.base": "observation.images.camera1",
                "observation.images.wrist": "observation.images.camera2",
            },
            empty_cameras=1,
            load_vlm_weights=False,
            cameras=("base", "wrist"),
            notes="SmolVLA 450M LoRA fine-tuning with base (camera1) + wrist (camera2) and 1 empty camera.",
        ),
        "act": ModelPreset(
            name="act",
            policy_type="act",
            policy_repo=None,
            policy_revision=None,
            use_lora=False,
            default_batch_size=16,
            mixed_precision=None,
            rename_map={},
            cameras=("wrist",),
            policy_kwargs=dict(act_common),
            requires_class_conditioning=True,
            notes="ACT ResNet18 baseline (default wrist cam; override with --cameras base,wrist) with class one-hot state.",
        ),
        "act_1cam": ModelPreset(
            name="act_1cam",
            policy_type="act",
            policy_repo=None,
            policy_revision=None,
            use_lora=False,
            default_batch_size=16,
            mixed_precision=None,
            rename_map={},
            cameras=("wrist",),
            policy_kwargs=dict(act_common),
            requires_class_conditioning=True,
            notes="ACT ResNet18 with wrist camera only and class one-hot state conditioning.",
        ),
        "act_2cam": ModelPreset(
            name="act_2cam",
            policy_type="act",
            policy_repo=None,
            policy_revision=None,
            use_lora=False,
            default_batch_size=16,
            mixed_precision=None,
            rename_map={},
            cameras=("base", "wrist"),
            policy_kwargs=dict(act_common),
            requires_class_conditioning=True,
            notes="ACT ResNet18 with base + wrist cameras and class one-hot state conditioning.",
        ),
        "xvla": ModelPreset(
            name="xvla",
            policy_type="xvla",
            policy_repo=xvla_repo,
            policy_revision=None,
            use_lora=True,
            default_batch_size=4,
            mixed_precision="bf16",
            rename_map={
                "observation.images.base": "observation.images.image",
                "observation.images.wrist": "observation.images.image2",
            },
            cameras=("base", "wrist"),
            policy_kwargs={
                "action_mode": "auto",
                "freeze_vision_encoder": True,
                "freeze_language_encoder": True,
                "train_soft_prompts": True,
                "tokenizer_max_length": 64,
            },
            lora_target_modules="all-linear",
            notes="X-VLA 900M LoRA fine-tuning (action_mode=auto, frozen VLM, batch 4, bf16 for 8 GB VRAM) with optional INT4/INT8 quantization handoff.",
        ),
    }


MODEL_PRESETS: dict[str, ModelPreset] = _build_presets()


def default_num_workers(platform_name: str | None = None) -> int:
    """Return 0 on Windows (avoids DataLoader spawn crashes) and 4 on Linux/POSIX."""
    plat = sys.platform if platform_name is None else platform_name
    return 0 if plat.lower().startswith("win") else 4


def _policy_spec_for(policy_type: str) -> tuple[str, str, str, str]:
    table = {
        "smolvla": (
            "lerobot.policies.smolvla.modeling_smolvla",
            "SmolVLAPolicy",
            "lerobot.policies.smolvla.configuration_smolvla",
            "SmolVLAConfig",
        ),
        "act": (
            "lerobot.policies.act.modeling_act",
            "ACTPolicy",
            "lerobot.policies.act.configuration_act",
            "ACTConfig",
        ),
        "xvla": (
            "lerobot.policies.xvla.modeling_xvla",
            "XVLAPolicy",
            "lerobot.policies.xvla.configuration_xvla",
            "XVLAConfig",
        ),
    }
    if policy_type not in table:
        raise ValueError(f"Unknown policy_type {policy_type!r}; supported: {sorted(table)}")
    return table[policy_type]


def check_policy_support(policy_name: str, *, policy_path: str | None = None) -> dict[str, Any]:
    """Probe ``lerobot.policies`` and report exact runtime support & missing requirements clearly."""
    preset = MODEL_PRESETS.get(policy_name)
    policy_type = preset.policy_type if preset is not None else policy_name.lower()
    result: dict[str, Any] = {
        "policy_name": policy_name,
        "policy_type": policy_type,
        "supported": False,
        "lerobot_installed": False,
        "lerobot_version": None,
        "policy_module_found": False,
        "policy_class": None,
        "config_class": None,
        "peft_available": importlib.util.find_spec("peft") is not None,
        "missing_packages": [],
        "config_fields": [],
        "supports_gradient_checkpointing": False,
        "requirements": [],
        "error": None,
    }
    if policy_type not in ("smolvla", "act", "xvla"):
        result["error"] = f"Unknown policy '{policy_name}'. Valid presets: {sorted(MODEL_PRESETS)}."
        return result

    lerobot_spec = importlib.util.find_spec("lerobot")
    if lerobot_spec is None:
        result["missing_packages"].append("lerobot")
        result["error"] = "lerobot is not installed in the active Python environment."
        result["requirements"].append("Run inside the pinned training environment: uv run --project vla/env/train ...")
        return result

    try:
        lerobot_mod = importlib.import_module("lerobot")
        result["lerobot_installed"] = True
        result["lerobot_version"] = getattr(lerobot_mod, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"Failed to import lerobot: {type(exc).__name__}: {exc}"
        return result

    mod_path, cls_name, cfg_mod_path, cfg_cls_name = _policy_spec_for(policy_type)
    result["policy_module_found"] = importlib.util.find_spec(mod_path) is not None
    if not result["policy_module_found"]:
        result["error"] = (
            f"Policy module '{mod_path}' is not available in lerobot {result['lerobot_version']}."
        )
        if policy_type == "xvla":
            result["requirements"].extend([
                "X-VLA requires a LeRobot build with `lerobot.policies.xvla` (e.g. lerobot[xvla] or >=0.7 with xvla extras).",
                f"Pretrained weights: pass --xvla-path {policy_path or DEFAULT_XVLA_PATH} (or 2toINF/X-VLA-SoftFold).",
            ])
        return result

    try:
        cfg_mod = importlib.import_module(cfg_mod_path)
        cfg_cls = getattr(cfg_mod, cfg_cls_name)
        result["config_class"] = f"{cfg_mod_path}:{cfg_cls_name}"
        if hasattr(cfg_cls, "__dataclass_fields__"):
            fields = sorted(cfg_cls.__dataclass_fields__.keys())
            result["config_fields"] = fields
            result["supports_gradient_checkpointing"] = "gradient_checkpointing" in fields
        pol_mod = importlib.import_module(mod_path)
        getattr(pol_mod, cls_name)
        result["policy_class"] = f"{mod_path}:{cls_name}"
    except ModuleNotFoundError as exc:
        pkg = exc.name or str(exc)
        result["missing_packages"].append(pkg)
        result["error"] = f"Missing optional dependency '{pkg}' required by {policy_type}: {exc}"
        result["requirements"].append(f"Install optional package '{pkg}' in the VLA training environment.")
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"Error importing {policy_type} policy: {type(exc).__name__}: {exc}"
        return result

    if preset is not None and preset.use_lora and not result["peft_available"]:
        result["missing_packages"].append("peft")
        result["error"] = f"Preset '{policy_name}' uses LoRA, which requires the 'peft' package."
        result["requirements"].append("Install peft (included in vla/env/train).")
        return result

    if policy_type == "xvla":
        target_repo = policy_path if policy_path is not None else (preset.policy_repo if preset else DEFAULT_XVLA_PATH)
        result["requirements"].append(
            f"Hub weights: {target_repo or 'train from scratch (--policy.type=xvla)'} (~1.8 GB FP16)."
        )
        result["requirements"].append(
            "8 GB VRAM fit: batch_size=4, bf16, LoRA r=16; for Jetson Orin Nano 8 GB deployment, run "
            "--quantize-xvla-bits 4 (or 8) after training to respect SYS-01 (>=1.0 GB free RAM)."
        )
    elif policy_type == "smolvla":
        result["requirements"].append(
            f"Pinned base weights: {SMOLVLA_REPO}@{SMOLVLA_REVISION} (~0.9 GB, load_vlm_weights=False)."
        )
    elif policy_type == "act":
        result["requirements"].append(
            "Vision backbone: torchvision ResNet18 weights; multi-class pick uses one-hot class conditioning in observation.state."
        )

    result["supported"] = True
    return result


def _config_supports_field(policy_type: str, field_name: str) -> bool:
    try:
        _, _, cfg_mod_path, cfg_cls_name = _policy_spec_for(policy_type)
        if importlib.util.find_spec(cfg_mod_path) is None:
            return False
        cfg_cls = getattr(importlib.import_module(cfg_mod_path), cfg_cls_name)
        return field_name in getattr(cfg_cls, "__dataclass_fields__", {})
    except Exception:  # noqa: BLE001
        return False


def _format_bool(value: bool) -> str:
    return "true" if value else "false"


def build_lerobot_train_cmd(
    model_name: str,
    data_root: Path | str,
    output_dir: Path | str,
    *,
    steps: int = 1000,
    batch_size: int | None = None,
    device: str = "cuda",
    seed: int = 1000,
    repo_id: str = DEFAULT_REPO_ID,
    eval_split: float = 0.0,
    lora_r: int = 16,
    lora_alpha: int = 16,
    num_workers: int | None = None,
    extra_args: Sequence[str] = (),
    policy_path: str | None = None,
    cameras: Sequence[str] | None = None,
    log_freq: int = 50,
    eval_steps: int = 100,
    save_freq: int = 500,
    job_name: str | None = None,
    rename_map: dict[str, str] | None = None,
    gradient_checkpointing: bool | None = None,
) -> list[str]:
    """Build the exact ``lerobot-train`` CLI command list for a Numbat model preset."""
    if model_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset {model_name!r}; expected one of {sorted(MODEL_PRESETS)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if not 0.0 <= float(eval_split) < 1.0:
        raise ValueError(f"eval_split must be in [0.0, 1.0), got {eval_split}")

    preset = MODEL_PRESETS[model_name]
    eff_batch = preset.default_batch_size if batch_size is None else int(batch_size)
    if eff_batch < 1:
        raise ValueError(f"batch_size must be >= 1, got {eff_batch}")
    eff_workers = default_num_workers() if num_workers is None else int(num_workers)
    if eff_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {eff_workers}")

    out_path = Path(output_dir)
    data_path = Path(data_root)
    eff_job = job_name or f"{model_name}-{out_path.name}"

    cmd: list[str] = ["lerobot-train"]

    # Policy selection: pretrained path vs policy type from scratch
    eff_policy_path = preset.policy_repo if policy_path is None else policy_path
    if preset.policy_type == "act" and not eff_policy_path:
        cmd.append("--policy.type=act")
    elif eff_policy_path:
        cmd.append(f"--policy.path={eff_policy_path}")
    else:
        cmd.append(f"--policy.type={preset.policy_type}")

    cmd.append(f"--policy.device={device}")
    cmd.append("--policy.push_to_hub=false")

    if preset.load_vlm_weights is not None:
        cmd.append(f"--policy.load_vlm_weights={_format_bool(preset.load_vlm_weights)}")
    if preset.empty_cameras is not None:
        cmd.append(f"--policy.empty_cameras={preset.empty_cameras}")

    for k, v in preset.policy_kwargs.items():
        val = _format_bool(v) if isinstance(v, bool) else str(v)
        cmd.append(f"--policy.{k}={val}")

    # Optional gradient checkpointing for large VRAM-constrained models like X-VLA
    want_gc = (preset.policy_type == "xvla") if gradient_checkpointing is None else bool(gradient_checkpointing)
    if want_gc and _config_supports_field(preset.policy_type, "gradient_checkpointing"):
        cmd.append("--policy.gradient_checkpointing=true")

    # Dataset configuration
    cmd.extend([
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={data_path}",
        "--dataset.video_backend=pyav",
        f"--dataset.eval_split={float(eval_split)}",
    ])

    # Camera rename map (SmolVLA / pretrained X-VLA)
    eff_rename = dict(preset.rename_map) if rename_map is None else dict(rename_map)
    if preset.policy_type == "xvla" and not eff_policy_path and rename_map is None:
        eff_rename = {}
    elif preset.policy_type == "xvla" and cameras is not None and rename_map is None:
        cam_list = [c.strip() for c in cameras if c.strip()]
        if cam_list == ["wrist"]:
            eff_rename = {"observation.images.wrist": "observation.images.image"}
        elif cam_list == ["base"]:
            eff_rename = {"observation.images.base": "observation.images.image"}
        elif len(cam_list) >= 2:
            eff_rename = {
                f"observation.images.{cam_list[0]}": "observation.images.image",
                f"observation.images.{cam_list[1]}": "observation.images.image2",
            }
    if eff_rename:
        cmd.append(f"--rename_map={json.dumps(eff_rename)}")

    # PEFT / LoRA configuration (LeRobot forbids PEFT when training from scratch without --policy.path)
    if preset.use_lora and eff_policy_path:
        cmd.extend([
            "--peft.method_type=LORA",
            f"--peft.r={int(lora_r)}",
            f"--peft.lora_alpha={int(lora_alpha)}",
        ])
        if preset.lora_target_modules:
            cmd.append(f"--peft.target_modules={preset.lora_target_modules}")

    # Training loop & precision
    cmd.extend([
        f"--batch_size={eff_batch}",
        f"--steps={int(steps)}",
        f"--log_freq={int(log_freq)}",
    ])
    if float(eval_split) > 0.0 and eval_steps > 0:
        cmd.append(f"--eval_steps={int(eval_steps)}")
    cmd.extend([
        f"--save_freq={int(save_freq)}",
        f"--num_workers={eff_workers}",
        f"--seed={int(seed)}",
    ])
    if preset.mixed_precision and str(device).startswith("cuda"):
        cmd.append(f"--accelerator.mixed_precision={preset.mixed_precision}")

    cmd.extend([
        f"--output_dir={out_path}",
        f"--job_name={eff_job}",
    ])
    cmd.extend(str(a) for a in extra_args)
    return cmd


def format_shell_cmd(cmd: Sequence[str]) -> str:
    """Format a command list into a readable POSIX shell string."""
    return " ".join(shlex.quote(str(part)) for part in cmd)


def _infer_class_from_instruction(instruction: str, catalog: list[dict[str, Any]]) -> str | None:
    text = " ".join(instruction.strip().lower().split())
    for obj in catalog:
        for key in ("pick_instruction", "place_instruction"):
            val = obj.get(key)
            if isinstance(val, str) and " ".join(val.strip().lower().split()) == text:
                return str(obj["name"])
    for obj in catalog:
        terms = [obj["name"].replace("_", " "), *(obj.get("synonyms") or [])]
        for term in sorted(terms, key=len, reverse=True):
            if term.lower() in text:
                return str(obj["name"])
    return None


def _episode_class_map(src_root: Path, config_dir: Path | str | None = None) -> dict[int, str]:
    """Build ``episode_index -> class_id`` from ``numbat-episodes.json`` (or fallback ``meta/tasks``)."""
    catalog = _load_objects_catalog(config_dir)
    provenance_path = src_root / "numbat-episodes.json"
    mapping: dict[int, str] = {}
    if provenance_path.is_file():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        for idx, entry in enumerate(provenance):
            ep_idx = int(entry.get("episode_index", idx))
            meta = entry.get("metadata") or {}
            cls = meta.get("class_id") or meta.get("class")
            if not cls and meta.get("instruction"):
                cls = _infer_class_from_instruction(str(meta["instruction"]), catalog)
            if cls:
                mapping[ep_idx] = str(cls)
        if mapping:
            return mapping

    # Fallback: read meta/tasks.jsonl or meta/tasks.parquet + episode task_index
    tasks_by_idx: dict[int, str] = {}
    tasks_jsonl = src_root / "meta" / "tasks.jsonl"
    tasks_pq = src_root / "meta" / "tasks.parquet"
    if tasks_jsonl.is_file():
        for line in tasks_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tasks_by_idx[int(row["task_index"])] = str(row["task"])
    elif tasks_pq.is_file():
        import pyarrow.parquet as pq

        tbl = pq.read_table(tasks_pq)
        if "task_index" in tbl.column_names and "task" in tbl.column_names:
            for ti, t in zip(tbl.column("task_index").to_pylist(), tbl.column("task").to_pylist()):
                tasks_by_idx[int(ti)] = str(t)

    if tasks_by_idx:
        import pyarrow.parquet as pq

        for p in sorted((src_root / "data").rglob("*.parquet")):
            tbl = pq.read_table(p, columns=["episode_index", "task_index"])
            for ep_i, task_i in zip(tbl.column("episode_index").to_pylist(), tbl.column("task_index").to_pylist()):
                ep_int = int(ep_i)
                if ep_int in mapping:
                    continue
                task_str = tasks_by_idx.get(int(task_i), "")
                cls = _infer_class_from_instruction(task_str, catalog)
                if cls:
                    mapping[ep_int] = cls
    return mapping


def _compute_vector_stats(values: np.ndarray, *, template: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute LeRobot-compatible feature statistics for a 2-D float array ``(N, D)``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D array for stats, got shape {arr.shape}")
    stats: dict[str, Any] = {
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "count": [int(arr.shape[0])],
    }
    quantiles = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
    if template is not None:
        for qname, qval in quantiles.items():
            if qname in template:
                stats[qname] = np.quantile(arr, qval, axis=0).tolist()
    return stats


def _rewrite_episode_stats_parquet(
    ep_parquet: Path,
    states_by_ep: dict[int, np.ndarray],
    dropped_cam_keys: set[str],
) -> None:
    """Update ``stats/observation.state/*`` and drop removed camera stat columns in ``meta/episodes``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(ep_parquet)
    if "episode_index" not in table.column_names:
        return
    ep_indices = [int(e) for e in table.column("episode_index").to_pylist()]

    quantiles = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}
    keep_cols: list[str] = []
    new_arrays: dict[str, pa.Array] = {}
    for col_name in table.column_names:
        if any(col_name.startswith(f"stats/{cam}/") for cam in dropped_cam_keys):
            continue
        keep_cols.append(col_name)
        if not col_name.startswith("stats/observation.state/"):
            continue
        stat_key = col_name.split("/")[-1]
        if stat_key == "count":
            continue
        col_vals: list[list[float]] = []
        for ep_i in ep_indices:
            arr = states_by_ep[ep_i]
            if stat_key == "min":
                vec = arr.min(axis=0)
            elif stat_key == "max":
                vec = arr.max(axis=0)
            elif stat_key == "mean":
                vec = arr.mean(axis=0)
            elif stat_key == "std":
                vec = arr.std(axis=0)
            elif stat_key in quantiles:
                vec = np.quantile(arr, quantiles[stat_key], axis=0)
            else:
                continue
            col_vals.append(vec.astype(np.float64).tolist())
        if len(col_vals) == len(ep_indices):
            orig_type = table.schema.field(col_name).type
            elem_type = orig_type.value_type if pa.types.is_list(orig_type) or pa.types.is_fixed_size_list(orig_type) else pa.float64()
            if pa.types.is_fixed_size_list(orig_type):
                dim = len(col_vals[0])
                new_arrays[col_name] = pa.array(col_vals, type=pa.list_(elem_type, dim))
            else:
                new_arrays[col_name] = pa.array(col_vals, type=pa.list_(elem_type))

    if len(keep_cols) != len(table.column_names):
        table = table.select(keep_cols)
    for col_name, arr in new_arrays.items():
        table = table.set_column(table.column_names.index(col_name), col_name, arr)
    pq.write_table(table, ep_parquet)


def prepare_class_conditioned_dataset(
    src_root: Path | str,
    dst_root: Path | str,
    class_names: Sequence[str] | None = None,
    *,
    keep_cameras: Sequence[str] | None = None,
    config_dir: Path | str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create a class-conditioned LeRobot dataset for ACT by appending a one-hot class vector to ``observation.state``.

    Preserves 7-D ``action`` and copies ``numbat-episodes.json`` (and ``numbat-manifest.json`` if present)
    completely intact. Optionally filters ``observation.images.*`` features to ``keep_cameras`` (e.g.
    ``("wrist",)`` for 1-cam ACT or ``("base", "wrist")`` for 2-cam ACT).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    src = Path(src_root)
    dst = Path(dst_root)
    if not src.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src}")
    if dst.exists():
        if overwrite:
            shutil.rmtree(dst)
        else:
            raise ValueError(f"Destination dataset already exists: {dst}")

    classes = list(class_names) if class_names is not None else load_object_classes(config_dir)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError(f"class_names must be non-empty and unique, got {classes!r}")
    class_to_idx = {c: i for i, c in enumerate(classes)}
    ep_to_class = _episode_class_map(src, config_dir=config_dir)
    if not ep_to_class:
        raise ValueError(
            f"Could not determine episode class labels in {src}; ensure numbat-episodes.json or meta/tasks is present."
        )

    info_src = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    orig_cam_keys = [k for k in info_src["features"] if k.startswith("observation.images.")]
    if keep_cameras is not None:
        wanted = {c if c.startswith("observation.images.") else f"observation.images.{c}" for c in keep_cameras}
        dropped_cam_keys = {k for k in orig_cam_keys if k not in wanted}
        kept_cam_keys = [k for k in orig_cam_keys if k in wanted]
        if not kept_cam_keys:
            raise ValueError(f"keep_cameras={keep_cameras!r} matched none of dataset cameras {orig_cam_keys}")
    else:
        dropped_cam_keys = set()
        kept_cam_keys = list(orig_cam_keys)

    shutil.copytree(src, dst)
    try:
        data_files = sorted((dst / "data").rglob("*.parquet"))
        if not data_files:
            raise ValueError(f"No parquet data files found under {dst / 'data'}")

        all_new_states: list[np.ndarray] = []
        states_by_ep: dict[int, list[np.ndarray]] = {}
        base_state_dim: int | None = None
        action_dim: int | None = None
        total_frames = 0

        for pq_path in data_files:
            table = pq.read_table(pq_path)
            ep_col = [int(e) for e in table.column("episode_index").to_pylist()]
            state_arr = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32)
            action_arr = np.asarray(table.column("action").to_pylist(), dtype=np.float32)
            if state_arr.ndim != 2:
                raise ValueError(f"{pq_path}: expected 2-D observation.state, got {state_arr.shape}")
            if base_state_dim is None:
                base_state_dim = int(state_arr.shape[1])
            elif state_arr.shape[1] != base_state_dim:
                raise ValueError(f"{pq_path}: inconsistent state dim {state_arr.shape[1]} != {base_state_dim}")
            if action_dim is None and action_arr.ndim == 2:
                action_dim = int(action_arr.shape[1])

            one_hot = np.zeros((len(ep_col), len(classes)), dtype=np.float32)
            for row_i, ep_i in enumerate(ep_col):
                cls = ep_to_class.get(ep_i)
                if cls is None:
                    raise ValueError(f"Episode {ep_i} has no class label in provenance/tasks")
                if cls not in class_to_idx:
                    raise ValueError(f"Episode {ep_i} class {cls!r} not in class_names {classes!r}")
                one_hot[row_i, class_to_idx[cls]] = 1.0

            new_state = np.concatenate([state_arr, one_hot], axis=1).astype(np.float32)
            total_state_dim = int(new_state.shape[1])
            all_new_states.append(new_state)
            total_frames += len(ep_col)
            for ep_i in sorted(set(ep_col)):
                mask = np.asarray([e == ep_i for e in ep_col], dtype=bool)
                states_by_ep.setdefault(ep_i, []).append(new_state[mask])

            new_col = pa.array(new_state.tolist(), type=pa.list_(pa.float32(), total_state_dim))
            table = table.set_column(table.column_names.index("observation.state"), "observation.state", new_col)
            if dropped_cam_keys:
                keep_names = [c for c in table.column_names if c not in dropped_cam_keys]
                table = table.select(keep_names)
            pq.write_table(table, pq_path)

        assert base_state_dim is not None
        total_state_dim = base_state_dim + len(classes)
        concat_states = np.concatenate(all_new_states, axis=0)
        merged_ep_states = {ep_i: np.concatenate(chunks, axis=0) for ep_i, chunks in states_by_ep.items()}

        # Update meta/info.json
        info_path = dst / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        state_feat = info["features"]["observation.state"]
        state_feat["shape"] = [total_state_dim]
        extra_names = [f"class.{c}" for c in classes]
        orig_names = state_feat.get("names")
        if isinstance(orig_names, list):
            state_feat["names"] = list(orig_names) + extra_names
        elif isinstance(orig_names, dict) and "motors" in orig_names and isinstance(orig_names["motors"], list):
            state_feat["names"] = {**orig_names, "motors": list(orig_names["motors"]) + extra_names}
        else:
            state_feat["names"] = [f"state_{i}" for i in range(base_state_dim)] + extra_names

        for cam_key in dropped_cam_keys:
            info["features"].pop(cam_key, None)

        cond_meta = {
            "class_names": classes,
            "base_state_dim": base_state_dim,
            "total_state_dim": total_state_dim,
            "action_dim": action_dim if action_dim is not None else 7,
            "cameras": kept_cam_keys,
        }
        info["numbat_class_conditioning"] = cond_meta
        info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        (dst / "numbat-class-conditioning.json").write_text(json.dumps(cond_meta, indent=2) + "\n", encoding="utf-8")

        # Update meta/stats.json if present
        stats_path = dst / "meta" / "stats.json"
        if stats_path.is_file():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            stats["observation.state"] = _compute_vector_stats(
                concat_states, template=stats.get("observation.state")
            )
            for cam_key in dropped_cam_keys:
                stats.pop(cam_key, None)
            stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

        # Update per-episode stats in meta/episodes/*.parquet if present
        ep_dir = dst / "meta" / "episodes"
        if ep_dir.is_dir():
            for ep_pq in sorted(ep_dir.rglob("*.parquet")):
                _rewrite_episode_stats_parquet(ep_pq, merged_ep_states, dropped_cam_keys)

        return {
            "src_root": str(src),
            "dst_root": str(dst),
            "class_names": classes,
            "base_state_dim": base_state_dim,
            "state_dim": total_state_dim,
            "action_dim": action_dim if action_dim is not None else 7,
            "episodes": len(merged_ep_states),
            "frames": total_frames,
            "cameras": kept_cam_keys,
        }
    except Exception:
        shutil.rmtree(dst, ignore_errors=True)
        raise


_STEP_RE = re.compile(r"\bstep[:=]\s*(\d+)")
_LOSS_RE = re.compile(r"\bloss[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_LR_RE = re.compile(r"\blr[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_UPDT_RE = re.compile(r"\b(?:updt_s|step_s)[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_DATA_RE = re.compile(r"\bdata_s[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_GRDN_RE = re.compile(r"\bgrdn[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_lerobot_train_log(log_text: str) -> dict[str, Any]:
    """Parse step timings and loss curve from ``lerobot-train`` stdout/stderr logs."""
    curve: list[dict[str, Any]] = []
    for line in log_text.splitlines():
        m_step = _STEP_RE.search(line)
        m_loss = _LOSS_RE.search(line)
        if not (m_step and m_loss):
            continue
        entry: dict[str, Any] = {
            "step": int(m_step.group(1)),
            "loss": float(m_loss.group(1)),
        }
        if m := _LR_RE.search(line):
            entry["lr"] = float(m.group(1))
        if m := _UPDT_RE.search(line):
            entry["updt_s"] = float(m.group(1))
        if m := _DATA_RE.search(line):
            entry["data_s"] = float(m.group(1))
        if m := _GRDN_RE.search(line):
            entry["grdn"] = float(m.group(1))
        curve.append(entry)

    losses = [e["loss"] for e in curve]
    step_times = [e["updt_s"] for e in curve if "updt_s" in e]
    return {
        "logged_points": len(curve),
        "final_step": curve[-1]["step"] if curve else None,
        "final_loss": losses[-1] if losses else None,
        "min_loss": min(losses) if losses else None,
        "mean_step_s": round(statistics.mean(step_times), 4) if step_times else None,
        "median_step_s": round(statistics.median(step_times), 4) if step_times else None,
        "loss_curve": curve,
    }


def read_dataset_sha256(data_root: Path | str) -> str | None:
    """Read dataset SHA-256 from ``numbat-manifest.json`` if present."""
    manifest_path = Path(data_root) / "numbat-manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    for key in ("dataset_sha256", "sha256", "manifest_sha256", "content_sha256"):
        val = data.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def read_git_commit(repo_root: Path | None = None) -> str:
    """Read the current git HEAD commit hash directly from ``.git`` without invoking git."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    git_dir = root / ".git"
    if git_dir.is_file():
        text = git_dir.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            git_dir = (root / text.split(":", 1)[1].strip()).resolve()
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return "unknown"
    head = head_file.read_text(encoding="utf-8").strip()
    if head.startswith("ref:"):
        ref_name = head.split(":", 1)[1].strip()
        ref_path = git_dir / ref_name
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8").strip()
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) >= 2 and parts[1] == ref_name:
                    return parts[0]
        return "unknown"
    return head or "unknown"


def _gpu_name(device: str) -> str:
    if not str(device).startswith("cuda"):
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            idx = int(device.split(":")[1]) if ":" in device else 0
            return str(torch.cuda.get_device_name(idx))
    except Exception:  # noqa: BLE001
        pass
    return "cuda (unavailable)"


def _resolve_lerobot_executable(cmd: list[str]) -> list[str]:
    exe = shutil.which(cmd[0])
    if exe:
        return [exe, *cmd[1:]]
    # Do not call .resolve() on sys.executable: in uv venvs it is a symlink to the base interpreter.
    scripts_dir = Path(sys.executable).parent
    for candidate in (scripts_dir / cmd[0], scripts_dir / f"{cmd[0]}.exe"):
        if candidate.is_file():
            return [str(candidate), *cmd[1:]]
    return [sys.executable, "-m", "lerobot.scripts.lerobot_train", *cmd[1:]]


def _resolve_pinned_policy_path(preset: ModelPreset, override_path: str | None) -> str | None:
    """Resolve pinned Hugging Face snapshot when executing real training for pinned base models."""
    if override_path is not None:
        return override_path
    if preset.policy_repo and preset.policy_revision:
        try:
            from huggingface_hub import snapshot_download

            return str(snapshot_download(preset.policy_repo, revision=preset.policy_revision))
        except Exception:  # noqa: BLE001
            return preset.policy_repo
    return preset.policy_repo


def _find_latest_checkpoint(run_dir: Path) -> Path | None:
    last_pm = run_dir / "checkpoints" / "last" / "pretrained_model"
    if last_pm.is_dir():
        return last_pm
    ckpts = sorted((run_dir / "checkpoints").glob("*/pretrained_model")) if (run_dir / "checkpoints").is_dir() else []
    return ckpts[-1] if ckpts else None


def merge_lora_checkpoint(
    checkpoint_dir: Path | str,
    merged_dir: Path | str,
    *,
    model_name: str,
    data_root: Path | str | None = None,
    device: str = "cpu",
    base_repo: str | None = None,
    base_revision: str | None = None,
) -> dict[str, Any]:
    """Merge a PEFT LoRA checkpoint into a standalone policy directory (no PEFT needed at runtime)."""
    from lerobot.configs.policies import PreTrainedConfig
    from peft import PeftModel

    ckpt = Path(checkpoint_dir)
    out_dir = Path(merged_dir)
    preset = MODEL_PRESETS.get(model_name)
    policy_type = preset.policy_type if preset is not None else "smolvla"
    mod_path, cls_name, _, _ = _policy_spec_for(policy_type)
    policy_cls = getattr(importlib.import_module(mod_path), cls_name)

    config = PreTrainedConfig.from_pretrained(ckpt)
    config.device = device
    if hasattr(config, "load_vlm_weights"):
        config.load_vlm_weights = False

    repo = base_repo or (preset.policy_repo if preset else None)
    rev = base_revision if base_revision is not None else (preset.policy_revision if preset else None)
    if not repo:
        adapter_cfg_path = ckpt / "adapter_config.json"
        if adapter_cfg_path.is_file():
            repo = json.loads(adapter_cfg_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
    if not repo:
        raise ValueError(f"Cannot determine base model repo to merge LoRA checkpoint {ckpt}")

    load_kwargs: dict[str, Any] = {"config": config, "strict": True}
    if rev:
        load_kwargs["revision"] = rev
    base = policy_cls.from_pretrained(repo, **load_kwargs)
    base.eval()

    peft_policy = PeftModel.from_pretrained(base, str(ckpt))
    peft_policy.eval()
    merged = peft_policy.merge_and_unload()
    merged.eval()

    if out_dir.exists():
        shutil.rmtree(out_dir)
    if hasattr(merged.config, "use_peft"):
        merged.config.use_peft = False

    declared_shapes: dict[str, Any] = {}
    if data_root is not None:
        info_path = Path(data_root) / "meta" / "info.json"
        if info_path.is_file():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            feats = info.get("features", {})
            if "observation.state" in feats and "observation.state" in merged.config.input_features:
                state_shape = tuple(feats["observation.state"]["shape"])
                declared_shapes["observation.state"] = {
                    "before": list(merged.config.input_features["observation.state"].shape),
                    "after": list(state_shape),
                }
                merged.config.input_features["observation.state"].shape = state_shape
            if "action" in feats and "action" in merged.config.output_features:
                action_shape = tuple(feats["action"]["shape"])
                declared_shapes["action"] = {
                    "before": list(merged.config.output_features["action"].shape),
                    "after": list(action_shape),
                }
                merged.config.output_features["action"].shape = action_shape

    # Prune unused/empty pretrained visual keys so ONNX/TRT export sees only trained active cameras.
    if preset is not None and preset.rename_map and getattr(merged.config, "input_features", None):
        active_model_cams = set(preset.rename_map.values())
        for feat_key in list(merged.config.input_features.keys()):
            if feat_key.startswith("observation.images.") and feat_key not in active_model_cams:
                merged.config.input_features.pop(feat_key, None)

    merged.save_pretrained(out_dir)
    if preset is not None:
        cam_meta = {
            "model_name": model_name,
            "cameras": list(preset.cameras),
            "rename_map": dict(preset.rename_map),
            "empty_cameras": int(preset.empty_cameras or 0),
        }
        (out_dir / "numbat_cameras.json").write_text(json.dumps(cam_meta, indent=2) + "\n", encoding="utf-8")
    for artifact in [*ckpt.glob("policy_*processor*"), ckpt / "tokenizer"]:
        if artifact.is_dir():
            shutil.copytree(artifact, out_dir / artifact.name, dirs_exist_ok=True)
        elif artifact.is_file():
            shutil.copy2(artifact, out_dir / artifact.name)

    size_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    params_m = round(sum(p.numel() for p in merged.parameters()) / 1e6, 2)
    return {
        "merged_dir": str(out_dir),
        "params_m": params_m,
        "merged_size_mb": round(size_bytes / 2**20, 2),
        "declared_shapes": declared_shapes,
    }


def run_xvla_quantization_handoff(
    checkpoint_dir: Path | str,
    out_dir: Path | str,
    *,
    bits: int = 4,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run post-train quantization handoff for X-VLA via ``vla/optimize/int8_ptq.py`` (INT8 or weight-only INT4)."""
    if bits not in (4, 8):
        raise ValueError(f"Unsupported quantization bitwidth {bits}; expected 4 or 8")
    ptq_script = REPO_ROOT / "vla" / "optimize" / "int8_ptq.py"
    ckpt = Path(checkpoint_dir)
    out = Path(out_dir)
    ptq_cmd = [sys.executable, str(ptq_script), "--checkpoint", str(ckpt), "--out", str(out)]
    plan: dict[str, Any] = {
        "bits": bits,
        "checkpoint": str(ckpt),
        "out_dir": str(out),
        "int8_ptq_script": str(ptq_script),
        "int8_ptq_cmd": ptq_cmd,
        "dry_run": dry_run,
    }
    if dry_run:
        plan["status"] = "dry_run"
        return plan

    out.mkdir(parents=True, exist_ok=True)
    # Import shared precision classification from vla/optimize/int8_ptq.py (never bypasses sensitive-layer FP16 rules)
    spec = importlib.util.spec_from_file_location("_numbat_int8_ptq", ptq_script)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Could not load quantization module at {ptq_script}")
    ptq_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ptq_mod)

    import torch
    import torch.nn as nn
    from lerobot.configs.policies import PreTrainedConfig

    config = PreTrainedConfig.from_pretrained(ckpt)
    mod_path, cls_name, _, _ = _policy_spec_for(config.type)
    policy_cls = getattr(importlib.import_module(mod_path), cls_name)
    policy = policy_cls.from_pretrained(str(ckpt), local_files_only=True).eval()

    if bits == 8:
        q_policy, pmap = ptq_mod.quantize_model_int8(policy)
        fallback = ptq_mod.verify_no_silent_fp_fallback(q_policy, pmap)
        save_path = out / "xvla_int8.pt"
        torch.save(q_policy, save_path)
        fp16_bytes = sum(e["weight_bytes_fp16"] for e in pmap)
        quant_bytes = sum(e["weight_bytes_quant"] for e in pmap)
        summary = {
            **plan,
            "status": "ok",
            "artifact": str(save_path),
            "fallback_check": fallback,
            "fp16_size_mib": round(fp16_bytes / 2**20, 2),
            "quant_size_mib": round(quant_bytes / 2**20, 2),
            "quantized_layers": sum(1 for e in pmap if e["precision"] == "int8"),
            "fp16_layers": sum(1 for e in pmap if e["precision"] == "fp16"),
        }
    else:
        # Aggressive symmetric per-channel 4-bit weight-only quantization keeping sensitive layers FP16 via int8_ptq rules
        pmap = ptq_mod.build_precision_map(policy)
        quant_state: dict[str, Any] = {}
        quant_layers = 0
        fp16_layers = 0
        fp16_bytes = 0
        int4_bytes = 0
        for name, mod in policy.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            prec, _ = ptq_mod.classify_module_precision(name, mod)
            w = mod.weight.detach().float()
            fp16_bytes += w.numel() * 2 + (mod.bias.numel() * 2 if mod.bias is not None else 0)
            if prec == "int8":
                max_val = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
                scale = (max_val / 7.0).to(torch.float16)
                q_int4 = torch.clamp(torch.round(w / scale.float()), -8, 7).to(torch.int8)
                # Pack two signed 4-bit values per uint8 byte for compact storage
                flat = (q_int4.reshape(-1) + 8).to(torch.uint8)
                if flat.numel() % 2 == 1:
                    flat = torch.cat([flat, torch.zeros(1, dtype=torch.uint8)])
                packed = (flat[0::2] << 4) | (flat[1::2] & 0x0F)
                quant_state[name] = {
                    "packed_int4": packed.cpu(),
                    "scale": scale.cpu(),
                    "shape": list(w.shape),
                    "bias": mod.bias.detach().to(torch.float16).cpu() if mod.bias is not None else None,
                }
                int4_bytes += packed.numel() + scale.numel() * 2 + (mod.bias.numel() * 2 if mod.bias is not None else 0)
                quant_layers += 1
            else:
                int4_bytes += w.numel() * 2 + (mod.bias.numel() * 2 if mod.bias is not None else 0)
                fp16_layers += 1

        save_path = out / "xvla_w4a16_packed.pt"
        torch.save({"bits": 4, "checkpoint": str(ckpt), "layers": quant_state}, save_path)
        summary = {
            **plan,
            "status": "ok",
            "artifact": str(save_path),
            "fp16_size_mib": round(fp16_bytes / 2**20, 2),
            "quant_size_mib": round(int4_bytes / 2**20, 2),
            "compression_ratio": round(fp16_bytes / max(1, int4_bytes), 3),
            "quantized_layers": quant_layers,
            "fp16_layers": fp16_layers,
        }

    (out / "precision_map.json").write_text(json.dumps(pmap, indent=2) + "\n", encoding="utf-8")
    (out / f"xvla_ptq_{bits}bit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def train_model(
    model_name: str,
    data_root: Path | str,
    output_dir: Path | str,
    *,
    val_root: Path | str | None = None,
    steps: int = 1000,
    batch_size: int | None = None,
    device: str = "cuda",
    seed: int = 1000,
    repo_id: str = DEFAULT_REPO_ID,
    eval_split: float = 0.0,
    lora_r: int = 16,
    lora_alpha: int = 16,
    num_workers: int | None = None,
    extra_args: Sequence[str] = (),
    policy_path: str | None = None,
    cameras: Sequence[str] | None = None,
    class_names: Sequence[str] | None = None,
    quantize_xvla_bits: int | None = None,
    use_qlora: bool = False,
    qlora_quant_type: str = "nf4",
    qlora_group_size: int = 64,
    qlora_double_quant: bool = True,
    dry_run: bool = False,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Train one model preset, merge LoRA adapter if applicable, and write ``train_summary.json``."""
    if model_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset {model_name!r}; expected one of {sorted(MODEL_PRESETS)}")

    preset = MODEL_PRESETS[model_name]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = Path(data_root)
    val_path = Path(val_root) if val_root is not None else None

    # Strict held-out validation split: disable internal random split to prevent specimen leakage
    eff_eval_split = 0.0 if val_path is not None else float(eval_split)
    eff_cameras = tuple(cameras) if cameras is not None else preset.cameras
    eff_batch = preset.default_batch_size if batch_size is None else int(batch_size)
    eff_workers = default_num_workers() if num_workers is None else int(num_workers)

    support = check_policy_support(model_name, policy_path=policy_path)
    if not dry_run and not support["supported"]:
        raise RuntimeError(
            f"Policy '{model_name}' is not supported in this environment: {support['error']}\n"
            + "\n".join(f"  - {r}" for r in support["requirements"])
        )

    # Pure-PyTorch 4-bit NF4/INT4 QLoRA path for LoRA models (smolvla_1cam, smolvla_2cam, xvla)
    if use_qlora and preset.use_lora:
        qlora_script = Path(__file__).resolve().parent / "train_qlora.py"
        qlora_cmd = [
            sys.executable,
            str(qlora_script),
            "--model",
            model_name,
            "--data-root",
            str(data_path),
            "--output-dir",
            str(out_dir),
            "--steps",
            str(int(steps)),
            "--batch-size",
            str(eff_batch),
            "--lora-r",
            str(int(lora_r)),
            "--lora-alpha",
            str(int(lora_alpha)),
            "--quant-type",
            qlora_quant_type,
            "--group-size",
            str(int(qlora_group_size)),
            "--device",
            device,
            "--seed",
            str(int(seed)),
            "--repo-id",
            repo_id,
        ]
        if not qlora_double_quant:
            qlora_cmd.append("--no-double-quant")
        if policy_path:
            qlora_cmd.extend(["--policy-path", str(policy_path)])
        if dry_run:
            summary: dict[str, Any] = {
                "model_name": model_name,
                "policy_type": preset.policy_type,
                "method": f"qlora_{qlora_quant_type}",
                "command": qlora_cmd,
                "command_shell": format_shell_cmd(qlora_cmd),
                "hyperparams": {
                    "steps": int(steps),
                    "batch_size": eff_batch,
                    "seed": int(seed),
                    "eval_split": eff_eval_split,
                    "use_lora": True,
                    "use_qlora": True,
                    "lora_r": int(lora_r),
                    "lora_alpha": int(lora_alpha),
                    "quant_type": qlora_quant_type,
                    "group_size": int(qlora_group_size),
                    "double_quant": bool(qlora_double_quant),
                    "mixed_precision": preset.mixed_precision,
                    "cameras": list(eff_cameras),
                },
                "device": device,
                "gpu_name": _gpu_name(device),
                "wall_s": 0.0,
                "gpu_hours": 0.0,
                "dry_run": True,
                "status": "dry_run",
            }
            (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            return summary

        import train_qlora  # noqa: PLC0415

        qres = train_qlora.train_qlora_model(
            model_name,
            data_path,
            out_dir,
            steps=int(steps),
            batch_size=eff_batch,
            lora_r=int(lora_r),
            lora_alpha=float(lora_alpha),
            quant_type=qlora_quant_type,
            group_size=int(qlora_group_size),
            double_quant=bool(qlora_double_quant),
            device=device,
            seed=int(seed),
            repo_id=repo_id,
            policy_path=policy_path,
        )
        summary = {
            "model_name": model_name,
            "policy_type": preset.policy_type,
            "method": qres["method"],
            "git_commit": qres["git_commit"],
            "dataset_sha256": qres["dataset_sha256"],
            "data_root": str(data_path),
            "val_root": str(val_path) if val_path is not None else None,
            "hyperparams": {
                "steps": int(steps),
                "batch_size": eff_batch,
                "seed": int(seed),
                "eval_split": eff_eval_split,
                "use_lora": True,
                "use_qlora": True,
                "lora_r": int(lora_r),
                "lora_alpha": int(lora_alpha),
                "quant_type": qlora_quant_type,
                "group_size": int(qlora_group_size),
                "double_quant": bool(qlora_double_quant),
                "mixed_precision": preset.mixed_precision,
                "cameras": list(eff_cameras),
            },
            "command": qlora_cmd,
            "command_shell": format_shell_cmd(qlora_cmd),
            "device": device,
            "gpu_name": qres["gpu_name"],
            "wall_s": qres["training"]["train_wall_s"],
            "gpu_hours": round(qres["training"]["train_wall_s"] / 3600.0, 4) if str(device).startswith("cuda") else 0.0,
            "steps": int(steps),
            "final_loss": qres["training"]["final_loss"],
            "min_loss": qres["training"]["min_loss"],
            "mean_step_s": qres["training"]["mean_step_s"],
            "loss_curve": qres["training"]["loss_curve"],
            "checkpoint_dir": qres["qlora_dir"],
            "merged_dir": qres["merged_dir"],
            "qlora_summary": qres,
            "dry_run": False,
            "status": "ok",
        }
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    # For ACT, prepare class-conditioned dataset (and filter cameras if requested)
    train_data_root = data_path
    class_cond_info: dict[str, Any] | None = None
    if preset.requires_class_conditioning:
        cc_dst = out_dir / "act_class_conditioned_train"
        if dry_run:
            class_cond_info = {
                "status": "planned",
                "src_root": str(data_path),
                "dst_root": str(cc_dst),
                "cameras": list(eff_cameras),
                "class_names": list(class_names) if class_names is not None else load_object_classes(config_dir),
            }
            train_data_root = cc_dst
        else:
            class_cond_info = prepare_class_conditioned_dataset(
                data_path,
                cc_dst,
                class_names=class_names,
                keep_cameras=eff_cameras,
                config_dir=config_dir,
                overwrite=True,
            )
            train_data_root = cc_dst

    run_dir = out_dir / "lerobot_run"
    resolved_policy_path = policy_path if dry_run else _resolve_pinned_policy_path(preset, policy_path)
    cmd = build_lerobot_train_cmd(
        model_name,
        train_data_root,
        run_dir,
        steps=steps,
        batch_size=eff_batch,
        device=device,
        seed=seed,
        repo_id=repo_id,
        eval_split=eff_eval_split,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        num_workers=eff_workers,
        extra_args=extra_args,
        policy_path=resolved_policy_path,
        cameras=eff_cameras,
    )

    summary: dict[str, Any] = {
        "model_name": model_name,
        "policy_type": preset.policy_type,
        "policy_repo": resolved_policy_path or preset.policy_repo,
        "policy_revision": preset.policy_revision,
        "git_commit": read_git_commit(),
        "dataset_sha256": read_dataset_sha256(data_path),
        "data_root": str(data_path),
        "train_data_root": str(train_data_root),
        "val_root": str(val_path) if val_path is not None else None,
        "repo_id": repo_id,
        "hyperparams": {
            "steps": int(steps),
            "batch_size": eff_batch,
            "seed": int(seed),
            "eval_split": eff_eval_split,
            "num_workers": eff_workers,
            "use_lora": preset.use_lora,
            "lora_r": int(lora_r) if preset.use_lora else None,
            "lora_alpha": int(lora_alpha) if preset.use_lora else None,
            "mixed_precision": preset.mixed_precision if str(device).startswith("cuda") else "no",
            "cameras": list(eff_cameras),
            "empty_cameras": preset.empty_cameras,
            "load_vlm_weights": preset.load_vlm_weights,
            "policy_kwargs": dict(preset.policy_kwargs),
        },
        "class_conditioning": class_cond_info,
        "capability_probe": support,
        "command": cmd,
        "command_shell": format_shell_cmd(cmd),
        "device": device,
        "gpu_name": _gpu_name(device),
        "wall_s": 0.0,
        "gpu_hours": 0.0,
        "steps": int(steps),
        "final_loss": None,
        "min_loss": None,
        "mean_step_s": None,
        "loss_curve": [],
        "checkpoint_dir": str(run_dir / "checkpoints" / "last" / "pretrained_model"),
        "merged_dir": str(out_dir / "merged_policy") if preset.use_lora else None,
        "quantization_handoff": None,
        "dry_run": dry_run,
        "status": "dry_run" if dry_run else "running",
    }

    if dry_run:
        if preset.policy_type == "xvla" and quantize_xvla_bits:
            summary["quantization_handoff"] = run_xvla_quantization_handoff(
                out_dir / "merged_policy",
                out_dir / f"xvla_ptq_{quantize_xvla_bits}bit",
                bits=quantize_xvla_bits,
                dry_run=True,
            )
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary

    if run_dir.exists():
        shutil.rmtree(run_dir)
    exec_cmd = _resolve_lerobot_executable(cmd)
    log_path = out_dir / "train.log"
    t0 = time.perf_counter()
    log_lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            exec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_f.write(line)
            log_lines.append(line)
            sys.stdout.write(line)
        ret = proc.wait()
    wall_s = time.perf_counter() - t0
    parsed = parse_lerobot_train_log("".join(log_lines))
    summary["wall_s"] = round(wall_s, 2)
    summary["gpu_hours"] = round(wall_s / 3600.0, 4) if str(device).startswith("cuda") else 0.0
    summary["final_loss"] = parsed["final_loss"]
    summary["min_loss"] = parsed["min_loss"]
    summary["mean_step_s"] = parsed["mean_step_s"]
    summary["loss_curve"] = parsed["loss_curve"]

    if ret != 0:
        summary["status"] = "failed"
        summary["return_code"] = ret
        (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError(f"lerobot-train failed for {model_name} (exit {ret}); see {log_path}")

    ckpt_dir = _find_latest_checkpoint(run_dir)
    summary["checkpoint_dir"] = str(ckpt_dir) if ckpt_dir is not None else None
    if preset.use_lora and ckpt_dir is not None:
        merge_res = merge_lora_checkpoint(
            ckpt_dir,
            out_dir / "merged_policy",
            model_name=model_name,
            data_root=train_data_root,
            device=device,
            base_repo=resolved_policy_path or preset.policy_repo,
            base_revision=preset.policy_revision,
        )
        summary["merged_dir"] = merge_res["merged_dir"]
        summary["merge_info"] = merge_res

    if preset.policy_type == "xvla" and quantize_xvla_bits:
        q_target_str = summary["merged_dir"] or summary["checkpoint_dir"]
        if q_target_str:
            summary["quantization_handoff"] = run_xvla_quantization_handoff(
                Path(q_target_str),
                out_dir / f"xvla_ptq_{quantize_xvla_bits}bit",
                bits=quantize_xvla_bits,
                dry_run=False,
            )

    summary["status"] = "ok"
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def render_suite_markdown(suite_summary: dict[str, Any]) -> str:
    """Render a Markdown comparison table across trained models."""
    lines = [
        "# Numbat Multi-Model Pick Training Summary",
        "",
        f"- **Git commit:** `{suite_summary.get('git_commit', 'unknown')}`",
        f"- **Train data root:** `{suite_summary.get('data_root')}` (SHA-256: `{suite_summary.get('dataset_sha256') or 'n/a'}`)",
        f"- **Strict val root:** `{suite_summary.get('val_root') or 'none'}`",
        f"- **Device / GPU:** `{suite_summary.get('device')}` ({suite_summary.get('gpu_name')})",
        f"- **Total wall time:** `{suite_summary.get('total_wall_s', 0.0)} s` (`{suite_summary.get('total_gpu_hours', 0.0)} GPU-h`)",
        "",
        "| Model | Type | Cameras | LoRA | Batch | Steps | Precision | Final Loss | Mean Step (s) | Wall (s) | Status | Artifact |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for m in suite_summary.get("models", []):
        hp = m.get("hyperparams", {})
        cams = ",".join(hp.get("cameras", []))
        lora = f"r={hp['lora_r']}" if hp.get("use_lora") else "none"
        floss = f"{m['final_loss']:.4f}" if isinstance(m.get("final_loss"), (int, float)) else "—"
        ms = f"{m['mean_step_s']:.3f}" if isinstance(m.get("mean_step_s"), (int, float)) else "—"
        artifact = m.get("merged_dir") or m.get("checkpoint_dir") or "—"
        lines.append(
            f"| `{m['model_name']}` | `{m['policy_type']}` | {cams} | {lora} | {hp.get('batch_size')} | "
            f"{hp.get('steps')} | {hp.get('mixed_precision') or 'fp32'} | {floss} | {ms} | {m.get('wall_s', 0.0)} | "
            f"{m.get('status')} | `{artifact}` |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_models_arg(models_arg: str) -> list[str]:
    tokens = [t.strip() for t in models_arg.split(",") if t.strip()]
    if not tokens:
        raise ValueError("--models must specify at least one preset or 'all'")
    out: list[str] = []
    for tok in tokens:
        if tok == "all":
            for m in SUITE_MODELS:
                if m not in out:
                    out.append(m)
        elif tok in MODEL_PRESETS:
            if tok not in out:
                out.append(tok)
        else:
            raise ValueError(f"Unknown model preset {tok!r}; expected 'all' or subset of {sorted(MODEL_PRESETS)}")
    return out


def run_training_suite(
    models: Sequence[str],
    data_root: Path | str,
    output_dir: Path | str,
    *,
    val_root: Path | str | None = None,
    steps: int = 1000,
    batch_size: int | None = None,
    device: str = "cuda",
    seed: int = 1000,
    repo_id: str = DEFAULT_REPO_ID,
    eval_split: float = 0.0,
    lora_r: int = 16,
    lora_alpha: int = 16,
    num_workers: int | None = None,
    xvla_path: str | None = None,
    cameras: Sequence[str] | None = None,
    class_names: Sequence[str] | None = None,
    quantize_xvla_bits: int | None = None,
    use_qlora: bool = False,
    qlora_quant_type: str = "nf4",
    qlora_group_size: int = 64,
    qlora_double_quant: bool = True,
    dry_run: bool = False,
    continue_on_error: bool = False,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run one or more training presets sequentially and write unified JSON + Markdown summaries."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    t_suite = time.perf_counter()

    for model_name in models:
        p_override = xvla_path if model_name == "xvla" else None
        cam_override = cameras if model_name in ("act", "xvla") else None
        try:
            res = train_model(
                model_name,
                data_root,
                out_root / model_name,
                val_root=val_root,
                steps=steps,
                batch_size=batch_size,
                device=device,
                seed=seed,
                repo_id=repo_id,
                eval_split=eval_split,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                num_workers=num_workers,
                policy_path=p_override,
                cameras=cam_override,
                class_names=class_names,
                quantize_xvla_bits=quantize_xvla_bits,
                use_qlora=use_qlora,
                qlora_quant_type=qlora_quant_type,
                qlora_group_size=qlora_group_size,
                qlora_double_quant=qlora_double_quant,
                dry_run=dry_run,
                config_dir=config_dir,
            )
            results.append(res)
        except Exception as exc:  # noqa: BLE001
            if not continue_on_error:
                raise
            results.append({
                "model_name": model_name,
                "policy_type": MODEL_PRESETS[model_name].policy_type,
                "hyperparams": {"steps": steps, "batch_size": batch_size},
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "wall_s": 0.0,
            })

    total_wall = round(time.perf_counter() - t_suite, 2)
    suite_summary: dict[str, Any] = {
        "git_commit": read_git_commit(),
        "data_root": str(data_root),
        "val_root": str(val_root) if val_root is not None else None,
        "dataset_sha256": read_dataset_sha256(data_root),
        "device": device,
        "gpu_name": _gpu_name(device),
        "dry_run": dry_run,
        "total_wall_s": total_wall,
        "total_gpu_hours": round(sum(float(m.get("gpu_hours", 0.0)) for m in results), 4),
        "models": results,
    }
    (out_root / "suite_train_summary.json").write_text(json.dumps(suite_summary, indent=2) + "\n", encoding="utf-8")
    (out_root / "suite_train_summary.md").write_text(render_suite_markdown(suite_summary), encoding="utf-8")
    return suite_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--models",
        default="smolvla_1cam",
        help="Comma-separated presets (smolvla_1cam,smolvla_2cam,act,act_1cam,act_2cam,xvla) or 'all'",
    )
    parser.add_argument("--data-root", type=Path, help="LeRobot training dataset root")
    parser.add_argument("--val-root", type=Path, default=None, help="Strict held-out val split (forces eval_split=0.0)")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pick-suite"))
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=None, help="Override preset default batch size")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--eval-split", type=float, default=0.0, help="Ignored (forced 0.0) when --val-root is given")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=None, help="Default: 0 on Windows, 4 on Linux")
    parser.add_argument("--cameras", default=None, help="Override ACT cameras, e.g. 'wrist' or 'base,wrist'")
    parser.add_argument("--classes", default=None, help="Comma-separated class names for ACT one-hot conditioning")
    parser.add_argument("--xvla-path", default=None, help="Override X-VLA policy path (e.g. 2toINF/X-VLA-SoftFold or '')")
    parser.add_argument("--quantize-xvla-bits", type=int, choices=[4, 8], default=None)
    parser.add_argument("--qlora", action="store_true", help="Use 4-bit NF4/INT4 QLoRA for LoRA presets (smolvla_1cam, smolvla_2cam, xvla)")
    parser.add_argument("--qlora-quant-type", choices=["nf4", "int4"], default="nf4")
    parser.add_argument("--qlora-group-size", type=int, default=64)
    parser.add_argument("--no-double-quant", action="store_true", help="Disable QLoRA scale double quantization")
    parser.add_argument("--dry-run", action="store_true", help="Build commands & summaries without running training")
    parser.add_argument("--probe", action="store_true", help="Inspect lerobot.policies support for requested models and exit")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args(argv)

    selected = parse_models_arg(args.models)
    if args.probe:
        report = {
            m: check_policy_support(m, policy_path=args.xvla_path if m == "xvla" else None)
            for m in selected
        }
        print(json.dumps(report, indent=2))
        return 0 if all(v["supported"] for v in report.values()) else 1

    if args.data_root is None:
        parser.error("--data-root is required unless --probe is specified")

    cameras = [c.strip() for c in args.cameras.split(",") if c.strip()] if args.cameras else None
    classes = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None

    summary = run_training_suite(
        selected,
        args.data_root,
        args.output_dir,
        val_root=args.val_root,
        steps=args.steps,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        repo_id=args.repo_id,
        eval_split=args.eval_split,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        num_workers=args.num_workers,
        xvla_path=args.xvla_path,
        cameras=cameras,
        class_names=classes,
        quantize_xvla_bits=args.quantize_xvla_bits,
        use_qlora=args.qlora,
        qlora_quant_type=args.qlora_quant_type,
        qlora_group_size=args.qlora_group_size,
        qlora_double_quant=not args.no_double_quant,
        dry_run=args.dry_run,
        continue_on_error=args.continue_on_error,
    )
    print(render_suite_markdown(summary))
    failed = [m for m in summary["models"] if m.get("status") not in ("ok", "dry_run")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
