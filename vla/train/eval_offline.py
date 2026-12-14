#!/usr/bin/env python3
"""Offline open-loop action-chunk evaluation for Numbat manipulation policies.

Evaluates any checkpoint (merged SmolVLA, LoRA SmolVLA, ACT, X-VLA, or quantized/pruned PyTorch
checkpoint) on a held-out LeRobot dataset (strict validation split, zero specimen leakage).

Outputs written to ``--out``:
  * ``eval_offline.json`` — finite-value gate, overall joint & gripper accuracy, horizon breakdown
    at steps 0, 9, 24, 49 (0.1 s, 1.0 s, 2.5 s, 5.0 s at 10 Hz), plus ``by_class`` and ``by_specimen``.
  * ``eval_offline.md`` — Markdown summary tables.
  * ``trajectory_sample.png`` — Predicted vs ground-truth 6-joint + gripper curves (matplotlib Agg).

Example:
    uv run --project vla/env/train python vla/train/eval_offline.py \\
        --checkpoint outputs/pick-suite/smolvla_1cam/merged_policy \\
        --data-root datasets/pick-val --out outputs/pick-suite/smolvla_1cam/eval
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ID = "numbat/local-demonstrations"
DEFAULT_HORIZONS: tuple[int, ...] = (0, 9, 24, 49)


def _load_smoke_pins() -> tuple[str, str]:
    smoke_path = REPO_ROOT / "vla" / "env" / "smoke.py"
    if smoke_path.is_file():
        spec = importlib.util.spec_from_file_location("_numbat_eval_smoke", smoke_path)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return str(mod.MODEL_REPO), str(mod.MODEL_REVISION)
    return "lerobot/smolvla_base", "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"


SMOLVLA_REPO, SMOLVLA_REVISION = _load_smoke_pins()


def _load_object_classes(config_dir: Path | str | None = None) -> list[str]:
    cfg_dir = Path(config_dir) if config_dir else Path(os.environ.get("NUMBAT_CONFIG_DIR", REPO_ROOT / "config"))
    obj_path = cfg_dir / "objects.yaml"
    if not obj_path.is_file():
        return []
    data = yaml.safe_load(obj_path.read_text(encoding="utf-8"))
    return [str(c["name"]) for c in data.get("classes", [])]


def _feature_shape(feature: Any) -> tuple[int, ...]:
    if isinstance(feature, Mapping):
        return tuple(int(x) for x in feature["shape"])
    return tuple(int(x) for x in feature.shape)


def _append_or_resize_vector(vec: Any, target_dim: int, extra: Sequence[float] | None = None) -> Any:
    """Resize a 1-D numpy array or torch tensor to ``target_dim`` (appending ``extra`` if matching)."""
    is_numpy = isinstance(vec, np.ndarray)
    arr = np.asarray(vec, dtype=np.float32) if is_numpy else vec.detach().cpu().numpy().astype(np.float32)
    flat = arr.reshape(-1)
    cur_dim = flat.shape[0]
    if cur_dim == target_dim:
        return vec
    if target_dim > cur_dim:
        if extra is not None and cur_dim + len(extra) == target_dim:
            tail = np.asarray(extra, dtype=np.float32)
        else:
            tail = np.zeros(target_dim - cur_dim, dtype=np.float32)
        out = np.concatenate([flat, tail], axis=0)
    else:
        out = flat[:target_dim]
    if is_numpy:
        return out
    import torch

    return torch.from_numpy(out).to(dtype=vec.dtype, device=vec.device)


def _zeros_like_image(template: Any, shape: tuple[int, ...]) -> Any:
    if isinstance(template, np.ndarray):
        return np.zeros(shape, dtype=template.dtype)
    import torch

    return torch.zeros(shape, dtype=template.dtype, device=template.device)


def map_observation_for_policy(
    item: Mapping[str, Any],
    input_features: Mapping[str, Any],
    *,
    episode_meta: Mapping[str, Any] | None = None,
    class_names: Sequence[str] | None = None,
    empty_cameras: int = 0,
) -> dict[str, Any]:
    """Map a LeRobot dataset frame into the exact observation keys/shapes expected by a policy checkpoint.

    Handles:
      * 1-cam SmolVLA (``camera1`` <- ``wrist``, fallback ``front`` / ``base``)
      * 2-cam SmolVLA (``camera1`` <- ``base``, ``camera2`` <- ``wrist``)
      * Native ACT keys (``observation.images.wrist`` / ``observation.images.base``)
      * X-VLA keys (``observation.images.image`` / ``observation.images.image2``)
      * Class-conditioned ACT ``observation.state`` (appending one-hot class vector if expected dim matches)
    """
    batch: dict[str, Any] = {}

    # 1. Task / instruction
    if "task" in item and item["task"] is not None:
        batch["task"] = item["task"]
    elif episode_meta is not None:
        meta = episode_meta.get("metadata", episode_meta)
        if "instruction" in meta:
            batch["task"] = str(meta["instruction"])

    # 2. State vector (adapt dimension for class-conditioned ACT or 6-vs-7 state mismatches)
    if "observation.state" in item:
        state = item["observation.state"]
        if "observation.state" in input_features:
            expected_dim = _feature_shape(input_features["observation.state"])[0]
            one_hot: list[float] | None = None
            if class_names:
                meta = (episode_meta or {}).get("metadata", episode_meta or {})
                cls_id = meta.get("class_id") or meta.get("class")
                if cls_id in class_names:
                    one_hot = [1.0 if c == cls_id else 0.0 for c in class_names]
            state = _append_or_resize_vector(state, expected_dim, extra=one_hot)
        batch["observation.state"] = state

    # 3. Camera feature mapping
    expected_cams = sorted(k for k in input_features if k.startswith("observation.images."))
    avail_cams = sorted(k for k in item if k.startswith("observation.images."))
    if not expected_cams:
        for k in avail_cams:
            batch[k] = item[k]
        return batch

    # Exact matches first (covers ACT native keys and pre-renamed datasets)
    unmapped: list[str] = []
    for key in expected_cams:
        if key in item:
            batch[key] = item[key]
        else:
            unmapped.append(key)

    if unmapped:
        has_base = "observation.images.base" in item
        has_wrist = "observation.images.wrist" in item
        has_front = "observation.images.front" in item
        sample_img = item[avail_cams[0]] if avail_cams else None

        # SmolVLA camera1 / camera2 (/ camera3)
        if any(k.endswith((".camera1", ".camera2", ".camera3")) for k in unmapped):
            active_expected = [k for k in expected_cams if k.endswith((".camera1", ".camera2", ".camera3"))]
            if len(active_expected) == 1 and "observation.images.camera1" in unmapped:
                # 1-cam SmolVLA: prefer wrist -> front -> base
                if has_wrist:
                    batch["observation.images.camera1"] = item["observation.images.wrist"]
                elif has_front:
                    batch["observation.images.camera1"] = item["observation.images.front"]
                elif has_base:
                    batch["observation.images.camera1"] = item["observation.images.base"]
            else:
                # 2-cam or 3-cam SmolVLA: base -> camera1, wrist -> camera2
                if "observation.images.camera1" in unmapped:
                    if has_base:
                        batch["observation.images.camera1"] = item["observation.images.base"]
                    elif has_wrist:
                        batch["observation.images.camera1"] = item["observation.images.wrist"]
                    elif has_front:
                        batch["observation.images.camera1"] = item["observation.images.front"]
                if "observation.images.camera2" in unmapped:
                    if has_wrist and batch.get("observation.images.camera1") is not item.get("observation.images.wrist"):
                        batch["observation.images.camera2"] = item["observation.images.wrist"]
                    elif has_base and batch.get("observation.images.camera1") is not item.get("observation.images.base"):
                        batch["observation.images.camera2"] = item["observation.images.base"]
                    elif empty_cameras == 0 and sample_img is not None:
                        batch["observation.images.camera2"] = _zeros_like_image(
                            sample_img, _feature_shape(input_features["observation.images.camera2"])
                        )
                if "observation.images.camera3" in unmapped and empty_cameras == 0 and sample_img is not None:
                    batch["observation.images.camera3"] = _zeros_like_image(
                        sample_img, _feature_shape(input_features["observation.images.camera3"])
                    )

        # X-VLA image / image2
        if any(k.endswith((".image", ".image2")) for k in unmapped):
            want_two = "observation.images.image2" in expected_cams
            if "observation.images.image" in unmapped:
                if want_two and has_base:
                    batch["observation.images.image"] = item["observation.images.base"]
                elif has_wrist:
                    batch["observation.images.image"] = item["observation.images.wrist"]
                elif has_base:
                    batch["observation.images.image"] = item["observation.images.base"]
                elif has_front:
                    batch["observation.images.image"] = item["observation.images.front"]
            if "observation.images.image2" in unmapped:
                if has_wrist:
                    batch["observation.images.image2"] = item["observation.images.wrist"]
                elif sample_img is not None:
                    batch["observation.images.image2"] = _zeros_like_image(
                        sample_img, _feature_shape(input_features["observation.images.image2"])
                    )

    return batch


def _safe_float(val: float) -> float | None:
    return float(val) if math.isfinite(val) else None


def _subset_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    valid_mask: np.ndarray,
    *,
    gripper_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute joint (0..5, rad/deg) and gripper (6, [0, 1]) error metrics over masked valid & finite steps."""
    step_finite = np.isfinite(pred).all(axis=-1) & np.isfinite(target).all(axis=-1)
    mask = valid_mask & step_finite
    valid_steps = int(mask.sum())
    if valid_steps == 0:
        return {
            "valid_steps": 0,
            "joint_rmse_rad": None,
            "joint_rmse_deg": None,
            "joint_mae_rad": None,
            "joint_mae_deg": None,
            "joint_max_abs_rad": None,
            "joint_max_abs_deg": None,
            "per_joint_rmse_deg": None,
            "gripper_mae": None,
            "gripper_rmse": None,
            "gripper_binary_acc": None,
        }

    p = pred[mask]  # (K, D)
    t = target[mask]
    n_joints = min(6, p.shape[-1])
    err_j = p[:, :n_joints] - t[:, :n_joints]
    joint_rmse_rad = float(np.sqrt(np.mean(err_j**2)))
    joint_mae_rad = float(np.mean(np.abs(err_j)))
    joint_max_abs_rad = float(np.max(np.abs(err_j)))
    per_joint_rmse_deg = [
        float(np.degrees(np.sqrt(np.mean(err_j[:, j] ** 2)))) for j in range(n_joints)
    ]

    out: dict[str, Any] = {
        "valid_steps": valid_steps,
        "joint_rmse_rad": _safe_float(joint_rmse_rad),
        "joint_rmse_deg": _safe_float(math.degrees(joint_rmse_rad)),
        "joint_mae_rad": _safe_float(joint_mae_rad),
        "joint_mae_deg": _safe_float(math.degrees(joint_mae_rad)),
        "joint_max_abs_rad": _safe_float(joint_max_abs_rad),
        "joint_max_abs_deg": _safe_float(math.degrees(joint_max_abs_rad)),
        "per_joint_rmse_deg": per_joint_rmse_deg,
    }

    if p.shape[-1] >= 7:
        p_g = p[:, 6]
        t_g = t[:, 6]
        err_g = p_g - t_g
        out["gripper_mae"] = _safe_float(float(np.mean(np.abs(err_g))))
        out["gripper_rmse"] = _safe_float(float(np.sqrt(np.mean(err_g**2))))
        out["gripper_binary_acc"] = _safe_float(
            float(np.mean((p_g >= gripper_threshold) == (t_g >= gripper_threshold)))
        )
    else:
        out["gripper_mae"] = None
        out["gripper_rmse"] = None
        out["gripper_binary_acc"] = None
    return out


def compute_action_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    meta_rows: Sequence[Mapping[str, Any]] | None = None,
    valid_mask: np.ndarray | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    gripper_threshold: float = 0.5,
    fps: float = 10.0,
) -> dict[str, Any]:
    """Pure offline action-chunk metric computation (testable without any ML checkpoint).

    Args:
        pred: Predicted actions, shape ``(N, H, 7)`` or ``(N, 7)`` (6 joints in rad + gripper in [0, 1]).
        target: Ground-truth actions with identical shape.
        meta_rows: Optional length-``N`` sequence of dicts with ``class_id`` / ``specimen_id``.
        valid_mask: Optional boolean mask ``(N, H)`` marking non-padded steps within each episode.
        horizons: Step indices to break down (default ``(0, 9, 24, 49)`` = 0.1 s, 1.0 s, 2.5 s, 5.0 s at 10 Hz).
        gripper_threshold: Threshold for binary open/closed gripper accuracy (default 0.5).
        fps: Control frequency in Hz used to report horizon timestamps.
    """
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"pred shape {p.shape} != target shape {t.shape}")
    if p.ndim == 2:
        p = p[:, None, :]
        t = t[:, None, :]
    if p.ndim != 3 or p.shape[0] == 0 or p.shape[2] < 6:
        raise ValueError(f"Expected action arrays of shape (N, H, >=6), got {p.shape}")

    n_samples, horizon, action_dim = p.shape
    if valid_mask is None:
        mask = np.ones((n_samples, horizon), dtype=bool)
    else:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.ndim == 1 and horizon == 1:
            mask = mask[:, None]
        if mask.shape != (n_samples, horizon):
            raise ValueError(f"valid_mask shape {mask.shape} != ({n_samples}, {horizon})")

    if meta_rows is not None and len(meta_rows) != n_samples:
        raise ValueError(f"meta_rows length {len(meta_rows)} != num_samples {n_samples}")

    non_finite_pred = int((~np.isfinite(p)).sum())
    non_finite_target = int((~np.isfinite(t)).sum())
    finite_all = (non_finite_pred == 0) and (non_finite_target == 0)

    overall = _subset_metrics(p, t, mask, gripper_threshold=gripper_threshold)

    by_horizon: dict[str, dict[str, Any]] = {}
    for step in horizons:
        if 0 <= int(step) < horizon:
            h = int(step)
            h_metrics = _subset_metrics(p[:, h : h + 1, :], t[:, h : h + 1, :], mask[:, h : h + 1], gripper_threshold=gripper_threshold)
            h_metrics["step"] = h
            h_metrics["time_s"] = round((h + 1) / float(fps), 3)
            by_horizon[f"step_{h}"] = h_metrics

    by_class: dict[str, dict[str, Any]] = {}
    by_specimen: dict[str, dict[str, Any]] = {}
    if meta_rows is not None:
        class_groups: dict[str, list[int]] = {}
        spec_groups: dict[str, list[int]] = {}
        for idx, row in enumerate(meta_rows):
            cls = row.get("class_id") or row.get("class")
            if cls:
                class_groups.setdefault(str(cls), []).append(idx)
            spec = row.get("specimen_id") or row.get("specimen")
            if spec:
                spec_groups.setdefault(str(spec), []).append(idx)

        for cls_name, indices in sorted(class_groups.items()):
            idx_arr = np.asarray(indices, dtype=np.int64)
            entry = _subset_metrics(p[idx_arr], t[idx_arr], mask[idx_arr], gripper_threshold=gripper_threshold)
            entry["num_samples"] = len(indices)
            by_class[cls_name] = entry

        for spec_id, indices in sorted(spec_groups.items()):
            idx_arr = np.asarray(indices, dtype=np.int64)
            entry = _subset_metrics(p[idx_arr], t[idx_arr], mask[idx_arr], gripper_threshold=gripper_threshold)
            entry["num_samples"] = len(indices)
            by_specimen[spec_id] = entry

    return {
        "num_samples": n_samples,
        "horizon": horizon,
        "action_dim": action_dim,
        "fps": float(fps),
        "gripper_threshold": float(gripper_threshold),
        "finite_all": finite_all,
        "non_finite_pred_count": non_finite_pred,
        "non_finite_target_count": non_finite_target,
        "overall": overall,
        "by_horizon": by_horizon,
        "by_class": by_class,
        "by_specimen": by_specimen,
    }


def save_trajectory_plot(
    pred_chunk: np.ndarray,
    gt_chunk: np.ndarray,
    out_path: Path | str,
    *,
    fps: float = 10.0,
    title: str = "Offline Action-Chunk Sample",
    valid_len: int | None = None,
) -> str | None:
    """Save a 7-panel (6 joints in deg + gripper) predicted vs ground-truth curve using matplotlib Agg."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    pred_arr = np.asarray(pred_chunk, dtype=np.float64)
    gt_arr = np.asarray(gt_chunk, dtype=np.float64)
    horizon = pred_arr.shape[0]
    t_axis = (np.arange(horizon) + 1.0) / float(fps)
    end_k = horizon if valid_len is None else max(1, min(horizon, int(valid_len)))

    fig, axes = plt.subplots(4, 2, figsize=(12, 10), sharex=True)
    axes_flat = axes.ravel()
    for j in range(min(6, pred_arr.shape[1])):
        ax = axes_flat[j]
        ax.plot(t_axis[:end_k], np.degrees(gt_arr[:end_k, j]), label="Ground truth", linewidth=2.0, color="#1f77b4")
        ax.plot(t_axis[:end_k], np.degrees(pred_arr[:end_k, j]), label="Predicted", linewidth=1.8, linestyle="--", color="#d62728")
        ax.set_ylabel(f"joint{j + 1} (deg)")
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc="best", fontsize=8)

    if pred_arr.shape[1] >= 7:
        ax_g = axes_flat[6]
        ax_g.plot(t_axis[:end_k], gt_arr[:end_k, 6], label="Ground truth", linewidth=2.0, color="#1f77b4")
        ax_g.plot(t_axis[:end_k], pred_arr[:end_k, 6], label="Predicted", linewidth=1.8, linestyle="--", color="#d62728")
        ax_g.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0, label="threshold=0.5")
        ax_g.set_ylabel("gripper [0..1]")
        ax_g.set_ylim(-0.1, 1.1)
        ax_g.set_xlabel("horizon time (s)")
        ax_g.grid(True, alpha=0.3)
        ax_g.legend(loc="best", fontsize=8)

    axes_flat[7].axis("off")
    err_deg = np.degrees(pred_arr[:end_k, :6] - gt_arr[:end_k, :6])
    rmse_deg = float(np.sqrt(np.mean(err_deg**2))) if np.isfinite(err_deg).all() else float("nan")
    g_mae = float(np.mean(np.abs(pred_arr[:end_k, 6] - gt_arr[:end_k, 6]))) if pred_arr.shape[1] >= 7 else float("nan")
    axes_flat[7].text(
        0.05,
        0.55,
        f"Sample Joint RMSE: {rmse_deg:.2f} deg\nSample Gripper MAE: {g_mae:.3f}\nValid steps: {end_k}/{horizon}",
        fontsize=11,
        verticalalignment="center",
        family="monospace",
    )

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=140)
    plt.close(fig)
    return str(out_file)


def _fmt(val: Any, digits: int = 3) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "—"
    return f"{val:.{digits}f}"


def render_eval_markdown(result: Mapping[str, Any]) -> str:
    """Render ``eval_offline.md`` from an evaluation result dictionary."""
    finite = bool(result.get("finite_all", False))
    gate = "PASS (`finite_all=true`, 0 NaNs/Infs)" if finite else (
        f"FAIL (`finite_all=false`, non_finite_pred={result.get('non_finite_pred_count')})"
    )
    overall = result.get("overall", {})
    g_acc_val = overall.get("gripper_binary_acc")
    g_acc_str = f"{g_acc_val * 100.0:.1f}%" if isinstance(g_acc_val, (int, float)) else "—"
    lines = [
        "# Offline Policy Evaluation Report",
        "",
        f"- **Hard gate:** {gate}",
        f"- **Checkpoint:** `{result.get('checkpoint', 'n/a')}` (`{result.get('policy_type', 'unknown')}`)",
        f"- **Dataset:** `{result.get('data_root', 'n/a')}` (`{result.get('repo_id', '')}`)",
        f"- **Evaluated samples:** `{result.get('num_samples')}` chunks × `{result.get('horizon')}` steps @ `{result.get('fps', 10.0)} Hz`",
        "",
        "## Overall Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| `finite_all` | `{finite}` |",
        f"| `joint_rmse_rad` | {_fmt(overall.get('joint_rmse_rad'), 4)} rad |",
        f"| `joint_rmse_deg` | {_fmt(overall.get('joint_rmse_deg'), 2)} deg |",
        f"| `joint_mae_deg` | {_fmt(overall.get('joint_mae_deg'), 2)} deg |",
        f"| `joint_max_abs_deg` | {_fmt(overall.get('joint_max_abs_deg'), 2)} deg |",
        f"| `gripper_mae` | {_fmt(overall.get('gripper_mae'), 4)} |",
        f"| `gripper_rmse` | {_fmt(overall.get('gripper_rmse'), 4)} |",
        f"| `gripper_binary_acc` (@{result.get('gripper_threshold', 0.5)}) | {g_acc_str} |",
        "",
    ]

    by_horizon = result.get("by_horizon") or {}
    if by_horizon:
        lines.extend([
            "## Horizon Breakdown",
            "",
            "| Step | Time (s) | Joint RMSE (deg) | Joint MAE (deg) | Max Abs (deg) | Gripper MAE | Gripper Acc |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for key, h in by_horizon.items():
            gacc = f"{h['gripper_binary_acc'] * 100:.1f}%" if isinstance(h.get("gripper_binary_acc"), (int, float)) else "—"
            lines.append(
                f"| `{h.get('step', key)}` | {_fmt(h.get('time_s'), 1)} | {_fmt(h.get('joint_rmse_deg'), 2)} | "
                f"{_fmt(h.get('joint_mae_deg'), 2)} | {_fmt(h.get('joint_max_abs_deg'), 2)} | "
                f"{_fmt(h.get('gripper_mae'), 4)} | {gacc} |"
            )
        lines.append("")

    for section, title in (("by_class", "Per-Class Breakdown"), ("by_specimen", "Per-Specimen Breakdown")):
        groups = result.get(section) or {}
        if not groups:
            continue
        lines.extend([
            f"## {title}",
            "",
            "| Group | Samples | Joint RMSE (deg) | Joint MAE (deg) | Max Abs (deg) | Gripper MAE | Gripper Acc |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for name, g in groups.items():
            gacc = f"{g['gripper_binary_acc'] * 100:.1f}%" if isinstance(g.get("gripper_binary_acc"), (int, float)) else "—"
            lines.append(
                f"| `{name}` | {g.get('num_samples', 0)} | {_fmt(g.get('joint_rmse_deg'), 2)} | "
                f"{_fmt(g.get('joint_mae_deg'), 2)} | {_fmt(g.get('joint_max_abs_deg'), 2)} | "
                f"{_fmt(g.get('gripper_mae'), 4)} | {gacc} |"
            )
        lines.append("")

    if result.get("plot_path"):
        lines.append(f"Sample trajectory plot: `{Path(result['plot_path']).name}`")
        lines.append("")
    return "\n".join(lines)


def _detect_class_names(checkpoint: Path, data_root: Path, expected_state_dim: int) -> list[str] | None:
    """Locate class ordering for class-conditioned ACT checkpoints."""
    candidates = [
        data_root / "numbat-class-conditioning.json",
        checkpoint / "numbat-class-conditioning.json",
        checkpoint.parent / "numbat-class-conditioning.json",
        checkpoint.parent / "act_class_conditioned_train" / "numbat-class-conditioning.json",
    ]
    if len(checkpoint.parents) >= 4:
        candidates.append(checkpoint.parents[3] / "act_class_conditioned_train" / "numbat-class-conditioning.json")
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            names = data.get("class_names")
            if isinstance(names, list) and names:
                return [str(x) for x in names]
    # Fallback: check config/objects.yaml if state dim matches 7 + len(classes)
    obj_classes = _load_object_classes()
    if obj_classes and expected_state_dim == 7 + len(obj_classes):
        return obj_classes
    return None


def _policy_class_for_type(policy_type: str):
    mapping = {
        "smolvla": ("lerobot.policies.smolvla.modeling_smolvla", "SmolVLAPolicy"),
        "act": ("lerobot.policies.act.modeling_act", "ACTPolicy"),
        "xvla": ("lerobot.policies.xvla.modeling_xvla", "XVLAPolicy"),
    }
    if policy_type in mapping:
        mod_path, cls_name = mapping[policy_type]
        return getattr(importlib.import_module(mod_path), cls_name)
    from lerobot.policies.factory import get_policy_class

    return get_policy_class(policy_type)


def _load_policy_and_processors(
    checkpoint: Path,
    device: str,
    *,
    processor_path: Path | None = None,
    base_repo: str | None = None,
    base_revision: str | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Load merged, LoRA, ACT, X-VLA, or quantized/pruned PyTorch checkpoint + pre/post processors."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    # Case 1: direct .pt / .pth quantized or pruned PyTorch policy artifact
    if checkpoint.is_file() and checkpoint.suffix in (".pt", ".pth"):
        proc_dir = processor_path or checkpoint.parent
        config = PreTrainedConfig.from_pretrained(proc_dir)
        config.device = device
        loaded = torch.load(checkpoint, map_location=device, weights_only=False)
        policy = loaded if isinstance(loaded, torch.nn.Module) else loaded.get("policy") or loaded.get("model")
        if policy is None:
            raise ValueError(f"Unsupported .pt checkpoint format at {checkpoint}: expected nn.Module or dict with 'policy'")
        policy.to(device).eval()
        preprocess, postprocess = make_pre_post_processors(
            config,
            pretrained_path=str(proc_dir),
            preprocessor_overrides={"device_processor": {"device": device}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        return policy, config, preprocess, postprocess

    # Directory containing a quantized/pruned .pt alongside config.json
    for pt_name in ("quantized_policy.pt", "pruned_policy.pt", "xvla_int8.pt"):
        pt_file = checkpoint / pt_name
        if pt_file.is_file():
            return _load_policy_and_processors(pt_file, device, processor_path=processor_path or checkpoint)

    # Standard LeRobot directory (merged or LoRA)
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = device
    if hasattr(config, "load_vlm_weights"):
        config.load_vlm_weights = False

    policy_cls = _policy_class_for_type(config.type)
    adapter_cfg = checkpoint / "adapter_config.json"
    if adapter_cfg.is_file():
        from peft import PeftModel

        meta = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        repo = base_repo or meta.get("base_model_name_or_path") or (SMOLVLA_REPO if config.type == "smolvla" else None)
        rev = base_revision if base_revision is not None else (SMOLVLA_REVISION if repo == SMOLVLA_REPO else None)
        kwargs: dict[str, Any] = {"config": config, "strict": True}
        if rev:
            kwargs["revision"] = rev
        base = policy_cls.from_pretrained(repo, **kwargs)
        base.eval()
        policy = PeftModel.from_pretrained(base, str(checkpoint))
        policy.eval()
    else:
        policy = policy_cls.from_pretrained(str(checkpoint), config=config, local_files_only=True)
        policy.eval()

    proc_dir = processor_path or checkpoint
    preprocess, postprocess = make_pre_post_processors(
        config,
        pretrained_path=str(proc_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return policy, config, preprocess, postprocess


def _load_ground_truth_actions(data_root: Path) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[int, int]]]:
    """Read all ground-truth action vectors and episode bounds directly from parquet."""
    import pyarrow.parquet as pq

    action_chunks: list[np.ndarray] = []
    ep_chunks: list[np.ndarray] = []
    for p in sorted((data_root / "data").rglob("*.parquet")):
        tbl = pq.read_table(p, columns=["action", "episode_index"])
        action_chunks.append(np.asarray(tbl.column("action").to_pylist(), dtype=np.float64))
        ep_chunks.append(np.asarray(tbl.column("episode_index").to_pylist(), dtype=np.int64))
    actions = np.concatenate(action_chunks, axis=0)
    episodes = np.concatenate(ep_chunks, axis=0)
    bounds: dict[int, tuple[int, int]] = {}
    for ep_id in sorted(set(int(e) for e in episodes)):
        idx = np.nonzero(episodes == ep_id)[0]
        bounds[ep_id] = (int(idx[0]), int(idx[-1]) + 1)
    return actions, episodes, bounds


def _load_provenance_by_episode(data_root: Path) -> dict[int, dict[str, Any]]:
    path = data_root / "numbat-episodes.json"
    if not path.is_file():
        return {}
    entries = json.loads(path.read_text(encoding="utf-8"))
    return {int(e.get("episode_index", i)): e for i, e in enumerate(entries)}


def _detect_repo_id(data_root: Path, repo_id: str | None) -> str:
    if repo_id:
        return repo_id
    info_path = data_root / "meta" / "info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        feats = info.get("features", {})
        if "observation.images.front" in feats and "observation.images.wrist" not in feats:
            return "isYes/mycobot280-pick-place"
    return DEFAULT_REPO_ID


def evaluate_checkpoint(
    checkpoint: Path | str,
    data_root: Path | str,
    out_dir: Path | str,
    *,
    repo_id: str | None = None,
    device: str = "cuda",
    stride: int = 5,
    max_samples: int = 200,
    seed: int = 0,
    processor_path: Path | None = None,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run offline open-loop evaluation on a held-out LeRobot dataset and save JSON, Markdown, and PNG plot."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ckpt_path = Path(checkpoint)
    ds_root = Path(data_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eff_repo = _detect_repo_id(ds_root, repo_id)

    policy, config, preprocess, postprocess = _load_policy_and_processors(
        ckpt_path, device, processor_path=processor_path
    )
    ds = LeRobotDataset(eff_repo, root=ds_root, video_backend="pyav")
    fps = float(getattr(ds, "fps", 10.0))
    all_actions, all_eps, ep_bounds = _load_ground_truth_actions(ds_root)
    provenance = _load_provenance_by_episode(ds_root)

    expected_state_dim = (
        _feature_shape(config.input_features["observation.state"])[0]
        if "observation.state" in config.input_features
        else 7
    )
    eff_classes = list(class_names) if class_names else _detect_class_names(ckpt_path, ds_root, expected_state_dim)
    empty_cameras = int(getattr(config, "empty_cameras", 0))
    chunk_size = int(getattr(config, "chunk_size", 50))
    action_dim = int(all_actions.shape[1])

    # Build evenly strided evaluation indices across all episodes
    eval_indices: list[int] = []
    step = max(1, int(stride))
    for ep_id, (start_i, end_i) in sorted(ep_bounds.items()):
        eval_indices.extend(range(start_i, end_i, step))
    if max_samples > 0 and len(eval_indices) > max_samples:
        pick = np.linspace(0, len(eval_indices) - 1, max_samples, dtype=int)
        eval_indices = [eval_indices[i] for i in pick]
    if not eval_indices:
        raise ValueError(f"No evaluation frames found in dataset {ds_root}")

    sig_params = inspect.signature(policy.predict_action_chunk).parameters
    accepts_noise = "noise" in sig_params and hasattr(config, "max_action_dim")
    fixed_noise = None
    if accepts_noise:
        fixed_noise = torch.randn(
            (1, chunk_size, int(config.max_action_dim)),
            generator=torch.Generator().manual_seed(seed),
        )

    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    torch.manual_seed(seed)
    for idx in eval_indices:
        ep_id = int(all_eps[idx])
        ep_start, ep_end = ep_bounds[ep_id]
        ep_prov = provenance.get(ep_id, {})
        item = ds[idx]
        raw = map_observation_for_policy(
            item,
            config.input_features,
            episode_meta=ep_prov,
            class_names=eff_classes,
            empty_cameras=empty_cameras,
        )
        batch = preprocess(raw)
        policy.reset()
        with torch.inference_mode():
            if accepts_noise and fixed_noise is not None:
                raw_chunk = policy.predict_action_chunk(dict(batch), noise=fixed_noise.clone())
            else:
                raw_chunk = policy.predict_action_chunk(dict(batch))
        chunk = postprocess(raw_chunk)
        if hasattr(chunk, "detach"):
            chunk_np = chunk.detach().float().cpu().numpy()
        else:
            chunk_np = np.asarray(chunk, dtype=np.float64)
        if chunk_np.ndim == 3 and chunk_np.shape[0] == 1:
            chunk_np = chunk_np[0]
        elif chunk_np.ndim == 1:
            chunk_np = chunk_np[None, :]
        eff_h = min(chunk_size, chunk_np.shape[0])
        pred_h = chunk_np[:eff_h, :action_dim]

        gt_indices = np.minimum(idx + np.arange(eff_h), ep_end - 1)
        gt_h = all_actions[gt_indices, :action_dim]
        valid_h = (idx + np.arange(eff_h)) < ep_end

        preds.append(pred_h)
        targets.append(gt_h)
        masks.append(valid_h)

        ep_meta = ep_prov.get("metadata") or {}
        meta_rows.append({
            "dataset_index": int(idx),
            "episode_index": ep_id,
            "frame_index": int(idx - ep_start),
            "class_id": ep_meta.get("class_id") or ep_meta.get("class"),
            "specimen_id": ep_meta.get("specimen_id") or ep_meta.get("specimen"),
            "instruction": ep_meta.get("instruction") or item.get("task"),
        })

    pred_arr = np.stack(preds, axis=0)
    target_arr = np.stack(targets, axis=0)
    mask_arr = np.stack(masks, axis=0)

    metrics = compute_action_metrics(
        pred_arr,
        target_arr,
        meta_rows=meta_rows,
        valid_mask=mask_arr,
        horizons=DEFAULT_HORIZONS,
        gripper_threshold=0.5,
        fps=fps,
    )

    # Pick a representative sample with maximum valid horizon for the trajectory plot
    best_sample_i = int(np.argmax(mask_arr.sum(axis=1)))
    sample_meta = meta_rows[best_sample_i]
    plot_title = (
        f"{config.type} | ep={sample_meta['episode_index']} frame={sample_meta['frame_index']} "
        f"| class={sample_meta.get('class_id') or 'n/a'} | specimen={sample_meta.get('specimen_id') or 'n/a'}"
    )
    plot_path = save_trajectory_plot(
        pred_arr[best_sample_i],
        target_arr[best_sample_i],
        out / "trajectory_sample.png",
        fps=fps,
        title=plot_title,
        valid_len=int(mask_arr[best_sample_i].sum()),
    )

    result: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "policy_type": str(getattr(config, "type", "unknown")),
        "data_root": str(ds_root),
        "repo_id": eff_repo,
        "device": device,
        "stride": step,
        "seed": seed,
        "class_names": eff_classes,
        "plot_path": plot_path,
        **metrics,
    }
    (out / "eval_offline.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "eval_offline.md").write_text(render_eval_markdown(result), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Merged, LoRA, ACT, X-VLA, or quantized .pt checkpoint")
    parser.add_argument("--data-root", type=Path, required=True, help="Held-out LeRobot dataset directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for eval_offline.{json,md} and PNG plot")
    parser.add_argument("--repo-id", default=None, help="Dataset repo_id (auto-detected if omitted)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stride", type=int, default=5, help="Evaluate every Nth frame per episode")
    parser.add_argument("--max-samples", type=int, default=200, help="Maximum frames to evaluate (0 = unlimited)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--processor-path", type=Path, default=None, help="Optional directory containing policy processors")
    parser.add_argument("--classes", default=None, help="Optional comma-separated class names for class-conditioned ACT")
    args = parser.parse_args(argv)

    classes = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None
    result = evaluate_checkpoint(
        args.checkpoint,
        args.data_root,
        args.out,
        repo_id=args.repo_id,
        device=args.device,
        stride=args.stride,
        max_samples=args.max_samples,
        seed=args.seed,
        processor_path=args.processor_path,
        class_names=classes,
    )
    print(render_eval_markdown(result))
    return 0 if result["finite_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
