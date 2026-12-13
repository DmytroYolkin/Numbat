#!/usr/bin/env python3
"""Knowledge distillation (full teacher -> pruned student) + no-KD baseline (#79, VLA-07 step 4)."""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import platform
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _import_sibling(module_name: str):
    if __package__:
        return importlib.import_module(f".{module_name}", package=__package__)
    return importlib.import_module(module_name)


@dataclass(frozen=True)
class DistillConfig:
    """Training hyperparameters for teacher-student distillation."""

    steps: int = 80
    lr: float = 1e-4
    alpha_action_kd: float = 1.0
    beta_feat_kd: float = 0.2
    seed: int = 0


def compute_distill_loss(
    student_actions: torch.Tensor,
    ground_truth_actions: torch.Tensor | None,
    teacher_actions: torch.Tensor | None = None,
    student_feat: torch.Tensor | None = None,
    teacher_feat: torch.Tensor | None = None,
    *,
    alpha_action_kd: float = 1.0,
    beta_feat_kd: float = 0.0,
    has_label: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute combined task + action-chunk KD + feature KD loss.

    Supports both labelled demonstrations (``has_label=True``) and unlabelled
    robot logs (``has_label=False``, where only teacher KD terms contribute).
    """
    zero = student_actions.new_zeros(())
    if has_label and ground_truth_actions is not None:
        s_task, gt_task = _align_action_for_task_loss(student_actions, ground_truth_actions)
        task_loss = F.mse_loss(s_task.float(), gt_task.float().to(s_task.device))
    else:
        task_loss = zero
    action_kd = (
        F.mse_loss(student_actions.float(), teacher_actions.float().to(student_actions.device))
        if (alpha_action_kd > 0.0 and teacher_actions is not None)
        else zero
    )
    feat_kd = (
        F.mse_loss(student_feat.float(), teacher_feat.float().to(student_feat.device))
        if (
            beta_feat_kd > 0.0
            and student_feat is not None
            and teacher_feat is not None
            and student_feat.shape == teacher_feat.shape
        )
        else zero
    )
    total = task_loss + alpha_action_kd * action_kd + beta_feat_kd * feat_kd
    return {
        "total": total,
        "task_loss": task_loss,
        "action_kd": action_kd,
        "feat_kd": feat_kd,
    }


def _align_action_for_task_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align predicted action chunk ``(B, T, D_pred)`` with single-frame or chunk ground truth."""
    if pred.shape == gt.shape:
        return pred, gt
    if pred.ndim == 3:
        if gt.ndim == 1:
            d = min(pred.shape[-1], gt.shape[-1])
            return pred[:, 0, :d], gt[:d].unsqueeze(0).expand(pred.shape[0], -1)
        if gt.ndim == 2:
            d = min(pred.shape[-1], gt.shape[-1])
            if gt.shape[0] == pred.shape[0]:
                return pred[:, 0, :d], gt[:, :d]
            t = min(pred.shape[1], gt.shape[0])
            return pred[:, :t, :d], gt[:t, :d].unsqueeze(0).expand(pred.shape[0], -1, -1)
        if gt.ndim == 3:
            b = min(pred.shape[0], gt.shape[0])
            t = min(pred.shape[1], gt.shape[1])
            d = min(pred.shape[2], gt.shape[2])
            return pred[:b, :t, :d], gt[:b, :t, :d]
    return pred, gt


class _SwiGLUBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.gate_proj = nn.Linear(hidden, intermediate)
        self.up_proj = nn.Linear(hidden, intermediate)
        self.down_proj = nn.Linear(intermediate, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1]), dim=-1)
        x = x + self.o_proj(torch.matmul(attn, v))
        h2 = self.norm2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class DistillProxyVLA(nn.Module):
    """SwiGLU proxy VLA returning ``actions`` and optional ``expert_features``."""

    def __init__(self, hidden: int = 128, intermediate: int = 512, n_blocks: int = 3) -> None:
        super().__init__()
        self.hidden = hidden
        self.intermediate = intermediate
        self.state_proj = nn.Linear(7, hidden)
        self.action_in_proj = nn.Linear(7, hidden)
        self.blocks = nn.ModuleList([_SwiGLUBlock(hidden, intermediate) for _ in range(n_blocks)])
        self.norm_out = nn.LayerNorm(hidden)
        self.action_out_proj = nn.Linear(hidden, 7)

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        *,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.action_in_proj(obs["noisy_actions"]) + self.state_proj(obs["state"]).unsqueeze(1)
        for blk in self.blocks:
            x = blk(x)
        feat = self.norm_out(x)
        actions = self.action_out_proj(feat)
        if return_features:
            return actions, feat
        return actions


def build_pruned_student_from_teacher(teacher: DistillProxyVLA, keep_ratio: float = 0.80) -> DistillProxyVLA:
    """Create a narrower student initialized from the top FFN channels of ``teacher``."""
    keep_dim = max(8, int(round((teacher.intermediate * keep_ratio) / 8) * 8))
    student = copy.deepcopy(teacher)
    student.intermediate = keep_dim
    with torch.no_grad():
        for blk in student.blocks:
            scores = (
                blk.up_proj.weight.norm(dim=1)
                * blk.gate_proj.weight.norm(dim=1)
                * blk.down_proj.weight.norm(dim=0)
            )
            idx, _ = torch.sort(torch.topk(scores, k=keep_dim).indices)

            for attr in ("gate_proj", "up_proj"):
                old: nn.Linear = getattr(blk, attr)
                new = nn.Linear(old.in_features, keep_dim, bias=old.bias is not None)
                new.weight.copy_(old.weight[idx])
                if old.bias is not None and new.bias is not None:
                    new.bias.copy_(old.bias[idx])
                setattr(blk, attr, new)

            old_d = blk.down_proj
            new_d = nn.Linear(keep_dim, old_d.out_features, bias=old_d.bias is not None)
            new_d.weight.copy_(old_d.weight[:, idx])
            if old_d.bias is not None and new_d.bias is not None:
                new_d.bias.copy_(old_d.bias)
            blk.down_proj = new_d
    return student


def _make_dataset(teacher: DistillProxyVLA, n: int, seed: int, label_noise: float = 0.01) -> list[dict[str, Any]]:
    g = torch.Generator().manual_seed(seed)
    items: list[dict[str, Any]] = []
    teacher.eval()
    with torch.no_grad():
        for _ in range(n):
            obs = {
                "state": torch.randn((1, 7), generator=g),
                "noisy_actions": torch.randn((1, 50, 7), generator=g),
            }
            target = teacher(obs) + label_noise * torch.randn((1, 50, 7), generator=g)
            items.append({"obs": obs, "target": target})
    return items


def _eval_student(
    teacher: DistillProxyVLA,
    student: DistillProxyVLA,
    val_demos: list[dict[str, Any]],
) -> tuple[float, float]:
    teacher.eval()
    student.eval()
    task_sq = 0.0
    kd_sq = 0.0
    elems = 0
    with torch.no_grad():
        for item in val_demos:
            s_act = student(item["obs"])
            t_act = teacher(item["obs"])
            task_sq += float(((s_act - item["target"]) ** 2).sum().item())
            kd_sq += float(((s_act - t_act) ** 2).sum().item())
            elems += s_act.numel()
    return task_sq / max(1, elems), kd_sq / max(1, elems)


def train_student(
    teacher: DistillProxyVLA,
    student_init: DistillProxyVLA,
    labelled_demos: list[dict[str, Any]],
    unlabelled_logs: list[dict[str, Any]],
    val_demos: list[dict[str, Any]],
    cfg: DistillConfig,
    *,
    use_kd: bool,
) -> dict[str, Any]:
    """Train ``student_init`` with KD (demos + unlabelled logs) or without KD (demos only)."""
    torch.manual_seed(cfg.seed)
    teacher.eval()
    student = copy.deepcopy(student_init)
    val_task_before, val_teacher_before = _eval_student(teacher, student, val_demos)

    opt = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=1e-4)
    loss_curve: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for step in range(1, cfg.steps + 1):
        student.train()
        opt.zero_grad()

        # Cycle through labelled demos (and unlabelled robot logs when use_kd=True).
        demo = labelled_demos[(step - 1) % len(labelled_demos)]
        s_act, s_feat = student(demo["obs"], return_features=True)
        with torch.no_grad():
            t_act, t_feat = teacher(demo["obs"], return_features=True)
        loss_d = compute_distill_loss(
            s_act,
            demo["target"],
            teacher_actions=t_act if use_kd else None,
            student_feat=s_feat if use_kd else None,
            teacher_feat=t_feat if use_kd else None,
            alpha_action_kd=cfg.alpha_action_kd if use_kd else 0.0,
            beta_feat_kd=cfg.beta_feat_kd if use_kd else 0.0,
            has_label=True,
        )
        step_loss = loss_d["total"]

        if use_kd and unlabelled_logs:
            ulog = unlabelled_logs[(step - 1) % len(unlabelled_logs)]
            su_act, su_feat = student(ulog["obs"], return_features=True)
            with torch.no_grad():
                tu_act, tu_feat = teacher(ulog["obs"], return_features=True)
            loss_u = compute_distill_loss(
                su_act,
                None,
                teacher_actions=tu_act,
                student_feat=su_feat,
                teacher_feat=tu_feat,
                alpha_action_kd=cfg.alpha_action_kd,
                beta_feat_kd=cfg.beta_feat_kd,
                has_label=False,
            )
            step_loss = 0.5 * (step_loss + loss_u["total"])

        step_loss.backward()
        opt.step()

        if step == 1 or step % 10 == 0 or step == cfg.steps:
            vt, vk = _eval_student(teacher, student, val_demos)
            loss_curve.append({
                "step": step,
                "train_loss": round(float(step_loss.item()), 6),
                "val_task_mse": round(vt, 6),
                "val_teacher_mse": round(vk, 6),
            })

    elapsed = round(time.perf_counter() - t0, 3)
    val_task_after, val_teacher_after = _eval_student(teacher, student, val_demos)
    return {
        "mode": "kd" if use_kd else "no_kd_baseline",
        "steps": cfg.steps,
        "train_time_s": elapsed,
        "val_task_mse_before": val_task_before,
        "val_task_mse_after": val_task_after,
        "val_teacher_mse_before": val_teacher_before,
        "val_teacher_mse_after": val_teacher_after,
        "loss_curve": loss_curve,
    }


def plot_loss_curves(
    kd_curve: list[dict[str, Any]],
    no_kd_curve: list[dict[str, Any]],
    out_png: Path,
    *,
    title: str = "Full -> 20%-pruned student: KD vs no-KD baseline (#79 proxy)",
) -> None:
    """Save held-out validation MSE curves comparing KD vs no-KD baseline."""
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.plot([p["step"] for p in no_kd_curve], [p["val_teacher_mse"] for p in no_kd_curve],
            marker="s", linestyle="--", label="no-KD baseline (val MSE vs teacher)")
    ax.plot([p["step"] for p in kd_curve], [p["val_teacher_mse"] for p in kd_curve],
            marker="o", label="KD student (val MSE vs teacher)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Held-out validation MSE")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def run_proxy_distillation(out_dir: Path, *, steps: int = 80) -> dict[str, Any]:
    """Run KD and no-KD baseline training on ``DistillProxyVLA``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    teacher = DistillProxyVLA(hidden=128, intermediate=512, n_blocks=3).eval()
    student_init = build_pruned_student_from_teacher(teacher, keep_ratio=0.80)

    labelled_demos = _make_dataset(teacher, n=6, seed=10)
    unlabelled_logs = _make_dataset(teacher, n=12, seed=20)
    val_demos = _make_dataset(teacher, n=8, seed=99)

    cfg = DistillConfig(steps=steps, lr=1e-4, alpha_action_kd=1.0, beta_feat_kd=0.2, seed=0)
    no_kd_res = train_student(teacher, student_init, labelled_demos, unlabelled_logs, val_demos, cfg, use_kd=False)
    kd_res = train_student(teacher, student_init, labelled_demos, unlabelled_logs, val_demos, cfg, use_kd=True)

    plot_loss_curves(kd_res["loss_curve"], no_kd_res["loss_curve"], out_dir / "kd_vs_no_kd_loss.png")
    summary = {
        "mode": "proxy",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "teacher_params": sum(p.numel() for p in teacher.parameters()),
        "student_params": sum(p.numel() for p in student_init.parameters()),
        "config": asdict(cfg),
        "no_kd_baseline": no_kd_res,
        "kd_student": kd_res,
    }
    (out_dir / "distill_proxy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class _ExpertFeatureTap:
    """Forward hook capturing the last action-expert norm or pre-head projection tensor."""

    def __init__(self, model: nn.Module, *, detach: bool = False) -> None:
        self.detach = detach
        self.tensor: torch.Tensor | None = None
        self.layer_name: str | None = None
        self.hook_kind: str = "none"
        self._handle: Any = None
        self._attach(model)

    @staticmethod
    def _extract_tensor(val: Any) -> torch.Tensor | None:
        if isinstance(val, torch.Tensor):
            return val
        if isinstance(val, (tuple, list)) and val and isinstance(val[0], torch.Tensor):
            return val[0]
        return None

    def _attach(self, model: nn.Module) -> None:
        named = list(model.named_modules())

        # Priority 1: last action-expert norm (e.g. lm_expert.norm, action_expert.*.norm)
        expert_norms = [
            (n, m)
            for n, m in named
            if ("expert" in n.lower() or "decoder" in n.lower())
            and ("norm" in n.lower() or "norm" in type(m).__name__.lower())
        ]
        # Priority 2: final_norm / norm_out
        final_norms = [
            (n, m)
            for n, m in named
            if n.lower().endswith(("final_norm", "norm_out", ".norm"))
        ]
        # Priority 3: pre-hook on action_out_proj / action_head (captures exact pre-head features)
        action_heads = [
            (n, m)
            for n, m in named
            if isinstance(m, nn.Linear)
            and any(k in n.lower() for k in ("action_out_proj", "action_head"))
        ]

        if action_heads:
            name, mod = action_heads[-1]
            self.layer_name = f"{name}:input"
            self.hook_kind = "pre_hook"

            def _pre_hook(_m: nn.Module, inputs: tuple[Any, ...]) -> None:
                t = self._extract_tensor(inputs)
                if t is not None:
                    self.tensor = t.detach() if self.detach else t

            self._handle = mod.register_forward_pre_hook(_pre_hook)
            return

        candidates = expert_norms or final_norms
        if candidates:
            name, mod = candidates[-1]
            self.layer_name = name
            self.hook_kind = "forward_hook"

            def _fwd_hook(_m: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
                t = self._extract_tensor(output)
                if t is not None:
                    self.tensor = t.detach() if self.detach else t

            self._handle = mod.register_forward_hook(_fwd_hook)

    def clear(self) -> None:
        self.tensor = None

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def _save_distilled_student(
    student: nn.Module,
    out_dir: Path,
    *,
    student_checkpoint: Path,
    policy_type: str,
    student_manifest: dict[str, Any] | None,
    extra_meta: dict[str, Any],
) -> Path:
    prune_mod = _import_sibling("ffn_prune")
    out_dir = Path(out_dir)
    if student_manifest is not None:
        manifest = dict(student_manifest)
        manifest["distillation"] = extra_meta
        return prune_mod.save_pruned_checkpoint(
            student,
            out_dir,
            source_checkpoint=student_checkpoint,
            policy_type=policy_type,
            pruning_manifest=manifest,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(student, "save_pretrained"):
        try:
            student.save_pretrained(out_dir)
        except Exception:
            torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, out_dir / "student_state.pt")
    else:
        torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, out_dir / "student_state.pt")
    for f in [*student_checkpoint.glob("policy_*processor*"), student_checkpoint / "tokenizer", student_checkpoint / "config.json"]:
        dst = out_dir / f.name
        if f.is_dir() and not dst.exists():
            shutil.copytree(f, dst)
        elif f.is_file() and not dst.exists():
            shutil.copy2(f, dst)
    (out_dir / "distill_meta.json").write_text(json.dumps(extra_meta, indent=2), encoding="utf-8")
    return out_dir


def _eval_checkpoint_student(
    teacher: nn.Module,
    student: nn.Module,
    val_items: list[dict[str, Any]],
    *,
    eval_fn,
) -> tuple[float, float]:
    teacher.eval()
    student.eval()
    task_sq = 0.0
    task_elems = 0
    kd_sq = 0.0
    kd_elems = 0
    with torch.no_grad():
        for item in val_items:
            s_act = eval_fn(student, item["batch"]).detach().float().cpu()
            t_act = eval_fn(teacher, item["batch"]).detach().float().cpu()
            kd_diff = s_act - t_act
            kd_sq += float((kd_diff * kd_diff).sum().item())
            kd_elems += kd_diff.numel()
            if item["target"] is not None:
                s_aligned, gt_aligned = _align_action_for_task_loss(s_act, item["target"].detach().float().cpu())
                t_diff = s_aligned - gt_aligned
                task_sq += float((t_diff * t_diff).sum().item())
                task_elems += t_diff.numel()
    return task_sq / max(1, task_elems), kd_sq / max(1, kd_elems)


def _train_checkpoint_student(
    teacher: nn.Module,
    student: nn.Module,
    student_init_state: dict[str, torch.Tensor],
    labelled_items: list[dict[str, Any]],
    unlabelled_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    cfg: DistillConfig,
    *,
    use_kd: bool,
    eval_fn,
    train_fn,
) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    student.load_state_dict(student_init_state, strict=True)
    teacher.eval()
    for p in student.parameters():
        p.requires_grad_(True)

    teacher_tap = _ExpertFeatureTap(teacher, detach=True)
    student_tap = _ExpertFeatureTap(student, detach=False)
    eval_every = max(1, min(10, cfg.steps // 5 or 1))
    val_task_before, val_teacher_before = _eval_checkpoint_student(teacher, student, val_items, eval_fn=eval_fn)

    opt = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=1e-4)
    loss_curve: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for step in range(1, cfg.steps + 1):
            student.train()
            opt.zero_grad()

            demo = labelled_items[(step - 1) % len(labelled_items)]
            student_tap.clear()
            teacher_tap.clear()
            s_act = train_fn(student, demo["batch"])
            s_feat = student_tap.tensor
            with torch.no_grad():
                t_act = eval_fn(teacher, demo["batch"]).detach() if use_kd else None
                t_feat = teacher_tap.tensor if use_kd else None

            loss_d = compute_distill_loss(
                s_act,
                demo["target"],
                teacher_actions=t_act if use_kd else None,
                student_feat=s_feat if use_kd else None,
                teacher_feat=t_feat if use_kd else None,
                alpha_action_kd=cfg.alpha_action_kd if use_kd else 0.0,
                beta_feat_kd=cfg.beta_feat_kd if use_kd else 0.0,
                has_label=demo["target"] is not None,
            )
            step_loss = loss_d["total"]

            if use_kd and unlabelled_items:
                ulog = unlabelled_items[(step - 1) % len(unlabelled_items)]
                student_tap.clear()
                teacher_tap.clear()
                su_act = train_fn(student, ulog["batch"])
                su_feat = student_tap.tensor
                with torch.no_grad():
                    tu_act = eval_fn(teacher, ulog["batch"]).detach()
                    tu_feat = teacher_tap.tensor
                loss_u = compute_distill_loss(
                    su_act,
                    None,
                    teacher_actions=tu_act,
                    student_feat=su_feat,
                    teacher_feat=tu_feat,
                    alpha_action_kd=cfg.alpha_action_kd,
                    beta_feat_kd=cfg.beta_feat_kd,
                    has_label=False,
                )
                step_loss = 0.5 * (step_loss + loss_u["total"])

            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            opt.step()

            if step == 1 or step % eval_every == 0 or step == cfg.steps:
                vt, vk = _eval_checkpoint_student(teacher, student, val_items, eval_fn=eval_fn)
                loss_curve.append({
                    "step": step,
                    "train_loss": round(float(step_loss.item()), 6),
                    "val_task_mse": round(vt, 6),
                    "val_teacher_mse": round(vk, 6),
                })
    finally:
        feature_layer = student_tap.layer_name
        teacher_tap.remove()
        student_tap.remove()
        student.eval()

    elapsed = round(time.perf_counter() - t0, 3)
    val_task_after, val_teacher_after = _eval_checkpoint_student(teacher, student, val_items, eval_fn=eval_fn)
    return {
        "mode": "kd" if use_kd else "no_kd_baseline",
        "steps": cfg.steps,
        "train_time_s": elapsed,
        "feature_hook_layer": feature_layer,
        "val_task_mse_before": val_task_before,
        "val_task_mse_after": val_task_after,
        "val_teacher_mse_before": val_teacher_before,
        "val_teacher_mse_after": val_teacher_after,
        "loss_curve": loss_curve,
    }


def run_checkpoint_distillation(
    teacher_checkpoint: Path,
    student_checkpoint: Path,
    out_dir: Path,
    *,
    data_root: Path | None = None,
    val_root: Path | None = None,
    repo_id: str = "numbat/local-demonstrations",
    steps: int = 50,
    lr: float = 1e-4,
    alpha_action_kd: float = 1.0,
    beta_feat_kd: float = 0.2,
    device: str = "cpu",
    seed: int = 0,
    num_train_samples: int = 24,
    num_val_samples: int = 12,
    unlabelled_fraction: float = 0.25,
) -> dict[str, Any]:
    """Distill a full teacher LeRobot policy into a pruned student + run matched no-KD baseline."""
    int8_mod = _import_sibling("int8_ptq")
    prune_mod = _import_sibling("ffn_prune")

    teacher_checkpoint = Path(teacher_checkpoint)
    student_checkpoint = Path(student_checkpoint)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher, teacher_cfg, policy_type = int8_mod.load_lerobot_policy(teacher_checkpoint, device=device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    student, _student_cfg, _student_type, student_manifest = prune_mod.load_pruned_checkpoint(
        student_checkpoint, device=device
    )
    student_init_state = {k: v.detach().clone() for k, v in student.state_dict().items()}

    if data_root is not None:
        train_batches, train_targets, noise = int8_mod.load_lerobot_calibration_batches(
            teacher_checkpoint,
            Path(data_root),
            repo_id=repo_id,
            num_samples=num_train_samples,
            device=device,
            seed=seed,
            include_targets=True,
        )
        val_src = Path(val_root) if val_root is not None else Path(data_root)
        val_batches, val_targets, _ = int8_mod.load_lerobot_calibration_batches(
            teacher_checkpoint,
            val_src,
            repo_id=repo_id,
            num_samples=num_val_samples,
            device=device,
            seed=seed + 99,
            include_targets=True,
        )
        all_train = [{"batch": b, "target": t} for b, t in zip(train_batches, train_targets)]
        n_unlabelled = int(round(len(all_train) * max(0.0, min(0.5, unlabelled_fraction))))
        labelled_items = all_train[n_unlabelled:] or all_train
        unlabelled_items = [{"batch": x["batch"], "target": None} for x in all_train[:n_unlabelled]]
        val_items = [{"batch": b, "target": t} for b, t in zip(val_batches, val_targets)]
        batch_source = f"lerobot:{data_root}"
    else:
        preprocess = None
        try:
            from lerobot.policies.factory import make_pre_post_processors  # noqa: PLC0415

            preprocess, _ = make_pre_post_processors(
                teacher_cfg,
                pretrained_path=str(teacher_checkpoint),
                preprocessor_overrides={"device_processor": {"device": device}},
                postprocessor_overrides={"device_processor": {"device": "cpu"}},
            )
        except Exception:
            preprocess = None

        train_batches, noise = int8_mod.build_synthetic_policy_batches(
            teacher_cfg, num_samples=num_train_samples, device=device, seed=seed + 10, preprocess=preprocess
        )
        val_batches, _ = int8_mod.build_synthetic_policy_batches(
            teacher_cfg, num_samples=num_val_samples, device=device, seed=seed + 99, preprocess=preprocess
        )
        g = torch.Generator().manual_seed(seed + 7)
        labelled_items = []
        unlabelled_items = []
        n_unlabelled = max(1, int(round(len(train_batches) * max(0.0, min(0.5, unlabelled_fraction)))))
        with torch.no_grad():
            for idx, b in enumerate(train_batches):
                if idx < n_unlabelled:
                    unlabelled_items.append({"batch": b, "target": None})
                else:
                    t_out = int8_mod.predict_action_chunk_deterministic(teacher, b, noise=noise).detach()
                    noisy_gt = t_out + 0.01 * torch.randn(t_out.shape, generator=g).to(t_out.device, t_out.dtype)
                    labelled_items.append({"batch": b, "target": noisy_gt})
            val_items = []
            for b in val_batches:
                t_out = int8_mod.predict_action_chunk_deterministic(teacher, b, noise=noise).detach()
                noisy_gt = t_out + 0.01 * torch.randn(t_out.shape, generator=g).to(t_out.device, t_out.dtype)
                val_items.append({"batch": b, "target": noisy_gt})
        batch_source = "synthetic"

    def _eval_fwd(m: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        return int8_mod.predict_action_chunk_deterministic(m, batch, noise=noise)

    def _train_fwd(m: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        return int8_mod.predict_action_chunk_differentiable(m, batch, noise=noise)

    cfg = DistillConfig(
        steps=steps,
        lr=lr,
        alpha_action_kd=alpha_action_kd,
        beta_feat_kd=beta_feat_kd,
        seed=seed,
    )

    no_kd_res = _train_checkpoint_student(
        teacher,
        student,
        student_init_state,
        labelled_items,
        unlabelled_items,
        val_items,
        cfg,
        use_kd=False,
        eval_fn=_eval_fwd,
        train_fn=_train_fwd,
    )
    no_kd_dir = _save_distilled_student(
        student,
        out_dir / "no_kd_student",
        student_checkpoint=student_checkpoint,
        policy_type=policy_type,
        student_manifest=student_manifest,
        extra_meta={"mode": "no_kd_baseline", "config": asdict(cfg), "result": no_kd_res},
    )

    kd_res = _train_checkpoint_student(
        teacher,
        student,
        student_init_state,
        labelled_items,
        unlabelled_items,
        val_items,
        cfg,
        use_kd=True,
        eval_fn=_eval_fwd,
        train_fn=_train_fwd,
    )
    kd_dir = _save_distilled_student(
        student,
        out_dir / "kd_student",
        student_checkpoint=student_checkpoint,
        policy_type=policy_type,
        student_manifest=student_manifest,
        extra_meta={"mode": "kd", "config": asdict(cfg), "result": kd_res},
    )

    plot_loss_curves(
        kd_res["loss_curve"],
        no_kd_res["loss_curve"],
        out_dir / "kd_vs_no_kd_loss.png",
        title=f"Teacher -> Pruned Student KD vs no-KD ({policy_type}, #79)",
    )

    summary = {
        "mode": "checkpoint",
        "policy_type": policy_type,
        "teacher_checkpoint": str(teacher_checkpoint),
        "student_checkpoint": str(student_checkpoint),
        "device": device,
        "batch_source": batch_source,
        "labelled_samples": len(labelled_items),
        "unlabelled_samples": len(unlabelled_items),
        "val_samples": len(val_items),
        "teacher_params": int(sum(p.numel() for p in teacher.parameters())),
        "student_params": int(sum(p.numel() for p in student.parameters())),
        "config": asdict(cfg),
        "no_kd_baseline": {**no_kd_res, "saved_checkpoint": str(no_kd_dir)},
        "kd_student": {**kd_res, "saved_checkpoint": str(kd_dir)},
    }
    (out_dir / "distill_checkpoint_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Knowledge distillation full->pruned + no-KD baseline (#79)")
    parser.add_argument("--proxy", action="store_true", help="Run KD vs no-KD on DistillProxyVLA")
    parser.add_argument("--teacher-checkpoint", type=Path, help="Merged teacher LeRobot checkpoint")
    parser.add_argument("--student-checkpoint", type=Path, help="Pruned student LeRobot checkpoint")
    parser.add_argument("--data-root", type=Path, default=None, help="Local LeRobot dataset root for distillation")
    parser.add_argument("--val-root", type=Path, default=None, help="Optional separate held-out validation dataset root")
    parser.add_argument("--repo-id", default="numbat/local-demonstrations", help="LeRobot dataset repo_id")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--alpha-action-kd", type=float, default=1.0)
    parser.add_argument("--beta-feat-kd", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("reports/assets/79"))
    args = parser.parse_args(argv)

    if args.proxy:
        summary = run_proxy_distillation(args.out, steps=args.steps)
    elif args.teacher_checkpoint and args.student_checkpoint:
        summary = run_checkpoint_distillation(
            args.teacher_checkpoint,
            args.student_checkpoint,
            args.out,
            data_root=args.data_root,
            val_root=args.val_root,
            repo_id=args.repo_id,
            steps=args.steps,
            lr=args.lr,
            alpha_action_kd=args.alpha_action_kd,
            beta_feat_kd=args.beta_feat_kd,
            device=args.device,
            seed=args.seed,
        )
    else:
        parser.error("Provide --proxy or both --teacher-checkpoint and --student-checkpoint")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
