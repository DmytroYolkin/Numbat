#!/usr/bin/env python3
"""Knowledge distillation (full teacher -> pruned student) + no-KD baseline (#79, VLA-07 step 4)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    task_loss = F.mse_loss(student_actions, ground_truth_actions) if (has_label and ground_truth_actions is not None) else zero
    action_kd = (
        F.mse_loss(student_actions, teacher_actions)
        if (alpha_action_kd > 0.0 and teacher_actions is not None)
        else zero
    )
    feat_kd = (
        F.mse_loss(student_feat, teacher_feat)
        if (beta_feat_kd > 0.0 and student_feat is not None and teacher_feat is not None)
        else zero
    )
    total = task_loss + alpha_action_kd * action_kd + beta_feat_kd * feat_kd
    return {
        "total": total,
        "task_loss": task_loss,
        "action_kd": action_kd,
        "feat_kd": feat_kd,
    }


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
) -> None:
    """Save held-out validation MSE curves comparing KD vs no-KD baseline."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.plot([p["step"] for p in no_kd_curve], [p["val_teacher_mse"] for p in no_kd_curve],
            marker="s", linestyle="--", label="no-KD baseline (val MSE vs teacher)")
    ax.plot([p["step"] for p in kd_curve], [p["val_teacher_mse"] for p in kd_curve],
            marker="o", label="KD student (val MSE vs teacher)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Held-out validation MSE")
    ax.set_title("Full -> 20%-pruned student: KD vs no-KD baseline (#79 proxy)")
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Knowledge distillation full->pruned + no-KD baseline (#79)")
    parser.add_argument("--proxy", action="store_true", help="Run KD vs no-KD on DistillProxyVLA")
    parser.add_argument("--teacher-checkpoint", type=Path, help="Merged teacher SmolVLA checkpoint")
    parser.add_argument("--student-checkpoint", type=Path, help="Pruned student SmolVLA checkpoint")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--out", type=Path, default=Path("reports/assets/79"))
    args = parser.parse_args(argv)

    if args.proxy:
        summary = run_proxy_distillation(args.out, steps=args.steps)
    elif args.teacher_checkpoint and args.student_checkpoint:
        summary = {
            "mode": "checkpoint_ready",
            "teacher": str(args.teacher_checkpoint),
            "student": str(args.student_checkpoint),
            "config": asdict(DistillConfig(steps=args.steps)),
        }
    else:
        parser.error("Provide --proxy or both --teacher-checkpoint and --student-checkpoint")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
