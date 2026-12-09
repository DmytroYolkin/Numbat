"""Unit tests for #79 teacher-student distillation and no-KD baseline."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from optimize.distill import (  # noqa: E402
    DistillConfig,
    DistillProxyVLA,
    _make_dataset,
    build_pruned_student_from_teacher,
    compute_distill_loss,
    train_student,
)


def test_compute_distill_loss_variants():
    s_act = torch.ones(1, 10, 7)
    gt = torch.zeros(1, 10, 7)
    t_act = torch.full((1, 10, 7), 0.5)
    s_feat = torch.ones(1, 10, 16)
    t_feat = torch.zeros(1, 10, 16)

    no_kd = compute_distill_loss(s_act, gt, alpha_action_kd=0.0, beta_feat_kd=0.0, has_label=True)
    assert no_kd["task_loss"].item() == 1.0
    assert no_kd["action_kd"].item() == 0.0
    assert no_kd["total"].item() == 1.0

    unlabelled = compute_distill_loss(
        s_act, None, teacher_actions=t_act, student_feat=s_feat, teacher_feat=t_feat,
        alpha_action_kd=1.0, beta_feat_kd=0.2, has_label=False,
    )
    assert unlabelled["task_loss"].item() == 0.0
    assert unlabelled["action_kd"].item() == 0.25
    assert unlabelled["feat_kd"].item() == 1.0
    assert abs(unlabelled["total"].item() - 0.45) < 1e-5


def test_kd_beats_no_kd_on_held_out_teacher_mse():
    torch.manual_seed(0)
    teacher = DistillProxyVLA(hidden=64, intermediate=128, n_blocks=2).eval()
    student_init = build_pruned_student_from_teacher(teacher, keep_ratio=0.75)

    demos = _make_dataset(teacher, n=4, seed=1)
    unlabelled = _make_dataset(teacher, n=8, seed=2)
    val = _make_dataset(teacher, n=6, seed=3)

    cfg = DistillConfig(steps=30, lr=1e-4, alpha_action_kd=1.0, beta_feat_kd=0.2, seed=0)
    no_kd = train_student(teacher, student_init, demos, unlabelled, val, cfg, use_kd=False)
    kd = train_student(teacher, student_init, demos, unlabelled, val, cfg, use_kd=True)

    assert kd["val_teacher_mse_after"] < kd["val_teacher_mse_before"]
    assert kd["val_teacher_mse_after"] < no_kd["val_teacher_mse_after"]
