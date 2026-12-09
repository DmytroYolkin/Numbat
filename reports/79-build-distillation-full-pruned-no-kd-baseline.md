# #79 — Build distillation full → pruned (+ no-KD baseline)

| Field | Value |
|---|---|
| Issue | #79 |
| PR | see PR (`Part of #79`) |
| Author(s) | Nazar |
| Date | 2026-12-09 |
| Status | interim (proxy-verified; real `#16`/`#63` SmolVLA GPU checkpoint run pending GPU/checkpoint access) |

## Report

**Goal / acceptance:** VLA-07 step 4 — recover accuracy lost by FFN pruning via teacher-student knowledge distillation (action-chunk + optional action-expert feature matching on labelled demos + unlabelled logs) alongside an identical no-KD fine-tuning baseline; report loss curves and ready script.
**Result:** **partial (interim)** — Distillation pipeline (`vla/optimize/distill.py`) and unit tests (`vla/optimize/tests/test_distill.py`) are implemented and pass (`53 passed` across `vla/optimize/tests` and `config/tests`). On `DistillProxyVLA` (teacher `796,167` params → 20%-pruned student `675,735` params, `80` steps at `lr = 1e-4`, CPU), the **KD student** (`demos + unlabelled logs`, `α = 1.0`, `β = 0.2`) lowered held-out teacher MSE by **`40.9%`** (`0.001318 → 0.000779`, task MSE `0.001428 → 0.000875`) vs **`34.1%`** (`0.001318 → 0.000868`, task MSE `0.001428 → 0.000973`) for the **no-KD baseline** (`10.3%` lower final error with KD). Running on the `#16`/`#63` SmolVLA GPU checkpoint remains open.

### What we did
- Created [`vla/optimize/distill.py`](../vla/optimize/distill.py):
  - `compute_distill_loss`: combines supervised task MSE (`has_label=True`), action-chunk KD MSE (`α = 1.0`), and action-expert feature MSE (`β = 0.2`), supporting unlabelled robot logs (`has_label=False`) via teacher-only targets.
  - `build_pruned_student_from_teacher`: initializes a `20%`-pruned SwiGLU student from top teacher FFN channels.
  - `train_student` + `plot_loss_curves`: trains both KD and no-KD baseline students from identical initial weights and plots held-out validation MSE (`reports/assets/79/kd_vs_no_kd_loss.png`).
- Created [`vla/optimize/tests/test_distill.py`](../vla/optimize/tests/test_distill.py).
- Ran `PYTHONPATH=config pytest vla/optimize/tests config/tests -q` (`53 passed`) and `python vla/optimize/distill.py --proxy --steps 80 --out reports/assets/79`.

### Trials (`DistillProxyVLA`, `80` steps, CPU)
| # | Setup | Time (s) | Val task MSE (`before → after`) | Val teacher MSE (`before → after`) | Observation |
|---|---|---:|---|---|---|
| 1 | `lr = 5e-4` (abandoned initial hyperparam) | `5.902` / `8.526` | `0.001428 → 0.012286` (no-KD) / `0.003154` (KD) | `0.001318 → 0.012084` (no-KD) / `0.003056` (KD) | Initial `lr = 5e-4` was too large for teacher-sliced student weights; no-KD overfit `6` demos (`9×` worse val MSE), while KD stabilized at `4×` lower error. |
| 2 | **No-KD baseline** (`lr = 1e-4`, `6` demos) | `5.794` | `0.001428 → 0.000973` (`-31.9%`) | `0.001318 → 0.000868` (`-34.1%`) | Recovers smoothly at `lr = 1e-4` without unlabelled logs. |
| 3 | **KD student** (`lr = 1e-4`, `6` demos + `12` unlabelled logs, `α=1.0`, `β=0.2`) | `8.816` | `0.001428 → 0.000875` (`-38.7%`) | `0.001318 → 0.000779` (`-40.9%`) | Lowest held-out task & teacher MSE (`10.3%` lower MSE than no-KD). |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `lr = 5e-4` perturbed teacher-sliced weights on step 1 | Step size was too high relative to `0.0013` initial pruning MSE | Lowered default `DistillConfig.lr` from `5e-4` to `1e-4`; both students converged cleanly below baseline |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Combine action-chunk KD (`α=1.0`) + expert-feature KD (`β=0.2`) across demos and unlabelled logs | Action-only KD on labelled demos only | Feature matching + unlabelled logs lowered held-out teacher MSE by `10.3%` vs no-KD baseline | — |

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed.

### Evidence
- Loss curves: ![KD vs no-KD loss curves](assets/79/kd_vs_no_kd_loss.png)
- Raw JSON: [distill_proxy_summary.json](assets/79/distill_proxy_summary.json)
- Tests: `PYTHONPATH=config pytest vla/optimize/tests config/tests -q` → `53 passed`.
- Measurement setup: Laptop CPU (`13th Gen Intel Core i7-13700H`), Windows 11, Python `3.12.4`, `torch 2.7.0+cpu`, git base `9d7baa4`.

### Report-ready summary
Implemented the full-to-pruned teacher-student distillation pipeline (`vla/optimize/distill.py`, `#79`) supporting labelled demonstrations plus unlabelled robot logs, action-chunk and expert-feature KD losses, and a matched no-KD baseline. On `DistillProxyVLA` (`796k → 676k` params, `80` steps at `lr = 1e-4` on CPU), the KD student reduced held-out teacher MSE by `40.9%` (`0.001318 → 0.000779`) and task MSE by `38.7%` (`0.001428 → 0.000875`), outperforming the no-KD baseline (`0.000868` teacher MSE, `0.000973` task MSE). Running on the `#16`/`#63` SmolVLA GPU checkpoint remains to close `#79`.

### Follow-ups
- Run KD vs no-KD distillation on the `#16`/`#63` SmolVLA teacher + `#78` pruned student on the training GPU (`#81`).
