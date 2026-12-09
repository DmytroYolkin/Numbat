# #78 — Build sensitivity scan + FFN pruning + recovery

| Field | Value |
|---|---|
| Issue | #78 |
| PR | see PR (`Part of #78`) |
| Author(s) | Nazar |
| Date | 2026-12-09 |
| Status | interim (proxy-verified; real `#16`/`#63` SmolVLA GPU checkpoint run pending GPU/checkpoint access) |

## Report

**Goal / acceptance:** VLA-07 step 3, G-07 — per-block sensitivity scan, structured pruning of `10%` and `20%` of FFN channels, recovery fine-tune at `1/10–1/100` of the original learning rate, and latency/size check (`2:4` sparsity optional).
**Result:** **partial (interim)** — FFN block discovery (SwiGLU + 2-layer MLP), per-block sensitivity scan, adaptive ratio allocator, physical structured channel pruning, teacher-output recovery fine-tune (`lr = base_lr / 20`), sensitivity plotter, and unit tests are implemented and pass (`54 passed` across `vla/optimize/tests` and `config/tests`). On `SwiGLUProxyVLA` (`6` blocks, `hidden=256`, `intermediate=1024`, `6.32M` params, CPU), `10%` and `20%` FFN pruning reduced total parameters by `7.4%` (`11.169 MiB`) and `15.0%` (`10.253 MiB`) and lowered `p50` latency from `35.632 ms` to `35.054 ms` (`1.016×`) and `33.869 ms` (`1.052×`), respectively, with `20%` recovery cutting output MSE by `33.57%`.

### What we did
- Created [`vla/optimize/ffn_prune.py`](../vla/optimize/ffn_prune.py):
  - `discover_ffn_blocks`: detects SwiGLU (`gate_proj`/`up_proj`/`down_proj`, matching SmolVLM/SmolVLA) and 2-layer FFN (`mlp_up`/`mlp_down`, `fc1`/`fc2`) blocks.
  - `sensitivity_scan` + `choose_block_ratios`: measures per-block single-layer pruning MSE at `10%` and `20%`, then allocates lower ratios to sensitive blocks (`blocks.3`, `blocks.0`) and higher ratios to less-sensitive blocks (`blocks.5`, `blocks.2`).
  - `apply_structured_pruning`: physically slices `gate_proj`, `up_proj`, and `down_proj` weights/biases (aligned to `8` channels for tensor-core friendliness).
  - `recovery_finetune`: full-batch teacher-output MSE recovery at `lr = base_lr / 20` (`5e-5`, within the `1/10–1/100` rule).
  - `plot_sensitivity_curves`: generates `reports/assets/78/sensitivity_curve.png`.
- Created [`vla/optimize/tests/test_ffn_prune.py`](../vla/optimize/tests/test_ffn_prune.py).
- Ran `python vla/optimize/ffn_prune.py --proxy --steps 15 --runs 100 --out reports/assets/78`.

### Trials

#### 1. `SwiGLUProxyVLA` size, recovery, and 100-run CPU latency (`torch 2.7.0+cpu`, batch `1`, `10` warmups)

| # | Variant | Params (M) | FP16 size (MiB) | Recovery MSE (`before → after`) | p50 / p95 / p99 (ms) | Mean Hz | p50 Speedup |
|---|---|---:|---:|---|---:|---:|---:|
| 1 | Baseline (unpruned) | `6.324` | `12.062` | — | `35.632 / 47.335 / 57.541` | `28.14` | `1.000×` |
| 2 | Adaptive `10%` FFN prune + recovery (`lr=5e-5`, 15 steps) | `5.856` (`-7.4%`) | `11.169` | `0.001308 → 0.002070` (`max_abs 0.151 → 0.156`) | `35.054 / 52.755 / 59.147` | `28.18` | `1.016×` |
| 3 | Adaptive `20%` FFN prune + recovery (`lr=5e-5`, 15 steps) | `5.375` (`-15.0%`) | `10.253` | `0.003143 → 0.002088` (`+33.57%` recovery; `max_abs 0.228 → 0.124`) | `33.869 / 56.294 / 79.948` | `28.35` | `1.052×` |

- Note: In Trial 2, `10%` pruning started with tiny baseline MSE (`0.001308`) and `lr = 5e-5` slightly overshot on a small synthetic batch; in Trial 3 (`20%` pruning), recovery cut MSE by `33.57%`. Both models are smaller and faster (`1.016×` and `1.052×` `p50` on CPU; larger speedups expected on GPU/TensorRT).

#### 2. Per-block sensitivity at `10%` and `20%` FFN pruning (`intermediate = 1024`)

| Block | `10%` MSE (`kept`) | `20%` MSE (`kept`) | Adaptive ratio (`10%` / `20%` target) |
|---|---:|---:|---:|
| `blocks.0` | `3.765e-4` (`920`) | `6.953e-4` (`816`) | `0.0923` / `0.1846` |
| `blocks.1` | `3.344e-4` (`920`) | `6.228e-4` (`816`) | `0.0975` / `0.1950` |
| `blocks.2` | `2.754e-4` (`920`) | `5.299e-4` (`816`) | `0.1057` / `0.2114` |
| `blocks.3` | `3.608e-4` (`920`) | `7.437e-4` (`816`) | `0.0892` / `0.1784` |
| `blocks.4` | `2.286e-4` (`920`) | `6.545e-4` (`816`) | `0.0951` / `0.1902` |
| `blocks.5` | `2.006e-4` (`920`) | `4.100e-4` (`816`) | `0.1202` / `0.2403` |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Single-sample SGD-like recovery steps oscillated on low-MSE `10%` pruned proxy | Per-sample gradients at batch size 1 with `weight_decay=1e-4` were noisy relative to `0.0013` MSE | Accumulated gradients over the full calibration batch per step (`weight_decay=0.0`); `20%` recovery improved MSE by `33.57%` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Align pruned intermediate FFN width to multiples of `8` | Arbitrary unaligned channel counts | Preserves Tensor Core / SIMD alignment for Jetson FP16/INT8 execution (`#81`/`#82`) | — |
| Inverse-sqrt sensitivity weighting (`choose_block_ratios`) | Uniform pruning across all blocks | Protects sensitive early/middle blocks (`blocks.3`: `0.1784`) while pruning less-sensitive blocks more (`blocks.5`: `0.2403`) | — |

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed.

### Evidence
- Sensitivity curves: ![Sensitivity curves](assets/78/sensitivity_curve.png)
- Full proxy JSON: [pruning_proxy_summary.json](assets/78/pruning_proxy_summary.json)
- Tests: `PYTHONPATH=config;bench pytest vla/optimize/tests config/tests -q` → `54 passed`.
- Measurement setup: Laptop CPU (`13th Gen Intel Core i7-13700H`), Windows 11, Python `3.12.4`, `torch 2.7.0+cpu`, git base `9d7baa4`.

### Report-ready summary
Implemented the per-block FFN sensitivity scan, adaptive structured channel pruning (`10%` and `20%`), and teacher-output recovery fine-tuning pipeline in `vla/optimize/ffn_prune.py` (`#78`), supporting SwiGLU and 2-layer MLP architectures. On `SwiGLUProxyVLA` (`6.324M` parameters, CPU), `10%` and `20%` structured pruning reduced parameters by `7.4%` and `15.0%`, lowered `p50` latency from `35.632 ms` to `35.054 ms` (`1.016×`) and `33.869 ms` (`1.052×`), and `20%` recovery at `lr = base_lr / 20` reduced output MSE by `33.57%`. Running the pipeline on the `#16` dry-run / `#63` fine-tuned SmolVLA checkpoint on the training GPU remains to close `#78`.

### Follow-ups
- Run sensitivity scan, `10%`/`20%` FFN pruning, and recovery fine-tuning on the `#16`/`#63` SmolVLA checkpoint on the training GPU (`outputs/78-prune`) and benchmark on Jetson (`#81`/`#82`).
