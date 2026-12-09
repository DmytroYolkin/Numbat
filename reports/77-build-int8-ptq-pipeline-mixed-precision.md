# #77 — Build INT8 PTQ pipeline (mixed precision)

| Field | Value |
|---|---|
| Issue | #77 |
| PR | see PR (`Part of #77`) |
| Author(s) | Nazar |
| Date | 2026-12-09 |
| Status | interim (proxy-verified; real `#16`/`#63` SmolVLA checkpoint run pending GPU/checkpoint access) |

## Report

**Goal / acceptance:** VLA-07 step 2, R-04 — mixed-precision INT8 PTQ keeping action-output layers, state/time projections, LayerNorm, and softmax in FP16; verify no silent FP fallback; report size, per-layer precision map, and output difference vs FP baseline.
**Result:** **partial (interim)** — Pipeline, precision-map builder, activation calibration hooks, silent-FP-fallback verifier, and drift measurement are implemented and tested (`54 passed` across `vla/optimize/tests` and `config/tests`). On `SmolVLAProxy` (`32` calibration samples, `16` eval samples, CPU), `60` of `96` leaf modules (`96.62%` of parameters) quantized to symmetric per-channel INT8 with `0` silent fallbacks, cutting theoretical weight storage from `3.2547 MiB` to `1.7117 MiB` (`1.901×`) at `mean_abs_diff = 0.00401`, `max_abs_diff = 0.01497`, and `cosine_similarity = 0.999967`. Running on the `#16` dry-run / `#63` fine-tuned SmolVLA checkpoint on GPU/Jetson remains open.

### What we did
- Created [`vla/optimize/int8_ptq.py`](../vla/optimize/int8_ptq.py) and [`vla/optimize/README.md`](../vla/optimize/README.md):
  - `classify_module_precision` / `build_precision_map`: assigns `"fp16"` to `LayerNorm`/`RMSNorm`/`BatchNorm`/`GroupNorm`, `Softmax`/`LogSoftmax`, `action_out_proj`, `action_in_proj`, `state_proj`, `action_time_mlp`, `lm_head`, and embeddings; assigns `"int8"` to all remaining `nn.Linear` backbone/expert layers.
  - `calibrate_activation_scales`: forward-hook pass collecting per-layer `min`/`max`/`absmax` and symmetric `int8_scale` across calibration samples (`docs/optimization-protocol.md`).
  - `WeightOnlyInt8Linear` + `quantize_model_int8`: per-channel symmetric INT8 weight quantization (`[-127, 127]` + `float16` scale).
  - `verify_no_silent_fp_fallback`: checks every `"int8"` entry in the precision map is replaced by a quantized module (raises `RuntimeError` on any float `nn.Linear` fallback).
  - `measure_ptq_drift` + CLI (`--proxy` and `--checkpoint <merged_smolvla_dir>`).
- Created [`vla/optimize/tests/test_int8_ptq.py`](../vla/optimize/tests/test_int8_ptq.py).
- Ran `python vla/optimize/int8_ptq.py --proxy --calib-samples 32 --runs 50 --out reports/assets/77`.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `SmolVLAProxy` mixed-precision INT8 PTQ (`32` calib, `16` eval, CPU) | `60` INT8 / `36` FP16 layers (`96.62%` INT8 params), `0` silent FP fallbacks; `3.2547 → 1.7117 MiB` (`1.901×`); `max_abs_diff = 0.01497`, `mean_abs_diff = 0.00401`, `MSE = 2.53e-5`, `cos_sim = 0.999967` | Sensitive action/state/time/norm/softmax layers stay FP16 while backbone/expert linears quantize cleanly. |
| 2 | CPU forward timing (`50` runs, `10` warmups, batch `1`) | FP32 `p50 = 23.044 ms` (`p95 = 30.942 ms`); weight-only INT8 `p50 = 29.571 ms` (`p95 = 34.965 ms`) | Expected on CPU because `WeightOnlyInt8Linear` dequantizes weights per forward pass; hardware INT8 speedup requires TensorRT / CUDA INT8 kernels on Jetson (`#81`/`#82`). |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None | — | — |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Keep `action_out_proj`, `action_in_proj`, `state_proj`, `action_time_mlp`, norms, and softmax FP16 | Uniform INT8 across all layers | Matches `#77` / `R-04` sensitivity constraint; preserves `0.999967` cosine similarity while still quantizing `96.62%` of weights | — |
| Leave `vla/env/train/uv.lock` and `vla/env/jetson/uv.lock` untouched | Add new quantization dependencies to `uv.lock` | Avoids breaking `#15` pinned lockfiles in CI; uses pure PyTorch primitives | — |

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed.

### Evidence
- Proxy summary & full per-layer precision map: [ptq_proxy_summary.json](assets/77/ptq_proxy_summary.json), [precision_map.json](assets/77/precision_map.json)
- Tests: `PYTHONPATH=config pytest vla/optimize/tests config/tests -q` → `54 passed`.
- Measurement setup: Laptop CPU (`13th Gen Intel Core i7-13700H`), Windows 11, Python `3.12.4`, `torch 2.7.0+cpu`, git base `9d7baa4`.

### Report-ready summary
Implemented the mixed-precision INT8 post-training quantization pipeline in `vla/optimize/int8_ptq.py` (`#77`) with automatic FP16 preservation for action/state/time projections, normalisation, and softmax layers, activation calibration hooks, explicit silent-FP-fallback verification, and drift reporting. On `SmolVLAProxy` (`32` calibration samples, `16` eval samples), `60/96` leaf modules (`96.62%` of parameters) quantized to per-channel INT8 with zero fallbacks, reducing weight size from `3.255 MiB` to `1.712 MiB` (`1.901×`) with `0.00401` mean abs diff and `0.999967` cosine similarity. Running the `--checkpoint` path on the `#16` dry-run / `#63` fine-tuned SmolVLA model on GPU/Jetson remains for completion.

### Follow-ups
- Run `python vla/optimize/int8_ptq.py --checkpoint <merged_smolvla_dir> --out outputs/77-ptq` on the `#16` dry-run / `#63` fine-tuned checkpoint on the training GPU / Jetson to close `#77`.
