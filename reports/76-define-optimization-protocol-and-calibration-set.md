# #76 — [vla] Define optimization protocol and calibration set

| Field | Value |
|---|---|
| Issue | #76 |
| PR | Linked from issue #76 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-06 |
| Status | final — ready for team review in PR |

## Report

**Goal / acceptance:** VLA-07, G-05, G-07.
1. `docs/optimization-protocol.md` + result-table template: **pass** (defines FP16 compiled baseline `#64`, `numbat_bench` `#7` rules, all required metrics, live A/B rules, and a copy-ready Markdown result table).
2. Calibration set defined (source, size): **pass** (100–1,000 samples, recommended 256–512 uniformly strided from held-out validation demonstrations in deployment lighting, plus on-device FP16-vs-optimized numerical drift check).

**Result:** pass (protocol/documentation deliverable). All optimization steps (`#77` INT8 PTQ, `#78` FFN pruning, `#79` distillation, `#80` knob sweep, `#82`/`#83` Jetson & live A/B trials) share one fixed comparison protocol aligned with `numbat_bench` (`#7`) and `config/models.yaml`.

### What we did
- Created [`docs/optimization-protocol.md`](../docs/optimization-protocol.md) covering:
  - Baseline (`#64` FP16 compiled policy) and `numbat_bench` rules (batch 1, `≥ 10` warm-up, `≥ 100` timed runs, `tegrastats` power/energy, `VLA-01`/`VLA-02`/`VLA-03`/`SYS-01` pass marks).
  - Required per-step metrics: success with 95 % Wilson CI + partial stages (`reach`/`grasp`/`lift`/`place`), `p50`/`p95`/`p99`/`max` latency, achieved action rate (Hz), peak memory, model size, energy per inference (mJ) and per episode (J), params (M), and GMACs.
  - Live A/B comparison rules (`≥ 20` trials/condition, matched start positions, interleaved order, blind scorer).
  - Calibration set spec (100–1,000 arena samples from held-out validation demos, never test specimens `5–6` or synthetic mocks) and post-export on-device accuracy check (`max_abs_diff`, `mean_abs_diff`, MSE vs FP16).
  - Copy-ready result-table template for `#77`–`#84`.
- Linked `optimization-protocol.md` from [`docs/README.md`](../docs/README.md).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Cross-checked protocol against `bench/README.md`, `config/models.yaml`, and `docs/budget.md` | Pass marks (`16/20`, `≤ 5` pt drop, `≥ 1.0 GB` free RAM), `numbat_bench` CLI flags, and `2 FLOPs = 1 MAC` convention match repo specs | No code or config changes required. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None | — | — |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Stride 256–512 samples from held-out validation demos (`#60`/`#61`/`#62`) for calibration | Use training set; use synthetic/public data | Avoids calibrating on training data or out-of-domain public lighting while keeping test specimens `5–6` completely untouched. | No spec change |

### Adjustments
- No config/spec changes; aligns with `config/models.yaml`, `bench/README.md` (`#7`), and `docs/budget.md` (`#8`).

### Evidence
- [`docs/optimization-protocol.md`](../docs/optimization-protocol.md), [`docs/README.md`](../docs/README.md).
- Measurement setup: documentation/protocol deliverable; no robot or GPU run performed.

### Report-ready summary
Defined the fixed VLA optimization protocol and calibration-set specification in `docs/optimization-protocol.md`. It standardizes the FP16 compiled baseline, `numbat_bench` metrics (95 % Wilson CI, partial stages, p50/p99 latency, action rate, peak memory, model size, energy/inference, energy/episode, params/MACs), live A/B rules, a 100–1,000-sample arena calibration set with post-export drift checks, and a result-table template. Ready for team review in the PR.

### Follow-ups
- #77 / #78 / #80: apply this protocol and result-table template to INT8 PTQ, FFN pruning, and VLA knob-sweep experiments.
