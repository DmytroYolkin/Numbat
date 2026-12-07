# Numbat VLA Optimization Protocol & Calibration Set (#76)

Fixed evaluation protocol so every VLA optimization step (`#77` INT8 PTQ, `#78` pruning,
`#79` distillation, `#80` knob sweep) is compared fairly against the same baseline
(`VLA-07`, `G-05`, `G-07`).

---

## 1. Baseline & Measurement Rules

- **Baseline:** FP16 compiled policy (`#64`), running on the target Jetson Orin Nano in
  the documented `nvpmodel` power mode with `tegrastats` active.
- **Harness:** All latency, memory, and power measurements use `numbat_bench` (`#7`,
  `bench/README.md`):
  - Batch size `1` (robot runs one inference per control step).
  - `≥ 10` untimed warm-up runs followed by `≥ 100` timed runs (`--warmup 10 --runs 100`).
  - CUDA `synchronize()` around timed sections; `perf_counter_ns` per stage.
  - Record full setup metadata with every run: model/variant, precision, input size,
    hardware, power mode, JetPack/L4T version, runtime, and git commit.
- **Pass marks (`config/models.yaml`):**
  - Pick success (`VLA-01`): `≥ 16 / 20` (`80 %`)
  - Place success (`VLA-02`): `≥ 16 / 20` (`80 %`)
  - Optimization drop (`VLA-03`): `≤ 5` percentage points below the FP16 baseline
  - Free RAM on Jetson (`SYS-01`): `≥ 1.0 GB` (decimal `10^9` bytes)

---

## 2. Required Metrics Per Optimization Step

Every candidate variant must report all of the following metrics:

| Metric | Unit / Format | How measured |
|---|---|---|
| **Task success** | `k / n` (`%`) + **95 % Wilson CI** | Live trials (`n ≥ 20`), `python -m numbat_bench wilson k n` |
| **Partial stages** | `reach / grasp / lift / place` counts | Per-trial stage checklist |
| **Latency** | `p50 / p95 / p99 / max` (ms) | `numbat_bench` (`result.json`) |
| **Action rate** | Achieved `Hz` | `timed_runs / wall_time_s` (`numbat_bench`) |
| **Peak memory** | `GB` (process RSS + GPU/unified) | `tegrastats` / allocator peak during inference + ROS stack |
| **Model size** | `MB` or `GB` | On-disk artifact size (`.pt` / `.onnx` / `.engine`) |
| **Energy / inference** | `mJ` | `mean VDD_IN power (mW) × mean latency (s)` (`tegrastats`) |
| **Energy / episode** | `J` | `mean VDD_IN power (W) × episode duration (s)` |
| **Params / MACs** | `M` params · `GMACs` | Static model summary (`params`, `2 FLOPs = 1 MAC`) |

---

## 3. Live A/B Comparison Rules (`#83`)

When comparing an optimized variant against the FP16 baseline on the robot:

1. **Sample size:** `≥ 20` trials per condition (baseline vs. candidate).
2. **Matched start positions:** Use the same start positions and object orientations across
   conditions (using the 12-cell pick-zone grid in `docs/demonstration-protocol.md` and
   the `station_box_*` docking marks in `config/arena.yaml`).
3. **Interleaved order:** Alternate conditions (`A, B, A, B, ...` or balanced blocks) to
   cancel battery voltage sag, thermal throttling, and ambient lighting drift.
4. **Blind scorer:** The person scoring trial outcome and partial stages (`reach`, `grasp`,
   `lift`, `place`) must not know which variant (`A` or `B`) is active during the trial.

---

## 4. Calibration Set Definition (`#77`, `#78`)

- **Source:** Held-out validation demonstrations recorded in the target arena under
  deployment lighting (`#60`/`#61`/`#62`, exported via `vla/recording/export.py`).
  Exclude specimens marked `split: test` in [`config/specimens.yaml`](../config/specimens.yaml)
  and synthetic mock episodes from calibration.
- **Size:** **100–1,000** observation-action samples (recommended: **256–512** samples
  uniformly strided across held-out validation episodes, covering all required classes,
  boxes, lighting variations, and distractor scenes).
- **On-device accuracy check after export:**
  1. Run the FP16 baseline and the exported/quantized Jetson artifact on the same fixed
     calibration batch and fixed noise seed.
  2. Report action-chunk numerical drift (`max_abs_diff`, `mean_abs_diff`, MSE) relative
     to the action range before running live robot trials (`#82` / `#83`).

---

## 5. Result-Table Template

Copy this template into `reports/77-*`, `reports/78-*`, `reports/79-*`, `reports/80-*`,
`reports/81-*`, `reports/82-*`, `reports/83-*`, and `reports/84-*`:

```markdown
| Variant | Precision | Params (M) | GMACs | Size (GB) | Peak RAM (GB) | p50 / p99 (ms) | Rate (Hz) | Energy/inf (mJ) | Energy/ep (J) | Success (95% Wilson CI) | Partial (R/G/L/P) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Baseline (FP16 compiled) | fp16 | | | | | | | | | | |
| Variant 1 | | | | | | | | | | | |
```

Setup header to include below the table:
- **Hardware / Power mode / JetPack:** `<Jetson Orin Nano, nvpmodel, JetPack/L4T>`
- **Calibration set:** `<source dataset commit/ID, N samples, classes/boxes covered>`
- **On-device export check (vs FP16):** `<max_abs_diff, mean_abs_diff, MSE>`
