# #7 — [infra] Build benchmark harness (p50/p99, energy, Wilson CI)

| Field | Value |
|---|---|
| Issue | #7 |
| PR | see PR "Closes #7" |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | final |

## Report

**Goal / acceptance:** G-04, G-05, G-07, G-11 and the context/03 benchmark rules. The harness runs on the laptop CPU with a dummy model and writes JSON + CSV + plot. It parses a saved tegrastats log (fixture in the repo). Wilson check: 16/20 → [58 %, 92 %] and 7/10 → [40 %, 89 %].
**Result:** pass. A dummy run on the laptop gives p50 0.843 ms, p99 1.059 ms and 1174 Hz over 100 runs, with all three files written. The tegrastats fixtures parse to the expected values. Wilson gives 16/20 → [58.4 %, 91.9 %] and 7/10 → [39.7 %, 89.2 %]. 24/24 tests pass.

### What we did
- Package `bench/numbat_bench` (`pip install -e bench`):
  - `stats.py`: `percentile` (linear, same as NumPy), `latency_summary` (p50/p95/p99/max/min/mean/std), `wilson_ci`, `success_table` + markdown.
  - `plugin.py`: `ModelPlugin` with load → sample_input → preprocess → infer → postprocess, plus `synchronize` and `setup`; `load_plugin("pkg.mod:Class")`.
  - `dummy.py`: NumPy MLP, so the harness runs without ML libraries.
  - `runner.py`: protocol. Warm-up, then ≥ 100 timed runs (fewer only with `allow_short`, marked `protocol.ok=false`). Batch 1 only. Inputs are prepared outside the timing. Each step is timed with `perf_counter_ns` and followed by `synchronize()`. Achieved Hz comes from the wall time of the timed loop.
  - `tegrastats.py`: parser for the JetPack 5 and 6 line formats (RAM, swap, CPU per core with `off`, GPU %, temperatures, power rails current/average). Also a background `TegrastatsLogger` (command can be replaced by a fake stream), `MemAvailable` sampling for SYS-01, a summary over the timed window, and energy per inference = average `VDD_IN` × mean latency.
  - `metadata.py`: model, input size, precision, hardware (device-tree model on Jetson), power mode (`nvpmodel -q`), L4T release, runtime, batch, OS, Python, git commit, UTC time. Precedence: CLI > plug-in > auto-detected. Anything not detectable is `unknown`.
  - `output.py`: `result.json`, `latencies.csv` (per run and step), `latency.png` (trace + histogram with p50/p99), success bar chart with Wilson error bars.
  - CLI: `python -m numbat_bench run | tegrastats | wilson`.
- Fixtures `bench/tests/fixtures/tegrastats_*.log` (synthetic, see Decisions) with expected values in their README.
- CI workflow `bench`: 24 unit tests + a 100-run dummy smoke run, uploaded as an artifact.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `pytest bench/tests` (first run) | 23/24 passed | `wilson_ci(10, 10)` upper bound = 0.9999999999999999, not 1.0 (see errors) |
| 2 | After fix | 24/24 passed, 5.4 s | — |
| 3 | `numbat_bench run` with dummy MLP 64×64×3 → 256 → 4, FP32 NumPy, 10 warm-up + 100 timed runs | total p50 **0.843 ms**, p95 0.984 ms, p99 **1.059 ms**, max 1.111 ms, mean 0.848 ms; **1174 Hz**; load 0.098 s. infer p50 0.788 ms, preprocess 0.037 ms, postprocess 0.017 ms | Writes `result.json`, `latencies.csv` (100 rows), `latency.png`. Power `n/a` (no tegrastats on the laptop), so energy is `n/a` |
| 4 | `numbat_bench tegrastats` on the JP6 fixture | 6 samples; VDD_IN avg 7.433 W, max 10.0 W; RAM used max 3420/7620 MB; GPU max 92 %; temp max 52.8 °C | Matches the hand-computed values in the fixtures README |
| 5 | JP5 fixture | 2 samples (non-tegrastats line skipped); `GPU@-256C` ignored; `GR3D_FREQ 75%` without frequency parsed | — |
| 6 | Fake tegrastats stream at constant 8 W during a 100-run benchmark | power_avg 8.000 W; energy = 8 W × mean latency (test passes) | Checks that the logger window lines up with the timed runs |
| 7 | `wilson 16 20` / `wilson 7 10` | [58.4 %, 91.9 %] / [39.7 %, 89.2 %] | Rounds to the issue's [58 %, 92 %] and [40 %, 89 %] |
| 8 | CI `bench` workflow | see PR checks | — |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `wilson_ci(10, 10)` returned 0.9999999999999999 | Float rounding of centre + half-width when p = 1 | Bounds set exactly at s = 0 (low = 0) and s = n (high = 1); test added |
| CLI output showed `�` on Windows | `·` separator not in the Windows console code page | ASCII `\|` separators in CLI output |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Energy uses **mean** latency × average `VDD_IN` | p50 latency; integrate power over the timed window ÷ runs | Mean × average power = total energy ÷ runs, so it adds up over an episode; p50 would under-count tail runs. The formula is stored in `protocol.energy_formula` | — |
| `VDD_IN` is the default rail | `VDD_CPU_GPU_CV` | Module input power = what the battery pays (Jetson only; dashboard states this, §11.1). Rail selectable with `--rail` | — |
| Refuse < 100 runs unless flagged | Warn only | context/03 §6 requires ≥ 100; short runs stay possible for smoke tests but are marked | — |
| tegrastats fixtures are **synthetic** lines in the documented format | Wait for a real robot log | No robot access before EC-06 (#19). Marked synthetic in the fixtures README; a real log is added as a follow-up | — |
| Own workflow `bench.yml` | Extend `python.yml` from #5 | #7 then does not depend on #5's review; #3 consolidates CI | — |
| RAM: report `total − used` **and** sampled `MemAvailable` | Only tegrastats used/total | tegrastats has no "available"; SYS-01 needs available RAM ≥ 1 GB | — |

### Adjustments
- None to the design. Implements G-04 (p99 reported everywhere), G-05 (Wilson CI) and G-11 (achieved Hz).

### Evidence
- Plot of the acceptance run: ![dummy latency](assets/7/dummy-latency.png)
- Wilson check: ![wilson](assets/7/wilson-example.png)
- Measurement setup (trial 3): Windows 11 laptop, AMD64 Family 25 Model 97 CPU, Python 3.12.3, NumPy 2.5.5, FP32, batch 1, no power mode (laptop), commit 5712519.

### Report-ready summary
All models are measured with one harness (`numbat_bench`), so every reported number follows the same protocol. Each run uses warm-up, at least 100 timed runs and batch 1, with per-step and end-to-end p50/p95/p99/max latency and the achieved rate. Jetson power, temperature, RAM and load come from tegrastats over the same window, and energy per inference is average module power × mean latency. Every result stores its full setup (model, input size, precision, hardware, power mode, JetPack, runtime). Success rates are reported with 95 % Wilson intervals; the implementation reproduces 16/20 → [58 %, 92 %] and 7/10 → [40 %, 89 %].

### Follow-ups
- #19 (EC-06): save a real tegrastats log from the robot as a fixture and record power mode and L4T.
- #3: consolidate the `bench` and `python` workflows; make `bench` a required check.
- Model plug-ins in #40 (YOLO), #53 (Whisper) and #23 (VLA) reuse `ModelPlugin`.
