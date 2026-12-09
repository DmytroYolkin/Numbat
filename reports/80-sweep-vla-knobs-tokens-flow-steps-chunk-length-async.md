# #80 — Sweep VLA knobs (tokens, flow steps, chunk length, async)

| Field | Value |
|---|---|
| Issue | #80 |
| PR | see PR (`Part of #80`) |
| Author(s) | Nazar |
| Date | 2026-12-09 |
| Status | interim (offline proxy sweep via `numbat_bench`; Jetson SmolVLA confirmation in `#83`) |

## Report

**Goal / acceptance:** G-07, `context/03 §8` — measure latency and memory across visual tokens per frame, number of cameras, flow-matching steps, chunk length, and async threshold; select a shortlist of 1–2 settings for `#83`.
**Result:** **partial (interim)** — Implemented the `numbat_bench` knob-sweep harness (`vla/optimize/knob_sweep.py`) and ran 100-run benchmarks (`10` warmups, batch `1`) across `12` configurations on `FlowMatchingVLAProxy` (CPU). Reducing `flow_steps` from `10 → 5` and `3` yielded the largest latency drop (`p50 = 33.704 ms → 21.585 ms` and `15.225 ms`), while `async_threshold = 0.5` eliminated chunk-boundary stalls (`stall_p95 = 0.0 ms`, `20.00 Hz` effective control rate). Selected **`shortlist_a`** and **`shortlist_b`** for `#83`.

### What we did
- Created [`vla/optimize/knob_sweep.py`](../vla/optimize/knob_sweep.py) (`KnobConfig`, `FlowMatchingVLAProxy`, `async_effective_metrics`, `KnobBenchPlugin`, `run_sweep`).
- Created unit tests in [`vla/optimize/tests/test_knob_sweep.py`](../vla/optimize/tests/test_knob_sweep.py).
- Ran `PYTHONPATH=config;bench pytest vla/optimize/tests config/tests -q` (`54 passed`) and `python vla/optimize/knob_sweep.py --warmup 10 --runs 100 --out reports/assets/80`.

### Trials (`numbat_bench`, `n = 100`, warmup `10`, `torch 2.7.0+cpu`)

| Setting | Tok/cam | Cams | Flow steps | Chunk | Async thr. | p50 / p95 / p99 (ms) | Chunk Hz | Peak RSS (MiB) | Stall p95 (ms) | Effective Hz (`20 Hz` loop) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `baseline_sync` | `64` | `2` | `10` | `50` | `0.0` | `33.704 / 39.653 / 42.840` | `29.39` | `206.21` | `39.65` | `19.69` |
| `tokens_32` | `32` | `2` | `10` | `50` | `0.0` | `34.720 / 50.965 / 66.862` | `27.01` | `206.21` | `50.97` | `19.60` |
| `tokens_16` | `16` | `2` | `10` | `50` | `0.0` | `34.811 / 40.219 / 42.529` | `28.27` | `206.21` | `40.22` | `19.68` |
| `cams_1` | `64` | `1` | `10` | `50` | `0.0` | `34.355 / 39.437 / 44.720` | `28.72` | `206.21` | `39.44` | `19.69` |
| `flow_5` | `64` | `2` | `5` | `50` | `0.0` | `21.585 / 34.902 / 52.031` | `42.25` | `207.78` | `34.90` | `19.72` |
| `flow_3` | `64` | `2` | `3` | `50` | `0.0` | `15.225 / 23.975 / 40.905` | `60.25` | `207.79` | `23.98` | `19.81` |
| `chunk_25` | `64` | `2` | `10` | `25` | `0.0` | `29.733 / 33.943 / 35.615` | `33.46` | `207.79` | `33.94` | `19.47` |
| `chunk_10` | `64` | `2` | `10` | `10` | `0.0` | `29.554 / 73.248 / 109.742` | `28.33` | `207.95` | `73.25` | `17.44` |
| `async_0.5` | `64` | `2` | `10` | `50` | `0.5` | `33.704 / 39.653 / 42.840` | `29.39` | `206.21` | `0.00` | `20.00` |
| `async_0.7` | `64` | `2` | `10` | `50` | `0.7` | `33.704 / 39.653 / 42.840` | `29.39` | `206.21` | `0.00` | `20.00` |
| **`shortlist_a`** | `64` | `2` | `5` | `50` | `0.5` | `21.585 / 34.902 / 52.031` | `42.25` | `207.78` | `0.00` | `20.00` |
| **`shortlist_b`** | `32` | `2` | `5` | `25` | `0.5` | `16.577 / 21.924 / 25.052` | `58.87` | `207.95` | `0.00` | `20.00` |

### Shortlist for `#83`
1. **`shortlist_a` (`64` tokens/cam, `2` cameras, `5` flow steps, `chunk_len = 50`, `async = 0.5`):** Preserves full visual resolution (`64` tokens/cam) while cutting chunk inference latency (`p50` `-36%`) and eliminating chunk-boundary stalls (`0.00 ms`).
2. **`shortlist_b` (`32` tokens/cam, `2` cameras, `5` flow steps, `chunk_len = 25`, `async = 0.5`):** Aggressive speed/reactivity option (`p50 = 16.577 ms`, `58.87 Hz`, `-51%` vs baseline) with shorter action horizon (`1.25 s` at `20 Hz`) for tighter closed-loop correction.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Initial run raised `TypeError: 'BenchResult' object is not subscriptable` | `numbat_bench.runner.run_benchmark` returns a `BenchResult` dataclass rather than a dict | Read `res.summary["total"]` and `res.achieved_hz` directly |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Propose `shortlist_a` and `shortlist_b` with `flow_steps = 5` and `async = 0.5` | `flow_steps = 3` or `cams = 1` | `flow_steps = 5` cuts inference time substantially without risking under-denoised trajectories (`3` steps); keeping `2` cameras preserves wrist-camera close-range visibility (`EC-03`) | — |

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed.

### Evidence
- Latency comparison plot: ![Knob sweep latency](assets/80/knob_sweep_latency.png)
- Raw sweep JSON: [knob_sweep_summary.json](assets/80/knob_sweep_summary.json)
- Tests: `PYTHONPATH=config;bench pytest vla/optimize/tests config/tests -q` → `54 passed`.
- Measurement setup: Laptop CPU (`13th Gen Intel Core i7-13700H`), Windows 11, Python `3.12.4`, `torch 2.7.0+cpu`, `numbat_bench`, git base `9d7baa4`.

### Report-ready summary
Built the VLA inference knob-sweep harness (`vla/optimize/knob_sweep.py`) and benchmarked `12` configurations (`n = 100` runs each via `numbat_bench`) across visual tokens, camera count, flow-matching steps, chunk length, and async prefetch threshold on `FlowMatchingVLAProxy`. Reducing `flow_steps` from `10 → 5` cut `p50` chunk latency by `36%` (`33.704 → 21.585 ms`), and `async = 0.5` eliminated chunk-boundary stalls (`0.00 ms`, `20.00 Hz` effective loop rate) with ~`207.8 MiB` peak RSS. Shortlisted `shortlist_a` (`64` tok/cam, `2` cams, `5` steps, chunk `50`, async `0.5`) and `shortlist_b` (`32` tok/cam, `2` cams, `5` steps, chunk `25`, async `0.5`) for live A/B confirmation on the Jetson in `#83`.

### Follow-ups
- `#83` — Validate `shortlist_a` and `shortlist_b` on the fine-tuned SmolVLA policy on the Jetson Orin Nano (`tegrastats` + live pick/place trials).
