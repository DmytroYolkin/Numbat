# #96 — [infra] numbat_bench records no power when tegrastats starts slower than the timed runs

| Field | Value |
|---|---|
| Issue | #96 |
| PR | #97 |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | final |

## Report

**Goal / acceptance:** context/03 benchmark protocol (energy per inference); PER-07, VLA-07.
1. The reproduction steps no longer show the bug.
2. A test covers the case.

**Result:** pass.
- (1) The #6 reproduction (100 dummy runs, `ros2 run numbat_mock fake_tegrastats --interval 20 --profile load`): **10 samples, 9.52 W, 21.3 mJ/inference**. Before the fix: 0 samples, n/a.
- (2) Four new tests. The slow-start test fails on the old code with `{'samples': 0}` and passes with the fix.

### What we did
- **Cause:** `run_benchmark` started the timed loop right after warm-up, without checking that the tegrastats command had printed anything. `ros2 run` needs about 1 s to start, longer than 100 dummy runs (≈ 0.2 s), so the timed window had no samples. The existing test hid this with `time.sleep(0.5)` before the run.
- `TegrastatsLogger.wait_for_sample(timeout_s)`: blocks until the first line is parsed. It returns False on timeout, or early when the command exits without a parsable line.
- `run_benchmark`:
  - waits for the first sample after load and warm-up (the logger starts before load, so its startup overlaps them), with a new parameter `tegrastats_timeout_s` (default 10 s);
  - writes `system["warning"]` when the command printed nothing in time, or when the timed window holds fewer than `MIN_POWER_SAMPLES` = 3 samples (window shorter than about 3 intervals);
  - power is still reported from what was sampled. The warning says it is not reliable and how to fix it (more runs or a shorter `--tegrastats-interval-ms`).
- CLI: prints the warning. "n/a (no tegrastats)" is shown only when tegrastats really is missing.
- Tests (`bench/tests/test_runner.py`):
  - `test_waits_for_slow_tegrastats_start`: a fake stream starts 1.5 s late, then 100 runs with no sleep; checks ≥ 3 samples, 8.0 W, no warning;
  - `test_warns_when_window_has_too_few_samples`: one line every 5 s;
  - `test_warns_when_tegrastats_prints_nothing`: 0.5 s timeout;
  - `test_wait_returns_when_command_exits`;
  - `test_energy_from_fake_tegrastats`: the `sleep(0.5)` workaround is removed.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Before (from #6 trial 6): 100 runs, fake stream via `ros2 run`, 20 ms interval | 0 samples, power n/a | Bug |
| 2 | New tests against the **old** code (`git stash` of `numbat_bench/`) | slow-start test fails: `AssertionError: {'samples': 0}`; the other new tests fail on the missing API | The test reproduces the bug |
| 3 | `pytest bench/tests` with the fix (Windows laptop, Python 3.12) | **28/28 passed** in 9.6 s | — |
| 4 | Reproduction in numbat-dev:jazzy, 100 runs | **10 samples**, 9.52 W, energy 21.33 mJ/inference; p50 2.136 ms, 445 Hz | Fake profile `load` = 9.5 W, so the value is right |
| 5 | Same, 3000 runs | 327 samples, 9.49 W, 21.26 mJ/inference | Same power as the short run (trial 7 of #6: 290 samples, 9.49 W) |
| 6 | CI `pytest (bench)` on PR #97, first push | **1 failed** / 27: slow-start test got 0 samples; the 100 timed runs took only **0.021 s** on the runner | Test bug: a 21 ms window holds about 4 lines of a 5 ms stream, so the count depends on scheduling. The fix itself worked (it waited, then warned correctly) |
| 7 | Test uses `SleepyModel` (dummy + fixed 2 ms per inference → window ≥ 0.2 s) | laptop 5/5 runs of `test_runner.py` pass; dev container with `--cpus 2`, 6/6 runs of `bench/tests` (28 passed) | Window length no longer depends on runner speed |

Measurement setup: numbat-dev:jazzy (#3) on Docker Desktop 27.5.1, Windows 11 laptop (Ryzen 9 7940HX); dummy model, fake tegrastats. These numbers only check the harness. They are not model results.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Slow-start test failed in CI (trial 6) | The dummy model is so fast on the runner that the timed window (21 ms) was too short for ≥ 3 samples | Fixed-duration test model (`SleepyModel`) |
| First version of the new tests did not compile | Heredoc turned `\n` inside the test's script strings into real newlines | Fixed by hand in the file |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Wait for the first sample after warm-up | Sleep a fixed time; wait before load | Startup overlaps load and warm-up, so no time is lost; a fixed sleep is either too short (`ros2 run`) or wasted | — |
| Too few samples → warning, power kept | Drop power (None); extend the timed loop | Dropping hides a usable number; extending changes the protocol (number of runs). The warning names the fix | — |
| Threshold 3 samples | 1; 10 | 1 sample is one reading, not an average; 10 would flag normal 100-run benchmarks of fast models at a 100 ms interval | — |

### Adjustments
- None to the design or protocol. `numbat_bench` results may now contain `system.warning`.

### Evidence
- Files: `bench/numbat_bench/tegrastats.py`, `bench/numbat_bench/runner.py`, `bench/numbat_bench/__main__.py`, `bench/tests/test_runner.py`.
- CI: `pytest (bench)` and `ros (colcon build + test)` on the PR.

### Report-ready summary
The benchmark harness now waits for the first power sample before it starts timing. A short benchmark therefore no longer ends before the power logger has started. When the timed window still holds fewer than three power samples, the result carries a warning instead of a silent "n/a". A 100-run benchmark that used to record no power now reports 9.52 W against a 9.5 W reference stream.

### Follow-ups
- None.
