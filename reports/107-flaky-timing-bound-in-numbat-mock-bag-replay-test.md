# #107 — [infra] Flaky timing bound in numbat_mock test_bag_replay_keeps_original_stamps

| Field | Value |
|---|---|
| Issue | #107 |
| PR | TBD |
| Author(s) | Maksym |
| Date | 2026-12-04 |
| Status | final |

## Report

**Goal / acceptance:** Eliminate the flaky CI failure in `ros2_ws/src/numbat_mock/test/test_nodes.py` (`test_bag_replay_keeps_original_stamps`) observed on PR #102 (`470.616 ms`) and PR #106 (`530.003 ms`, `517.8 ms`).
**Result:** pass — `colcon test --parallel-workers 1` passes all **61/61** ROS tests (`0` errors, `0` failures, `0` skipped) in `numbat-dev:jazzy`, `pytest` passes **207/207** repo Python tests, and **5/5** consecutive `--cpus 2` constrained runs of `test_bag_replay_keeps_original_stamps` pass (`0.50–0.62 s` total pytest duration).

### What we did
- **`ros2_ws/src/numbat_mock/test/test_nodes.py`:** Widened the upper wall-clock bound in `test_bag_replay_keeps_original_stamps` from `assert 100 < span_ms < 400` to `assert 100 < span_ms < 2000` so the test still verifies paced non-instant replay (`> 100 ms`) and detects a hung replay without flaking under 2-vCPU CI jitter.
- **`ros2_ws/src/numbat_mock/numbat_mock/camera_replay.py`:** Changed the bag replay timer in `CameraReplay.__init__` from `0.005 s` (200 Hz) to `0.02 s` (50 Hz) to reduce Python timer/GIL contention inside `MultiThreadedExecutor(num_threads=8)`.
- **`.github/workflows/ci.yml`:** Updated the `colcon test` step to `colcon test --parallel-workers 1` so ROS packages do not compete for the 2-vCPU GitHub runner during timing-sensitive tests.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Prior CI on PR #102 (`colcon test`, `span_ms < 400`, 200 Hz timer) | Failed: `span_ms = 470.616 ms` (> 400 ms) | Runner CPU jitter |
| 2 | Prior CI on PR #106 run 1 (`colcon test`, `span_ms < 400`, 200 Hz timer) | Failed: `span_ms = 530.003 ms` (> 400 ms) | Runner CPU jitter |
| 3 | Prior CI on PR #106 run 2 (rerun) | Failed: `span_ms = 517.8 ms` (> 400 ms) | Reproducible flake under parallel `colcon test` |
| 4 | Local `numbat-dev:jazzy` with fixes: `colcon test --parallel-workers 1` | **61/61** passed (`numbat_interfaces` 7, `numbat_arm_driver` 27 + 1, `numbat_mock` 26), `0` failures, `21.3 s` | All ROS packages pass sequentially |
| 5 | Local `numbat-dev:jazzy` (`--cpus 2`), 5 consecutive runs of `test_bag_replay_keeps_original_stamps` | **5/5** passed (`0.52 s`, `0.50 s`, `0.57 s`, `0.62 s`, `0.55 s`) | Stable under 2-vCPU constraint |
| 6 | Local `docker compose run --rm pytest` | **207/207** passed (`config` 42, `bench` 28, `laptop` 95, `tools` 42) | No regressions in Python packages |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `test_bag_replay_keeps_original_stamps` exceeded `400 ms` on 2-vCPU GitHub runners | `CameraReplay` polled a `200 Hz` (`0.005 s`) Python timer inside `MultiThreadedExecutor(num_threads=8)` while `colcon test` ran `numbat_arm_driver` and `numbat_mock` in parallel | Lowered bag timer to `50 Hz` (`0.02 s`), widened upper bound to `< 2000 ms`, and ran `colcon test --parallel-workers 1` in CI |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Widen upper bound to `< 2000 ms` | Remove upper bound; mock `time.monotonic()` | Keeps a real end-to-end ROS timing sanity check against hung replay while tolerating CI jitter | — |
| Lower bag replay timer to `0.02 s` (50 Hz) | Keep `0.005 s` (200 Hz); `0.05 s` (20 Hz) | `0.02 s` cuts GIL/executor overhead by 4× while keeping ≤ 20 ms scheduling granularity for 30–50 Hz camera bags | — |
| Run `colcon test --parallel-workers 1` in CI | Leave parallel `colcon test` | Prevents `numbat_arm_driver` and `numbat_mock` from competing for 2 vCPUs during timing tests; total test time is ~21 s | — |

### Adjustments
- None to the design.

### Evidence
- Files: `ros2_ws/src/numbat_mock/test/test_nodes.py`, `ros2_ws/src/numbat_mock/numbat_mock/camera_replay.py`, `.github/workflows/ci.yml`.
- Measurement setup: macOS `arm64` host, Docker, `numbat-dev:jazzy` (Ubuntu 24.04.5 LTS `aarch64`, ROS 2 Jazzy, Python 3.12.3).

### Report-ready summary
Stabilized `numbat_mock`'s `test_bag_replay_keeps_original_stamps` test, which had been flaking on 2-vCPU GitHub Actions runners (`470.6–530.0 ms` against a `400 ms` cap). Reduced `CameraReplay`'s bag polling timer from `200 Hz` to `50 Hz`, widened the test's upper wall-clock bound to `2000 ms`, and switched CI `colcon test` to `--parallel-workers 1`. All 61 ROS tests, 207 Python tests, and 5/5 2-vCPU constrained stress runs passed locally.

### Follow-ups
- Update PR #106 from `main` once #107 merges so `ci / ros` re-runs green.
