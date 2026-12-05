# #69 — Implement metrics node

| Field | Value |
|---|---|
| Issue | [#69](https://github.com/DmytroYolkin/Numbat/issues/69) |
| PR | See the linked pull request on issue #69 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** DEL-03, G-04, G-11: one `/metrics` stream with
- tegrastats values: CPU, GPU, RAM, available RAM, temperature, power;
- node timings: YOLO and VLA latency p50/p99, achieved Hz, action rate, image age, control-loop deadline
  misses;
- task events.

Acceptance: tested on a saved tegrastats log and the mock stack; rolling p50/p99 over a configurable
window.

**Result:** pass. 9 tests pass in the Jazzy dev container, 3 consecutive runs green:
- the two saved tegrastats logs (JetPack 5, JetPack 6 Orin Nano);
- the mock stack (MockArm + `fake_tegrastats --replay`);
- rolling p50/p99 with window pruning, checked for 2 s and 5 s windows (`window_s` parameter).

A live mock run published all five components at 1 Hz ([sample](assets/69/mock_run_metrics.txt)).

### What we did
- **New ament_python package `numbat_metrics`.**
  - `core.py` `MetricsCore` (no ROS): `Rolling` windows with p50/p99 (linear interpolation, same as
    `numbat_bench.stats`), rate and pruning.
  - Inputs:
    - YOLO: capture → received latency, `inference_ms`, rate, model;
    - VLA: `inference_ms`, image age at arrival, chunk rate, action rate = trajectory points/s;
    - control loop: joint-state rate, and deadline misses = gaps > 1.5 × the `control_loop_hz` period;
    - tegrastats samples;
    - task events from TaskStatus changes: phase, pick (box count up), failure (new `last_error`), retry,
      state.
  - `node.py` `metrics`:
    - Reads the stdout of a tegrastats command and parses it with `numbat_bench.tegrastats.parse_line`.
      Auto mode uses `tegrastats` when installed; tests and laptops use `numbat_mock fake_tegrastats`.
    - Adds `/proc/meminfo` MemAvailable.
    - Subscribes to `/detections`, `/action_chunks`, `/joint_states` and `/task_status`, and logs task
      events.
    - Publishes `/metrics` (`DiagnosticArray`) with statuses `numbat/compute|yolo|vla|control|task`.
    - Simple WARN levels: image age > `image_age_reject_ms`, deadline misses, MemAvailable <
      `min_free_ram_gb`, last event a failure.
  - Thresholds come from `config/robot.yaml` `timing`.
- Key list in `ros2_ws/src/numbat_metrics/README.md`; `docs/topics.md` links to it.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Core: 100 values over 10 s, window 10 s, then 5 s later | p50 49.5, p99 98.01; after 5 s: 50 values left, p50 74.5 | Rolling window prunes correctly |
| 2 | Core: saved logs `tegrastats_jp6_orin_nano.log` (6 lines), `tegrastats_jp5.log` (3 lines) | Last-sample CPU/RAM/temperature/power reproduced; power p50 ≤ p99 | Both JetPack formats |
| 3 | Core: 10 Hz detections, 2 Hz chunks of 10 points, joint states with two 200 ms gaps | YOLO 10.0 Hz, latency p50 64.5 ms; VLA 2.0 chunks/s, 20.0 points/s, image age p50 550 ms, 5 over 500 ms; 2 deadline misses | |
| 4 | Node on the mock stack: MockArm, `fake_tegrastats --replay` (Orin Nano log, 100 ms), test publishers | All 5 statuses present. Rates match what the test sent within 25–30 %. Power > 0, RAM total 7620 MB, 2 phase changes + 1 pick | First version used fixed 10 Hz / 20 Hz ranges and failed: the test's own timers reached only 5–6 Hz on this host. It now compares with the measured send rate. |
| 5 | Live mock run (`ros2 run`, `fake_tegrastats --profile load`, task status via `ros2 topic pub`) | joint states 19.8 Hz; CPU 40 %, power 9.44 W (p50 9.45, p99 9.73); task: 2 phase changes, 1 pick, `last_event` "pick: +1"; `numbat/control` WARN for deadline misses | Deadline misses come from joint-state gaps > 75 ms on this host (Docker Desktop) |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Action rate overcounted | The first chunk's points precede the measured span | Leave the first chunk's points out of points/span |
| Task events missing in a test | `/task_status` is LATCHED depth 1; two back-to-back publishes arrive as one | Test waits until each status is processed |
| Rate assertions flaky | Test timers fire at half rate on the loaded host | Compare against what the test actually sent and received |
| First live run showed no task data | Wrong `ros2 topic pub` flags (my `-q`) | `--qos-durability transient_local --qos-reliability reliable`, `-t 2` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Reuse `numbat_bench.tegrastats` for parsing; read any command's stdout | Own parser; `jtop` | One parser for bench and metrics, with JetPack 5/6 fixtures already tested. A command makes the saved-log replay (`fake_tegrastats --replay`) and the real Jetson the same code path. | none |
| Control-loop deadline miss = joint-state gap > 1.5 × period (20 Hz → 75 ms) | Parse arm-driver logs (`/rosout`) for "late burst" | Topic-based and driver-independent. The factor is a parameter of the core; driver-side counters can be added later. | none |
| YOLO latency = ROS time at receipt − capture stamp | Use `inference_ms` only | PER-02 is about capture → detection; `inference_ms` is published as well | none |
| Rolling window in seconds (`window_s` 30) | Fixed sample count | Different rates per source; seconds are what the dashboard shows | none |

### Adjustments
- None to requirements or config. `docs/topics.md`: the `/metrics` key list now points to the package
  README.

### Evidence
- Tests: `ros2_ws/src/numbat_metrics/test/` (core + node on the mock stack).
- [Live mock run: one `/metrics` message + node log](assets/69/mock_run_metrics.txt).
- Measurement setup: Windows 11 laptop, Docker Desktop (WSL2), image `numbat-dev:jazzy` (ROS 2 Jazzy,
  Python 3.12). Tegrastats values are from saved logs or the fake generator, not a live Jetson.

### Report-ready summary
A metrics node collects all runtime metrics into one `/metrics` stream at 1 Hz:

- Jetson load, memory, temperature and power from tegrastats;
- YOLO and VLA latency p50/p99, rates and image age;
- control-loop rate and deadline misses;
- task events.

Statistics use a configurable rolling window. The node was tested on saved tegrastats logs and on the
mock robot, and it feeds the dashboard (#70).

### Follow-ups
- Run on the Jetson with real `tegrastats` during the pilot loop (#60) to check the power rail names on
  the installed JetPack.
- The dashboard (#70) consumes the keys listed in the README.
