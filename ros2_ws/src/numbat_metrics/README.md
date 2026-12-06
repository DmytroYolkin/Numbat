# numbat_metrics (#69)

The node `metrics` collects computing, model and task metrics into one `/metrics` stream for the dashboard
(#70) (DEL-03, G-04, G-11). It publishes `diagnostic_msgs/DiagnosticArray` (RELIABLE) at `publish_hz`,
with one `DiagnosticStatus` per component. p50/p99 and rates are computed over a rolling window of
`window_s` seconds.

```bash
ros2 run numbat_metrics metrics                       # Jetson: runs `tegrastats --interval 1000`
ros2 run numbat_metrics metrics --ros-args -p "tegrastats_command:=['ros2','run','numbat_mock','fake_tegrastats','--replay','saved.log']"
```

## Inputs

| Source | Used for |
|---|---|
| tegrastats output (parsed with `numbat_bench.tegrastats`) + `/proc/meminfo` MemAvailable | compute |
| `/detections` (SENSOR) | YOLO: capture → received latency, `inference_ms`, achieved Hz |
| `/action_chunks` (RELIABLE) | VLA: `inference_ms`, image age at arrival, chunk rate, action rate |
| `/joint_states` (SENSOR) | Control loop: achieved Hz, deadline misses |
| `/task_status` (LATCHED) | Task events, also logged |

## Keys (`DiagnosticStatus.values`, strings; `nan` = no data in the window, empty = unknown)

| Status name | Keys | WARN when |
|---|---|---|
| `numbat/compute` | `cpu_pct`, `gpu_pct`, `ram_used_mb`, `ram_total_mb`, `mem_available_mb`, `temp_max_c`, `power_w`, `power_w_p50`, `power_w_p99`, `tegrastats_samples` | MemAvailable < `timing.min_free_ram_gb` (robot.yaml) |
| `numbat/yolo` | `rate_hz`, `frames`, `model`, `latency_ms_p50`, `latency_ms_p99` (capture → received), `inference_ms_p50`, `inference_ms_p99` | — |
| `numbat/vla` | `chunk_rate_hz`, `chunks`, `action_rate_hz` (trajectory points / s), `inference_ms_p50`, `inference_ms_p99`, `image_age_ms_p50`, `image_age_ms_p99` (capture → chunk received), `image_age_over_500ms` | Any chunk in the window with image age > `timing.image_age_reject_ms` |
| `numbat/control` | `joint_state_rate_hz`, `deadline_misses` (gaps > 1.5 × 1/`timing.control_loop_hz`), `nominal_hz` | `deadline_misses` > 0 |
| `numbat/task` | `phase_changes`, `picks` (box counts up), `failures` (new `last_error`), `retries`, `state`, `phase`, `last_event` | Last event is a failure |

Every status also carries `window_s`. Power is `VDD_IN` (Jetson module input, not the whole robot;
parameter `power_rail`).

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `window_s` | 30.0 | Rolling window for p50/p99 and rates |
| `publish_hz` | 1.0 | `/metrics` rate (docs/topics.md: 1–2 Hz) |
| `tegrastats_command` | `[""]` (auto) | Command whose stdout is tegrastats lines. Auto = `tegrastats --interval <tegrastats_interval_ms>` if installed, else none (compute keys stay empty, except MemAvailable). |
| `tegrastats_interval_ms` | 1000 | |
| `power_rail` | `VDD_IN` | |
| `config_dir` | `$NUMBAT_CONFIG_DIR` / repo `config/` | Reads `robot.yaml` timing |

## Tests

`colcon test --packages-select numbat_metrics` (9 tests):

- **Core:** rolling p50/p99 and window pruning, configurable window, YOLO/VLA timings, deadline misses,
  both saved tegrastats logs (`bench/tests/fixtures`, JetPack 5 and 6), task events.
- **Node on the mock stack:** MockArm joint states, `fake_tegrastats --replay` of the saved Orin Nano log,
  detections, chunks and task status; WARN levels.
