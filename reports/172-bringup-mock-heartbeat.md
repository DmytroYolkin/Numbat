# #172 — [infra] numbat_bringup mock control layer masks SAF-03 when the real laptop server is connected

| Field | Value |
|---|---|
| Issue | #172 |
| PR | see PR (`Closes #172`) |
| Author(s) | Maksym |
| Date | 2026-12-08 |
| Status | final |

## Report

**Goal / acceptance:** SAF-03 (`DEC-013`), `#172` — Add `control_link:=true|false` to `numbat_bringup` (`control.launch.py` and `bringup.launch.py`) so `mock_control_link` is omitted when `control_link:=false`, verify in CI launch tests, and confirm the coordinator pauses after the last page ping when connected to the real `numbat-control` laptop server.
**Result:** pass — `control_link:=false` omits `mock_control_link` in both `control.launch.py` and `bringup.launch.py`, `numbat_bringup` launch tests pass **`17/17`**, and across 3 live trials on `bringup.launch.py mock:=true control_link:=false` with `ControlServer` + `rosbridge_websocket`, the coordinator paused with `last_error='control page contact lost'` in **`3.175 s`**, **`3.231 s`**, and **`3.182 s`** after the last `/api/heartbeat` ping (3.0 s `contact_loss_pause_s` + coordinator tick/status latency), resuming cleanly on `Continue`.

### What we did
- Added `control_link` (`default: "true"`) to `LAYER_ARGS["control"]` in `ros2_ws/src/numbat_bringup/numbat_bringup/layers.py` (automatically propagated to `control.launch.py` and `bringup.launch.py`).
- Guarded `mock_control_link` startup in `_control()` with `if a.flag("control_link"):`.
- Documented `control_link:=false` in `ros2_ws/src/numbat_bringup/README.md`.
- Added `test_control_link_false_omits_mock_control_link` in `ros2_ws/src/numbat_bringup/test/test_launch.py` verifying `coordinator`, `metrics`, and `rosbridge_websocket` start while `mock_control_link` is absent.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `colcon test --packages-select numbat_bringup` in `numbat-dev:jazzy` | **`17/17` passed** (`81.27 s`, `0` skipped) | Includes new `test_control_link_false_omits_mock_control_link` |
| 2 | Live SAF-03 Trial 1 (`bringup.launch.py mock:=true control_link:=false` + `ControlServer` + `rosbridge`) | Paused in **`3.175 s`** (`last_error='control page contact lost'`) | `sort everything` accepted in `1.6 ms` |
| 3 | Live SAF-03 Trial 2 (resumed via `Continue`, then stopped `/api/heartbeat`) | Paused in **`3.231 s`** (`last_error='control page contact lost'`) | `continue` accepted in `1.4 ms` |
| 4 | Live SAF-03 Trial 3 (resumed via `Continue`, then stopped `/api/heartbeat`) | Paused in **`3.182 s`** (`last_error='control page contact lost'`) | `continue` accepted in `1.4 ms` |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `mock_control_link` masked real `ControlServer` contact loss in `mock:=true` | `control.launch.py` unconditionally started `mock_control_link` | Added `control_link:=true\|false` launch argument (`true` by default for standalone mock tests, `false` when connecting `numbat-control`) |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Default `control_link:=true` in `mock:=true` and disable explicitly with `control_link:=false` | Default `false` and break standalone `mock:=true` tests | Preserves existing `test_launch.py` & `lab_up.sh --mock` standalone behavior while supporting desk rehearsals with `numbat-control` | — |

### Adjustments
- None (`config/*.yaml` and `context/*.md` unchanged).

### Evidence
- Launch & layer code: `ros2_ws/src/numbat_bringup/numbat_bringup/layers.py`, `ros2_ws/src/numbat_bringup/test/test_launch.py`, `ros2_ws/src/numbat_bringup/README.md`.
- Measurement setup: `numbat-dev:jazzy` Docker container (Ubuntu 24.04, ROS 2 Jazzy, Python 3.12.3) on Apple M4 host; `colcon test --packages-select numbat_bringup --parallel-workers 1`; live `ControlServer` + `RosbridgeClient` over `ws://127.0.0.1:9090`.

### Report-ready summary
Added the `control_link:=true|false` launch argument to `numbat_bringup` (`control.launch.py` and `bringup.launch.py`) so `mock_control_link` can be disabled when the real `numbat-control` laptop server is connected in mock mode. All `17/17` `numbat_bringup` launch tests pass in `numbat-dev:jazzy`, and three live trials with `ControlServer` + `rosbridge_websocket` confirmed that stopping page heartbeats pauses the coordinator with `'control page contact lost'` in `3.175–3.231 s` (3.0 s `contact_loss_pause_s` plus coordinator tick latency) and resumes on `Continue`.

### Follow-ups
- None.
