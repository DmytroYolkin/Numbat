# #20 — EC-04 Measure joint-state rate and record/replay

| Field | Value |
|---|---|
| Issue | #20 |
| PR | TBD |
| Author(s) | Nazar |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** EC-04, G-06, §9.1 — measure joint-state polling rate (`≥ 10 Hz`, p50 & p99 intervals), command latency, and 5-motion × 3-replay repeatability (end-pose error in mm and joint error in ° vs `±0.5 mm` spec), plus note arm-link chunk-execution rate limits (`#8`, `#59`).
**Result:** pass on rate (`20.00 Hz`, `p50 = 50.00 ms`, `p99 = 51.20 ms` across `1,200` active-motion samples; `send_angle` latency `p50 = 5.97 ms`, `max = 6.48 ms`); **partial vs `±0.5 mm` positioning spec** (`M2` `0.00 mm`, `M4` `0.07 mm`, `M3` `0.20 mm` pass; `M5` `0.82 mm` and `M1` `1.49 mm` exceed `±0.5 mm` due to `0.23°` J1 backlash at ~230 mm lever arm; steady-state servo deadband `0.50°–1.63°`).

### What we did
- Verified stationary read-only serial polling on `/dev/ttyACM0` at `115200` baud (`pymycobot 4.0.6`, firmware `7.2`, `HUPCL` cleared) and compared firmware vs `#134` DH FK.
- Executed a live 5-motion × 3-replay test (`M1`–`M5`, `speed = 20`) commanding `J1`–`J4` via `send_angle()` while leaving `J5`/`J6` untouched (to protect the wrist-camera cable), polling `get_angles()` at `20 Hz` (`1,200` samples) and logging `get_coords()` at each motion endpoint.
- Generated the commanded-vs-measured joint trajectory plot (`assets/20/replay-commanded-vs-measured.png`).

### Trials
| # | Setup | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Stationary `pymycobot 4.0.6`, `/dev/ttyACM0` @ `115200` baud, 10 s @ 20 Hz | `200/200` reads: `19.97 Hz`, interval `p50 = 50.00 ms`, `p99 = 51.56 ms`; SDK call `p50 = 13.29 ms`, `p99 = 14.09 ms`; fw `7.2` | Read-only baseline passed `≥ 10 Hz` spec. |
| 2 | Offline FK compare vs `#134` (`c729fe2`, 1 pose) | Model `(-116.7, -99.1, 87.5) mm` vs controller `(-116.6, -99.1, 95.6) mm` (`Δz = 8.10 mm`) | Exceeded 3 mm G1 threshold; investigated separately under `#134`. |
| 3 | Read-only controller frame/offset query | Reference frame `0`, end type `0`, tool/world offsets all `0` | Reproduced `8.1 mm` vertical offset. |
| 4 | Initial live `send_angles()` attempt | Aborted (`MyCobot280DataException`: J5 read `171.03°`, outside `-155°..160°`) | Clamping during `M1` caused wrist spin and cable wrap before `send_angles(home)` rejected. |
| 5 | J1–J4-only `send_angle()` attempt with J5 at `173.32°` | `1,200` samples at `20.00 Hz`, `p50 = 50.00 ms`, `p99 = 51.20 ms`, `send_angle` `p50 = 5.87 ms`; **`0°` motion** | `get_error_information()` returned `5` (J5 limit fault); firmware silently blocks all motion while `error_info != 0`. |
| 6 | **Live J1–J4 5×3 replay** (`J5` moved to `112.3°`, `clear_error_information()`, `error_info = 0`) | `1,200` samples: **`20.00 Hz`**, `p50 = 50.00 ms`, `p99 = 51.20 ms`; `send_angle` latency **`p50 = 5.97 ms`**, `max = 6.48 ms`; `error_info_after = 0` | All 5 motions × 3 replays executed smoothly with zero faults. |

#### 5-Motion × 3-Replay Results (Trial 6, `speed = 20`)
| Motion | Commanded Joints | Cmd-vs-Meas Max Error (°) | Repeatability Max (°) | Repeatability Radius (mm) | Max Pairwise Spread (mm) | vs `±0.5 mm` Spec |
|---|---|---:|---:|---:|---:|---|
| `M1_j1_yaw` | `J1 +15°` | `0.50, 0.94, 0.76` | `0.23°` | `1.49 mm` | `2.48 mm` | Exceeds (`J1` backlash at ~230 mm lever arm) |
| `M2_j2_pitch` | `J2 -15°` | `1.55, 1.55, 1.55` | `0.00°` | `0.00 mm` | `0.00 mm` | **Pass** |
| `M3_j3_elbow` | `J3 -15°` | `1.29, 1.38, 1.29` | `0.06°` | `0.20 mm` | `0.30 mm` | **Pass** |
| `M4_j4_wrist` | `J4 +15°` | `1.08, 1.16, 1.08` | `0.05°` | `0.07 mm` | `0.10 mm` | **Pass** |
| `M5_j1_j2_j3` | `J1 -12°, J2 -12°, J3 -12°` | `1.54, 1.54, 1.63` | `0.23°` | `0.82 mm` | `1.35 mm` | Exceeds (`J1` backlash + multi-joint deadband) |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `send_angles()` spun wrist / threw `MyCobot280DataException` | J5 was `171.03°` (above firmware `-155°..160°` limit) | Never command `send_angles()` when any joint is near `±160°–180°`; command `J1`–`J4` only when wrist cable is attached. |
| `send_angle()` returned without moving the arm | `get_error_information() == 5` (J5 limit fault) silently blocks all commands | Rotate J5 inside `[-145°, +145°]`, call `clear_error_information()`, and assert `error_info == 0` before motion. |
| Serial port open resets M5 controller | Default termios `HUPCL` toggles DTR/RTS on close | Clear `HUPCL` on `/dev/ttyACM0` before `MyCobot280` init (needed in `#17` ROS `arm_driver`). |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Test `J1`–`J4` via `send_angle()` while keeping `J5`/`J6` fixed | Full 6-DOF `send_angles()` | Prevents wrist-camera USB cable wrap/strain (`#22`) while measuring base/shoulder/elbow/wrist-pitch replay accuracy. | — |
| Cap arm-link control loop / chunk execution at `≤ 20 Hz` | `> 20 Hz` polling/streaming | Serial `get_angles()` (`~13.3 ms`) + `send_angle()` (`~6.0 ms`) totals `~19.3 ms` per cycle; `20.00 Hz` achieved `p99 = 51.20 ms` with zero drops (`#8`, `#59`). | — |

### Adjustments
- `#17` (`arm_driver`), `#8`, `#59`: serial driver must clear `HUPCL`, check `get_error_information() == 0` before executing chunks, and keep control/chunk-execution rate at `≤ 20 Hz`.
- Manipulation tolerances: account for `0.5°–1.6°` steady-state servo deadband and `~0.8–1.5 mm` `J1` replay spread (larger than nominal `±0.5 mm` when `J1` rotates under load).

### Evidence
- Commanded vs measured joint trajectory plot: ![commanded vs measured joints](assets/20/replay-commanded-vs-measured.png)
- Raw logs & JSON summaries (local ignored):
  - `robot-captures/2026-12-07_11-21-56-arm-point3/` (stationary 20 Hz timing + controller frame check)
  - `robot-captures/2026-12-07_14-45-39-arm-replay-20-live/` (`replay-summary.json`, `replay-samples.json`, plot)
- Measurement setup: AgileX LIMO Cobot (`10.32.4.57`) + myCobot 280 M5 (firmware `7.2`, `/dev/ttyACM0` @ `115200` baud), Jetson Orin Nano (`15W` mode `0`, L4T R35.4.1), container `ros2-jazzy-limo-arm:20261126`, `pymycobot 4.0.6`.

### Report-ready summary
EC-04 (`#20`) verified `20.00 Hz` joint-state feedback (`p50 = 50.00 ms`, `p99 = 51.20 ms` across `1,200` active-motion samples) and `5.97 ms` median (`6.48 ms` max) `send_angle` command latency on `/dev/ttyACM0`, establishing a `≤ 20 Hz` safe arm-link ceiling for chunk execution (`#8`, `#59`). Across 5 motions × 3 replays (`J1`–`J4` at `speed = 20`), single-axis pitch/wrist motions (`M2` `0.00 mm`, `M4` `0.07 mm`, `M3` `0.20 mm`) met the `±0.5 mm` repeatability spec, while `J1` yaw (`M1` `1.49 mm`, `M5` `0.82 mm`) exceeded `±0.5 mm` due to `0.23°` backlash at ~230 mm reach and `0.50°–1.63°` steady-state servo deadband. Testing also uncovered that `get_error_information() != 0` (triggered when `J5 > 160°`) silently blocks all motion commands, which the `#17` ROS `arm_driver` must check and clear alongside `HUPCL` handling.

### Follow-ups
- `#17` Add `HUPCL` clear and `get_error_information() == 0` guard in the ROS `arm_driver` node, then verify end-to-end ROS topic latency.
- `#134` Resolve the `8.1 mm` vertical FK discrepancy between controller and DH model.
- `#21` Complete base-camera pick-zone visibility (`EC-03`) and commit `measure_arm.py`.
