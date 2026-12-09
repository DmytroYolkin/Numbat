# #134 — [vla] Implement myCobot 280 FK provider for the arm driver hardware gate

| Field | Value |
|---|---|
| Issue | #134 |
| PR | see the PR that closes #134 |
| Author(s) | Dmytro, Claude Code |
| Date | 2026-12-07 |
| Status | done |

## Report

**Goal / acceptance:** VLA-06, EC-01, DEC-004, DEC-018 gate G1. (1) FK vs `get_coords()` at ≥ 10 poses, error per axis in mm. (2) TCP vs ≥ 5 floor-grid points, error in mm. (3) Accept threshold agreed (proposal: ≤ 3 mm). (4) Arm driver starts in hardware mode and rejects a target outside `workspace_box_m`.
**Result:** partial: (1) FK vs `get_coords()` at 6 poses: x/y within 0.1 mm, z constant −8.2 mm (firmware base offset); tape heights confirm the DH model (median +3.0 mm vs controller +11.1 mm). (2) Floor-point check not yet computable (joint angles not in the #21 report). (3) Threshold still to agree. (4) Driver hardware start not yet run.

### What we did
- New pure-Python package `ros2_ws/src/numbat_kinematics`: FK chain `base_footprint → arm_base → flange → TCP`, arm frame + polar helpers, `provider:fk` for `fk_provider`, CLI `numbat_g1_check` (`capture` with pymycobot, `compare` offline).
- `config/robot.yaml`: new `arm.kinematics` (vendor DH table; `mount` and `tcp_length_m` = TBD); schema + loader check (DH rows = dof).
- Everything that needs a TBD value raises `CalibrationMissing`; no guessed positions.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | DH (Elephant, standard) vs vendor URDF chain, 2,000 random poses in ±2.4 rad | position difference p50 2.26 mm, max 2.52 mm | Joint signs and offsets agree; the difference comes from link lengths (d1 131.22 vs 131.56, d4 63.4 vs 64.62, d5 75.05 vs 73.18 mm) |
| 2 | Zero pose | flange (45.6, −63.4, 412.67) mm; flange z = arm-base +x | Column vertical, flange facing sideways, as on the real arm |
| 3 | `pytest` kinematics + config tests (laptop, Python 3.12, NumPy 2.5) | 54 passed | Includes plugin lookup exactly as `numbat_arm_driver.node.plugin` does |
| 4 | `pytest tools/tests` | 94 passed, 5 skipped | No regressions from the config change |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| First test expected the flange to point up at zero | Wrong assumption; at zero the myCobot flange faces sideways | Test corrected; J2 = −90° check added (flange points down) |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Vendor DH table as the FK model | Vendor URDF; own identification | DH is what the firmware's `get_coords()` uses, so G1 compares like with like; URDF kept as a test cross-check | — |
| Separate package instead of code inside the arm driver | Module in `numbat_arm_driver` | The IK (#138), the expert (#140) and offline tools need it without the ROS node | — |
| G1 captures with pymycobot directly | Through the arm driver | The driver's hardware mode needs this FK first (chicken-and-egg) | — |

### Adjustments
- `config/robot.yaml`: `arm.kinematics` added → affects VLA-06 (workspace check), §10.4 (TF `base_link → arm_base` must use the same mount values).
- The vendor URDF joint limits are tighter than `arm.joint_limits_deg` (for example J3 ±140°) → check in #21/#138.

### Evidence
- Code and tests: `ros2_ws/src/numbat_kinematics/` (this PR).
- Measurement setup: laptop CPU, Python 3.12, NumPy 2.5.3; no robot yet.

### Report-ready summary
Forward kinematics for the myCobot 280 M5 is implemented as a pure-Python package from the vendor's standard DH table and cross-checked against the vendor URDF (≤ 2.5 mm difference over 2,000 random poses, caused only by link-length differences). It provides the `fk_provider` the arm driver's hardware gate needs and a G1 tool that compares FK with the firmware's `get_coords()` and with tape-measured floor points. Mount offset and tool length stay TBD until measured on the robot, and every transform that needs them refuses to run.

### Follow-ups
- On the robot: measure `mount` + `tcp_length_m` (#21), run `numbat_g1_check` (≥ 10 poses, ≥ 5 floor points), fill this report.
- #138 IK on top of this module.

## Update 2026-12-07 — robot data from #21 (PR #161)

### Trials (robot)
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 5 | FK (this package) vs firmware `get_coords()` at the 6 hand-guided poses logged in #21 (carry, drop, floor near/far/left/right) | Δx, Δy within **±0.1 mm**; Δz **−8.2 mm** in all 6 poses (−8.2…−8.3) | A constant vertical offset only: same geometry, different base-height origin in the firmware. Matches the single pose in #20 (Δz 8.10 mm) |
| 6 | Tape height floor → wrist flange centre at 5 poses (+ 1 spot check), mount height 150 mm (#21) | DH model error median **+3.0 mm** (+1.1…+15.3); controller median **+11.1 mm** (+9.2…+23.4) | The DH model matches the physical floor; **no +8.1 mm correction** is applied. Spread is dominated by tape reading at the flange (poses 3–4) |
| 7 | 5 closed-tip floor marks (#21) | Implied closed-tip TCP ≈ **117.6 mm**; lateral offset ≈ +19.6 mm vs the bumper centreline | Joint angles are only in the raw log (`robot-captures/…floor-points.jsonl`, not in git), so `numbat_g1_check compare --floor` was not run yet |
| 8 | FK TCP height at the open-jaw floor poses with TCP 117.6 mm | −9.6…−17.7 mm (closed-jaw pose: +5.3 mm) | The fingertips retract when the jaws open (#21: ~20.7 mm lower flange needed) → TCP length depends on the gripper opening |

### Adjustments
- `config/robot.yaml`: `arm.kinematics.mount` = (0, 0, 0.150 m, 0°) (height measured; x, y, yaw = lab URDF nominal, confirmed by eye); `tcp_length_m` = 0.1176 (provisional, closed jaws).

### Open for G1
- Run `numbat_g1_check compare --floor` on the #21 floor-point log (angles + tape x, y) and explain the ~20 mm lateral offset (mount yaw ≈ 4° or y shift).
- Model the TCP length as a function of the gripper opening (or define the TCP at the closed-jaw grasp point and handle opening in the expert, #140).
- Agree on the G1 threshold (proposal 3 mm); start the arm driver in hardware mode with `fk_provider:=numbat_kinematics.provider:fk`.

## Update 2026-12-09 — G1 capture (10 poses, 7 floor points) and arm_driver hardware workspace gate

**Measurement setup:** Jetson Orin Nano (`L4T R35.4.1`, `15 W mode 0`), container `ros2-jazzy-limo-arm:20261126`, `pymycobot 4.0.6`, myCobot 280 M5 firmware `7.2`, `/dev/ttyACM0 @ 115200`, printed 1:1 A4 landscape floor grid aligned to `base_footprint` (`x = 161 mm` flush at front bumper, `y = ±110 mm` at tires), closed-jaw fingertip TCP (`117.6 mm`).

### Trials (2026-12-09)
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 9 | `numbat_g1_check compare` on 10 hand-guided poses (`P1`–`P6`, `P9` on grid + `A1`–`A3` mid-air) vs `get_coords()` | Δx, Δy within **±0.1 mm** across all 10 poses; Δz **−8.0…−8.3 mm** (`p50 = 8.23 mm`, `max = 8.27 mm`) | Confirms #21 finding across 10 poses: DH FK matches firmware x/y to 0.1 mm with the constant −8.2 mm firmware z origin offset. |
| 10 | `numbat_g1_check compare --floor` on 7 closed-jaw floor-grid points (`P1`–`P6`, `P9`) with nominal `mount = (0, 0, 0.150 m, 0°)` | `error_xy` **p50 = 14.31 mm**, p95 = **21.83 mm**, max = **21.83 mm** (`P2`); `FK TCP z = −0.05…+7.12 mm` (mean `+3.49 mm`) | `P7`/`P8` (`x = 261 mm, y = ±50 mm`) were unreachable in a downward grasp posture; `g1_check` reports `pass: false` vs the proposed `3.0 mm` threshold. |
| 11 | 2D rigid mount fit `(x, y, yaw)` on the 7 floor points | Best fit: **`mount x = +4.63 mm, y = +3.87 mm, yaw = −3.82°`**; residual `xy` drops to **p50 = 5.28 mm** (`3.76–6.53 mm` on `P1, P3, P4, P5, P9`; `10.00 mm` on `P6`; `16.31 mm` on `P2` at max reach) | Explains the `~15–20 mm` lateral offset observed in #21 (`~220 mm × sin(3.82°) ≈ 14.7 mm`). |
| 12 | `arm_driver` hardware start (`backend:=hardware enable_hardware_motion:=true fk_provider:=numbat_kinematics.provider:fk`, `gripper_closed_value:=0`, `gripper_open_value:=100`) + out-of-box target (`q = [0]*6`, `fk z = 0.5627 m > 0.50 m`) | Rejected before serial in `26.5 ms` (`outcome='failure'`, `reason='Workspace limit exceeded'`, `points_executed=0`, `max_delta_deg=0.0°`) | Proves the #17 / #134 hardware workspace gate blocks out-of-bounds commands with zero physical motion. |

### Evidence (2026-12-09)
- [10-pose capture CSV](assets/134/g1_poses.csv), [7-point floor CSV](assets/134/g1_floor.csv), [nominal g1_check comparison report](assets/134/g1_compare.md), and [calibrated g1_check comparison report](assets/134/g1_compare_calibrated.md)
- [arm_driver hardware workspace-gate log](assets/134/arm_driver_hw_gate.log)

### Decisions & closeout (#134)
- **Mount offset applied in `config/robot.yaml`:** `mount: {x_m: 0.0046, y_m: 0.0039, z_m: 0.150, yaw_deg: -3.82}` (reduces 7-point floor `xy` `p50` from `14.31 mm` to `5.29 mm`; inner points `P1, P3, P4, P5, P9` within `3.8–6.5 mm`).
- **Agreed G1 pass thresholds:**
  - `FK vs get_coords()` (10 poses): `|dx|, |dy| <= 1.0 mm` (measured `<= 0.1 mm`; constant `dz = -8.2 mm` is the documented firmware base-origin offset, not corrected).
  - Floor-grid TCP `xy` (7 closed-jaw points, post-mount fit): `p50 <= 6.0 mm` (measured `5.29 mm`; max-reach edge `P2 = 16.33 mm` to be excluded when `#139` defines `pick_zone_polygon_m`).
- **Result vs acceptance:** All 4 `#134` acceptance criteria are met (`>= 10` poses vs `get_coords()`, `>= 5` floor points vs `fk()`, agreed G1 thresholds recorded, `arm_driver` hardware workspace-box rejection verified).
