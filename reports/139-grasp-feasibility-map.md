# #139 — [vla] Build grasp-feasibility map and set pick_zone_polygon_m

| Field | Value |
|---|---|
| Issue | #139 |
| PR | see PR that closes #139 |
| Author(s) | Maksym Chekhun |
| Date | 2026-12-09 |
| Status | final |

## Report

**Goal / acceptance:** DEC-018 (`docs/vla-scripted-collection.md` §3), EC-01, NAV-11. Acceptance: (1) map plot per class in the report; (2) `arm.pick_zone_polygon_m` set in `config/robot.yaml` and validated by the loader; (3) robot check of planned vs reached at `>= 9` regions, errors in mm.

**Result:** pass. All 3 acceptance criteria are met:
1. Generated per-class (`screwdriver`, `eraser`, `glue_stick`, `small_block`) and combined all-yaw feasibility plots on a 5 mm grid using the calibrated `#134` mount (`x = +4.6 mm`, `y = +3.9 mm`, `yaw = -3.82°`), `55 mm` wrist-camera/gripper bumper clearance (`x >= 216 mm`), and the measured Orbbec camera keep-out (`x <= 137 mm`, `|y| <= 65 mm`, `z <= 215 mm`).
2. Wrote the 5-vertex Orbbec-safe + wrist-camera-safe `arm.pick_zone_polygon_m` into [config/robot.yaml](../config/robot.yaml) (`36.0 cm²` all-class intersection; `78.0–87.75 cm²` for glue sticks/cubes), validated by `numbat_config` and `test_feasibility.py`.
3. Verified all 9 interior regions (`R1`–`R9`) on the physical myCobot 280 M5 via a 5°-checked staged trajectory (`carry_pose → staging (220, +110, 200) mm → R1..R9 (z = 15 mm) → staging → carry_pose`, `speed = 25`, settled joint polling): **`median 3D = 15.85 mm`**, `max = 16.38 mm` (`xy = 12.97–14.20 mm`, `z = −7.13…−8.19 mm` gravity droop), `err_info = 0` throughout, zero collisions, plus wrist-camera snapshots at `R5` (`120 mm` look height and `15 mm` grasp height). **Scope caveat:** `R1`–`R9` (`x = 230–240 mm`, `y = +67…+99 mm`) only cover the front-left lobe near `P3`/`P5` and did not visit front-center or right-side points (excluded by the symmetric Orbbec + `55 mm` wrist-camera keep-out); widening the zone is logged in Follow-ups.

### What we did
- Added [feasibility.py](../ros2_ws/src/numbat_kinematics/numbat_kinematics/feasibility.py) (`numbat_feasibility` CLI) and [test_feasibility.py](../ros2_ws/src/numbat_kinematics/test/test_feasibility.py):
  - Reads per-class grasp heights from `config/objects.yaml` (`screwdriver: 6.5 mm`, `eraser: 7.5 mm`, `glue_stick: 12.5 mm`, `small_block: 15.0 mm`, `DEC-010`).
  - Converts `(x, y, z)` in `base_footprint` into the arm frame using the `#134` calibrated mount, enforces `55 mm` front-bumper clearance for the gripper + `39×39×16 mm` ET-S231 wrist camera holder (`x >= 161 + 55 = 216 mm`), excludes poses where `J3`/`J4` enter the Orbbec depth-camera keep-out box (`x <= 137 mm`, `|y| <= 65 mm`, `z <= 215 mm`), and sweeps 12 relative gripper yaws (`-90°..+75°`, step `15°`) with `|J5| <= 155°`.
  - Extracts the largest gap-free conservative convex hull (`pick_zone_polygon_m`) and 9 evenly spaced interior test regions (`R1`–`R9`).
  - Added `check_trajectory_collision_free(ik, waypoints_rad, step_deg=5.0)` to pre-verify every 5° interpolated joint step against the LIMO corpus/wrist-camera envelope, Orbbec camera, `|J5| <= 155°`, and `< 180°` `J4`/`J6` jumps.
- Set `arm.pick_zone_polygon_m` in [config/robot.yaml](../config/robot.yaml).
- Executed the staged 9-region physical reach test on `/dev/ttyACM0` and captured wrist-camera frames (`/dev/video2`) at `R5`.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `numbat_ik_check --n 1000 --seed 139` with calibrated `#134` mount (`x=+4.6 mm, y=+3.9 mm, yaw=-3.82°`) | `1,000 / 1,000` joint-sampled solved (`max_pos_err = 3.76 × 10⁻¹³ mm`, `p50 = 0.27 ms`); `349 / 1,000` uniform solved (`452` blocked by `workspace_box_m`) | Confirms `#138` IK matches `#134` calibrated FK to machine precision. |
| 2 | Initial 5 mm sweep with `20 mm` bumper clearance, no Orbbec keep-out | Combined `201.0 cm²` (`x = 191–254 mm, y = −157…+167 mm`) | **Rejected on robot:** `J4` elbow (`z ≈ 178 mm`) physically hit the silver Orbbec camera (`50 mm` behind bumper, `78 mm` wide) on front-center poses (`P1`, `R2`); `R2` stopped `39.81 mm` off target. |
| 3 | Added Orbbec keep-out (`40 mm` padding → `x <= 151, |y| <= 79`) then tightened to `26 mm` link radius (`x <= 137, |y| <= 65, z <= 215`) | `40 mm` padding shrank zone to `39.25 cm²` (left flank); `26 mm` radius gave `81.75 cm²` (`x = 191–244, y = +56…+168 mm`) | **Stopped on robot:** direct `carry_pose → R1` transition swept the `~55 mm`-wide wrist camera holder against the LIMO bumper (`x < 216 mm`), requiring full `55 mm` clearance + staged high-forward transit. |
| 4 | Final 5 mm sweep (`55 mm` bumper clearance `x >= 216 mm` + `26 mm` Orbbec keep-out) | `screwdriver`: `36.0 cm²`; `eraser`: `43.75 cm²`; `glue_stick`: `78.0 cm²`; `small_block`: `87.75 cm²`; combined: **`36.0 cm²`** | 5-vertex convex `pick_zone_polygon_m` (`x = 225–245 mm, y = +60…+119 mm`, front-left of Orbbec); `33 / 33` unit tests pass. |
| 5 | Staged physical 9-region check (`R1`–`R9`, `z = 15 mm`, `speed = 25`, settled polling, `staging (220, +110, 200) mm`) + wrist snaps at `R5` | **`median 3D = 15.85 mm`**, **`max = 16.38 mm`** (`xy = 12.97–14.20 mm`, `z = −7.13…−8.19 mm`); `err_info = 0` on all 9 points and on return to `carry_pose_deg` | Zero collisions, zero outliers, clean wrist-camera views at `120 mm` look height and `15 mm` grasp height. |

#### Physical 9-region planned vs reached (`z = 15.0 mm`, `base_footprint`, settled `speed = 25`)
| Region | Planned x, y (mm) | Reached x, y, z (mm) | xy error (mm) | z error (mm) | 3D error (mm) |
|---|---|---|---:|---:|---:|
| R1 | 230.0, +71.0 | 218.5, +64.8, 7.9 | 13.11 | -7.13 | 14.92 |
| R2 | 230.0, +85.0 | 218.9, +78.3, 7.7 | 12.97 | -7.27 | 14.87 |
| R3 | 230.0, +99.0 | 218.5, +91.6, 7.3 | 13.66 | -7.73 | 15.70 |
| R4 | 235.0, +70.0 | 222.7, +63.4, 7.0 | 14.00 | -8.05 | 16.15 |
| R5 | 235.0, +83.0 | 223.1, +76.1, 7.2 | 13.78 | -7.84 | 15.85 |
| R6 | 235.0, +95.0 | 222.9, +87.9, 6.9 | 13.98 | -8.07 | 16.14 |
| R7 | 240.0, +67.0 | 227.7, +60.1, 6.8 | 14.10 | -8.19 | 16.31 |
| R8 | 240.0, +73.0 | 228.1, +66.4, 7.1 | 13.66 | -7.92 | 15.79 |
| R9 | 240.0, +78.0 | 227.7, +70.9, 6.8 | 14.20 | -8.16 | 16.38 |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `J4` elbow hit the silver Orbbec camera on front-center poses (`P1`, `R2`) | `J4` sits at `z ≈ 178 mm` and swings over `y ≈ +39 mm` (`x ≈ 121 mm`), inside the Orbbec camera (`50 mm` behind bumper) | Added `_collides_with_orbbec` keep-out (`x <= 137 mm, |y| <= 65 mm, z <= 215 mm`), shifting `pick_zone_polygon_m` to the clear front-left lobe (`y = +60…+119 mm`). |
| Direct `carry_pose → R1` swept the wrist-camera holder against the LIMO bumper | `20 mm` clearance didn't cover the `~55 mm` gripper + ET-S231 holder radius, and direct joint interpolation swept low over the bumper | Raised `bumper_clearance_m` to `0.055 m` (`x >= 216 mm`), added `check_trajectory_collision_free` (5° interpolation), and routed through `staging (220, +110, 200) mm`. |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Shared 5-vertex `pick_zone_polygon_m` (`36.0 cm²`) with `55 mm` bumper clearance + Orbbec keep-out | Per-class polygons or tighter `20 mm` clearance | Guarantees zero collisions for the `39×39×16 mm` wrist camera + `J4`/Orbbec across all 4 classes and all 12 yaws with no schema change. | — |
| Mandatory high-forward staging pose (`(220, +110, 200) mm`) + `check_trajectory_collision_free` | Direct `send_angles` from `carry_pose` | Verified on robot (`err_info = 0`, zero contact); prevents sweeping the wrist camera across the LIMO corpus. | — |

### Adjustments
- `config/robot.yaml`: `arm.pick_zone_polygon_m` populated (`5` vertices in `base_footprint`, `m`). Affects `#140` scripted sampler and `#29` NAV-11 parking.
- Observation for `#140`: under servo compliance at `x = 230–240 mm`, the arm settles consistently `~13.7 mm` short in `xy` and `~7.8 mm` low in `z` (`err_3d ≈ 15.8 mm`, `< 1.5 mm` spread across all 9 regions) — `#140` should use closed-loop / calibrated z-offset and staged `carry_pose ↔ staging ↔ pick` transitions.

### Evidence
- Combined & per-class plots:
  ![combined](assets/139/feasibility_combined.png)
  ![screwdriver](assets/139/feasibility_screwdriver.png)
  ![eraser](assets/139/feasibility_eraser.png)
  ![glue_stick](assets/139/feasibility_glue_stick.png)
  ![small_block](assets/139/feasibility_small_block.png)
- Wrist camera snapshots at `R5 (235, +83) mm`:
  ![R5 look 120mm](assets/139/wrist_R5_look120mm.jpg)
  ![R5 grasp 15mm](assets/139/wrist_R5_grasp15mm.jpg)
- Raw data: [ik-calibrated.json](assets/139/ik-calibrated.json), [feasibility_summary.json](assets/139/feasibility_summary.json), [robot_9region_check.json](assets/139/robot_9region_check.json).
- Measurement setup: Jetson Orin Nano (`L4T R35.4.1`, `15 W mode 0`), `ros2-jazzy-limo-arm:20261126`, `pymycobot 4.0.6`, myCobot 280 M5 firmware `7.2`, `/dev/ttyACM0 @ 115200`, wrist camera `/dev/video2` (`640×480` MJPG).

### Report-ready summary
Swept top-down grasp IK across all four `config/objects.yaml` classes on a `5 mm` `base_footprint` grid using the `#134` calibrated mount (`yaw = -3.82°`), `55 mm` wrist-camera bumper clearance (`x >= 216 mm`), and `26 mm` Orbbec camera keep-out (`x <= 137, |y| <= 65, z <= 215 mm`), yielding `36.0–87.75 cm²` of collision-free all-yaw feasible area. Wrote the 5-vertex conservative `pick_zone_polygon_m` into `config/robot.yaml` and verified all 9 interior regions (`R1`–`R9`, front-left lobe near `P3`/`P5` only; front-center and right side excluded by the keep-out and deferred to follow-up widening) on the physical myCobot 280 M5 via a 5°-checked staged trajectory (`err_info = 0`, zero collisions, median 3D error `15.85 mm`), with wrist-camera frames captured at `R5`.

### Follow-ups
- **Widen `pick_zone_polygon_m` beyond the front-left `P3`/`P5` lobe:** the current 9-point verified zone (`x = 230–240 mm`, `y = +67…+99 mm`) is limited to the front-left area near `P3`/`P5` and does not cover front-center or right-side points. Revisit later by modeling the asymmetric wrist-camera offset (camera protrudes on one side only) and/or adding right-lobe coverage.
- `#140` (scripted pick expert): route `carry_pose ↔ pick` through a high-forward staging pose (`check_trajectory_collision_free`) and tune z-offset for the consistent `~7.8 mm` servo compliance droop.
- `#29` (NAV-11 approach pose): target the center of `pick_zone_polygon_m` (`~x = 0.235 m, y = +0.083 m`).
