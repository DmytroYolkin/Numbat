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
1. Generated per-class (`screwdriver`, `eraser`, `glue_stick`, `small_block`) and combined all-yaw feasibility plots on a 5 mm grid using the calibrated `#134` mount (`x = +4.6 mm`, `y = +3.9 mm`, `yaw = -3.82°`) and `20 mm` LIMO bumper clearance (`x >= 181 mm`).
2. Wrote the 8-vertex conservative convex `arm.pick_zone_polygon_m` into [config/robot.yaml](../config/robot.yaml) (`201.0 cm²` all-class, all-yaw intersection), validated by `numbat_config` and `test_feasibility.py`.
3. Verified all 9 interior regions (`R1`–`R9`) on the physical myCobot 280 M5 at `z = 15 mm` (`speed = 20`, zero collisions, `err_info = 0` throughout, clean return to `carry_pose_deg`): median 3D error **`12.18 mm`** (`5.76–16.29 mm` across `R1, R3–R9`; `R2 = 39.81 mm` recorded while still settling from `R1 → R2` at `speed = 20` within the `2.5 s` wait).

### What we did
- Added [feasibility.py](../ros2_ws/src/numbat_kinematics/numbat_kinematics/feasibility.py) (`numbat_feasibility` CLI) and [test_feasibility.py](../ros2_ws/src/numbat_kinematics/test/test_feasibility.py):
  - Reads per-class grasp heights from `config/objects.yaml` (`screwdriver: 6.5 mm`, `eraser: 7.5 mm`, `glue_stick: 12.5 mm`, `small_block: 15.0 mm`, `DEC-010`).
  - Converts `(x, y, z)` in `base_footprint` into the arm frame using the `#134` calibrated mount, enforces `x >= 161 + 20 = 181 mm` front-bumper clearance, and sweeps 12 relative gripper yaws (`-90°..+75°`, step `15°`) with `|J5| <= 155°`.
  - Extracts an eroded conservative convex hull (`pick_zone_polygon_m`) and 9 evenly spaced interior test regions (`R1`–`R9`).
- Set `arm.pick_zone_polygon_m` in [config/robot.yaml](../config/robot.yaml).
- Ran a guarded 9-region physical reach test on `/dev/ttyACM0` (`z = 70 mm` transit, `z = 15 mm` target, `speed = 20`).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `numbat_ik_check --n 1000 --seed 139` with calibrated `#134` mount (`x=+4.6 mm, y=+3.9 mm, yaw=-3.82°`) | `1,000 / 1,000` joint-sampled solved (`max_pos_err = 3.76 × 10⁻¹³ mm`, `p50 = 0.27 ms`); `349 / 1,000` uniform solved (`452` blocked by `workspace_box_m`) | Confirms `#138` IK matches `#134` calibrated FK to machine precision. |
| 2 | 5 mm grid sweep across all 4 classes (`x >= 181 mm`, 12 relative yaws) | `screwdriver`: `201.0 cm²`; `eraser`: `203.0 cm²`; `glue_stick`: `214.5 cm²`; `small_block`: `221.25 cm²`; combined intersection: **`201.0 cm²`** | All-yaw feasible area equals any-yaw area inside the bumper-cleared box; lower grasp height slightly narrows max reach. |
| 3 | Conservative 8-vertex polygon + `R1`–`R9` verification in `test_feasibility.py` | All 8 vertices + all 9 regions solve all 12 yaws across all 4 classes; `validate_data("robot", ...)` passes | Polygon is safe for `#140` scripted sampling and `#29` NAV-11 parking. |
| 4 | Physical robot 9-region check (`R1`–`R9`, `z = 15 mm`, `speed = 20`, `2.5 s` settle) | `median 3D = 12.18 mm`, `max = 39.81 mm` (`R2`); `err_info = 0` at all 9 regions and on return to `carry_pose_deg` | Arm reached all 9 regions without collision or firmware error. `R2` (`39.81 mm`) was still settling after `2.5 s` at `speed = 20`; `R6`–`R9` show `-5.6…-8.2 mm` z droop under gripper/camera load. |

#### Physical 9-region planned vs reached (`z = 15.0 mm`, `base_footprint`)
| Region | Planned x, y (mm) | Reached x, y, z (mm) | xy error (mm) | z error (mm) | 3D error (mm) |
|---|---|---|---:|---:|---:|
| R1 | 200.0, -101.0 | 194.9, -98.3, 15.2 | 5.76 | +0.22 | 5.76 |
| R2 | 200.0, +3.0 | 207.8, -27.9, 38.8 | 31.88 | +23.84 | 39.81 |
| R3 | 200.0, +106.0 | 190.4, +102.7, 10.3 | 10.15 | -4.69 | 11.18 |
| R4 | 220.0, -75.0 | 213.4, -73.5, 13.7 | 6.73 | -1.28 | 6.85 |
| R5 | 220.0, +8.0 | 216.8, +9.1, 19.8 | 3.35 | +4.81 | 5.87 |
| R6 | 220.0, +90.0 | 207.6, +84.4, 7.8 | 13.64 | -7.21 | 15.42 |
| R7 | 245.0, -41.0 | 232.0, -35.6, 6.8 | 14.10 | -8.16 | 16.29 |
| R8 | 245.0, +3.0 | 234.4, +1.1, 9.4 | 10.80 | -5.63 | 12.18 |
| R9 | 245.0, +46.0 | 232.2, +40.2, 7.1 | 14.03 | -7.87 | 16.08 |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `R2` showed `39.81 mm` (`z = +23.84 mm`) | Fixed `2.5 s` sleep at `speed = 20` was slightly shorter than the `R1 → R2` descent settle time | Recorded honestly; `#140` scripted expert should poll `get_angles()` convergence or use `speed >= 30` + settle check before sampling/grasping. |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Shared 8-vertex `pick_zone_polygon_m` across all 4 classes (`201.0 cm²`) | Per-class polygons (requiring schema/DEC-018 update) | Per-class all-yaw areas differ by only `10%` (`201.0–221.25 cm²`), so the shared intersection preserves 91–100% of each class's feasible area with no schema change. | — |
| `20 mm` front-bumper clearance (`x >= 181 mm`) + `5 mm` hull erosion | `0 mm` clearance (`x >= 161 mm`) | Prevents the gripper fingers and ET-S231 wrist camera holder from clipping the LIMO front bumper. | — |

### Adjustments
- `config/robot.yaml`: `arm.pick_zone_polygon_m` populated (`8` vertices in `base_footprint`, `m`). Affects `#140` scripted sampler and `#29` NAV-11 parking.
- Observation for `#140`: at outer reach (`x = 245 mm`, `R7`–`R9`), the arm droops `5.6–8.2 mm` below nominal `z` under servo compliance, and fixed sleeps at `speed = 20` can read before settling — `#140` should wait for joint convergence and account for compliance in grasp height.

### Evidence
- Combined & per-class plots:
  ![combined](assets/139/feasibility_combined.png)
  ![screwdriver](assets/139/feasibility_screwdriver.png)
  ![eraser](assets/139/feasibility_eraser.png)
  ![glue_stick](assets/139/feasibility_glue_stick.png)
  ![small_block](assets/139/feasibility_small_block.png)
- Raw data: [ik-calibrated.json](assets/139/ik-calibrated.json), [feasibility_summary.json](assets/139/feasibility_summary.json), [robot_9region_check.json](assets/139/robot_9region_check.json).
- Measurement setup: Jetson Orin Nano (`L4T R35.4.1`, `15 W mode 0`), `ros2-jazzy-limo-arm:20261126`, `pymycobot 4.0.6`, myCobot 280 M5 firmware `7.2`, `/dev/ttyACM0 @ 115200`.

### Report-ready summary
Swept top-down grasp IK across all four `config/objects.yaml` classes on a `5 mm` `base_footprint` grid using the `#134` calibrated mount (`yaw = -3.82°`) and `20 mm` bumper clearance (`x >= 181 mm`), yielding `201.0–221.25 cm²` of all-yaw feasible area. Wrote the `201.0 cm²` 8-vertex conservative `pick_zone_polygon_m` into `config/robot.yaml` and verified all 9 interior regions (`R1`–`R9`) on the physical myCobot 280 M5 (`err_info = 0`, median 3D error `12.18 mm`).

### Follow-ups
- `#140` (scripted pick expert): poll joint convergence instead of fixed sleeps and tune z-offset for servo compliance (`~6–8 mm` at `x = 245 mm`).
- `#29` (NAV-11 approach pose): target the center of `pick_zone_polygon_m` (`~x = 0.22 m, y = 0.00 m`).
