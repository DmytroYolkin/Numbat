# #203 — [nav] 3×3 m cardboard arena: config, SLAM launch, map save, station marking

| Field | Value |
|---|---|
| Issue | #203 |
| PR | see the PR that closes #203 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | interim (home part done; the Friday checkbox is open) |

## Report

**Goal / acceptance:** NAV-02, NAV-12, §4.2 — make the Friday map a short, scripted job for a 3 × 3 m cardboard arena (DEC-021).
**Result:** partial — all home criteria pass; the real map, station poses and wall deviations are measured on Friday 2026-12-11 (#208).

### What we did
- `config/arena.yaml`: `size_m` 3 × 3 m, new `size_tolerance_m: 0.05` and `floor_polygon_m: TBD`; schema and loader accept them (the polygon must enclose an area); config tests updated (55 pass).
- DEC-021 in `context/04` (v1.7) and `context/01` v1.9 (§4.2, NAV-07 wording); `docs/demo-runbook.md` arena size.
- `numbat_nav`:
  - `launch/slam.launch.py` + `config/slam_toolbox.yaml` (slam_toolbox 2.8.5 online async; 2.5 cm cells, 6 m range, 0.2 m / 0.3 rad travel thresholds, no interactive mode). `mock:=true` adds the mock base and the mock LiDAR.
  - `save_map` (map_saver_cli into the package `maps/`), `arena_from_map` (inner floor rectangle from the saved map → `floor_polygon_m`, size check), `mark_station` (TF `map → base_footprint`, mean of 20 samples → one `pose`/`docking_pose` line in `arena.yaml`, comments kept).
  - Packaged Nav2 test map regenerated as 3 × 3 m (120 × 120 cells, one 1.5 m inner wall); its tests updated.
  - Nav2 `map:=` already existed; inflation 0.35 m and AMCL thresholds fit a 3 × 3 m room, so no parameter change.
- `numbat_mock`: `mock_base` follows `/cmd_vel` while no NavigateToPose goal runs (caps: `nav_speed_mps`, `max_angular_rps`, 0.5 s timeout) and has `publish_map_to_odom` (false under SLAM/AMCL); new `mock_scan` ray-casts a world map from the odom pose; world `config/worlds/arena_3x3` (3.00 × 3.025 m floor, right wall 2 cm out, top wall sloping 3 cm — uneven like cardboard) + its generator.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `arena_from_map` on the mock world map itself, seed (1.5, 1.5) | 3.000 × 3.025 m, yaw 0.0° | Fit = the generated floor |
| 2 | SLAM on mock, 360 beams, first try | map 122 × 123 cells (3.05 × 3.08 m) but fit = 0.025 m | Unknown specks between far beams cut the 4-connected free floor into islands |
| 3 | + closing of the free cells (radius 2 cells, never over occupied) | fitted 3.025 × 3.000 m, free 8.87 m² | Matches the world within one cell |
| 4 | Full chain test (`test_slam_mock.py`): SLAM → drive 52 s by `/cmd_vel` → `save_map` → `arena_from_map` → `mark_station` | passes in ≈ 70 s | See note on parallel tests below |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `mock_scan` crashed on the world PGM | header comment line not skipped | token reader that skips `#` comments |
| Fitted floor 1 cell | ray gaps (see trial 2) | morphological closing before the flood fill |
| SLAM test failed (6.2 × 4.4 m map) when `colcon test` ran packages in parallel | other packages' mock nodes on the same ROS domain publish `/odom`, `/tf`, `/cmd_vel` | run as CI does (`--parallel-workers 1`) |
| Nav2 launch test expected a 160-cell map | hard-coded 4 × 4 m size | 120 cells (3 × 3 m) |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Arena 3 × 3 m ± 5 cm | keep 4 × 4 m | team build for Friday | DEC-021 |
| Measure the floor from the SLAM map (flood fill + min-area rectangle) | tape-measure corners; drive to the corners | uneven walls are measured, not assumed; a wall gap shows up as a size warning | — |
| Mock LiDAR by ray-casting a world PGM | Gazebo | no simulator in the dev image; numpy ray-cast is enough for SLAM and runs in CI | — |

### Adjustments
- Arena 4 × 4 → 3 × 3 m → affects NAV-07 wording, §4.2, `arena.yaml`, the Nav2 test map (context/01 v1.9).
- Open: 1–2 inner walls with ≥ 80 cm corridors may not fit in 3 × 3 m; re-check after the Friday build.

### Evidence
- Tests: `numbat_nav/test/test_arena_tools.py` (12), `test_slam_mock.py` (1), `numbat_mock/test/test_scan.py` (2), `config/tests` (55).
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy` (ROS 2 Jazzy, slam_toolbox 2.8.5, nav2_map_server), mock base + mock LiDAR (360 beams, 10 Hz, σ 5 mm).

### Report-ready summary
For the 3 × 3 m cardboard arena (DEC-021) we prepared the whole mapping step before the robot session: one launch for slam_toolbox, one command to save the map, one to measure the inner floor from the map and one to store station poses from TF. A ray-cast mock LiDAR in an uneven 3 × 3 m world lets the chain run end to end in about 70 s at home and in CI; the fitted floor matched the world within one 2.5 cm cell.

### Follow-ups
- Friday (#208): map the real arena, `arena_from_map --write`, mark home and boxes 1–4, list wall deviations (cm); commit the map.

### 2026-12-15 live-robot session update (Maksym)
- **Added `tools/live_nav/`** (`scan_relay_fixed.py`, `slam_clean.yaml`, `frozen_loc.launch.py`, `numbat_live_dashboard.py`, `make_apriltags_boxes_4x4.py`, `README.md`) for live arena mapping, YOLO26n-seg object memory, AprilTag station docking (`ID 0 = home`, `ID 1..4 = box_1..4`, 50 mm `tag36h11`), and deadman-safe web teleop (`:8888`).
- **Root causes identified on hardware:**
  1. **YDLidar `/limo/scan` CW mirroring + 180° offset:** Depth camera wall fit in `base_link` measured normal `-6.84°` (perp `1.430 m`), whereas raw `/limo/scan` with `yaw = 180°, roll = 0` measured `+6.24°` (opposite sign, perp `1.438 m`); un-mirroring via `theta_base = wrap(pi - theta_raw)` matched the camera at `-6.24°` (perp `1.438 m`). `scan_relay_fixed.py` now publishes un-mirrored, fixed-length `N = 720` CCW scans in frame `laser` (`yaw = 0` relative to `base_link`) with rear arm self-hits masked and stale USB scan stamps clamped.
  2. **`limo_base` IMU yaw deadband:** `limo_driver.cpp` drops IMU yaw deltas `< 0.1°` per tick at `/imu = 89.5 Hz` (`0.156 rad/s` threshold), eating slow `0.18 rad/s` `/odom` turns. `numbat_live_dashboard.py` now rotates at `0.36 rad/s` (min `0.24 rad/s` docking) and tracks un-deadbanded `/imu.orientation` yaw.
  3. **Nav2 / AMCL fixes:** Switched from fire-and-forget `/goal_pose` to `NavigateToPose` `ActionClient` with `cancel_nav2()` + `nav_allow_auto` gate, fixed `/initialpose` stamp (`0`) for AMCL, and removed the hardcoded `Reset to Arena Center` button.
- **Verified before robot return:** `scan_relay_fixed.py` + `numbat_live_dashboard.py` + `slam_toolbox` + Nav2 + `yolo26n-seg-opt_640_std.onnx` ran cleanly in `numbat-nav-live` (`ROS_DOMAIN_ID=2`) with `/scan` length constant at `720`, `0` unmasked rear self-hits, `0.3 cm` perpendicular wall agreement (`1.427 m` vs `1.430 m`), and crisp SLAM walls with zero errors in logs.
- **Local ROS 2 hardware-in-the-loop simulation & Jetson TRT YOLO FPS fix (evening 2026-12-15):**
  - Added `sim_limo_arena.py`, `run_sim_e2e.py`, and `sim_up.sh` reproducing the 3.00 × 3.025 m uneven walls, mirrored + 180° YDLidar, `0.1°`/tick `limo_base` IMU deadband, Orbbec depth blind zone, and `50 mm` `tag36h11` markers. Caught and fixed 3 software bugs in `numbat_live_dashboard.py` (4-point DLT depth collapse on distant `13–19 px` tags via depth-fusion + pinhole guard, `box` close-range FOV loss spin, and `y2 >= 435` early item stop), achieving **5/5 E2E simulation tests passing** (`diff = 0.00°`, `perp_diff = 0.08 cm`; `120 × 121` locked map with all 5 tags & 4 items; `box_1` `0.142 m` / `5.7°`; `screwdriver` `0.189 m`; `home` back-in `0.178 m` / `+11.7°`).
  - Added `jetson_yolo_trt_server.py` (TensorRT 8.5 FP16 + class-agnostic NMS HTTP server, unit-tested on `480×640` / `640×640` decode and `--mock` HTTP) + `--yolo-trt-url` dashboard support + `jetson_up.sh` 1-command bring-up, plus `colab_train_yolo26_seg.ipynb`.
  - Added 2D grid A* floor-item obstacle avoidance (`0.27 m` keep-out radius around non-target confirmed floor items + live-camera blocking-item shield + keep-out/path overlay on dashboard map), fixed hidden lifecycle/race/deadband/duplicate-class/Home-wall-alignment bugs, added 50 Hz wall/floor-item collision telemetry in `sim_limo_arena.py`, and passed **9/9 E2E stress tests** (`wall_hits = 0`, `item_hits = [0,0,0,0,0,0]`, `min_wall_m = 0.042 m`, item clearances `0.076–0.222 m`; `box_1` `0.079 m`/`5.3°`, `box_2` `0.086 m`/`5.0°`, `box_4` `0.143 m`/`5.0°`, `screwdriver #1` `gap=0.10` → `0.117 m`, `screwdriver #2` `gap=0.15` → `0.157 m`, `small_block` `gap=0.15` → `0.162 m`, `home` back-in `0.111 m`/`+16.3°`, E-STOP halt & rejection).
- **Remaining / unverified on physical hardware:** On the second robot pose right before power-off, the `±25°` wall-normal fit reported `-12.61°` (LiDAR) vs `+2.67°` (camera); run `bash tools/live_nav/jetson_up.sh`, the 30 s point-by-point check, and one manual `+45°` turn test in `tools/live_nav/README.md`, then verify `Scan Map (360°)` and docking end to end on the robot.
