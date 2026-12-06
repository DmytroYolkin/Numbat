# #25 — [nav] Configure Nav2 + AMCL (0.3 m/s cap, costmaps, Collision Monitor, RPP/DWB/MPPI)

| Field | Value |
|---|---|
| Issue | #25 |
| PR | TBD |
| Author(s) | Maksym |
| Date | 2026-12-06 |
| Status | final |

## Report

**Goal / acceptance:** `NAV-03`, `NAV-07`, `NAV-08`, `NAV-09`, `NAV-10`, `SAF-01`, `G-09`, `G-10`, `01 §7` — Configure ROS 2 Jazzy Nav2 + AMCL with a `0.3 m/s` speed cap enforced in both every controller (`RPP`, `DWB`, `MPPI`) and `velocity_smoother`, `NavfnPlanner` (`A*`), LiDAR + depth (`0.3–3.0 m`, `≥ 18 mm`) costmaps with `≥ 10 cm` wall clearance, Collision Monitor stop/slowdown zones sized for `0.3 m/s`, and `20 Hz` control output. Verify that all three controller configurations launch and activate without errors on a static map in `numbat-dev:jazzy`.
**Result:** pass — Added [`ros2_ws/src/numbat_nav`](../ros2_ws/src/numbat_nav) with shared base parameters (`config/nav2_base.yaml`), switchable controller overrides (`config/controllers/{rpp,dwb,mppi}.yaml`), a `4.0 × 4.0 m` test arena map (`maps/test_arena.{pgm,yaml}`), `launch/nav2.launch.py`, and `tools/lab_up.sh nav` integration. All **10/10** `numbat_nav` config and live Nav2+AMCL lifecycle launch tests (`rpp`, `dwb`, `mppi`) passed in `numbat-dev:jazzy` (`12.97 s`).

### What we did
- Created [`ros2_ws/src/numbat_nav/`](../ros2_ws/src/numbat_nav) (`ament_python`):
  - [`config/nav2_base.yaml`](../ros2_ws/src/numbat_nav/config/nav2_base.yaml):
    - `amcl` (`NAV-03`): `nav2_amcl::DifferentialMotionModel`, `base_footprint`, `/scan`, `500–2000` particles, `update_min_d/a = 0.05`.
    - `planner_server` (`NAV-07`): `nav2_navfn_planner::NavfnPlanner` with `use_astar: true` on `0.025 m` resolution grid.
    - `controller_server` + `velocity_smoother` (`NAV-08`, `SAF-01`, `G-10`): `20.0 Hz` loop (`50 ms` period `< 0.5 s` lab timeout), linear speed cap `0.3 m/s` (`max_velocity: [0.3, 0.0, 1.0]`, `min_velocity: [-0.3, 0.0, -1.0]`).
    - `local_costmap` & `global_costmap` (`NAV-07`, `NAV-09`): `322 × 220 mm` LIMO Pro footprint + `0.02 m` padding, `inflation_radius: 0.35 m` (`≥ 0.23 m` required for `10 cm` wall clearance), `/scan` `ObstacleLayer` + `/camera/depth/points` depth layer (`0.30–3.0 m`, `min_obstacle_height: 0.015 m ≤ 18 mm`).
    - `collision_monitor` (`NAV-10`, `DEC-004`): sole `/cmd_vel` publisher reading `cmd_vel_smoothed`, watching `/scan` + `/camera/depth/points`, with `PolygonStop` (`+0.15 m` ahead of `0.161 m` front bumper) and `PolygonSlowdown` (`0.5×`).
  - [`config/controllers/rpp.yaml`](../ros2_ws/src/numbat_nav/config/controllers/rpp.yaml), [`dwb.yaml`](../ros2_ws/src/numbat_nav/config/controllers/dwb.yaml), [`mppi.yaml`](../ros2_ws/src/numbat_nav/config/controllers/mppi.yaml): switchable `FollowPath` plugins (`RegulatedPurePursuitController`, `DWBLocalPlanner`, `MPPIController`), each capped at `0.3 m/s`.
  - [`launch/nav2.launch.py`](../ros2_ws/src/numbat_nav/launch/nav2.launch.py) + [`maps/test_arena.{pgm,yaml}`](../ros2_ws/src/numbat_nav/maps/test_arena.yaml) (`160 × 160` @ `0.025 m/px` = `4.0 × 4.0 m` with inner wall) + [`README.md`](../ros2_ws/src/numbat_nav/README.md).
- Wired the `nav` layer in [`tools/lab_up.sh`](../tools/lab_up.sh) to `ros2 launch numbat_nav nav2.launch.py` and added a `--dry-run nav` check in [`tools/tests/test_lab_up_and_bags.py`](../tools/tests/test_lab_up_and_bags.py).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `colcon test --parallel-workers 1 --packages-select numbat_nav` (initial) | 1/10 passed, 9 failed | `REPO_ROOT` in `test_nav_config.py` was `parents[3]`; `test_nav_launch.py` lacked `/initialpose` for AMCL |
| 2 | Fixed `REPO_ROOT` lookup + added `/initialpose` & poll retry; re-ran `colcon test --packages-select numbat_nav` in `numbat-dev:jazzy` | **10/10 passed** (`12.97 s`, exit 0) | All 7 config tests and all 3 live Nav2+AMCL launch tests (`rpp`, `dwb`, `mppi`) reached `ACTIVE` (`id == 3`) with `0.3 m/s` cap and `20.0 Hz` verified |
| 3 | Full `colcon build --symlink-install` across 13 ROS packages in `numbat-dev:jazzy` | **13/13 built** (`2.93 s`, exit 0) | Clean `ament_python` install of `numbat_nav` configs, maps, and launch files |
| 4 | `tools/ci/check_colcon_layout.sh` and `docker compose run --rm pytest` | Exit 0 (**336/336** Python tests across 7 packages; `13` ROS packages in layout) | Includes `config` 45, `bench` 28, `laptop` 121, `perception` 18, `perception/detection_eval` 17, `vla/policy` 8, `tools` 99 |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `FileNotFoundError` for `config/robot.yaml` in `test_nav_config.py` | `Path(__file__).resolve().parents[3]` resolved to `ros2_ws/` rather than repo root | Replaced with ancestor search `_find_repo_root()` |
| `TimeoutError` polling lifecycle state in `test_nav_launch.py` | `amcl` does not publish `map → odom` until an initial pose is received (`set_initial_pose: false`), holding `global_costmap` in activation | Added `/initialpose` publisher to `_MockSensors` and caught transient `TimeoutError` inside `_get_lifecycle_state` polling |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Base YAML (`nav2_base.yaml`) + small `FollowPath` controller override YAMLs (`rpp`, `dwb`, `mppi`) | Three full 300-line Nav2 YAML copies | Eliminates costmap/AMCL drift across `G-09` controller comparisons (`#73`) while keeping `controller:=rpp\|dwb\|mppi` trivial | — |
| Test `nav2.launch.py` against a minimal sensor/TF fixture instead of `numbat_mock` | Launch `mock_base` alongside Nav2 | `mock_base` publishes `map → odom` and hosts `navigate_to_pose`, which conflicts with `amcl` and `bt_navigator` (`DEC-004`) | — |
| Wire `tools/lab_up.sh nav` in the same PR | Leave `nav` failing closed until `#32` | Launch file `numbat_nav/nav2.launch.py` now exists and is directly runnable with `--dry-run` tested | — |

### Adjustments
- None to `context/` or `config/`. Real-robot tuning of AMCL particles, costmap thresholds, and RPP/DWB/MPPI tracking (`NAV-03`, `NAV-07`–`NAV-10`) happens in `#33` and `#73`.

### Evidence
- Package: [`ros2_ws/src/numbat_nav/`](../ros2_ws/src/numbat_nav)
- Measurement setup: `numbat-dev:jazzy` container (ROS 2 Jazzy, Nav2 `1.3.14`, Ubuntu 24.04.5 LTS `aarch64`, Python 3.12.3).

### Report-ready summary
Configured the ROS 2 Jazzy Nav2 + AMCL stack in [`ros2_ws/src/numbat_nav`](../ros2_ws/src/numbat_nav) with switchable **RPP**, **DWB**, and **MPPI** controller overrides (`controller:=rpp|dwb|mppi`), a `0.3 m/s` linear speed cap enforced in both every controller and `velocity_smoother` (`SAF-01`, `G-10`), `NavfnPlanner` (`A*`), LiDAR + Orbbec depth (`0.30–3.0 m`, `≥ 18 mm`) costmaps with `0.35 m` inflation (`≥ 10 cm` wall clearance), and `collision_monitor` stop/slowdown zones as the sole `/cmd_vel` owner. All **10/10** config and live Nav2+AMCL lifecycle launch tests (`rpp`, `dwb`, `mppi`) pass in `numbat-dev:jazzy`, and `tools/lab_up.sh nav` is wired and tested.

### Follow-ups
- Tune AMCL and compare RPP vs DWB vs MPPI on the physical robot and arena in `#33` and `#73` (`NAV-03`, `NAV-08`, `G-09`).
- Confirm Collision Monitor stopping distance and depth obstacle clearing on hardware (`#24`, `NAV-09`, `NAV-10`).
