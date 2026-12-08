# #30 — [nav] Implement station_align AprilTag docking

| Field | Value |
|---|---|
| Issue | #30 |
| PR | see PR (`Closes #30`) |
| Author(s) | Maksym |
| Date | 2026-12-08 |
| Status | final |

## Report

**Goal / acceptance:** NAV-12 (`≤ 0.02 m` position error, `≤ 3°` yaw error), G-10 (`/cmd_vel_smoothed` faster than `0.5 s` timeout, `|v_x| ≤ 0.3 m/s`), §10.4 (`AlignStation` action, single wheel owner — publishes nothing while inactive).
**Result:** pass — implemented `ros2_ws/src/numbat_station_align` (`station_align` node + `DockingController` + pure-NumPy DLT planar homography pose recovery + TF2 fallback). All **`16/16`** package unit and ROS 2 integration tests pass in `numbat-dev:jazzy`, converging to `≤ 0.02 m` / `≤ 3.0°` with `|v_x| ≤ 0.3 m/s` and publishing `0` `/cmd_vel_smoothed` messages while inactive.

### What we did
- Created `ros2_ws/src/numbat_station_align/` (`package.xml`, `setup.py`, `setup.cfg`, `README.md`, `launch/station_align.launch.py`).
- Implemented `numbat_station_align/core.py`:
  - `load_station_align_config()`: loads `apriltag` (`family`, `size_m`), `stations`, `base.max_linear_speed_mps`, `base.lab_safety_layer.cmd_vel_timeout_s`, and `navigation.docking_tolerance` from `config/arena.yaml` and `config/robot.yaml` via `numbat_config` (`DEC-010`, rejecting `TBD` values).
  - `estimate_tag_pose_from_corners()` + `optical_to_dock_error()`: pure-NumPy DLT planar homography from `AprilTagDetection.corners` and `CameraInfo.k` to `(R, t)` in camera optical frame and docking target error `(dx, dy, dyaw_rad)` in `base_footprint`.
  - `DockingController`: Astolfi polar differential-drive controller with tag-facing backup cone (`dx < -0.01` or `|alpha| > 0.40 rad`), hard `≤ 0.3 m/s` speed clamp, and `3`-tick settle dwell.
- Implemented `numbat_station_align/node.py` (`StationAlignNode`): `AlignStation` action server subscribing to `/tag_detections` and `/camera/color/camera_info` (with TF2 fallback), publishing `Twist` to `/cmd_vel_smoothed` at `20 Hz` **only while an `AlignStation` goal is active**, and emitting a zero `Twist` on exit/cancel/timeout.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `test_core.py`: `TBD` config rejection + configured `arena.yaml`/`robot.yaml` load (`2` tests) | **`2/2` passed** | Rejects repo `arena.yaml` while `tag_id`/`docking_pose` are `TBD` (`DEC-010`) |
| 2 | `test_core.py`: planar homography pose recovery across `4` synthetic poses (`dx 0..0.4 m`, `dy ±0.12 m`, `yaw ±15°`) | **`4/4` passed** (`< 1 mm`, `< 0.25°` error) | Exact SE(3)→2D docking error from projected `80 mm` tag corners |
| 3 | `test_core.py`: closed-loop convergence across `8` initial poses (`x ∈ [-0.90, -0.34] m`, `y ∈ [-0.15, +0.20] m`, `yaw ∈ [-18°, +14°]`) | **`8/8` passed** (`pos_err ≤ 0.02 m`, `|yaw| ≤ 3.0°`, `|v_x| ≤ 0.3 m/s`) | Converged in `14–107` steps (`0.7–5.35 s` simulated) |
| 4 | `test_node.py`: idle silence (`12` tag frames before goal + `0.8 s` after goal) + live ROS 2 closed-loop docking + timeout + cancel (`2` tests) | **`2/2` passed** (`0` idle msgs, `pos_err ≤ 0.02 m`, `|yaw| ≤ 3°`, `|v_x| ≤ 0.3 m/s`) | Median publish interval `< 0.25 s`, `p95 < 0.5 s` |
| 5 | `config/tests` + `tools/tests` in `numbat-dev:jazzy` | **`171/171` passed** | No regressions |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Close-range lateral offsets (`x0 = -0.34, -0.42 m`) rotated camera past tag FoV | Backup trigger allowed large `alpha` turns near the wall | Added tag-facing backup cone (`dx < -0.01` or `\|alpha\| > 0.40 rad`) keeping `t_z > 0.05 m` |
| Initial close-range hysteresis oscillated at `dx = 0.12 m` | Turning in place without receding left lateral offset unchanged | Replaced with Astolfi polar controller (`2.0 * alpha - 0.7 * beta`) |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Pure-NumPy DLT planar homography + TF2 fallback in `core.py` | OpenCV `solvePnP` or TF-only | Zero extra runtime dependency; works directly from `apriltag_msgs/AprilTagDetection.corners` + `CameraInfo` even without TF | — |
| Astolfi polar control law (`v = 0.65*rho*cos(alpha)`, `w = 2.0*alpha - 0.7*beta`) | Pure-pursuit + separate final rotation | Converges smoothly in both lateral offset and heading in `0.7–5.35 s` without limit cycles | — |

### Adjustments
- None (`config/*.yaml` and `context/*.md` unchanged).

### Evidence
- Package & tests: `ros2_ws/src/numbat_station_align/` (`test/test_core.py`, `test/test_node.py`).
- Measurement setup: `numbat-dev:jazzy` Docker container (Ubuntu 24.04, ROS 2 Jazzy, Python 3.12.3, NumPy) on Apple M4 host; `colcon test --packages-select numbat_station_align --parallel-workers 1`.

### Report-ready summary
Implemented the `numbat_station_align` ROS 2 package (`station_align` action server, pure-NumPy planar homography tag pose recovery with TF2 fallback, and Astolfi polar differential-drive docking controller). All `16/16` unit and ROS 2 integration tests pass in `numbat-dev:jazzy`, confirming convergence to `≤ 0.02 m` and `≤ 3.0°` on synthetic tag detections while clamping speed to `≤ 0.3 m/s` and publishing zero `/cmd_vel_smoothed` messages when inactive.

### Follow-ups
- `#11` — Fill real `apriltag` parameters and station `tag_id`/`docking_pose` in `config/arena.yaml`.
- `#37` — Test live docking across all 5 arena stations (`50` runs) on the robot.
