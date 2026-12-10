# #208 — [infra] Friday 2026-12-11 robot session: runbook, one-command bring-up, schedule

| Field | Value |
|---|---|
| Issue | #208 |
| PR | see the PR that refers to #208 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | interim — home part done; Friday times and counts to be added |

## Report

**Goal / acceptance:** a runbook with the schedule, checklist, commands and A/B rule, plus one bring-up command tested on the mock, so the robot hours go to data, not setup.
**Result:** home part done —
- `docs/friday-2026-12-11.md` written.
- `tools/friday/friday_up.sh` brings up the map stage and the Nav2 + objects stage on `numbat_mock`, end to end.
- Friday rows (actual times, counts) are still open.

### What we did
- `docs/friday-2026-12-11.md`:
  - schedule from the issue;
  - printable checklist (home and lab);
  - where each part runs (drivers container, Numbat container, laptop), with a laptop fallback;
  - step-by-step commands: drivers → map → Nav2 + objects + stations → YOLO capture → VLA;
  - counts table to fill in, the A/B rule, data hand-off (paths and `rsync` commands);
  - home test commands.
- `tools/friday/friday_up.sh`: one command per stage, with `--mock` for home.
  - `map` runs slam_toolbox and the web remote with the live map.
  - `nav MAP` runs Nav2 (AMCL, `odom_topic:=/odom`, `cmd_vel_out:=cmd_vel_auto`), objects on the map (pilot YOLO ONNX), the web remote forwarding Nav2, and an optional `--initial-pose`.
  - Each process logs to its own file. If any process exits, the script stops all of them, so a dead driver is never silent.
  - It refuses `ROS_DOMAIN_ID` unset or 0 on the robot (G-15).
- `tools/friday/drivers_up.sh` + `drivers_inner.sh`: `limo_base`, YDLidar and DaBai in `numbat-drivers`. Based on the #43 scripts, plus the EC-06 LiDAR device mapping `/dev/ttyUSB0:/dev/ydlidar`. It has no web teleop, because `friday_up.sh` runs the web remote.
- `numbat_nav`:
  - `robot_frames.launch.py`: static `base_link → base_footprint / laser / camera_link`. The lab drivers publish only `odom → base_link`; the mount offsets are arguments, to be measured on Friday.
  - `scan_relay`: `/limo_cobot_3363/scan` (frame `limo_cobot_3363/laser_frame`, EC-06) → `/scan` in frame `laser`, as SLAM, AMCL and Nav2 expect.
- `web_teleop.py`: the start log now shows the real `--port` (it printed 8888 always).
- This branch merges 204, 205 and 206, so the runbook's commands exist on it.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `friday_up.sh --mock map --port 8899`, drive 6 s + turn 5 s via `/cmd_vel`, `save_map` | `/map.json` served; map saved (`friday_mock.yaml/.pgm`); TERM stopped all processes | map stage works end to end |
| 2 | `friday_up.sh --mock nav <test_arena.yaml>` | mock LiDAR exited (`test_arena.pgm` is ASCII P2), so `friday_up` stopped everything | fail-fast works; the mock LiDAR now always uses the `numbat_mock` world |
| 3 | `--mock nav <arena_3x3 world>` (initial pose 0.5, 0.5, 0) | AMCL, controller, BT navigator, collision monitor `active`; `/amcl_pose` (0.575, 0.564); `/targets/markers` published; goal (1.5, 0.5) **SUCCEEDED** via `cmd_vel_auto` → web remote → `/cmd_vel`; clean stop | Nav2 stage works end to end |
| 4 | `robot_frames.launch.py` + fake namespaced scan | `/scan` frame `laser`; `base_link → laser` (0.12, 0, 0.15); `base_footprint → camera_link` (0.10, 0, 0.174) | relay and frames correct |
| 5 | `--dry-run` robot nav; `ROS_DOMAIN_ID=0` | robot commands printed (frames, Nav2, ONNX objects, web remote, initial pose); domain 0 → exit 2 | G-15 guard works |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Mock nav stage died at once | `mock_scan` needs a binary PGM; the nav test map is ASCII | mock LiDAR uses the `numbat_mock` world |
| Test scripts could not stop background launches with SIGINT | a non-interactive shell ignores SIGINT in background jobs | tests use TERM (the script handles both); Ctrl-C works in a terminal |
| Web remote logged port 8888 with `--port 8899` | log used the constant | log uses the argument |
| Review: DaBai started without a point cloud (copied from #43) | Nav2's depth layer and collision monitor read `/camera/depth/points`; cubes are below the LiDAR | `enable_point_cloud:=true`; runbook checks its rate |
| Review: runbook had no wrist-camera or recorder start, invented `/data` path, no disk budget | — | commands from #22 / #21 / #134; raw root under `/home/agilex/recordings`; ≈ 18 GiB free vs 8–16 GB for 165 episodes |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Pilot model as ONNX on CPU (`onnxruntime`) by default | PyTorch/ultralytics; TensorRT engine | ONNX export tested at home (#204); no ultralytics in the lab images; TensorRT build is not tested on the Jetson yet | — |
| Static frames + scan relay in our launch | change the lab driver config | no sudo on the robot and the lab image is shared; DEC-004 frame names stay | — |
| Laptop fallback for SLAM/Nav2 | only the robot | lab container mounts and packages are not verified for this stack (EC-06: `/group` unmounted) | — |

### Adjustments
- Friday: measure the laser and camera mounts first (defaults are estimates); check `lidar.launch.py` is found (`drivers.log`).

### Evidence
- Mock logs: per-process logs from `friday_up.sh` (map and nav stages), the trial 3 output and the dry-run output.
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy`, `numbat_mock` (base, ray-cast LiDAR on the 3 × 3 m world, synthetic camera), `yolo_seg` mock backend.

### Report-ready summary
We prepared the Friday robot session so that the lab hours go to data collection, not setup. A runbook gives the schedule, a printable checklist, step-by-step commands and the rule for choosing the arm-data approach. One command starts each stage: mapping with SLAM, then navigation on the saved map with detected objects shown on it. Both stages were tested end to end on the simulated robot: the map was saved, the robot localised to within 8 cm, and a navigation goal succeeded through the safety-capped web remote. Two small adapters cover the gaps between the lab drivers and our navigation stack: they add the missing robot frames and rename the laser topic.

### Follow-ups
- Friday: actual times vs plan, the counts table and the A/B decision added to this report.
- After Friday: if the laptop fallback was used, record why in the report and in #11.
