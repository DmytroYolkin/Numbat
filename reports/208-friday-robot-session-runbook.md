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
  - where each part runs: everything on the robot in Docker; the Windows laptop only has SSH terminals and a browser;
  - setup on the robot (clone or pull, `robot_shell.sh setup`) and the model copy with `scp`;
  - step-by-step commands: drivers → map → Nav2 + objects + stations → YOLO capture → VLA;
  - counts table to fill in, the A/B rule, data hand-off (paths, `scp` from PowerShell, `sha256sum` in Git Bash);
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
- `tools/friday/robot_shell.sh` (+ `robot_check.py`): a shell or one command in a lab image with the workspace built and sourced.
  - `nav` uses `limo-lab:jazzy-cam` (Nav2, slam_toolbox, usb_cam); `arm` uses `ros2-jazzy-limo-arm:20261126` (pymycobot, `/dev/ttyACM0`). EC-06 found the packages split this way.
  - One colcon build per image in `~/numbat_build/<role>`, the same way as #60 on the Jetson. Home is mounted at the same path, `ROS_DOMAIN_ID` is required, and the host network is used.
  - `setup` builds both workspaces, installs `onnxruntime` (with `--no-deps`, so it keeps the image's numpy) and `jsonschema` into `~/numbat_build/pydeps`, and prints ok / FAIL per module.
- `web_teleop.py`:
  - The start log now shows the real `--port` (it printed 8888 always).
  - `--markers targets/markers` draws the #204 objects and the stations on the web map, with the object list under it. The laptop is Windows without ROS, so it cannot run RViz.
  - With `--auto-topic`, a "click = Nav2 goal" box sends a `/goal_pose` from the map. Motion still goes through the caps, the deadman and the E-STOP. A goal is refused while the E-STOP is latched.
- This branch merges 204, 205 and 206, so the runbook's commands exist on it.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `friday_up.sh --mock map --port 8899`, drive 6 s + turn 5 s via `/cmd_vel`, `save_map` | `/map.json` served; map saved (`friday_mock.yaml/.pgm`); TERM stopped all processes | map stage works end to end |
| 2 | `friday_up.sh --mock nav <test_arena.yaml>` | mock LiDAR exited (`test_arena.pgm` is ASCII P2), so `friday_up` stopped everything | fail-fast works; the mock LiDAR now always uses the `numbat_mock` world |
| 3 | `--mock nav <arena_3x3 world>` (initial pose 0.5, 0.5, 0) | AMCL, controller, BT navigator, collision monitor `active`; `/amcl_pose` (0.575, 0.564); `/targets/markers` published; goal (1.5, 0.5) **SUCCEEDED** via `cmd_vel_auto` → web remote → `/cmd_vel`; clean stop | Nav2 stage works end to end |
| 4 | `robot_frames.launch.py` + fake namespaced scan | `/scan` frame `laser`; `base_link → laser` (0.12, 0, 0.15); `base_footprint → camera_link` (0.10, 0, 0.174) | relay and frames correct |
| 5 | `--dry-run` robot nav; `ROS_DOMAIN_ID=0` | robot commands printed (frames, Nav2, ONNX objects, web remote, initial pose); domain 0 → exit 2 | G-15 guard works |
| 6 | `--mock nav` with `--markers`; `POST /goal?x=1.5&y=1.5` | `goal sent`; web remote source `idle → auto`; robot pose (0.57, 0.57) → (1.96, 1.98) after 10 s; goal logged with yaw 0.79 | click goal reaches Nav2 and drives through the web remote |
| 7 | web remote + a fake map and 4 targets + 3 stations from `targets_to_markers` | 4 objects, 4 spread rings, 3 stations drawn at their map positions; object list "#1 screwdriver → box 1 · confirmed · 5 obs" … | objects on the map visible in a plain browser |
| 8 | `robot_shell.sh nav` with `NAV_IMAGE=numbat-dev:jazzy` (stand-in for the lab image) | colcon build ok; numbat_config, interfaces, yolo_seg, target_memory, nav, nav2, slam_toolbox `ok`; usb_cam and onnxruntime FAIL (not in the dev image) | script and import check work; the lab images are checked on Friday |
| 9 | `pip install --target pydeps --no-deps onnxruntime flatbuffers`, then the pilot `best.onnx` on zeros | onnxruntime 1.32.0 with the image numpy 1.26.4 (no numpy in pydeps); outputs (1, 40, 8400) and (1, 32, 160, 160) | the ONNX path works without replacing numpy |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Mock nav stage died at once | `mock_scan` needs a binary PGM; the nav test map is ASCII | mock LiDAR uses the `numbat_mock` world |
| Test scripts could not stop background launches with SIGINT | a non-interactive shell ignores SIGINT in background jobs | tests use TERM (the script handles both); Ctrl-C works in a terminal |
| Web remote logged port 8888 with `--port 8899` | log used the constant | log uses the argument |
| Review: DaBai started without a point cloud (copied from #43) | Nav2's depth layer and collision monitor read `/camera/depth/points`; cubes are below the LiDAR | `enable_point_cloud:=true`; runbook checks its rate |
| Review: runbook had no wrist-camera or recorder start, invented `/data` path, no disk budget | — | commands from #22 / #21 / #134; raw root under `/home/agilex/recordings`; ≈ 18 GiB free vs 8–16 GB for 165 episodes |
| Runbook assumed RViz and ROS on the laptop | the team laptop is Windows and only connects to the robot | objects and goals in the web remote; data copy with `scp`; all ROS on the robot |
| How our stack starts on the robot was not written down | #43 used a plain folder, #60 built the workspace by hand | `robot_shell.sh` (build per image, same paths); setup is the first step in the lab |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Pilot model as ONNX on CPU (`onnxruntime`) by default | PyTorch/ultralytics; TensorRT engine | ONNX export tested at home (#204); no ultralytics in the lab images; TensorRT build is not tested on the Jetson yet | — |
| Static frames + scan relay in our launch | change the lab driver config | no sudo on the robot and the lab image is shared; DEC-004 frame names stay | — |
| All ROS on the robot, laptop = SSH + browser | ROS on the laptop (`numbat-dev` over Wi-Fi) | the laptop is Windows: Docker there gives no reliable DDS discovery over Wi-Fi; the web remote already serves the map | — |
| One build per lab image | one shared build | the two images are not the same build of Jazzy; #60 built in the arm image | — |

### Adjustments
- Friday: measure the laser and camera mounts first (defaults are estimates); check `lidar.launch.py` is found (`drivers.log`).
- Friday: run `robot_shell.sh setup` first; every line must say ok (the lab images were never run with this stack).
- 2026-12-10 plan change (team): Friday records all 330 VLA **pick** episodes (300 train + 30 val); place moves to the week after (scripted, #141); object localization and navigation tests added (runbook §4.6, §4.7); no teleop approach (B) on the day. Affects #61, #62.
- 2026-12-10 YOLO split (team): the same objects in train / val / test; val and test are held out by whole capture sessions with their own layouts and light (runbook §4.4), not by held-out specimens (DEC-019). Affects #205.

### Evidence
- Mock logs: per-process logs from `friday_up.sh` (map and nav stages), the trial 3 output and the dry-run output.
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy`, `numbat_mock` (base, ray-cast LiDAR on the 3 × 3 m world, synthetic camera), `yolo_seg` mock backend.

### Report-ready summary
We prepared the Friday robot session so that the lab hours go to data collection, not setup. A runbook gives the schedule, a printable checklist, step-by-step commands and the rule for choosing the arm-data approach. One command starts each stage: mapping with SLAM, then navigation on the saved map with detected objects shown on it. Both stages were tested end to end on the simulated robot: the map was saved, the robot localised to within 8 cm, and a navigation goal succeeded through the safety-capped web remote. Two small adapters cover the gaps between the lab drivers and our navigation stack: they add the missing robot frames and rename the laser topic. Everything runs on the robot: the team's Windows laptop only needs SSH and a browser, and the web remote now shows the detected objects on the map and takes navigation goals by a click.

### Follow-ups
- Friday: actual times vs plan, the counts table and the A/B decision added to this report.
- After Friday: record which `robot_shell.sh setup` checks failed and how they were fixed.
