# #6 — [infra] Build mock robot nodes and bag replay

| Field | Value |
|---|---|
| Issue | #6 |
| PR | see PR "Closes #6" |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | final |

## Report

**Goal / acceptance:** §10.2, §10.3.
1. The mock stack launches in the dev container with one command.
2. Each scenario switch works and is covered by a test.
3. At least one CI test uses the mock stack.

**Result:** pass.
1. `docker compose run --rm mock`, with an optional `-e SCENARIO=<name>`.
2. Seven scenarios, each covered by a test. Five also switch at runtime via `ros2 param set`, and those switches are tested too.
3. `test_mock_launch.py` starts the stack with `ros2 launch` and talks to it, inside the CI `ros` job.

34/34 tests pass, 8 runs in a row stable.

### What we did
- New ament_python package `ros2_ws/src/numbat_mock`:
  - `mock_base`:
    - `/odom`, TF `map → odom → base_footprint → base_link` (DEC-004) and static `laser` / `camera_link` / `imu` frames, `/battery_state` (draining).
    - `navigate_to_pose` (nav2_msgs): drives a straight line to the goal at 0.3 m/s by default, with feedback and cancel.
    - Abort scenario: `nav_outcome=abort` stops the robot part-way and returns error_code 1.
  - `mock_arm`:
    - `/joint_states` at 20 Hz (6 joints + gripper), interpolated during motion.
    - `manipulate` (numbat_interfaces) with pick/place/carry_pose, chunk feedback and success/failure/uncertain outcomes; `fail_picks` = the first N picks fail.
    - `arm/carry_pose` service; optional SAF-04 interlock on `/interlock/base_stopped`.
  - `camera_replay`, three sources:
    - `synthetic`: test pattern with a depth "object", for CI;
    - `folder`: PNG/JPG colour + 16-bit depth, stamps from `stamps.csv` or the file names;
    - `bag`: rosbag2 mcap/sqlite3 at the recorded timing.
    - Common to all: `restamp=false` keeps the original capture stamps, `delay_ms` makes every image that old, CameraInfo comes from the 67.9° FoV.
    - A second instance serves the wrist camera.
  - `mock_control_link`: `/control_heartbeat` at 2 Hz with a disconnect/reconnect schedule and a runtime `connected` switch (SAF-03 input).
  - `fake_tegrastats` CLI: JetPack-6-style lines with idle/load/ramp profiles, or a replayed log. It plugs into `numbat_bench --tegrastats-cmd` and the metrics node (#69).
  - `launch/mock_robot.launch.py` with arguments `scenario`, `scenario_file`, `camera_source`, `camera_path`, `wrist_camera`.
  - Scenarios = ROS parameter files in `config/scenarios/`: `nominal`, `failed_pick`, `uncertain_pick`, `nav_abort`, `delayed_images`, `disconnect`, `arm_interlock`.
- Every node reads its parameters when it uses them, so every switch also works at runtime.
- `compose.yaml`: service `mock` (builds up to `numbat_mock`, then launches).
- `docs/topics.md`: added `/battery_state`. Package README; main README step 8 points to the mock.
- Tests, all Python (`ros2_ws/src/numbat_mock/test/`):
  - `test_scenarios.py`: each scenario file names existing nodes and parameters of the right type.
  - `test_nodes.py`: nodes in-process, one test per behaviour and scenario switch.
  - `test_mock_launch.py`: the whole stack via `ros2 launch scenario:=failed_pick`. It checks all expected topics, then sends two picks and gets failure, then success. This proves the scenario file reaches the nodes.
  - `conftest.py` isolates DDS with a random `ROS_DOMAIN_ID` and localhost-only discovery.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | First `colcon test` | 24/26 passed | (a) Jazzy `rosbag2_py.TopicMetadata` needs `id`. (b) The disconnect test waited only for the first beat after reconnect, so the "last gap" was the outage itself. Both were test bugs. |
| 2 | Fixed | 33/34 | Bag test: receive gaps 76 / 76 / 1.9 ms vs 50 ms recorded. The span was right (154 ms vs 150 ms); the test executor delivers in bunches. Now checks the span (100–400 ms) |
| 3 | 3 runs | 2 pass, 1 fail | Delayed images: ages 607–647 ms, one 783 ms > 750 ms bound. Delivery jitter adds to the age |
| 4 | Check changed to "all ages ≥ 600 ms (guaranteed by the stamp), median < 750 ms"; 8 runs in a row | **8/8 runs: 34 tests, 0 failures** | Slowest: launch test 9.1 s, disconnect 2.3 s |
| 5 | `docker compose run --rm -e SCENARIO=delayed_images mock` + `ros2 topic hz` | `/joint_states` **20.00 Hz** (std 0.09 ms); `/camera/color/image_raw` **10.00 Hz**; `/camera_replay delay_ms` = 600.0 | Nodes: camera_replay, mock_arm, mock_base, mock_control_link, wrist_camera_replay; 14 topics |
| 6 | `numbat_bench` (100 runs) with `--tegrastats-cmd "ros2 run numbat_mock fake_tegrastats --interval 20 --profile load"` | **0 samples, power n/a** | Found a bug in the #7 harness (see errors) |
| 7 | Same with 3000 runs (6.4 s) | 290 samples; 9.49 W average (profile 9.5 W); GPU 89.8 %; RAM max 3439 MB; energy 20.3 mJ/inference | The fake stream works on the metrics/benchmark path |

Measurement setup: numbat-dev:jazzy (#3) on Docker Desktop 27.5.1, Windows 11 laptop, 32 CPUs.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `TopicMetadata()` TypeError | Jazzy signature needs `id` | `id=0` in the test bag writer |
| Flaky timing asserts (trials 2–3) | Receive time of the test executor jitters by tens of ms | Assert guaranteed properties (stamp ≥ 600 ms old; total replay span), not per-message receive gaps |
| **numbat_bench reports no power for short runs (trial 6)** | `run_benchmark` starts timing without waiting for the first tegrastats sample; a run shorter than the startup time plus the interval gets 0 samples | **Bug in #7, not fixed here** (one issue per PR) → follow-up bug issue |
| `docker compose run -w /group/...` failed from Git Bash | MSYS path conversion (documented in docs/dev-setup.md) | `MSYS_NO_PATHCONV=1`, or use the compose services |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Scenarios = plain ROS parameter files; parameters read on use | Custom scenario format; parameters read once | Native `ros2 launch` / `ros2 param set` tools; the same switch works at launch and at runtime | — |
| Base + localisation + Nav2 in one `mock_base` node | Separate nodes | One owner of the pose: odometry, TF and navigation stay consistent | — |
| Images via Pillow + NumPy, no cv_bridge in replay | cv_bridge / OpenCV | Fewer dependencies; covers rgb8 + 16UC1 | — |
| `delay_ms` sets the stamp to now − delay | Publish later than captured | Same effect on image age (what the guards check), deterministic | — |
| Launch test as a subprocess `ros2 launch` | `launch_testing` framework | Tests exactly the one command users run; plain pytest | — |
| Not mocked here: AlignStation, NextLookout, ApproachPose, target_memory | Mock everything for #67 | Outside #6 scope; added when #67 needs them | — |

### Adjustments
- `docs/topics.md`: added `/battery_state` (`sensor_msgs/BatteryState`, base driver → coordinator, metrics, 1 Hz, `SENSOR`). It was needed for TaskStatus battery and was missing in #4.

### Evidence
- Files: `ros2_ws/src/numbat_mock/`, `compose.yaml` (service `mock`), `docs/topics.md`, `README.md`.
- CI: the `ros (colcon build + test)` job runs these tests on the PR.

### Report-ready summary
A mock robot (`numbat_mock`) runs the robot side of the ROS 2 graph on a laptop with one command: odometry and TF, battery, Nav2's `navigate_to_pose`, the arm's `manipulate` action and joint states, base and wrist cameras (synthetic, image folder or rosbag replay with original stamps), the control-page heartbeat and a fake tegrastats stream. Failure cases are switchable parameters, at launch or while running: failed or uncertain picks, navigation aborts, delayed images, control-link loss and the arm interlock. They let the coordinator, safety guards and dashboard be tested before lab time. Each scenario has an automated test, and CI starts the whole stack through `ros2 launch` on every pull request.

### Follow-ups
- Bug: numbat_bench must wait for the first tegrastats sample before timing and should warn when the window has no samples (found in trial 6). To be filed as a `type/bug` issue.
- #67: add mocks for `align_station`, `next_lookout`, `approach_pose` and `target_memory` when the coordinator needs them.
- #19 (EC-06): compare mock topic names and rates with the real drivers.
