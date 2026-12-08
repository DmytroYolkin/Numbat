# #68 — [infra] Write per-layer launch files and bringup

| Field | Value |
|---|---|
| Issue | #68 |
| PR | #171 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-08 |
| Status | interim |

## Report

**Goal / acceptance:** DEL-01, G-14, G-15. Each layer (drivers, localisation, navigation, perception, manipulation, control page) starts alone and in the full stack, **mock and robot**; a README explains how to start each layer; launch tests in CI (mock).
**Result:** partial (interim).
- **Mock: pass.** All 6 layers start alone, the full stack starts, and one layer can be left out; each check also uses one interface per layer as a client would. The `numbat_bringup` tests passed **5 of 5 runs** (16/16 each, one run under CPU load).
- **README: pass.**
- **Robot: open.** Robot mode fails closed on purpose. The `odom → base_footprint` owner is not decided (#32, NAV-01, DEC-004), and no layer has been started on the robot.

### What we did
- New package **`ros2_ws/src/numbat_bringup`**:
  - `launch/{drivers,localization,navigation,perception,manipulation,control}.launch.py` and `launch/bringup.launch.py` (all six; `<layer>:=false` leaves one out). They share `numbat_bringup/layers.py`.
  - Arguments: `mock` (default `false` = robot), `config_dir`, `scenario`/`scenario_file`, `log_level`, plus per-layer arguments (camera source, map, `pick_zone_override`, `fallback_range_m`, policy endpoint, rosbridge port).
- **Mock contents per layer:**
  - drivers: `mock_base`, `camera_replay`, `wrist_camera_replay`
  - localization: `map_server` with the `numbat_nav` test arena map + lifecycle manager
  - navigation: `search_planner`, `approach_planner`
  - perception: `yolo_seg` (mock backend), `target_memory`
  - manipulation: `mock_arm` (its `manipulate` remapped aside), the `vla_policy` dummy process, `vla_adapter`
  - control: `mock_control_link`, `coordinator`, `metrics` with `fake_tegrastats`, `rosbridge_websocket`
- **Robot mode** raises `robot mode of layer '<layer>' is not verified yet (#68 … #32 …). Use mock:=true.`, and `ros2 launch` exits with code 1.
- **`tools/lab_up.sh`:**
  - The `drivers`, `localization`, `perception` and `control` layers used to fail with "not implemented yet". Now they and the new `navigation`, `manipulation` and `bringup` layers launch `numbat_bringup`.
  - New `--mock` flag, which passes `mock:=true scenario:=<--scenario>`.
  - `nav` (Nav2 alone) is unchanged.
- **Docs:** `ros2_ws/src/numbat_bringup/README.md` covers starting each layer, mock vs robot, arguments, `ROS_DOMAIN_ID`, QoS and the TBD rule. The layer table in `docs/lab-runbook.md` §5 is updated.
- **Tests:**
  - `numbat_bringup/test/test_launch.py`, 16 tests: robot mode fails closed for all 7 launch files; each of the 6 layers starts alone without another layer's nodes; full stack; a layer left out; unknown scenario rejected.
  - `tools/tests/test_lab_up_and_bags.py::test_lab_up_bringup_layers`: 7 dry-run cases.

### Trials
Dev container `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12, Fast DDS) on Windows 11 + Docker Desktop 27.5.1.

| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Smoke run: each layer `mock:=true` for 8 s without overrides, then robot mode | drivers, localization, perception, manipulation: no errors. navigation: `search_planner` stops with `ConfigError` (`detection_range_m` TBD). control: `coordinator` stops with `ConfigError` (docking poses TBD). Robot mode: exit code **1** with the "not verified yet" message. | As designed: TBD values are not filled in by the launch files (decided by Dmytro: values come from the tests only). "process has died, exit code −2" lines are the SIGINT from `timeout`. |
| 2 | `numbat_bringup` tests, first run (with test config + overrides) | **16 passed in 91.2 s** | — |
| 3 | `config/tests` + `tools/tests`; colcon layout check; full `colcon build` | **166 passed, 5 skipped**; layout OK; build OK | 7 new lab_up dry-run cases |
| 4 | `numbat_bringup` tests, 3 more runs | **16 passed** ×3 (92.6 s, 88.6 s, 88.1 s) | — |
| 5 | `numbat_bringup` tests under CPU load (`--cpus 2` + 4 busy loops) | **16 passed in 146.4 s** | Same load profile as #156 |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `lab_up.sh: set: pipefail: invalid option name` in the container | Python `write_text` on Windows wrote CRLF line endings into three files | Converted to LF (git would also normalise on commit via `.gitattributes`) |
| `SyntaxError: unterminated f-string` in the new lab_up test | A `\n` escape inside a heredoc became a real line break | Fixed the line |
| Planned check "no other layer's nodes" could see a previous test's nodes | Nodes of a stopped launch stay in the DDS graph for a moment | Each launch test first waits until no Numbat bringup node is visible (≤ 30 s) |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Mock-only now; robot mode fails closed (decided by Dmytro) | Robot launches written untested, with base driver as odom owner assumed | The odom owner is an open decision (#32); an untested robot launch could hide a wrong TF owner | — |
| `coordinator` and `metrics` in the control layer (decided by Dmytro) | Seventh "mission" layer | DEL-01 lists six layers; `lab_up.sh` already named the layer `control` | — |
| TBD values only from tests; launch files ship no numbers (decided by Dmytro) | Mock defaults in the launch files; leave the three nodes out in mock | DEC-010 / "never invent numbers"; the test values already exist in the package tests | — |
| Mock manipulation = `mock_arm` + dummy `vla_policy` + `vla_adapter` | `mock_arm` alone (scripted `manipulate`); `arm_driver` synthetic backend | Same graph as on the robot (adapter ↔ policy IPC, SYS-03) and the same wiring as `numbat_vla_adapter/test/test_mock_stack.py` | — |
| Cameras keep `CameraReplay` defaults; wrist camera sets only topic/frame | Copy 640×480 / 30 Hz from `mock_robot.launch.py` | Camera data is robot data (DEC-010); `robot.yaml` has no wrist-camera block yet | — |
| New package instead of launch files in `numbat_mock` / `numbat_nav` | Spread over existing packages | One place per DEL-01 layer, the robot-mode switch in one module, no merge conflicts with the nav and mock owners | — |

### Adjustments
- `tools/lab_up.sh`: layers `drivers`, `localization`, `perception`, `control` no longer fail with "not implemented". New layers `navigation`, `manipulation`, `bringup`, and the `--mock` flag. Affects G-15 (the domain check is unchanged), `docs/lab-runbook.md` §5.
- No change to `config/`, `context/` or any requirement.

### Evidence
- Tests: `ros2_ws/src/numbat_bringup/test/test_launch.py`, `tools/tests/test_lab_up_and_bags.py::test_lab_up_bringup_layers`; CI job `ros (colcon build + test)` on the PR.
- Measurement setup: see Trials header.

### Report-ready summary
Every DEL-01 layer now has its own launch file in `numbat_bringup`, and `bringup.launch.py` starts all six together. `tools/lab_up.sh` starts any of them with one command. With `mock:=true` the whole stack runs on the mock robot and the repo's nodes. CI checks that each layer starts alone and in the full stack, and that each provides its main interface. Robot mode is deliberately blocked until the odometry TF owner is decided (#32) and the layers have been started on the robot.

### Follow-ups
- Robot mode of all six layers, which needs #32 decided and a lab session. It stays under #68.
- `robot.yaml` has no wrist-camera block (640 × 480, 30 fps measured in #22). Adding it is a config change for its owner, so it is not part of this PR.
