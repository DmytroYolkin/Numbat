# #10 — [infra] Write lab-session runbook and one-command bring-up

| Field | Value |
|---|---|
| Issue | #10 |
| PR | #106 |
| Author(s) | Maksym |
| Date | 2026-12-04 |
| Status | final (teammate dry-run review pending in PR) |

## Report

**Goal / acceptance:** SAF-02, G-10, G-15 — Provide `docs/lab-runbook.md`, `tools/lab_up.sh`, rosbag presets (`record_nav`, `record_perception`, `record_vla`), and a session plan template; `lab_up.sh mock` starts the mock stack in the dev container; each bag preset records and replays in the dev container.
**Result:** pass — `tools/lab_up.sh --no-pull mock` builds and launches `numbat_mock` in `numbat-dev:jazzy`, all three MCAP (`zstd_fast`) rosbag presets record and replay cleanly (`nav`: 74 msgs / 30.7 KiB, `perception`: 209 msgs / 81.1 KiB, `vla`: 446 msgs / 189.0 KiB), and 214/214 repo Python tests pass.

### What we did
- Added [`docs/lab-runbook.md`](../docs/lab-runbook.md): pre-session checklist (12 V 10 Ah ≈ 2.5 h battery & charging plan, specimens, arena, laptop), safety & E-stop rules (person at physical power switch, `SAF-01`/`SAF-02`/`SAF-03`/`SAF-04`, lab safety layer `0.4 m/s`, `1.5 rad/s`, `0.5 s`), power-mode check (`nvpmodel -q`, `jetson_clocks --show`, `ec06_env_check.py`), `ROS_DOMAIN_ID` (`G-15`), `lab_up.sh` usage, rosbag presets, and end-of-session `rsync` data copy.
- Added [`docs/session-plan-template.md`](../docs/session-plan-template.md) and updated [`docs/README.md`](../docs/README.md).
- Implemented [`tools/lab_up.sh`](../tools/lab_up.sh): no-`sudo` one-command bring-up (pull when clean, `colcon build --packages-up-to`, source ROS 2 Jazzy + workspace overlay, launch layer); supports `mock`, `arm`, `record_{nav,perception,vla}`, and fails closed with tracking issue numbers for unimplemented robot launch layers.
- Implemented [`tools/bag_presets.sh`](../tools/bag_presets.sh) and wrappers [`tools/record_nav.sh`](../tools/record_nav.sh), [`tools/record_perception.sh`](../tools/record_perception.sh), [`tools/record_vla.sh`](../tools/record_vla.sh) using MCAP + `zstd_fast` compression (`sqlite3` + `zstd` optional), `--topics`, and `--duration` timed stop via `timeout --kill-after=5s --signal=TERM`.
- Added unit tests in [`tools/tests/test_lab_up_and_bags.py`](../tools/tests/test_lab_up_and_bags.py) verifying every preset topic against `docs/topics.md`, dry-run flags, no-`sudo`, and runbook/template completeness; updated [`tools/README.md`](../tools/README.md).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `tools/lab_up.sh --no-pull mock` + `record_nav.sh --duration 3` (initial `SIGINT` + conditional `--disable-keyboard-controls`) | Timed out / exited 124 with no bag created | `compose.yaml` sets `tty: true`, so `[[ ! -t 0 ]]` was false and `ros2 bag record` blocked under `timeout` |
| 2 | `tools/lab_up.sh --no-pull mock` + `record_nav.sh --duration 5` (after `SIGTERM` + `--disable-keyboard-controls` when `--duration` set) | Exit 0; **30.7 KiB**, **1.156 s**, **74 msgs** (`/odom` 35, `/tf` 35, `/control_heartbeat` 2, `/battery_state` 1, `/tf_static` 1); `ros2 bag play` exit 0 | Clean MCAP flush & replay |
| 3 | `record_perception.sh --duration 5` against `mock` | Exit 0; **81.1 KiB**, **2.330 s**, **209 msgs** (`/camera/color/image_raw` 21, `/camera/depth/image_raw` 23, `/camera/color/camera_info` 24, `/odom` 70, `/tf` 70, `/tf_static` 1); `ros2 bag play` exit 0 | Clean MCAP flush & replay |
| 4 | `record_vla.sh --duration 5` against `mock` | Exit 0; **189.0 KiB**, **4.539 s**, **446 msgs** (`/wrist_camera/image_raw` 132, `/camera/color/image_raw` 42, `/camera/color/camera_info` 46, `/joint_states` 91, `/tf` 134, `/tf_static` 1); `ros2 bag play` exit 0 | Clean MCAP flush & replay |
| 5 | `docker compose run --rm pytest` | `config` 42/42, `bench` 28/28, `laptop` 95/95, `tools` 49/49 (214/214 total, exit 0) | All preset topics verified in `docs/topics.md` |
| 6 | `tools/ci/check_colcon_layout.sh src/numbat` | Exit 0 (3 ROS packages under `ros2_ws/src`) | `COLCON_IGNORE` layout intact |
| 7 | Review fixes (PR #106): `/group/bags` default, `ROS_DOMAIN_ID` guard, `--symlink-install`, runbook §3/§7; `docker compose run --rm pytest`, layout check, real `lab_up.sh --no-pull mock` in the dev container with `ROS_DOMAIN_ID=0` | `config` 42/42, `bench` 28/28, `laptop` 95/95, `tools` 70/70 (235/235, exit 0); layout check exit 0; mock built (`numbat_interfaces`, `numbat_mock`, 8.35 s) and launched | 21 new dry-run tests set/unset `ROS_DOMAIN_ID` via the environment and simulate lab container / dev container / laptop with `NUMBAT_GROUP_DIR` + `NUMBAT_DEV_MARKER` |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Timed `--duration` recording under `timeout` hung/exited without writing bag in `docker compose run` | `compose.yaml` sets `tty: true`, so `[[ ! -t 0 ]]` was false and `ros2 bag record` started keyboard controls; `SIGINT` also stalled when discovery had unpublished topics | Pass `--disable-keyboard-controls` whenever `[[ ! -t 0 \|\| -n "$DURATION" ]]` and use `timeout --kill-after=5s --signal=TERM` |
| Initial `vla` preset included `/wrist_camera/camera_info` | Topic is published by `numbat_mock` but not listed in `docs/topics.md` | Removed `/wrist_camera/camera_info` from `vla` preset so all preset topics match `docs/topics.md` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Use `mcap` + `--storage-preset-profile zstd_fast` by default (`sqlite3` + `zstd` optional) | `sqlite3` default | MCAP is ROS 2 Jazzy's default storage and `zstd_fast` verified cleanly in `numbat-dev:jazzy` (Trials 2–4) | — |
| Tolerate dirty tree / offline `git pull` unless `--strict-pull` is passed | Fail on any dirty tree or offline error | Robot in lab may have no internet or local config edits during a session | — |
| Fail closed on `drivers`/`localization`/`nav`/`perception`/`control` layers | Placeholder stub launches | Launch files are owned by `#19`, `#25`, `#41`, `#49`, `#67`; failing closed prevents silent no-ops | — |

### Adjustments
- Review fixes (PR #106):
  - Runbook §7: copy data off the robot (`rsync`) **before** parking and powering down (steps 2 and 3 swapped).
  - Default bag root: `$NUMBAT_BAG_DIR`, else `/group/bags` in the lab container, else `/tmp/numbat_bags`. `/tmp` inside the lab container is lost when the container is recreated and is not visible from the host. Runbook `rsync` path and `tools/README.md` updated.
  - `ROS_DOMAIN_ID` guard (G-15): `lab_up.sh` exits 2 if it is unset or `0` for `arm`/`record_*`, and for every layer in the lab container; `bag_presets.sh` does the same in the lab container. `--allow-default-domain` overrides. `mock` in the dev container keeps working without it. `lab_up.sh record_*` now also forwards `--dry-run` (before, a dry run of a record layer started a real recording).
  - Lab container detection: `compose.yaml` and CI mount the repo at `/group/ws/src/numbat`, so `/group` exists in the dev container too. The scripts treat it as the lab container only when `/etc/numbat/colcon-defaults.yaml` (installed only by our dev image) is absent (`tools/lab_common.sh`).
  - `lab_up.sh` passes `--symlink-install` to `colcon build` explicitly (lab rule; the robot has no `COLCON_DEFAULTS_FILE`).
  - Runbook §3 renamed to "Power-Mode Check": changing the mode (`nvpmodel -m`, `jetson_clocks`) needs `sudo`, so we only read and record it, and ask the lecturer if a fixed mode is needed.

### Evidence
- Files: `docs/lab-runbook.md`, `docs/session-plan-template.md`, `docs/README.md`, `tools/lab_up.sh`, `tools/bag_presets.sh`, `tools/record_nav.sh`, `tools/record_perception.sh`, `tools/record_vla.sh`, `tools/tests/test_lab_up_and_bags.py`, `tools/README.md`.
- Measurement setup: macOS `arm64` host, Docker 28.5.1, `numbat-dev:jazzy` (Ubuntu 24.04.5 LTS `aarch64`, ROS 2 Jazzy, Python 3.12.3).

### Report-ready summary
Added the lab-session runbook (`docs/lab-runbook.md`), per-session slot template (`docs/session-plan-template.md`), no-`sudo` one-command bring-up script (`tools/lab_up.sh`), and compressed MCAP rosbag presets (`tools/record_nav.sh`, `tools/record_perception.sh`, `tools/record_vla.sh`). End-to-end verification in `numbat-dev:jazzy` confirmed `lab_up.sh --no-pull mock` launches `numbat_mock` and all three presets record and replay cleanly with `ros2 bag play`, alongside 214/214 passing Python tests.

### Follow-ups
- Teammate runs the runbook checklist and `lab_up.sh mock` once against the dev container in PR review.
- Wire `drivers`, `localization`, `nav`, `perception`, and `control` targets in `tools/lab_up.sh` as `#19`, `#25`, `#41`, `#49`, and `#67` land.
- #111 — the `perception` preset records raw colour + depth at 30 Hz (≈ 38 MB/s before compression), but #39/#43 only need frames ≥ 1 s apart: add a rate-limited capture option (not implemented here).
