# #9 — [infra] Write EC-06 environment check script

| Field | Value |
|---|---|
| Issue | #9 |
| PR | TBD |
| Author(s) | Maksym |
| Date | 2026-12-04 |
| Status | final |

## Report

**Goal / acceptance:** EC-06, R-06, DEC-001 — Check the lab Jazzy container in one run without `sudo`; never crash on missing items; report missing items as `absent`; cover every item of EC-06; output a Markdown table ready for the #19 report.
**Result:** pass — `tools/ec06_env_check.py` runs in `numbat-dev:jazzy` with exit code `0`, reports 15 present / 9 absent items cleanly without `sudo`, and all 33 unit tests in `tools/tests` (plus `config` 42/42 and `bench` 28/28) pass inside the dev container.

### What we did
- Implemented `tools/ec06_env_check.py` (stdlib-only Python 3.10+ at top level; optional imports inside `try/except`).
  - **ROS 2 checks:** `ROS_DISTRO` / `/opt/ros/*`, `ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION`, `pymycobot`, `mycobot_280`, `robot_localization`, `apriltag_ros`, `m-explore-ros2` (probing `explore_lite`, `m_explore_ros2`, `m-explore-ros2`), `rosbridge_suite` (probing `rosbridge_suite`, `rosbridge_server`), Nav2 Collision Monitor (`nav2_collision_monitor`), Nav2 docking server (`opennav_docking`, `nav2_docking`), `nav2_bringup`, and `slam_toolbox` via `ament_index_python`, `ros2 pkg prefix`, and `dpkg-query`.
  - **System & Jetson checks:** Host OS (`/etc/os-release` + arch/kernel), JetPack/L4T (`/etc/nv_tegra_release` + `dpkg-query`), CUDA (`nvcc --version`, `/usr/local/cuda/version.json`, `torch.version.cuda`), TensorRT (`tensorrt`, `dpkg-query`, `trtexec`), PyTorch, Python, `nvpmodel -q` (no `sudo`), RAM (`/proc/meminfo`), and free disk in `--group-dir` (default `/group` or cwd).
  - **Runtime tests:** Small PyTorch CUDA 16×16 matmul smoke op (`sum == 4096.0`) and temporary `venv` creation inside the group folder (with `--without-pip` fallback if `ensurepip` is absent, always cleaned up via `tempfile.TemporaryDirectory`).
  - **CLI:** Markdown table output by default, `--json`, `--output`, `--group-dir`, `--skip-venv`.
- Added unit tests in `tools/tests/test_ec06_env_check.py` (no-`sudo` guard, all-absent graceful run, `explore_lite` mapping, mocked Jetson/CUDA/nvpmodel run + temp venv cleanup, JSON/output CLI).
- Updated `tools/README.md` with a one-line entry for `ec06_env_check.py`.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `python3 tools/ec06_env_check.py --group-dir /group` in `numbat-dev:jazzy` (initial) | Exit 0, 14 present / 10 absent (24 total) | `Group-folder venv` failed with `exit 1` because `python3 -m venv` wrote the `ensurepip` error to `stdout`, not `stderr` |
| 2 | `docker compose run --rm pytest` (initial) | `config` 42/42 (1.33 s), `bench` 28/28 (6.13 s), `tools` 32/33 (1 failed, 0.22 s) | `test_present_jetson_and_cuda_mocks` failed due to same `ensurepip` stdout handling |
| 3 | `python3 tools/ec06_env_check.py --group-dir /group` in `numbat-dev:jazzy` (after fix) | Exit 0, 15 present / 9 absent (24 total) | `Group-folder venv` passed (`Python 3.12.3`, `--without-pip` fallback); ROS 2 Jazzy packages reported with versions |
| 4 | `docker compose run --rm pytest` (after fix) | `config` 42/42 (1.31 s), `bench` 28/28 (5.97 s), `tools` 33/33 (0.21 s), exit 0 | All 103 tests pass in `numbat-dev:jazzy` |
| 5 | `tools/ci/check_colcon_layout.sh src/numbat` in `numbat-dev:jazzy` | Exit 0, 2 packages under `src/numbat/ros2_ws/src` | `COLCON_IGNORE` layout intact |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `Group-folder venv` reported `absent` in `numbat-dev:jazzy` (Trial 1) | On Ubuntu 24.04 without `python3-venv`, `python3 -m venv` prints the `ensurepip` message to `stdout` rather than `stderr` | Checked combined `stdout + stderr` for `"ensurepip"` before falling back to `venv --without-pip` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Stdlib-only Python 3.10+ script (`tools/ec06_env_check.py`) | Bash script | Cleaner JSON/Markdown escaping, cross-platform unit testing with `pytest`, and zero external dependencies | — |
| Probe `explore_lite` for `m-explore-ros2` and `opennav_docking` / `nav2_docking` for Nav2 docking server | Exact string match only | Upstream ROS 2 package names differ from repository/feature names; verified `opennav_docking 1.3.14` in `numbat-dev:jazzy` | — |
| Always exit `0` when report generation completes | Non-zero exit when items are `absent` | EC-06 is an inspection tool expected to run in #19 without crashing even when packages are missing | — |

### Adjustments
- None to the design.

### Evidence
- Files: `tools/ec06_env_check.py`, `tools/tests/test_ec06_env_check.py`, `tools/README.md`.
- Sample output from `docker compose run --rm -w /group/ws/src/numbat dev python3 tools/ec06_env_check.py --group-dir /group`:

```markdown
### EC-06 Environment Check

- **Timestamp:** 2026-12-04 09:10 UTC
- **Host:** `docker-desktop`
- **Group folder:** `/group`
- **Summary:** 15 present, 9 absent (24 total)

| Category | Item | Status | Version / Value | Notes |
|---|---|---|---|---|
| ROS 2 | ROS distro | present | jazzy | /opt/ros: jazzy |
| ROS 2 | ROS_DOMAIN_ID | present | 0 | set in env |
| ROS 2 | RMW_IMPLEMENTATION | present | rmw_fastrtps_cpp | set in env |
| ROS 2 | pymycobot | absent | absent | ModuleNotFoundError: No module named 'pymycobot' |
| ROS 2 | mycobot_280 | absent | absent | checked: mycobot_280 |
| ROS 2 | robot_localization | present | 3.8.4 | ament_index (/opt/ros/jazzy) |
| ROS 2 | apriltag_ros | present | 3.4.0 | ament_index (/opt/ros/jazzy) |
| ROS 2 | m-explore-ros2 | absent | absent | checked: explore_lite, m_explore_ros2, m-explore-ros2 |
| ROS 2 | rosbridge_suite | present | 2.7.1 | ament_index (/opt/ros/jazzy) |
| ROS 2 | Nav2 Collision Monitor | present | 1.3.14 | pkg=nav2_collision_monitor; ament_index (/opt/ros/jazzy) |
| ROS 2 | Nav2 docking server | present | 1.3.14 | pkg=opennav_docking; ament_index (/opt/ros/jazzy) |
| ROS 2 | nav2_bringup | present | 1.3.14 | ament_index (/opt/ros/jazzy) |
| ROS 2 | slam_toolbox | present | 2.8.5 | ament_index (/opt/ros/jazzy) |
| System & Jetson | Host OS | present | Ubuntu 24.04.5 LTS (aarch64) | kernel 6.10.14-linuxkit |
| System & Jetson | JetPack / L4T | absent | absent | /etc/nv_tegra_release not found |
| System & Jetson | CUDA | absent | absent | nvcc, version.json, and torch CUDA absent |
| System & Jetson | TensorRT | absent | absent | tensorrt module/dpkg/trtexec absent |
| System & Jetson | PyTorch | absent | absent | ModuleNotFoundError: No module named 'torch' |
| System & Jetson | Python | present | 3.12.3 | /usr/bin/python3 |
| System & Jetson | nvpmodel mode | absent | absent | [Errno 2] No such file or directory: 'nvpmodel' |
| System & Jetson | RAM | present | 5.54 GiB free / 7.65 GiB total | /proc/meminfo |
| System & Jetson | Free disk (group folder) | present | 374.31 GiB free / 452.13 GiB total | /group |
| Runtime Tests | GPU access (CUDA op) | absent | absent | torch absent; no GPU device node |
| Runtime Tests | Group-folder venv | present | Python 3.12.3 | created with --without-pip in /group (ensurepip missing) |
```

- Measurement setup: macOS `arm64` (27.2.1) host, Docker 28.5.1, `numbat-dev:jazzy` container (Ubuntu 24.04.5 LTS `aarch64`, ROS 2 Jazzy, Python 3.12.3).

### Report-ready summary
Added `tools/ec06_env_check.py`, a standalone, no-`sudo` Python script that checks every EC-06 item (ROS 2 distro and packages, host/Jetson/CUDA/TensorRT/PyTorch/nvpmodel versions, RAM, group-folder disk space, PyTorch CUDA smoke op, and group-folder `venv` creation) and outputs a report-ready Markdown table. Missing components are reported as `absent` without crashing. Verified in `numbat-dev:jazzy` (exit code 0, 15 present / 9 absent) and with 33 unit tests in `tools/tests/test_ec06_env_check.py` (103/103 total repo Python tests passing).

### Follow-ups
- #19 — [infra] EC-06 Run check on robot and close gaps
