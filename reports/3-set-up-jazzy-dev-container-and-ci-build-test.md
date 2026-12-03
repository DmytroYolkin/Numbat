# #3 — [infra] Set up Jazzy dev container and CI build/test

| Field | Value |
|---|---|
| Issue | #3 |
| PR | see PR "Closes #3" |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | interim: waiting for the second-teammate README run |

## Report

**Goal / acceptance:** SYS-03, DEC-001, context/01 §10.1.
1. `docker compose run dev colcon build` succeeds on a clean clone.
2. CI runs on every PR and blocks merge on failure.
3. The README dev setup has ≤ 10 steps and a second teammate has followed it.

**Result:** partial.
- (1) **pass** on a clean clone.
- (2) **pass** for "runs on every PR". "Blocks merge" is configured by `tools/set_branch_protection.sh` and is applied right after this PR merges: a required check must already exist on `main`, or all other open PRs would wait for it forever.
- (3) the README has 9 steps; **the run by a second teammate is still open** (Nazar or Maksym, on their own laptop).

### What we did
- `docker/Dockerfile`:
  - Base `ros:jazzy-ros-base-noble` pinned by digest `sha256:c7f97b40…68f75c`.
  - The ROS apt source is switched to the **2026-11-16 snapshot** of packages.ros.org, so every rebuild gets the same package versions. Its signing key is committed (`docker/ros-snapshots-archive-key.asc`).
  - Packages: Nav2 (`navigation2`, `nav2_bringup`; includes Collision Monitor and `opennav_docking`), SLAM Toolbox, `robot_localization`, `apriltag_ros`, `rosbridge_suite`, colcon, rosdep, launch-testing and pytest. Python libraries come from Jazzy apt.
  - Targets: `dev` and `gui` (adds RViz, rqt, rqt_tf_tree, Nav2 RViz plugins, teleop).
- `compose.yaml`:
  - Services `dev`, `pytest` and `gui`.
  - The repo is mounted at `/group/ws/src/numbat` and colcon runs from `/group/ws`, the same paths as on the robot.
  - build/install/log are named volumes; host networking; `ROS_DOMAIN_ID`, discovery range and RMW come from `.env` (template `.env.example`).
  - `--symlink-install` is the default via `docker/colcon-defaults.yaml`.
- `.github/workflows/ci.yml`, job `ros (colcon build + test)` on every PR and push to `main`:
  1. Builds the dev image with the GitHub Actions layer cache.
  2. Checks the colcon layout, i.e. that no package is found outside `ros2_ws/src` (`tools/ci/check_colcon_layout.sh`).
  3. `colcon build`, then `colcon test` + `colcon test-result`.
  4. Pytest for the repo's Python packages using the container's Jazzy libraries (`tools/ci/pytest_packages.sh`).
- `README.md`: dev setup in 9 steps. `docs/dev-setup.md`: what is in the image, Windows/WSL2, connecting RViz/rqt to the robot (`ROS_DOMAIN_ID`, discovery range, RMW, WSL mirrored networking, firewall, multicast checks), how to update the pins.
- `tools/set_branch_protection.sh`: the `main` protection settings as code (1 review, linear history, required checks `report-check` + `ros (colcon build + test)`).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Snapshot repo + committed key in a plain `ros:jazzy-ros-base-noble` container; `apt-get update` | Signature verified; candidates: navigation2 1.3.14, slam_toolbox 2.8.5, robot_localization 3.8.4, apriltag_ros 3.4.0, rosbridge_suite 2.7.1, rviz2 14.1.24, python3-jsonschema 4.10.3 | Key `4B63…25EA` "ROS Snapshot builder", expires 2027-06-01 |
| 2 | First `docker compose build dev` | **fail** after 4 min 58 s (apt layer done) | `rosdep init`: sources list already exists (see errors) |
| 3 | Fixed build | OK in 34 s (apt layer cached); image **4.0 GB** | — |
| 4 | **Clean clone** (`git clone` into an empty folder) → `docker compose run --rm dev colcon build` / `colcon test` | exit 0; "0 packages finished" in 0.44 s / 0.53 s | Workspace is empty until #4 adds `numbat_interfaces` |
| 5 | Clean clone with the #5 and #7 branches merged locally → layout check | OK: 0 packages | colcon ignores `config/` and `bench/` (both have `pyproject.toml`) thanks to `COLCON_IGNORE` |
| 6 | Same tree → `pytest_packages.sh` in the container | config 42/42, bench 24/24, tools 19/19 passed | Library versions in the image: jsonschema 4.10.3, PyYAML 6.0.1, NumPy 1.26.4, Matplotlib 3.6.3, i.e. the robot's |
| 7 | Negative test: `docs/COLCON_IGNORE` removed and a stray package added | 1st try: check passed (**bug in the test**: the hand-written `package.xml` was not a valid package). 2nd try with `ros2 pkg create`: check **fails**, exit 1, names `src/numbat/docs/stray_pkg` | The check catches a missing `COLCON_IGNORE` |
| 8 | `docker compose build gui` | OK in 30 s; image 4.1 GB; `rviz2`, `rqt_graph`, `rqt_tf_tree`, `nav2_rviz_plugins` present | GUI window not opened here (no X server in this test) |
| 9 | `docker compose run --rm pytest` in a working copy that was used on other branches | exit 1, "no tests ran" for config and bench | Stale `__pycache__` folders made empty `tests/` dirs look like packages. Fixed: only folders with `test_*.py` are run. Re-run: exit 0 |
| 10 | CI `ci` workflow on this PR | see PR checks | — |

Measurement setup: Windows 11 laptop, Docker Desktop 27.5.1 (WSL2 backend, 32 CPUs, 16 GB), Docker Compose 2.32.4.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `rosdep init` failed during the image build | The `ros:jazzy-ros-base` image already ran `rosdep init` | Run init only if `20-default.list` is missing, then `rosdep update` |
| Pinning apt versions with `pkg=version` would break | packages.ros.org keeps only the latest version of each package | Dated snapshot repo (`snapshots.ros.org/jazzy/2026-11-16`) + base image digest |
| The first WIP commit picked up `bench/results/` from the #7 work | `git add -A` on a branch where that folder is not git-ignored yet | Removed from the commit before pushing; files are now staged by explicit path |
| Negative test passed (trial 7) | Invalid hand-written `package.xml` | Repeated with a package from `ros2 pkg create` |
| `pytest` service exit 1 (trial 9) | Stale `__pycache__` folders | Folders count only when they contain `test_*.py` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Pin = base image digest + snapshot date | Pin `pkg=version` in apt; unpinned `ros:jazzy` | Trial 1; apt pins break at the next ROS sync | — |
| Mount at `/group/ws/src/numbat`, build from `/group/ws` | Build in `ros2_ws/` | Same paths as on the robot; tests the `COLCON_IGNORE` layout | — |
| CI builds the image itself (GHA cache) | `ros-tooling/action-ros-ci` on the runner | CI = the developers' container; no second environment to keep in sync | — |
| Python tests run inside the container | Plain runner with pip | Tests against the robot's library versions (#5 showed a jsonschema 4.10 incompatibility) | — |
| Windows: RViz natively in WSL2 with mirrored networking | GUI container on Docker Desktop | DDS multicast does not pass the default WSL NAT; WSLg runs RViz natively. **To verify in #19** | — |
| Required CI checks set after merge (script) | Set them now | A required check missing on `main` blocks every other open PR (#88–#90) | — |
| VLA/ML libraries not in this image | One image for everything | SYS-03: ML libraries stay out of the ROS environment (#15) | — |

### Adjustments
- None to the design. The image is the laptop counterpart of the lab container (DEC-001). Its versions are compared with the lab container in EC-06 (#19).

### Evidence
- Files: `docker/`, `compose.yaml`, `.env.example`, `.github/workflows/ci.yml`, `tools/ci/`, `tools/set_branch_protection.sh`, `docs/dev-setup.md`.
- CI run: see PR checks `ros (colcon build + test)`.

### Report-ready summary
Development and CI use a ROS 2 Jazzy Docker image that mirrors the lab container: Nav2, SLAM Toolbox, robot_localization, apriltag_ros and rosbridge. Versions are pinned through the base-image digest and a dated ROS snapshot repository, so every rebuild installs the same packages. The repository is mounted at the same path as on the robot (`/group/ws/src`). CI builds and tests the ROS workspace and all Python packages inside this image on every pull request, so the tests use the robot's library versions. Setup takes nine documented steps on Linux or Windows (WSL2).

### Follow-ups
- **Second teammate** follows the README on their own laptop and adds the result here (acceptance 3).
- After merge: run `tools/set_branch_protection.sh` so CI failures block merging (acceptance 2).
- #19 (EC-06): compare package versions, RMW and `ROS_DOMAIN_ID` of the lab container with this image; test the "Connecting to the robot" steps.
- Once #5 and #7 are merged, `ci.yml` runs their tests too; the separate `bench.yml` can be removed then (`python.yml` stays for the "latest" library set).
