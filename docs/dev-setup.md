# Dev setup: Jazzy container, RViz, connecting to the robot

The short version is in the [README](../README.md#development-setup). This page has the details.

## What the container is

| | |
|---|---|
| Image | `docker/Dockerfile`: `ros:jazzy-ros-base-noble` (pinned by digest) + ROS packages from the **2026-11-16 snapshot** of packages.ros.org |
| ROS packages | Nav2 (`navigation2`, `nav2_bringup`, incl. Collision Monitor and docking), SLAM Toolbox, `robot_localization`, `apriltag_ros`, `rosbridge_suite`, launch testing |
| Python | Jazzy apt versions: PyYAML 6.0.1, jsonschema 4.10.3, NumPy 1.26.4, Matplotlib 3.6.3, pytest |
| Targets | `dev` (headless: build, test, CI) · `gui` (+ RViz, rqt, rqt_tf_tree, Nav2 RViz plugins, teleop) |
| Layout | Repo mounted at `/group/ws/src/numbat`, colcon run from `/group/ws`: **the same paths as on the robot**. `build/`, `install/`, `log/` are named Docker volumes. |
| colcon | `--symlink-install` by default (lab rule), via `COLCON_DEFAULTS_FILE` |
| Not inside | ML libraries (PyTorch, LeRobot, TensorRT). The VLA has its own pinned environment (#15, SYS-03) |

The lab robot runs the **lab Jazzy container** (DEC-001). Its exact package versions, RMW and `ROS_DOMAIN_ID` are recorded in EC-06 (#19). If they differ from this image, align the snapshot date (below) and note it in the #19 report.

## Windows (WSL2)

- Docker Desktop → Settings → General → *Use the WSL 2 based engine*; Resources → WSL integration → enable your Ubuntu 24.04 distro.
- Clone and work **inside WSL** (`~/Numbat`), not under `C:\`. Bind mounts from the Windows file system are slow for builds.
- Line endings are handled by `.gitattributes` (LF in the working tree). Do not set `core.autocrlf=true` inside WSL.
- In Git Bash, `-w /group/...` style paths get rewritten; use PowerShell, WSL, or the compose services (`docker compose run --rm pytest`).

## Connecting to the robot

> Status: written from the ROS 2 / WSL documentation, **not yet tried against the robot**. Verified and corrected in the first lab session (EC-06, #19).

Requirements on every machine (laptop, container, robot):
1. **Same Wi-Fi** as the robot (context/01 §4.2).
2. **Same `ROS_DOMAIN_ID`** as the robot: the lab gives each robot its own ID (G-15). Put it in `.env`.
3. **Same RMW** (`RMW_IMPLEMENTATION`, Jazzy default `rmw_fastrtps_cpp`; confirm in EC-06).
4. Discovery beyond localhost: `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET` (set in `.env.example`).

### Linux laptop

```bash
xhost +local:docker                 # allow the container to open windows
docker compose build gui
docker compose run --rm gui         # starts rviz2; or: docker compose run --rm gui rqt
```
The `gui` service uses host networking, so DDS discovery works as on the host.

### Windows 11 laptop (WSL2)

DDS discovery uses multicast, which does not pass the default WSL NAT. Use **mirrored networking**:

1. `%UserProfile%\.wslconfig`:
   ```ini
   [wsl2]
   networkingMode=mirrored
   ```
2. Allow inbound traffic to WSL (PowerShell as administrator):
   ```powershell
   Set-NetFirewallHyperVVMSetting -Name '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -DefaultInboundAction Allow
   ```
3. `wsl --shutdown`, reopen Ubuntu 24.04.
4. RViz/rqt **natively in WSL** (most reliable with WSLg):
   ```bash
   sudo apt install ros-jazzy-desktop ros-jazzy-nav2-rviz-plugins ros-jazzy-rqt-tf-tree
   export ROS_DOMAIN_ID=<robot id> ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
   source /opt/ros/jazzy/setup.bash && rviz2
   ```
   The container is still used for building and testing.

### Checks when nothing shows up

```bash
ros2 multicast receive              # on one machine
ros2 multicast send                 # on the other: the first must print the message
ros2 topic list                     # should list the robot's /scan, /odom, /tf ...
printenv | grep -E 'ROS_DOMAIN_ID|RMW|DISCOVERY'
```
Typical causes: wrong `ROS_DOMAIN_ID`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, a different RMW, laptop firewall, Wi-Fi with client isolation (multicast blocked).

## Updating the pins

Both pins change together, in one PR with a report:
1. Pick a snapshot date from <http://snapshots.ros.org/jazzy/> and set `ARG ROS_SNAPSHOT` in `docker/Dockerfile`.
2. Base image digest: `docker pull ros:jazzy-ros-base-noble && docker inspect --format '{{index .RepoDigests 0}}' ros:jazzy-ros-base-noble` → `ARG ROS_BASE_IMAGE`.
3. The snapshot signing key `docker/ros-snapshots-archive-key.asc` (fingerprint `4B63 CF8F DE49 746E 98FA 01DD AD19 BAB3 CBF1 25EA`) **expires 2027-06-01**. After that, download it again from `keyserver.ubuntu.com` and check the fingerprint.
4. `docker compose build --no-cache dev`, then run CI.
