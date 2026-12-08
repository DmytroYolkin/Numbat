# Numbat Lab-Session Runbook

Standard operating procedure for lab sessions on the AgileX LIMO Cobot (`LimoPro - cobot 1`). Context: `SAF-02`, `G-10`, `G-15`.

## 1. Pre-Session Checklist

Complete these before powering on the robot or entering the arena:

- **Battery & charging plan:**
  - Nominal battery: **12 V, 10 Ah** (≈ **2.5 h** runtime per full charge).
  - Verify the robot is **charged to 100 %** before the session starts and bring the charger to the lab.
  - Monitor `/battery_state` on the control page or via `ros2 topic echo --once /battery_state`.
  - Stop trials and plug in the charger before battery drops below **20 %** (or during lunch/analysis breaks to top up for long sessions).
- **Specimens & arena:**
  - Bring measured specimens (`config/objects.yaml`, `config/specimens.yaml`), spare tape/markers, and a kitchen scale + ruler if adding specimens.
  - Verify arena walls (≈ 30 cm high, ≥ 80 cm corridors), 4 sorting boxes (≈ 10 cm high) with AprilTags, home station tag, and 10 taped floor marks.
- **Laptop & hardware:**
  - Laptop charged + power brick, connected to the **same Wi-Fi** as the robot (see [dev-setup.md](dev-setup.md#connecting-to-the-robot)).
  - Wrist camera (`ET-S231`) mounted and focus-locked (`#14` / `#22`).
  - Cloudflare quick tunnel (`cloudflared`) ready on the laptop (or self-signed HTTPS cert backup if lab Wi-Fi blocks tunnels).
- **Session plan:**
  - Fill out a copy of [`docs/session-plan-template.md`](session-plan-template.md) with the day's issue order, assigned person per slot, and exact data to bring back.

## 2. Safety & Emergency Stop (`SAF-02`, `G-10`)

- **Dedicated E-stop person:** For every powered run (driving or arm motion), one team member **must stand next to the robot's physical power switch**. The power switch is the hardware emergency stop and works independently of software.
- **Lab safety layer (`G-10`):** Enforced by the lab container (`0.4 m/s` max linear, `1.5 rad/s` max angular, `0.5 s` `cmd_vel` timeout). Numbat's own cap is **0.3 m/s** (`SAF-01`).
- **Arm/base interlock (`SAF-04`):** Base stays stopped (`/interlock/base_stopped == true`) while the arm moves; arm stays in its carry pose while driving.
- **Control heartbeat (`SAF-03`):** Every open control page pings the laptop server at 2 Hz and the server relays it as `/control_heartbeat`. If no page is reaching the robot for **3.0 s** (tab closed, phone locked or offline, tunnel or laptop down), the robot pauses and waits for Continue. Keep one control page open for the whole run; the page shows **Safety link: on/off**. The mock stack's `mock_control_link` also publishes it: do not run it together with the real control page.
- **Lab container rules:** **No `sudo`** on the robot. Work only inside **`/group/ws/src`**, built with `colcon build --symlink-install`.

## 3. Power-Mode Check & Environment Snapshot

Changing the Jetson power mode (`nvpmodel -m`, `jetson_clocks`) needs `sudo`, which we do not have on the robot. We therefore only **read and record** the current mode before any benchmark or timing trial, together with the environment snapshot. If a trial needs a fixed power mode, ask the lecturer to set it.

```bash
# 1. Read (not change) the current Jetson power mode and clocks
nvpmodel -q
jetson_clocks --show || true

# 2. Capture full EC-06 environment table (no sudo)
python3 /group/ws/src/numbat/tools/ec06_env_check.py --group-dir /group
```

- Only compare trials that ran in the **same** recorded `nvpmodel` mode. If the mode changed between sessions, say so in the report. Record hardware, power mode, precision, and JetPack/ROS versions with every number in `reports/<N>-*.md`.

## 4. `ROS_DOMAIN_ID` & Network Setup (`G-15`)

Never leave `ROS_DOMAIN_ID=0` in a shared lab. Use the robot's assigned ID on **both** the robot and the laptop (`.env`):

```bash
export ROS_DOMAIN_ID=<robot_id>          # G-15: robot's assigned ID
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET

# Quick discovery check from laptop or container
ros2 topic list
```

If topics do not appear, run `ros2 multicast receive` / `ros2 multicast send` (see [dev-setup.md](dev-setup.md#checks-when-nothing-shows-up)).

`tools/lab_up.sh` and the bag presets stop with an error when `ROS_DOMAIN_ID` is unset or `0`: in the lab container for every layer, and everywhere for the `arm` and `record_*` layers. `mock` in the dev container or on a laptop does not need it. Pass `--allow-default-domain` only if you really mean to use domain 0.

## 5. One-Command Bring-Up (`tools/lab_up.sh`)

`tools/lab_up.sh` pulls (when the working tree is clean), builds the needed package(s) with `colcon build --symlink-install` (passed explicitly: the robot has no `COLCON_DEFAULTS_FILE`), sources ROS 2 Jazzy + the workspace overlay, and launches the requested layer **without `sudo`**:

```bash
# Laptop / dev container: start the mock robot stack
./tools/lab_up.sh mock
./tools/lab_up.sh --no-pull --scenario failed_pick mock

# Arm driver (mock or configured serial); needs ROS_DOMAIN_ID set (G-15)
./tools/lab_up.sh arm

# Preview commands without executing
./tools/lab_up.sh --dry-run --no-pull mock
```

| Layer | Purpose | Status / Notes |
|---|---|---|
| `mock` | Starts `numbat_mock` (`mock_robot.launch.py`) | Ready (dev container & laptop) |
| `arm` | Starts `numbat_arm_driver` (`arm_driver` node) | Ready (mock-first; hardware gated by `#20`/`#21`) |
| `record_nav`, `record_perception`, `record_vla`, `record_frames` | Delegates to the rosbag preset scripts below | Ready |
| `drivers`, `localization`, `navigation`, `perception`, `manipulation`, `control` | One DEL-01 layer of [`numbat_bringup`](../ros2_ws/src/numbat_bringup/README.md) (`<layer>.launch.py`); `--mock` runs it on `numbat_mock` | Mock ready (`#68`); robot mode fails closed until the robot bring-up is verified (odom owner `#32`, robot run) |
| `bringup` | All six layers (`numbat_bringup bringup.launch.py`); `--mock` as above | Mock ready (`#68`); robot mode fails closed |
| `nav` | Nav2 alone (`numbat_nav nav2.launch.py`) | Ready (`#25`) |

## 6. Rosbag Recording Presets

All presets record **MCAP** with **`zstd_fast`** compression (see [topics.md](topics.md)) into `<bag root>/numbat_<preset>_<timestamp>`, always **outside** the git repo. The bag root is:

- `$NUMBAT_BAG_DIR` if set;
- otherwise **`/group/bags`** in the lab container. `/tmp` inside the lab container is lost when the container is recreated and is not visible from the host;
- otherwise `/tmp/numbat_bags` (dev container, CI, laptop).

| Preset script | Purpose | Key topics recorded |
|---|---|---|
| [`tools/record_nav.sh`](../tools/record_nav.sh) | EKF, AMCL, Nav2, AprilTag docking, battery | `/tf`, `/tf_static`, `/odom`, `/odometry/filtered`, `/imu`, `/scan`, `/amcl_pose`, `/map`, `/cmd_vel*`, `/battery_state`, `/task_status`, `/control_heartbeat`, `/tag_detections` |
| [`tools/record_perception.sh`](../tools/record_perception.sh) | YOLO-seg dataset capture & target memory | `/camera/color/image_raw`, `/camera/color/camera_info`, `/camera/depth/image_raw`, `/detections`, `/targets`, `/tf`, `/tf_static`, `/odom`, `/task_status` |
| [`tools/record_frames.sh`](../tools/record_frames.sh) | Dataset frames for labelling (#39 / #43): perception preset with `--max-rate 1` | `/capture/color/image_raw`, `/capture/color/camera_info`, `/capture/depth/image_raw` (matching triples, ≤ 1 Hz, from `numbat_capture`), plus the non-camera perception topics |
| [`tools/record_vla.sh`](../tools/record_vla.sh) | Arm demonstrations, VLA chunks, interlock | `/wrist_camera/image_raw`, `/camera/color/image_raw`, `/camera/color/camera_info`, `/joint_states`, `/action_chunks`, `/interlock/base_stopped`, `/tf`, `/tf_static`, `/task_status` |

```bash
# Record until Ctrl-C (SIGINT flushes MCAP cleanly)
./tools/record_nav.sh

# Timed recording (e.g. 30 s) to a custom path
./tools/record_perception.sh --duration 30 --output /group/bags/session1_perc

# Dataset frames: colour + depth + camera_info at most once per second (#111).
# About 30x less data than record_perception.sh; the full-rate camera topics are not recorded.
./tools/record_frames.sh --duration 600 --output /group/bags/session1_frames
./tools/record_perception.sh --max-rate 2 --duration 600   # another rate
# Replay the frames under the camera names the perception nodes expect:
ros2 bag play /group/bags/session1_frames --remap /capture/color/image_raw:=/camera/color/image_raw   /capture/depth/image_raw:=/camera/depth/image_raw /capture/color/camera_info:=/camera/color/camera_info

# List topics in a preset or preview the ros2 bag command
./tools/record_vla.sh --list-topics
./tools/record_vla.sh --dry-run

# Inspect and replay a recorded bag (lab: /group/bags, dev container: /tmp/numbat_bags)
ros2 bag info /group/bags/<bag_dir>
ros2 bag play /group/bags/<bag_dir>
```

## 7. End-of-Session Data Copy & Teardown

1. **Stop recording** cleanly (`Ctrl-C` on any running `record_*.sh` and wait for `ros2 bag record` to finish writing `metadata.yaml`).
2. **Copy data off the robot** while it is still powered on (never commit `.mcap`, `.db3`, or datasets to git):
   ```bash
   mkdir -p ~/numbat_sessions/$(date +%Y-%m-%d)
   rsync -avP <user>@<robot-ip>:/group/bags/ ~/numbat_sessions/$(date +%Y-%m-%d)/bags/
   ```
   Check that the copied bag sizes match before you go on.
3. **Park & power down:** Move the arm to its carry pose, power off the robot, and **plug in the charger**.
4. **Update reports & issues:** Record trial numbers, hardware/power mode, and external bag paths/links in `reports/<N>-*.md`. File any discovered bugs as separate `type/bug` issues.
