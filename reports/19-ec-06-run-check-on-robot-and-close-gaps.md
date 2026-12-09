# #19 — EC-06 Run check on robot and close gaps

| Field | Value |
|---|---|
| Issue | #19 |
| PR | TBD |
| Author(s) | Nazar |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** EC-06, DEC-001, SYS-03, R-06, G-10, G-15 — complete EC-06 package/version table, workarounds/follow-ups for every missing item, VLA environment location decision, verified CUDA/TensorRT/PyTorch availability, and full device/driver/topic/disk table.
**Result:** pass — EC-06 audited in `ros2-jazzy-limo-arm:20261126` and `limo-lab:jazzy-cam`; host CUDA `11.4` / TensorRT `8.5.2.2` / PyTorch `2.1.0a0+41361538.nv23.06` (`cuda=True`) verified with Docker `nvidia` default runtime; all serial/video devices readable without `sudo`; `/home/agilex` NVMe write speed `600 MB/s` (`18 GiB` free; `/group` absent); live `/odom`, `/imu`, `/limo_status`, and Orbbec RGB-D topics and rates measured.

### What we did
- Ran `tools/ec06_env_check.py` inside `ros2-jazzy-limo-arm:20261126` (`--json --skip-venv --group-dir /group`, non-root UID/GID `1000:1000`, `--network none`).
- Audited `limo-lab:jazzy-cam` and `limo-lab:jazzy` for missing ROS packages (`usb_cam`, `nav2_*`, `robot_localization`, `teleop_twist_keyboard`).
- Verified Jetson host ML runtime (`nvcc`, `libnvinfer8`, `torch.cuda.is_available()`, `docker info` runtimes) and `nvpmodel -q`.
- Tested non-root `O_RDONLY` device access on `/dev/video0`, `/dev/video1`, `/dev/ttyACM0`, `/dev/ttyUSB0`, `/dev/ttyTHS0`, and checked `/dev/input/js*`.
- Measured NVMe sequential write speed (`256 MiB`, `conv=fdatasync`) under `/home/agilex/recordings/pilot-yolo-moving/`.
- Measured live topic rates and encodings for `limo_base` (`/odom`, `/imu`, `/limo_status`) and `orbbec_camera` (`dabai.launch.py`, `depth_registration:=true`), and inspected `limo_jazzy_bringup/launch/camera.launch.py` and `/etc/limo-jazzy/limo-jazzy.env`.

### EC-06 Component & Package Table

| Component / Package | `ros2-jazzy-limo-arm:20261126` | `limo-lab:jazzy-cam` | Jetson Host (L4T R35.4.1) | Workaround / Follow-up |
|---|---|---|---|---|
| ROS 2 / Python / DDS | Jazzy, Python `3.12.3`, CycloneDDS (`ROS_DOMAIN_ID=42`, ns `limo_cobot_3363`) | Jazzy | — | Lab standard (`#136`) |
| `limo_base` / `limo_jazzy_bringup` | **Present** | Absent | — | Run base/arm/Orbbec in `ros2-jazzy-limo-arm:20261126` |
| `orbbec_camera` | **Present** (DaBai DC1, `RD1001`) | Absent | — | Default wrapper sets `depth_registration:=false`; override to `true` (`#135`, `#136`) |
| `slam_toolbox` | **Present** (`2.8.5`) | **Present** | — | Ready for `#23` |
| `pymycobot` | **Present** (`4.0.6`), arm fw `7.2` | Absent | — | Ready for `#20`/`#21`/`#134` |
| `usb_cam` | Absent | **Present** | — | Use `limo-lab:jazzy-cam` or OpenCV V4L2/build in workspace for wrist cam (`#14`, `#22`, `#136`) |
| `v4l2_camera` | Absent | Absent | — | Use `usb_cam` (`limo-lab:jazzy-cam`) or OpenCV V4L2 (`#14`, `#22`) |
| `nav2_*` (AMCL, BT, DWB, RPP, MPPI) | Absent | **Present** | — | Run Nav2 stack in `limo-lab:jazzy-cam` or build in workspace (`#23`, `#24`) |
| `robot_localization` | Absent | **Present** | — | Run EKF in `limo-lab:jazzy-cam` (`#23`) |
| `teleop_twist_keyboard` | Absent | **Present** | — | Use web teleop (`#135`) or `limo-lab:jazzy-cam` |
| `joy` / `teleop_twist_joy` | Absent | Absent | — | Run gamepad on laptop over DDS/HTTP (decision below) |
| `apriltag_ros` | Absent | Absent | — | Build from source in workspace or use Python `pupil-apriltags` (`#24`) |
| `rosbridge_server` | Absent | Absent | — | Build from source or use existing Foxglove bridge (`8765`) / laptop bridge (`#49`) |
| `explore_lite` | Absent | Absent | — | Build from source in workspace (`#31`) |
| CUDA / TensorRT / PyTorch | Absent (Ubuntu 24.04 container) | Absent | **Present**: CUDA `11.4` (`V11.4.315`), TensorRT `8.5.2.2`, PyTorch `2.1.0a0+41361538.nv23.06` (`cuda=True`), Docker `Default Runtime: nvidia` | Run ML/VLA in host venv or NVIDIA L4T container (decision below) |
| Power mode & EMC | `nvpmodel` absent in container | — | `NV Power Mode: 15W` (mode `0`); `/sys/kernel/nvpmodel_emc_cap/emc_iso_cap` permission denied | Record `15W` mode `0` from host (`#8`) |

### Device, Driver, Topic & Storage Table

| Item | Path / Topic | Details / Measured Rate | Non-root (`agilex`) Access |
|---|---|---|---|
| Base camera (DaBai DC1) | USB `2bc5:0557`, `2bc5:0657`; `/camera/color/image_raw` (`rgb8`, `640×480`), `/camera/depth/image_raw` (`16UC1`, `640×480` aligned / `640×400` Y11 raw), `/camera/color/camera_info` | `14.68 Hz` color, `14.80 Hz` depth, `14.80 Hz` info (at `15 fps`); lab wrapper sets `depth_registration:=false` under `/limo_cobot_3363/limo_camera/*`; `ALIGN_D2C_HW_MODE` verified with `depth_registration:=true` | OK (USB passthrough, `video`/`plugdev`) |
| Wrist camera (icSpring) | `/dev/video0`, `/dev/video1` (`usb-icSpring_icspring_camera_20240307110322-video-index0/1`, USB `2993:0858`) | Present on USB; FPS & calibration under `#14`/`#22` | **OPEN_OK** without `sudo` (`video` group) |
| Arm serial (myCobot 280 M5) | `/dev/ttyACM0` (CH `1a86:55d4`) | `pymycobot 4.0.6`, firmware `7.2`, `19.97 Hz` polling (`#20`) | **OPEN_OK** without `sudo` (`dialout` group) |
| Base motor UART (`limo_base`) | `/dev/ttyTHS0`; `/odom`, `/imu`, `/limo_status`, `/cmd_vel` | `/odom` `49.97 Hz`, `/imu` `100.14 Hz`, `/limo_status` `2.00 Hz` (`12.3 V`) | **OPEN_OK** without `sudo` (`dialout` group) |
| LiDAR (YDLidar) | `/dev/ttyUSB0` (CP210x `10c4:ea60`) → `/dev/ydlidar`; `/limo_cobot_3363/scan` | **`6.19 Hz`** (`31` scans / `5.0 s`, `664` beams, `430` valid, `0.105–5.125 m`, `frame_id = limo_cobot_3363/laser_frame`; requires `--device /dev/ttyUSB0:/dev/ydlidar` because `ydlidar.yaml` binds `/dev/ydlidar`) | **OPEN_OK** without `sudo` (`dialout` group) |
| Gamepad | `/dev/input/js*` | Absent (no gamepad attached on robot) | N/A |
| Group storage | `/group`, `/group/bags` | **Absent** on host and in audited images | N/A |
| Fallback NVMe storage | `/home/agilex` (`/dev/nvme0n1p1`) | **`18 GiB` free** (`98G` total, `76G` used, `82%`), **`600 MB/s`** write speed (`256 MiB`, `conv=fdatasync`, `0.447 s`) — >32× the `18.4 MB/s` VLA staging budget | **Writable** by `agilex` |

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `tools/ec06_env_check.py --json --skip-venv --group-dir /group` in `ros2-jazzy-limo-arm:20261126` | Exit `0`; Jazzy, Python `3.12.3`, `slam_toolbox 2.8.5`, `pymycobot 4.0.6`; `/group` absent | Isolated container lacked `usb_cam`, `joy`, `nav2_*`, CUDA/Torch. |
| 2 | Host ML + non-root `/dev` + `dd` write-speed + `limo-lab:jazzy-cam` audit | CUDA `11.4`, TRT `8.5.2.2`, PyTorch `2.1.0` (`cuda=True`), Docker `nvidia` default runtime; `OPEN_OK` on all 5 `/dev/*` nodes; `600 MB/s` write speed; `limo-lab:jazzy-cam` has `usb_cam` + `nav2_*` + `robot_localization` | Closed ML, device-access, disk-speed, and missing-ROS-package inventory gaps. |
| 3 | 5 s stationary `limo_base` + `lidar.launch.py` rate probe (`ROS_DOMAIN_ID=91`) | `/odom` `49.97 Hz`, `/imu` `100.14 Hz`, `/limo_status` `2.00 Hz` (`12.3 V`), `/scan` `0.00 Hz` | Base telemetry solid; `/scan` failed because `ydlidar.yaml` expects `/dev/ydlidar`. |
| 4 | `lidar.launch.py` with `--device /dev/ttyUSB0:/dev/ydlidar` | **`6.19 Hz`** (`31` scans / `5.0 s`, `664` beams, `430` valid, `0.105–5.125 m`) | Confirmed within `6–12 Hz` spec. |
| 5 | Lab safety-layer probe on `limo_base` (`296` `/odom` msgs; local `robot-captures/2026-12-07_15-34-02-safety-layer-check/safety-summary.json`) | `cmd = 0.60 m/s` → **`0.665 m/s`** (**NO `0.4 m/s` clamp**); `cmd = 2.0 rad/s` → **`2.045 rad/s`** (**NO `1.5 rad/s` clamp**); watchdog stop after silence **`0.761 s`** linear / **`0.621 s`** angular | Watchdog timeout works (~`0.5 s` + decel), but `limo_base` does **not** enforce speed caps. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `nvpmodel -q` EMC cap read failed (`Error 13`) | Kernel sysfs file restricted to root | Recorded `NV Power Mode: 15W` (mode `0`) from host output without `sudo`. |
| `/group` missing on host and container | Shared group volume not provisioned on robot | Verified `/home/agilex` (`18 GiB` free, `600 MB/s`) as persistent fallback until `/group` is mounted. |
| `ros2-jazzy-limo-arm:20261126` lacks `usb_cam`, `nav2_*`, CUDA/PyTorch | Split across lab images and host JetPack 5.1 (L4T R35.4.1) | Use `limo-lab:jazzy-cam` for `usb_cam`/`nav2_*`/`robot_localization` and host/NVIDIA-runtime container for CUDA/TRT/PyTorch. |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| **VLA & ML runtime on Jetson host venv or separate NVIDIA L4T container** (decoupled from ROS 2 Jazzy container) | Installing CUDA/Torch inside Ubuntu 24.04 Jazzy container | Host L4T R35.4.1 already has CUDA `11.4`, TRT `8.5.2.2`, PyTorch `2.1.0` (`cuda=True`), and Docker `nvidia` default runtime; Ubuntu 24.04 Python 3.12 lacks L4T R35.4.1 wheels. | — |
| **Gamepad attached to laptop** (over DDS/HTTP) rather than robot | Plugging gamepad into robot + building `joy` in container | `joy` and `teleop_twist_joy` are absent in both audited lab images and `/dev/input/js*` is absent on robot. | — |

### Adjustments
- Lab camera launch (`#135`, `#136`, `docs/topics.md`): `limo_jazzy_bringup/launch/camera.launch.py` defaults to `depth_registration:=false` under `/limo_cobot_3363/limo_camera/*`; perception/capture must override `depth_registration:=true` and map topics explicitly.
- Lab safety-layer (`G-10`, `#23`, `#54`, `SAF-01`): `limo_base` enforces the `cmd_vel` watchdog timeout (`0.761 s` linear / `0.621 s` angular to full stop after silence), **but does NOT enforce `0.4 m/s` or `1.5 rad/s` speed caps** (`0.665 m/s` and `2.045 rad/s` measured). Numbat must enforce `SAF-01` (`≤ 0.3 m/s`) in its own Nav2, velocity-smoother, and teleop layers.

### Evidence
- Raw EC-06 checker output: local ignored folder `robot-captures/2026-12-07-ec06/`.
- Related verified camera/odom rates: `#135` (`reports/135-pilot-floor-frame-capture.md`, PR `#153`) and `#20` arm serial/firmware (`7.2`).
- Measurement setup: AgileX LIMO Cobot (`10.32.4.57`), Jetson Orin Nano, L4T R35.4.1, `nvpmodel` `15W` (mode `0`), Docker images `ros2-jazzy-limo-arm:20261126` and `limo-lab:jazzy-cam`, host CUDA `11.4` / TensorRT `8.5.2.2` / PyTorch `2.1.0a0+41361538.nv23.06`.

### Report-ready summary
EC-06 (`#19`) audited the robot's installed ROS 2 Jazzy images (`ros2-jazzy-limo-arm:20261126` and `limo-lab:jazzy-cam`) and Jetson Orin Nano host (L4T R35.4.1, `15W` mode `0`). Hardware drivers (`limo_base`, `orbbec_camera`, `pymycobot 4.0.6`) live in `ros2-jazzy-limo-arm:20261126`, while `usb_cam`, `nav2_*`, `robot_localization`, and `teleop_twist_keyboard` are present in `limo-lab:jazzy-cam`; `joy`, `apriltag_ros`, `rosbridge_server`, and `explore_lite` are absent from both and have documented workarounds. The Jetson host provides working CUDA `11.4`, TensorRT `8.5.2.2`, and PyTorch `2.1.0` (`cuda=True`) with Docker's `nvidia` default runtime, so ML/VLA inference will run in a separate GPU-enabled host venv or L4T container while gamepad input stays on the laptop. All required `/dev/video*` and `/dev/tty*` devices are readable without `sudo`, `/home/agilex` delivers `600 MB/s` writes with `18 GiB` free while `/group` remains unmounted, and live base/camera topic rates (`/odom` `49.97 Hz`, `/imu` `100.14 Hz`, `/limo_status` `2.00 Hz`, Orbbec `~14.7–14.8 Hz`) are verified.

### Follow-ups
- `#136` Reconcile lab namespace `/limo_cobot_3363/*` and `docs/topics.md` (and verify `/scan` startup).
- `#23` / `#24` Verify `apriltag_ros` / `explore_lite` source builds.
- `#14` / `#22` Wrist camera FPS (`YUY2`/`MJPG` with base camera active) and fisheye calibration.

## Update 2026-12-09

Imported Nazar’s December 7 measurements from commit `d735d8b`. Trials 3–5 preserve the failed LiDAR launch, the successful device mapping, and the measured driver watchdog and lack of speed clamping. The device table and adjustments reflect the same session and setup above. The raw capture is stored outside Git and was unavailable for this report integration.
