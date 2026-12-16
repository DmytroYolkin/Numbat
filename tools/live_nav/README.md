# Live Navigation, SLAM & YOLO/AprilTag Dashboard (`tools/live_nav`)

Self-contained live arena mapping, YOLO-seg object memory, AprilTag station docking (`ID 0 = home`, `ID 1..4 = box_1..4`), and deadman-safe web teleop (`http://<robot-ip>:8888`) developed during the **2026-12-15** robot session (Part of `#203`).

## Files

| File | Purpose |
|---|---|
| `imu_odom_relay.py` | Fuses `76 Hz` `/imu.orientation` yaw (`0.00°` drift) with `/odom` `linear.x` into `50 Hz` `/odom_imu` + TF `odom_imu -> base_footprint_imu -> base_link_imu -> {laser, camera_link}` (replaces `robot_frames.launch.py`, eliminating `44°+` skid-steer wheel-odom yaw drift). |
| `scan_relay_fixed.py` | Rotates `/limo/scan` `180°` into `laser` (`th_raw = wrap(th_out + pi)`, preserving CCW since `ydlidar.yaml` already sets `reversion: true, inverted: true`), resamples to fixed `N = 720` beams, masks rear arm self-hits, and clamps stale USB scan timestamps. |
| `slam_clean.yaml` | Tuned `slam_toolbox` online async parameters for the 3 × 3 m arena (`odom_frame: odom_imu`, `base_frame: base_footprint_imu`, `do_loop_closing: false` to prevent symmetric 90°-corner false loop closures, `angle_variance_penalty: 1.5`, `min_pass_through: 4`). |
| `frozen_loc.launch.py` | Launches `map_server`, `amcl` (`odom_imu` / `base_footprint_imu`, `alpha1/2: 0.05`), and `lifecycle_manager_localization` onto `/tmp/frozen_arena_map.yaml`. |
| `jetson_yolo_trt_server.py` | Host-side TensorRT 8.5 FP16 YOLO26n-seg HTTP server (`127.0.0.1:8895`, `480×640`, `~22 ms` round-trip, class-agnostic NMS). |
| `numbat_live_dashboard.py` | Unified web UI (`:8888`): deadman teleop, live YOLO26n-seg + AprilTag (`50 mm`) + depth/pinhole-floor overlay, one-click `Scan Map (360°)` + `Lock Map`, 2D A* floor-item obstacle-avoiding planner (`0.20 m` keep-out + `Avoid floor items` toggle), cross-class `<13 cm` deduplication, 3D floor/size false-positive filtering, direct live-camera docking, `5–10 cm` (`7 cm` default) odom-tracked item stopping, `~10 cm` box stopping, and back-in Home parking. |
| `make_apriltags_boxes_4x4.py` | Generates the 2-page 1:1 A4 PDF with `50 × 50 mm` `tag36h11` tags (`4×` per box `1..4` + `1×` Home `0`) and verifies all 17 tags with OpenCV. |

## Hardware Root Causes Found & Verified Live (2026-12-15 & 2026-12-16)

1. **YDLidar `/limo/scan` is already CCW (`reversion: true, inverted: true` in `ydlidar.yaml`), rotated `180°`:**
   - Live stationary camera-vs-LiDAR cardboard wall fit (`2026-12-16` on `10.32.4.57`): depth camera `+6.99°` (`1.526 m`) vs `/scan` pure `180°` rotation (`th_raw = wrap(th_out + pi)`) `+2.07°` (`1.509 m`). Mirroring (`pi - th_out`) inverted the wall tilt sign and spun live walls by `2θ` during turns.
2. **`limo_base` wheel-odom skid-steer yaw drift (`44.1°` discrepancy vs `0.000°` `/imu` drift):**
   - Solved by `imu_odom_relay.py`, which fuses `76 Hz` `/imu.orientation` yaw with `/odom` `linear.x` into `/odom_imu` (`odom_imu -> base_footprint_imu`).
3. **Symmetric 3×3 m square arena false SLAM loop closures:**
   - Disabling `do_loop_closing: false` in `slam_clean.yaml` eliminated `~68°` corner-to-corner diamond/pentagon map distortions when driving in `MAPPING` mode.
4. **Orbbec `< 0.42 m` depth blind zone & YOLO 3D physical filtering:**
   - Item docking tracks the last valid Orbbec depth + exact `/odom_imu` displacement (with pinhole floor-plane ray fallback) to stop `5–10 cm` (`7 cm` default) from the front bumper, and filters YOLO detections by 3D floor height (`z ∈ [-0.09, +0.13] m`), physical bbox size (`<= 25 cm`), and cross-class `< 13 cm` voting.

## Jetson Launch Command

Assumes `numbat-drivers` (`ROS_DOMAIN_ID=2`) is already up and `yolo26n-seg-opt_640_std.onnx` is at `/home/agilex/numbat_models/yolo26n-seg-opt_640_std.onnx`.

> [!IMPORTANT]
> - Set **only** `-e ROS_DOMAIN_ID=2` (do **not** set `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`; `limo-lab:jazzy-cam` does not ship CycloneDDS).
> - Pass `scan_in:=/unused_scan_topic` to `robot_frames.launch.py` (an empty `scan_in:=` fails ROS 2 launch argument parsing).

```bash
docker run -d --name numbat-nav-live --network host \
  -e ROS_DOMAIN_ID=2 -e ROS_LOG_DIR=/home/agilex/friday-logs/ros \
  -v /home/agilex:/home/agilex \
  limo-lab:jazzy-cam bash -lc '
    source /opt/ros/jazzy/setup.bash
    source /home/agilex/numbat_build/nav/install/setup.bash
    export PYTHONPATH=/home/agilex/numbat_build/pydeps:/home/agilex/Numbat/config:${PYTHONPATH:-}
    cd /home/agilex/Numbat
    LOG=/home/agilex/friday-logs/live-dash
    mkdir -p "$LOG"
    ros2 launch numbat_nav robot_frames.launch.py \
      laser_xyz_yaw:="0.10 0.0 0.16 0.0" \
      camera_xyz_rpy:="0.10 0.0 0.174 0.0 -0.038 0.0" \
      scan_in:=/unused_scan_topic > "$LOG/frames.log" 2>&1 &
    python3 -u tools/live_nav/scan_relay_fixed.py > "$LOG/scan_relay.log" 2>&1 &
    ros2 launch numbat_nav nav2.launch.py launch_localization:=false \
      map:=/home/agilex/Numbat/ros2_ws/src/numbat_nav/maps/arena_2026-12-11.yaml \
      odom_topic:=/odom cmd_vel_out:=cmd_vel_auto > "$LOG/nav2.log" 2>&1 &
    ros2 launch numbat_target_memory objects_on_map.launch.py \
      backend:=onnx weights:=/home/agilex/numbat_models/yolo26n-seg-opt_640_std.onnx \
      rviz:=false > "$LOG/objects.log" 2>&1 &
    exec python3 -u tools/live_nav/numbat_live_dashboard.py --port 8888 --tag-size-m 0.050 > "$LOG/dash.log" 2>&1
  '
```

## First 30-Second Verification Checklist (Before Autonomous Driving)

On the final stationary check right before the robot was returned (`2026-12-15`), `/scan` showed constant `720` beams, `0` unmasked rear self-hits, `0.3 cm` perpendicular wall agreement (`1.427 m` LiDAR vs `1.430 m` camera), crisp SLAM walls, and zero errors in logs — **however**, the `±25°` linear wall-normal fit on that second robot pose reported `-12.61°` (LiDAR) vs `+2.67°` (camera), and the robot was disconnected before point-by-point inspection completed.

Before running `Scan Map (360°)` or docking tomorrow:
1. Run this read-only point-by-point check inside `numbat-nav-live` facing a flat cardboard wall:
   ```bash
   docker exec numbat-nav-live bash -c 'source /opt/ros/jazzy/setup.bash && python3 - << "PY"
   import math, time, numpy as np, rclpy
   from rclpy.node import Node
   from rclpy.qos import qos_profile_sensor_data
   from sensor_msgs.msg import LaserScan, Image, CameraInfo
   from cv_bridge import CvBridge
   rclpy.init(); n = Node("chk_pts"); br = CvBridge(); scans, deps, infos = [], [], []
   n.create_subscription(LaserScan, "/scan", lambda m: scans.append(m), qos_profile_sensor_data)
   n.create_subscription(Image, "/camera/depth/image_raw", lambda m: deps.append(m), qos_profile_sensor_data)
   n.create_subscription(CameraInfo, "/camera/color/camera_info", lambda m: infos.append(m), qos_profile_sensor_data)
   t0 = time.time()
   while time.time() - t0 < 3.5 and (len(scans) < 2 or not deps or not infos): rclpy.spin_once(n, timeout_sec=0.05)
   s = scans[-1]; angs = s.angle_min + np.arange(len(s.ranges)) * s.angle_increment; rngs = np.array(s.ranges, dtype=np.float64)
   for d in [-20, -10, 0, 10, 20]:
       m = (np.abs(angs - math.radians(d)) < math.radians(2)) & (rngs > 0.4) & (rngs < 3.0)
       if m.any(): r = np.median(rngs[m]); print(f"SCAN {d:+3d}deg: x={r*math.cos(math.radians(d))+0.1:.3f}, y={r*math.sin(math.radians(d)):+.3f}")
   K = np.array(infos[-1].k).reshape(3,3); fx, cx = K[0,0], K[0,2]
   dep = br.imgmsg_to_cv2(deps[-1], desired_encoding="passthrough").astype(np.float32)
   if deps[-1].encoding == "16UC1": dep *= 0.001
   for u in range(80, 561, 80):
       v = dep[90:180, u]; v = v[(v > 0.4) & (v < 3.0) & np.isfinite(v)]
       if len(v): z = float(np.median(v)); y = -(u - cx) * z / fx; print(f"CAM  u={u:3d}: x={z+0.1:.3f}, y={y:+.3f}")
   n.destroy_node(); rclpy.shutdown()
   PY'
   ```
2. Open `http://<robot-ip>:8888` and do one slow manual `+45°` turn (`↺`) while watching the red LiDAR dots on the map: confirm they stay locked onto the black SLAM walls without rotating in the opposite direction.
3. Once confirmed, run `Scan Map (360°)` (auto-locks to static AMCL map) and test `Go to box_1..4`, `Go to item`, and `Park at home (back-in)`.

## One-Command Jetson Bring-Up (with GPU TensorRT FP16 YOLO)

Running `640×640` ONNX on CPU inside the container took `~420 ms` (`~2 FPS`), causing YOLO boxes to lag behind turns. Use `jetson_up.sh` on the Jetson host (with `numbat-drivers` already up) to:
1. Download `yolo26n-seg-opt_480x640_std.onnx` (from Release `yolo26n-seg-v1`) if missing.
2. Compile `yolo26n-seg-opt_480x640_fp16.engine` via `tools/build_trt_engine.sh` (one-time ~60s build, cached).
3. Start `jetson_yolo_trt_server.py` (`127.0.0.1:8895`, TensorRT 8.5 FP16 + class-agnostic NMS, `~15–25 ms` GPU inference) and pass `--yolo-trt-url http://127.0.0.1:8895/infer` to the dashboard (with automatic fallback to `480×640` CPU ONNX if TRT is unavailable).

```bash
bash tools/live_nav/jetson_up.sh
```

## Local ROS 2 Hardware-in-the-Loop Simulator (`numbat-dev:jazzy`)

To test mapping, `Scan Map (360°)`, `Lock Map`, and docking locally without the physical robot (`sim_limo_arena.py` reproduces the 3.00 × 3.025 m uneven walls, mirrored + 180° YDLidar, `0.1°`/tick `limo_base` IMU deadband, Orbbec depth blind zone `< 0.30 m`, and `50 mm` `tag36h11` markers):

```bash
bash tools/live_nav/sim_up.sh          # interactive UI at http://localhost:8888
bash tools/live_nav/sim_up.sh --e2e    # automated 9-test E2E stress suite
```

**Verified 9/9 E2E stress-test results (2026-12-15, `wall_hits=0`, `item_hits=[0,0,0,0,0,0]`):**
- **Test 1 (LiDAR un-mirroring & wall-normal alignment):** `720` beams, `0` unmasked rear self-hits, `lidar_norm = -11.46°` vs `cam_norm = -11.47°` (`diff = 0.00°`, `perp_diff = 0.08 cm`).
- **Test 2 (`Scan Map 360°` + `Auto-Lock`):** `120 × 121` (`3.00 × 3.025 m`) static AMCL map locked, all 5 AprilTags (`0..4`) and all 6 floor items confirmed, zero `LaserRangeScan` errors.
- **Test 3 (`Go to box_1`, avoiding blocking `eraser #1`):** `bumper_dist = 0.079 m`, `heading_err = 5.3°`, `min_item_clear = 0.168 m`, `0` collisions.
- **Test 4 (`Go to box_2` diagonal, avoiding `eraser #2`):** `bumper_dist = 0.086 m`, `heading_err = 5.0°`, `min_item_clear = 0.084 m`, `0` collisions.
- **Test 5 (`Go to item: screwdriver #1`, `gap_m = 0.10`):** `bumper_dist = 0.117 m` (target `0.10 m`), `0` collisions.
- **Test 6 (`Go to item: screwdriver #2`, duplicate class, `gap_m = 0.15`):** `bumper_dist = 0.157 m` (target `0.15 m`), `dist_to_sd1 = 1.404 m`, `0` collisions.
- **Test 7 (Mid-dock E-STOP + Rejection + Clear Stop + Re-dock `box_4`):** instant E-STOP halt, command rejection while stopped, clean recovery to `box_4` (`bumper_dist = 0.143 m`, `heading_err = 5.0°`, `0` collisions).
- **Test 8 (`Park at home` back-in, avoiding blocking `glue_stick`):** `rear_bumper_dist = 0.111 m`, `yaw = +16.3°` (wall-normal aligned), `0` collisions.
- **Test 9 (Home departure → `small_block`, `gap_m = 0.15`):** `bumper_dist = 0.162 m` (target `0.15 m`), `0` collisions (`min_wall_m = 0.042 m`, item min clearances `0.076–0.222 m`).

## Overnight Colab YOLO Training (`colab_train_yolo26_seg.ipynb`)

`colab_train_yolo26_seg.ipynb` trains high-res (`imgsz=800`) `yolo26s-seg` / `yolo26n-seg-opt` and exports 3 static opset-17 ONNX models (`640_std`, `480x640_std`, `608x800_std`).
> [!NOTE]
> Dmytro's Release `yolo26n-seg-v1` (`yolo26n-seg-opt`) was already trained on the 3,139-frame cleaned dataset (`0.8603` Mask mAP@50). Only run the Colab notebook if using the cleaned `numbat-yolo-merged-3139.zip` dataset (training on the raw uncleaned `2,418`-frame zip will underperform `yolo26n-seg-v1`).

## Out-of-Band Artifacts (Not Committed to Git)

- **Auto-labeled & audited YOLO-seg dataset (`numbat-yolo-labeled-20261215.zip`, 145 MB):** 2,418 frames (`2,400` `yolo-fast` + `18` `pilot-yolo-stationary`), 4 classes (`screwdriver`, `eraser`, `glue_stick`, `small_block`), 6,868 valid polygons, 0 corrupted/blurry frames.
- **Printed 1:1 A4 AprilTag PDFs:** generated via `make_apriltags_boxes_4x4.py` (`50 × 50 mm` `tag36h11`, 17 tags total).
