# Live Navigation, SLAM & YOLO/AprilTag Dashboard (`tools/live_nav`)

Self-contained live arena mapping, YOLO-seg object memory, AprilTag station docking (`ID 0 = home`, `ID 1..4 = box_1..4`), and deadman-safe web teleop (`http://<robot-ip>:8888`) developed during the **2026-12-15** robot session (Part of `#203`).

## What runs on the Jetson

1. The driver container publishes wheel velocity, IMU orientation, raw LiDAR and registered Orbbec depth and RGB. Keep ROS domain 2. The live image uses the default middleware.
2. `imu_odom_relay.py` combines IMU yaw and wheel forward speed into `/odom_imu` and the sensor transforms. It stops sending transforms when either input drops out. `scan_relay_fixed.py` rotates the already counterclockwise scan by 180°, masks arm returns, resamples to 720 beams and drops stale messages.
3. `slam_clean.yaml` configures SLAM Toolbox. The heading check must admit in-place rotations. During a scan the dashboard measures signed IMU rotation, pauses at 45° intervals and collects stationary object and tag observations.
4. Locking saves the occupancy grid and starts the map server and AMCL through `frozen_loc.launch.py`. The dashboard uses its own A* path follower for clicked goals and docking approaches. The Jetson bring-up does not launch a full Nav2 planner.
5. The host TensorRT server provides boxes from the 480×640 YOLO segmentation model. The dashboard samples registered depth inside those boxes. AprilTags use 50 mm markers. `make_apriltags_boxes_4x4.py` generates print sheets.

## Operating the live dashboard

Check `docker ps`, `curl -fsS localhost:8895/health` and `curl -fsS localhost:8888/state` on the robot first. The following command **replaces the live navigation container** and restarts the detector. It assumes `numbat-drivers` is running. Use it with the robot idle and preserve any needed map first.

```bash
bash /home/agilex/Numbat-live-nav/tools/live_nav/jetson_up.sh
```

Open the dashboard on port 8888. Before a supervised scan, verify the arm is stowed, there is room to turn and the operator can stop the robot. Use **Scan Map (360°)**. After the scan, compare the live laser points against the mapped walls and check the remembered targets. A locked map indicates structural coverage and AMCL startup. It does not certify geometric accuracy.

For the 3 m arena, `map_quality` requires 5.5–11 m² of connected observed floor, occupied cells totalling at least 5 m at grid resolution and outer wall returns in at least 20 of 24 angular sectors. Each sector needs at least two cells over 1 m from the floor centroid. These thresholds assume this arena size. Unknown cells, map boundaries and obstacles block planning. The default planning clearances are 21 cm for walls and 25 cm for remembered items, measured from the chassis centre. The dashboard rejects blocked goals and checks position and heading before claiming arrival.

### Distances

The overlay and `yolo_dets[].depth_m` report optical-axis Z. The dashboard also shows `bumper_m`, the forward component relative to the front bumper, using a 6.1 cm setback from the bumper to the camera. This is not the Euclidean range or necessarily the distance to the object's nearest edge.

* `depth` uses a registered depth frame within 45 ms of the source RGB timestamp, with sufficient valid pixels and local support.
* `floor` estimates range from the bottom of the detection, a camera height of 17.4 cm and mount pitch of −0.038 rad. This assumes a level floor and a visible contact point. Near the Orbbec blind zone the estimate can differ by several centimetres.
* `unavailable` means neither method yielded usable geometry. A clipped lower edge alone cannot provide a reliable range.

Check `depth_skew_ms`, `scan_age_s`, `imu_age_s`, `odom_age_s`, `pose_age_s` and `front_scan_m` in `/state`. Confirm target identity and position before docking. Confirmed object memory persists until cleared. Moved objects and ambiguous classes can leave incorrect markers.

### AprilTag box approaches

Box buttons target an 8 cm gap between the front bumper and the plane of the 50 mm tag. The item-gap selector applies to floor objects only. The camera overlay and `visible_tags[].bumper_m` show forward distance from the bumper. The retained `dist_m` field is the camera-to-tag slant range. A last sighting can be stale once a marker leaves the image.

A box approach slows within 40 cm. When a low marker drops out of view, the robot pauses, checks at least three recent aligned observations and subtracts measured wheel travel since each image. The final straight approach is limited to 22 cm at 5.5 cm/s and retains the front LiDAR stop. Missing or inconsistent ranges can stop the job early. The final reported gap is an estimate because the marker can be outside the camera view. It assumes the box stays still and the tag is flush with the front face. Check actual spacing with a ruler before using the arm.

A second request for the same box holds position while odometry is within 1.5 cm and 0.06 rad of the stop. A nearby box without a clear visual approach also produces a hold. Home uses a separate back-in routine.

### Localization and short goals

AMCL receives the stationary lock pose with a 2 cm position standard deviation and 2° yaw standard deviation. Use a fresh map if the chassis was moved while tracking was offline. The dashboard exposes the map estimate as `pose` and wheel/IMU odometry as `odom_pose`. They have different origins. Compare *changes* in pose after rotating into a common frame.

For a map goal reachable in a single direct leg (up to 90 cm), the controller anchors the odometry at departure and uses it to drive within 1.2 cm of the requested position. It stops if the two estimates diverge by over 8 cm or 0.20 rad during translation. The final map check still requires a position error at most 6.5 cm and heading error below 0.10 rad. Multi-leg routes and docking retain their own tolerances.

On this Jetson, a fresh start through `jetson_up.sh` applies a −9.3° correction when rotating raw scan bearings into the chassis frame. The simulator uses zero. Override `NUMBAT_SCAN_YAW_DEG` before a fresh start if the sensor is remounted or recalibrated. A resumed map uses the original `scan_yaw_deg` from its saved state, defaulting to zero for legacy snapshots. A dashboard map reset alone does not restart the relay.

### Resume after a stationary software update

For a deliberate restart only, preserve `/tmp/frozen_arena_map.yaml` and its sibling `frozen_arena_map.pgm` from the container, plus the matching idle, locked `/state` as `state.json` in one host directory under `/home/agilex`. Set `NUMBAT_RESUME_DIR` to that directory for the bring-up command. This restores the saved pose and targets and starts AMCL. Use only if the chassis and arena stayed in place. Omit the variable for a new session. Check the live LiDAR overlay after localization.

## Verification

```bash
python3 -m unittest discover -s tools/live_nav -p 'test_*.py'   # needs NumPy and OpenCV
bash tools/live_nav/sim_up.sh --e2e                            # Docker, numbat-dev:jazzy
bash tools/live_nav/sim_up.sh                                  # interactive simulator
```

The automated ROS 2 simulation runs without an external network. It checks wall geometry, map coverage, five AprilTags, six floor items, a direct 50 cm goal checked against simulator ground truth, a map-goal round trip around an eraser, out-of-bounds rejection, 5–10 cm box stops, a repeated Box 2 request, duplicate-item approaches, E-STOP recovery, Home parking and departure. The simulator supplies synthetic detections and does not model every physical slip, timing error or occlusion.

## 16 December physical check

The prior frozen map had only 0.69 m² of connected floor and 22 occupied cells. The old simulation also accepted a map without occupied cells. Enabling precise heading checks, sampling at 0.10 rad and lowering the pass-through threshold to 2 produced a complete perimeter during one supervised turn. The new physical map had 9.98 m² of connected floor, 862 occupied cells and 24/24 populated wall sectors. Four tag IDs (0, 1, 2, 4) and seven item tracks were recorded. These counts describe the observations, not a ground-truth inventory.

There is still wall distortion. In a stationary snapshot after locking, the median distance from plotted scan points to the nearest occupied cell centre was 5.6 cm and the 90th percentile was 18.9 cm. The final mapped yaw differed from the start by about 9°. Do not infer physical docking accuracy from the simulator. Physical docking remains untested.

### Supervised 50 cm repeat

The first drive stopped early because the controller counted a change in the map-to-odometry transform as forward progress. After repositioning, the repeat used the same relative goal (+50 cm along map X, final yaw zero) with the tighter AMCL initialization and anchored controller. Both drives used the same frozen map and original scan calibration.

| Estimate | First drive | Repeat |
| --- | ---: | ---: |
| Map displacement | 47.4 cm | 49.4 cm |
| Integrated sampled velocity and yaw rate | 33.9 cm | 51.0 cm |
| Wheel/IMU endpoint displacement | unavailable | 50.6 cm |
| Stationary LiDAR scan registration | 34.1 cm | 51.1 cm |
| Front range decrease | 34.5 cm | 51.2 cm |

Run `python3 tools/live_nav/analyze_goal.py outputs/live-nav-20261216/physical-goal-*.json` on the local logs. The script aligns the stationary scans using robust point-to-line registration initialized from integrated velocities. The front range also depends on heading and which surface reflects the beam. These are sensor estimates without an external tape measurement.

After the repeat, a stationary comparison of ten raw scans against camera depth across ±20° gave a 9.5° wall-normal mismatch. Replaying those scans with the new correction reduced the difference to 1.0°. The two 50 cm runs used the original scan calibration.

### Calibrated scan and supervised 80 cm waypoint

The next fresh start used −9.3°. A stationary ±20° wall fit gave 2.13° from LiDAR and 2.47° from the camera. The new scan locked with 9.83 m² of connected floor, 850 occupied cells, 24/24 populated wall sectors, eight floor tracks and tags 0, 1, 2 and 4. Scan registration and the IMU both returned within 1° of the original heading. The mapped heading changed by −10.6°, so the resulting map still has distortion.

For the 80 cm waypoint toward Box 2, wheel/IMU displacement was 80.9 cm, LiDAR scan registration gave 81.3 cm and the map reported 87.3 cm. An external test monitor cancelled the final turn when mapped X displacement exceeded 86.5 cm. The final mapped heading was 9.4° short of the target. No physical docking command followed. Box 2 was still visible at an estimated 31 cm from the bumper with no valid registered depth at the marker.

In simulation, the measured bumper gaps for boxes 1, 2 and 4 were 8.7, 8.8 and 9.0 cm. The second Box 2 request held position. Physical confirmation of the close approach and repeat behavior remains outstanding.

## Overnight Colab YOLO Training (`colab_train_yolo26_seg.ipynb`)

`colab_train_yolo26_seg.ipynb` trains high-res (`imgsz=800`) `yolo26s-seg` / `yolo26n-seg-opt` and exports 3 static opset-17 ONNX models (`640_std`, `480x640_std`, `608x800_std`).
> [!NOTE]
> Dmytro's Release `yolo26n-seg-v1` (`yolo26n-seg-opt`) was already trained on the 3,139-frame cleaned dataset (`0.8603` Mask mAP@50). Only run the Colab notebook if using the cleaned `numbat-yolo-merged-3139.zip` dataset (training on the raw uncleaned `2,418`-frame zip will underperform `yolo26n-seg-v1`).

## Out-of-Band Artifacts (Not Committed to Git)

- **Auto-labeled & audited YOLO-seg dataset (`numbat-yolo-labeled-20261215.zip`, 145 MB):** 2,418 frames (`2,400` `yolo-fast` + `18` `pilot-yolo-stationary`), 4 classes (`screwdriver`, `eraser`, `glue_stick`, `small_block`), 6,868 valid polygons, 0 corrupted/blurry frames.
- **Printed 1:1 A4 AprilTag PDFs:** generated via `make_apriltags_boxes_4x4.py` (`50 × 50 mm` `tag36h11`, 17 tags total).
