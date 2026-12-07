# #22 — EC-09 Mount and calibrate wrist camera

| Field | Value |
|---|---|
| Issue | #22 |
| PR | TBD (interim) |
| Author(s) | Nazar |
| Date | 2026-12-07 |
| Status | interim |

## Report

**Goal / acceptance:** EC-09, DEC-004, §10.4 — repeatable mount & cable routing, non-root device access, 640×480 format/FPS with base camera streaming, intrinsic calibration + reprojection error, `/wrist_camera/image_raw` + `camera_info` rate (Hz), and verified `gripper → wrist_camera` TF in RViz.
**Result:** partial (interim) — non-root access (`OPEN_OK`), concurrent streaming (**`29.80 fps` MJPG** wrist + **`14.84 Hz` color/depth** base DaBai), `usb_cam` ROS 2 publishing (**`27.86 Hz`** `/wrist_camera/image_raw` `640×480 rgb8` + **`29.85 Hz`** `/wrist_camera/camera_info`), and 34-frame checkerboard calibration (**`0.2377 px` RMS** `plumb_bob`, `0.2378 px` fisheye) all passed. RViz TF screenshot and full joint-range cable check remain open.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Concurrent USB bandwidth test: icSpring `640×480` MJPG + DaBai DC1 `15 fps` (`ALIGN_D2C_HW_MODE`) | Wrist **`29.80 fps`** (`149` frames / `5.00 s`); Base **`14.84 Hz` color / `14.84 Hz` depth** | Zero USB bandwidth starvation; `YUYV` unsupported by wrist hardware. |
| 2 | `ros2 run usb_cam usb_cam_node_exe` (`limo-lab:jazzy-cam`, `mjpeg2rgb` vs `yuyv`, `640×480`, `30 fps`) | `mjpeg2rgb`: **`27.86 Hz`** `/wrist_camera/image_raw` (`rgb8`), **`29.85 Hz`** `/wrist_camera/camera_info`; `yuyv`: error (unsupported) | Use `pixel_format:=mjpeg2rgb` and stable `/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0`. |
| 3 | 34-frame checkerboard calibration (`9×6` inner corners, `12 mm` square, `640×480`) | `plumb_bob` RMS **`0.2377 px`** (`fx=431.74, fy=431.06, cx=286.97, cy=226.18`, H-FoV `73.1°`, V-FoV `58.2°`, D-FoV `85.7°`); `fisheye` RMS **`0.2378 px`** | Confirmed ~90° lens variant; `plumb_bob` YAML saved in `assets/22/wrist_camera_calibration.yaml`. |

### Mount & Cable Routing Observations
- **Measured offset (`gripper_midpoint → wrist_camera`)**: **`30 mm` back**, **`~2.5 mm` above**, **`0 mm` lateral** (`[-0.030, 0.0, +0.0025]` m).
- **Cable routing warning**: USB cable has adequate slack for standard pick/place poses, but continuous `≥ 180°` single-direction rotation on the wrist joint (`J4`/`J6`) can pull the cable; enforce software joint limits / cable-strain check before full-range arm motion.

### Evidence
- Undistortion check: ![undistortion check](assets/22/undistort-check.png)
- ROS 2 `camera_info` YAML: [wrist_camera_calibration.yaml](assets/22/wrist_camera_calibration.yaml)
- Raw calibration frames & JSON: `robot-captures/2026-12-07_13-30-47-wrist-cam-check/`

### Follow-ups
- Add static TF `gripper → wrist_camera` to launch/URDF and capture RViz screenshot.
- Verify full safe joint range without cable strain (guard against `≥ 180°` continuous wrist spin).
