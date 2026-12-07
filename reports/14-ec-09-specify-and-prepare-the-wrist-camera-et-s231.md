# #14 — EC-09 Specify and prepare the wrist camera (ET-S231)

| Field | Value |
|---|---|
| Issue | #14 |
| PR | TBD (interim) |
| Author(s) | Nazar |
| Date | 2026-12-07 |
| Status | interim |

## Report

**Goal / acceptance:** EC-09, §5.1, §8.3 — spec table (weight, variant, FoV), manual focus locked and sharp at 5 cm & 30 cm, measured 640×480 YUY2 & MJPG fps, mount design in repo, and `config/robot.yaml` camera section validated.
**Result:** partial (interim) — variant confirmed **90°** (`73.1°` H / `58.2°` V / `85.7°` D from 34-frame calibration), manual focus adjusted and sharp at **5 cm** and **30 cm**, `640×480` MJPG measured at **29.80 fps** (`YUYV` unsupported by device). Weight, unmounted module height, mount CAD file, and `config/robot.yaml` update remain open (camera was already mounted on the white bracket and no scale was available on site).

### Specification Table (Measured on Robot)
| Property | Value | Source / Notes |
|---|---|---|
| USB ID / Device | `2993:0858` (icSpring), stable symlink `/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0` | Verified on Jetson; never hard-code `/dev/videoN` (DaBai re-attachment shifts indices) |
| Confirmed lens variant | **90° variant** (not 120°) | Measured from 34-frame calibration: `73.1°` H, `58.2°` V, `85.7°` D |
| `640×480` MJPG FPS | **29.80 fps** (`149` frames in `5.00 s`) | Both solo and concurrently with DaBai DC1 (`14.84 Hz`) |
| `640×480` YUY2 (`YUYV`) | **Unsupported** | `usb_cam` rejects `yuyv`; OpenCV V4L2 silently falls back to `MJPG` |
| Focus (`5–30 cm`) | **Sharp at 5 cm (`lap_var=93.0`, crisp text) & 30 cm (`lap_var=259.3`)** | Adjusted ~1/8 turn CCW from factory focus |
| Weight (g) / Module height (mm) | **TBD** | Already mounted on white 3D-printed bracket; no scale on site |

### Evidence
- Focus at 5 cm (glue stick): ![focus 5 cm](assets/14/focus-5cm-final.png)
- Focus at 30 cm (glue stick): ![focus 30 cm](assets/14/focus-30cm-final.png)
- Raw benchmark & calibration JSON: `robot-captures/2026-12-07_13-30-47-wrist-cam-check/`

### Follow-ups
- Weigh module and measure unmounted height if unmounted later; add white-bracket CAD/photo and `wrist_camera` block to `config/robot.yaml`.
