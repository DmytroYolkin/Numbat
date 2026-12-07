# #60 — Run pilot loop: 20 demos → fine-tune → rollout

| Field | Value |
|---|---|
| Issue | #60 |
| PR | TBD (interim) |
| Author(s) | Nazar |
| Date | 2026-12-07 |
| Status | interim |

## Report

**Goal / acceptance:** R-02, EC-04, §9.1 — interim Row 5 VLA camera-path test (`recording_arm` / `numbat_recording.session.Session` with mock arm state and real base + wrist cameras): verify effective frame rate, dropped frames, camera/state sync (`≤ 50 ms` target), and raw staging disk rate (`MB/min`). Full 20-demo scripted collection (`#140`/`#142`/`#143`), LoRA fine-tune (`#16`), and 10-rollout gate remain open.
**Result:** partial (interim) — `2/3` episodes (`61/61` frames each, `10.15–10.16 Hz`) recorded cleanly with zero drops (`exportable: true`), median receive skew **`22.23–26.22 ms`** (`≤ 50 ms`), and measured raw staging rate **`18.52 MB/s`** (`1,111 MB/min`), matching the `#57` design estimate (`18.4 MB/s`) within `0.7%`. Found one integration gap (`numbat_interfaces` not prebuilt in `ros2-jazzy-limo-arm:20261126`) and `54.25–70.37 ms` max skew spikes from the `15 fps` (`66.7 ms`) base camera cadence.

### What we did
- Attempted `python3 -m numbat_recording.node` directly in `ros2-jazzy-limo-arm:20261126` with real base DaBai (`15 fps`, `depth_registration:=true`), real wrist icSpring (`30 fps` MJPG), and synthetic `/interlock/base_stopped` + `/arm/joy` (`3 × 6 s` episodes).
- Ran `numbat_recording.session.Session` (`fps=10`, `max_age_s=0.15`, `max_skew_s=0.10`) directly with real base DaBai `640×480` RGB8 (`/camera/color/image_raw`), real wrist icSpring `640×480` MJPG (`/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0`), and mock `20 Hz` arm state, staging `3` episodes (`6.0 s` each) to `/home/agilex/recordings/vla-pilot-cam-test/2026-12-07_14-52-11/demos-raw`.
- Measured staged directory byte size and per-frame receive-time skew.

### Trials
| # | Setup | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `python3 -m numbat_recording.node` in `ros2-jazzy-limo-arm:20261126` (without built `ros2_ws`) | `0` bytes; `ModuleNotFoundError: No module named 'numbat_interfaces'` | Lab image lacks built `numbat_interfaces`; `colcon build` in `ros2_ws` is required before running `recording_arm`. |
| 2 | `numbat_recording.session.Session` + real DaBai (`15 fps`) + real wrist icSpring (`30 fps`) + mock 20 Hz state (`3 × 6.0 s` episodes) | `181` frames (`297` base, `671` wrist, `458` state msgs); `333,785,016 B` (`318.3 MiB`) over `18.022 s` = **`18.52 MB/s`** (`1,111 MB/min`) | `2/3` episodes `exportable: true`; `rclpy.shutdown()` threw `SIGABRT` on exit after all `3` episodes were committed. |

#### Per-Episode Results (Trial 2)
| Episode | Duration (s) | Frames / Slots | Dropped (Reason) | Effective Rate (Hz) | Skew p50 (ms) | Skew Max (ms) | Exportable |
|---|---:|---:|---|---:|---:|---:|---|
| 1 (`episode-1d9c0c88...`) | `6.008` | `59 / 61` | `2` (`receive_skew`) | `9.82` | `26.22` | `54.25` | `false` |
| 2 (`episode-81580dac...`) | `6.008` | `61 / 61` | `0` | `10.15` | `22.23` | `70.37` | `true` |
| 3 (`episode-0a2a03e3...`) | `6.006` | `61 / 61` | `0` | `10.16` | `25.64` | `58.24` | `true` |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `ModuleNotFoundError: No module named 'numbat_interfaces'` | `numbat_arm_driver` imports `numbat_interfaces.action.Manipulate`, which is not in `ros2-jazzy-limo-arm:20261126` | Build `ros2_ws` (`colcon build`) on the robot/workspace before running `recording_arm`. |
| `max_skew` `54–70 ms` (above `50 ms` target) and `2` `receive_skew` drops in Ep 1 | Base DaBai runs at `15 fps` (`66.7 ms` period), so worst-case phase offset vs `10 Hz` tick exceeds `50 ms` | Increase base DaBai to `30 fps` (`33.3 ms` period) for VLA collection or keep `max_skew_s >= 0.10 s`. |
| `python3` aborted (`exit 134`) after `rclpy.shutdown()` | Background `rclpy.spin(node)` thread still active during shutdown | Stop spin loop cleanly before `rclpy.shutdown()` in probe scripts. |

### Evidence
- Local summary: `robot-captures/2026-12-07_14-52-11-vla-cam-path-60/vla-cam-summary.json`
- Robot staged episodes: `/home/agilex/recordings/vla-pilot-cam-test/2026-12-07_14-52-11/demos-raw` (`333,785,016` bytes; with `18 GiB` free on `/dev/nvme0n1p1` at `600 MB/s` write speed, raw staging holds ~`17` min before export/cleanup).
- Measurement setup: AgileX LIMO Cobot (`10.32.4.57`), Jetson Orin Nano (`15W` mode `0`, L4T R35.4.1), DaBai DC1 (`15 fps`, `640×480` RGB8, `depth_registration:=true`), icSpring ET-S231 (`30 fps` MJPG, `640×480`), `ros2-jazzy-limo-arm:20261126`.

### Follow-ups
- Build `ros2_ws` (`numbat_interfaces` + `numbat_arm_driver` + `numbat_recording`) on the robot and run `vla/recording/export.py` on staged real-camera episodes in the training env.
- Test base DaBai at `30 fps` alongside wrist MJPG `30 fps` to tighten worst-case skew below `50 ms`.
- Complete `#134`, `#21`, `#140`/`#142`/`#143`, and `#16` before the 20-demo `#60` pilot loop.

### Live `recording_arm` ROS 2 node verification (2026-12-07)
- Built `numbat_interfaces`, `numbat_arm_driver`, `numbat_recording`, and `numbat_capture` on the Jetson in `/home/agilex/numbat_ws/ros2_ws` (`colcon build`, `51.0 s`) and installed `jsonschema-4.26.0` + `pyyaml-6.0.4` into `/home/agilex/numbat_ws/pydeps`.
- Ran `ros2 run numbat_recording recording_arm` (mock arm backend, `-p config_dir:=/ws/config`, real DaBai `/camera/color/image_raw` + real wrist `/wrist_camera/image_raw`, `recording_fps:=10`):
  - Verified fail-closed `TRANSIENT_LOCAL` durability check on `/interlock/base_stopped` (a `VOLATILE` publisher was rejected with `0` motion and `no_dispatched_action`).
  - With a `TRANSIENT_LOCAL` interlock publisher, recorded **2/2 exportable episodes with 0 drops**:
    - `episode-5e77cd8d7cb94b3c8ddc5d7ccd181fd5`: `51` frames, `0` drops, **`10.02 Hz`**, `exportable: True`
    - `episode-eab52fa9b4ce4331ac5146ea545b6832`: `52` frames, `0` drops, **`10.13 Hz`**, `exportable: True`
