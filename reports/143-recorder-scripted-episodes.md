# Report — #143 Extend recorder for scripted episodes (services, labels, compressed staging; gate G3)

**Status:** Done (no-robot / mock-verified)
**PR / Issue:** Closes #143
**Date:** 2026-12-07

---

## Summary

Extended `numbat_recording` (`Session` and `RecordingArm`) and `numbat_interfaces` (`StartRecording.srv`) for scripted episode collection per `DEC-018` (§8). Added ROS services (`recording/start`, `recording/stop`, `recording/discard`) with per-episode JSON metadata, `action_source=label` (via `recording/action_label`), single serial read per publish tick, 50 ms image-to-state skew threshold, and compressed JPEG/PNG staging while keeping LeRobot export output format unchanged.

---

## Result vs acceptance

| Criterion | Target | Measured / Status | Source |
|---|---|---|---|
| Start/stop/discard via ROS services | No gamepad required; Joy kept | `recording/start` (`StartRecording.srv`), `recording/stop` (`Trigger`), `recording/discard` (`Trigger`) | `ros2_ws/src/numbat_recording/numbat_recording/node.py` |
| Metadata per episode | Passed from runner at start | `StartRecording.metadata_json` & `Session.start(now, metadata=...)` | `ros2_ws/src/numbat_recording/numbat_recording/session.py` |
| `action_source=label` + `dispatched` | Clean expert label or dispatched | `action_source` param (`label` / `dispatched`), `recording/action_label` (`JointState`) | `session.py`, `node.py` |
| Single serial read per tick | No double polling with `arm_driver` | `RecordingArm` shares `ArmNode._publish` via `states.publish` wrapper; verified `read()` count = 1/tick | `test/test_node.py` |
| Compressed staging | JPEG or PNG instead of raw PPM | JPEG (q=95): **53.4 MB** / 20 s ep (1.31 s encode); PNG: **253.59 MB** (25.45 s); PPM: **351.7 MB** | Synthetic 640x480 dual-cam bench |
| Sync `<= 50 ms`, EC-04 rate | `max_skew_s=0.05`, `fps=10` | Default `max_skew_s=0.05`; skew p50 **7.27 ms**, p99 **14.24 ms**, 0 % drops, 100 % exportable | `test/test_session.py`, bench |
| G3: `make_dataset` export | LeRobot 0.7 export + JPEG/PNG test | Added `test_jpeg_staged_episode_exports_cleanly` in `vla/recording/tests/test_export.py` (verified in CI `vla` job) | `vla/recording/tests/test_export.py` |

---

## Trials and measurements

### Dual-camera 20 s episode benchmark (640x480 RGB, 10 Hz, 200 frames = 400 images)

Ran in `numbat-dev:jazzy` with synthetic textured 640x480 frames containing a contrasting object patch and randomized receive jitter (`±8 ms` cameras, `±5 ms` state):

| Format | Disk / episode (MB) | 330 episodes est. (GB) | Encode + write time (s) | Skew p50 (ms) | Skew p99 (ms) | Drop rate (%) | Exportable |
|---|---|---|---|---|---|---|---|
| `ppm` (baseline) | 351.70 | ~116.1 | 0.35 | 7.14 | 13.69 | 0.0 | True |
| `png` (`compress_level=3`) | 253.59 | ~83.7 | 25.45 | 7.62 | 13.60 | 0.0 | True |
| `jpeg` (`quality=95`) | **53.40** | **~17.6** | **1.31** | **7.27** | **14.24** | **0.0** | **True** |

### Unit and node tests (`numbat-dev:jazzy`)

- `colcon test --packages-select numbat_interfaces numbat_recording --parallel-workers 1`: **27 tests, 0 errors, 0 failures, 0 skipped** (`7` in `numbat_interfaces`, `19` in `numbat_recording`, `1` CTest wrapper).

---

## Errors and fixes

- **PNG encode latency on noisy 640x480 frames:** Initial benchmark showed lossless PNG (`compress_level=3`) took 25.45 s for a 20 s episode (exceeding real-time) and used 253.59 MB/episode on noisy frames. Switched `RecordingArm` ROS default `image_format` to `"jpeg"` (`quality=95`, 53.40 MB/episode, 1.31 s encode) while keeping `Session` default `"png"` so lossless pixel assertions (`atol=1e-6`) in `vla/recording/tests/test_export.py` remain valid and both formats are tested.

---

## Decisions and alternatives

- **New service `numbat_interfaces/srv/StartRecording.srv`:** Chosen over overloading `std_srvs/srv/Trigger` + a separate topic/parameter so per-episode JSON metadata and episode start are atomic.
- **Sharing `ArmNode._publish()` serial read via `self.states.publish` wrapper:** Chosen over modifying `numbat_arm_driver` so `#17` stays untouched while eliminating the second `driver.read_state()` serial poll per tick.
- **Default camera topics in `RecordingArm`:** Updated to `camera/color/image_raw` and `wrist_camera/image_raw` to align with `docs/topics.md` (#136) and `DEC-018` §8.

---

## Measurement setup

- Container: `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12.3, Pillow 10.2.0, pytest 7.4.4).
- Hardware: CPU-only mock (`ArmDriver` mock backend); no physical robot, camera, or GPU attached.

---

## Follow-ups

- On first hardware trial, run a 5 % spot check on exported first frames to confirm target object visibility in both camera views before bulk collection.
