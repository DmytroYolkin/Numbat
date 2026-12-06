# #41 — [perception] Implement yolo_seg node (TensorRT, pause/resume, stamps)

| Field | Value |
|---|---|
| Issue | #41 |
| PR | Linked from issue #41 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-06 |
| Status | final for robot-free acceptance; real TensorRT engine / Jetson timing remains for #40 / #45 / #46 |

## Report

**Goal / acceptance:** PER-02, SYS-01, context/01 §8.1.
1. Runs on replayed images in the dev container with detections + latency log: **pass** (11/11 tests pass in `numbat-dev:jazzy` with `numbat_mock.camera_replay.CameraReplay`).
2. Pause/resume tested with no output while paused: **pass** (`yolo_seg/set_paused` stops inference/publishing immediately, unloads backend on pause, and resumes cleanly).

**Result:** pass (mock / synthetic replay). `numbat_yolo_seg` subscribes to `camera/color/image_raw` (`SENSOR` QoS), enforces `rate_hz` from `config/models.yaml` (`10.0` Hz default), preserves the exact source `header.stamp` on `DetectionArray`, encodes cropped `mono8` instance masks, logs capture-to-detection latency per published frame, and unloads the backend when paused via `yolo_seg/set_paused`. Real TensorRT `.engine` execution and Jetson latency/VRAM measurements remain for `#40`, `#45`, and `#46` once trained weights and Jetson hardware are used.

### What we did
- Added ROS 2 package [`ros2_ws/src/numbat_yolo_seg`](../ros2_ws/src/numbat_yolo_seg) (`ament_python`, entry point `yolo_seg = numbat_yolo_seg.node:main`).
- Implemented `YoloSegNode` in `numbat_yolo_seg/node.py`:
  - Subscribes to `camera/color/image_raw` and publishes `numbat_interfaces/msg/DetectionArray` on `detections` using `SENSOR` QoS.
  - Copies `image.header.stamp` and `image.header.frame_id` directly to `DetectionArray.header` and logs `capture->detection` latency in ms alongside `inference_ms`.
  - Serves `yolo_seg/set_paused` (`std_srvs/srv/SetBool`), halting inference/output while paused and calling `backend.unload()` (`unload_on_pause:=true`) to release model memory.
  - Reads class names/indices from `config/objects.yaml` and `input_px` / `rate_hz` / baseline model from `config/models.yaml`.
- Implemented lazy pluggable backends in `numbat_yolo_seg/backends.py` (`mock`, `onnx`, `pytorch`, `tensorrt`) with zero ML imports at package import time (SYS-03).
- Added 6 unit tests (`test/test_backends.py`) and 5 ROS 2 integration tests (`test/test_node.py`) using `numbat_mock.camera_replay.CameraReplay`.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `colcon build --packages-up-to numbat_yolo_seg` in `numbat-dev:jazzy` | 3 packages built in 2 min 48 s | `numbat_interfaces`, `numbat_mock`, `numbat_yolo_seg` built cleanly. |
| 2 | `colcon test --packages-select numbat_yolo_seg` in `numbat-dev:jazzy` | 11 passed in 11.26 s (0 errors, 0 failures, 0 skipped) | Verified capture stamp preservation, `mono8` mask dimensions, 250 ms delayed-image latency logging, 4 Hz rate cap vs 30 Hz replay, `bgr8` input, and pause/resume with backend unload. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None in build/test | — | First build and test run in `numbat-dev:jazzy` passed 11/11. |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Lazy ML imports in `backends.py` (`onnxruntime`, `ultralytics`, `torch`) | Hard dependency on `ultralytics` / `tensorrt` in `package.xml` | Preserves SYS-03 ROS/ML container isolation; allows `numbat_yolo_seg` to build and test in `numbat-dev:jazzy` without GPU/ML wheels. | No spec change |
| Unload backend on `set_paused(True)` (`unload_on_pause:=true`) and reload lazily on resume | Keep model resident in GPU memory while paused | Directly supports §8.1 / #41 requirement to free GPU memory for VLA phases 4–5. | No spec change |

### Adjustments
- No config/spec changes; uses existing `config/objects.yaml`, `config/models.yaml`, `DetectionArray`, and `yolo_seg/set_paused` contracts in `docs/topics.md`.

### Evidence
- [`ros2_ws/src/numbat_yolo_seg`](../ros2_ws/src/numbat_yolo_seg), [`test/test_backends.py`](../ros2_ws/src/numbat_yolo_seg/test/test_backends.py), [`test/test_node.py`](../ros2_ws/src/numbat_yolo_seg/test/test_node.py).
- Measurement setup: Docker `numbat-dev:jazzy` (Ubuntu 24.04, ROS 2 Jazzy, Python 3.12.3, NumPy) on Windows 11 laptop (CPU, no NVIDIA GPU). Tests use `MockDetector` on `CameraReplay` 640×400 synthetic images and synthetic ONNX tensor fixtures; no real `.engine` or Jetson hardware inference was run here.

### Report-ready summary
Implemented the `numbat_yolo_seg` ROS 2 node with `SENSOR` QoS, configurable rate limiting, `yolo_seg/set_paused` service (with backend unloading on pause), capture-stamp preservation, cropped `mono8` masks, and capture-to-detection latency logging. All 11 unit and `CameraReplay` integration tests pass in `numbat-dev:jazzy`. Real TensorRT `.engine` execution and Jetson latency measurements remain to be verified once trained models from `#40` / `#45` are deployed on the Jetson (`#46`).

### Follow-ups
- #40 / #45: supply trained `.onnx` / `.engine` weights and validate `onnx` / `tensorrt` backends on real GPU/Jetson hardware.
- #46: measure end-to-end capture-to-detection p95 latency on Jetson against the 200 ms PER-02 budget.
