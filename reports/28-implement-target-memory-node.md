# #28 — Implement target_memory node

| Field | Value |
|---|---|
| Issue | [#28](https://github.com/DmytroYolkin/Numbat/issues/28) |
| PR | See the linked pull request on issue #28 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** NAV-06 (and inputs to PER-03/04/05): keep each object's map position, class and
attempts, also inside the 0.3 m depth blind zone; confirm only after N frames within distance d; states
candidate / confirmed / attempted / done / unresolved. Acceptance: unit tests for confirmation, duplicate
merging, blind-zone persistence, attempt counter; replay test with mock detections.

**Result:** pass — 18 tests pass in the Jazzy dev container (14 core + 4 node); the node replay test
puts a synthetic detection at the expected map position (2.00, 1.00) m within 1 cm and its size at 40 mm
within 3 mm. Node tests passed 5/5 repeated runs.

### What we did
- New ament_python package `numbat_target_memory`: pure `core.py` (memory + geometry helpers) and
  `node.py` (`/detections` + aligned depth + camera_info + TF → `/targets`; `target_memory/update`,
  `target_memory/reset`), matching `docs/topics.md`.
- Position from the median depth of the mask pixels (only 0.3–3 m counts) at the mask centroid,
  transformed to `map` at the capture stamp; depth frame chosen by closest stamp (≤ 50 ms).
- Candidate → confirmed after 3 observations within 2 s; unconfirmed candidates expire after 3 s;
  confirmed and later states never expire (blind zone); attempted positions frozen; merging of
  targets that drift together; IDs stay unique across resets.
- Size: longest side of the back-projected mask points (same method as #42) for PER-06.
- Classes and depth range from `config/` (DEC-010); unknown classes are ignored with one warning.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Core + node tests, first run | 17/18 | Merge test arithmetic wrong (observation joined the nearer target); code correct, test numbers fixed |
| 2 | Same after fix | 18/18 | |
| 3 | Node replay: camera at map (1, 1, 0.2) looking +x, depth 1.0 m, 20 × 20 px mask at the image centre, f = 500 px | Target at (2.00, 1.00) m, confirmed after 3 frames, size 40 ± 3 mm | 3 depth/detection pairs with equal stamps |
| 4 | Same target, then 3 frames with depth 0.2 m (blind zone) | 3 detections counted as `no_depth`; target kept with 3 observations | NAV-06 behaviour |
| 5 | Node tests repeated | 5/5 runs pass (3.3–4.1 s each) | No timing flakiness seen |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Mock stack has no `camera_link → camera_color_optical_frame` TF | `numbat_mock` publishes `camera_link` only | Test publishes its own static `map → camera_color_optical_frame`; the robot's `robot_state_publisher` provides it (#19/#68) |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Median mask depth at the mask centroid | Floor projection of the contact point (NAV-06 alternative); mean depth | Median rejects floor pixels at the mask edge; the floor projection is the listed alternative to compare on the robot in #46 | No spec change |
| Running mean position, frozen once attempted | Kalman filter; always update | Static objects: mean is optimal and simple; a failed grasp may nudge the object and the wrist camera re-finds it (§6 phase 4) | No spec change |
| Never forget confirmed targets | Clear if not seen when in view | Blind zone and occlusions; a "not seen when expected" rule needs FoV ray-casting — follow-up if #46 shows ghost targets | No spec change |
| Merge distance 0.10 m, 3 frames / 2 s, 3 s candidate timeout | Larger N; longer timeout | Starting values from PER-03/05 marks; tuned in #46 | No spec change |

### Adjustments
- None.

### Evidence
- Tests: `ros2_ws/src/numbat_target_memory/test/` (`colcon test` in CI).
- Measurement setup: `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12), CPU only.

### Report-ready summary
target_memory turns YOLO detections into remembered objects in the map frame: the median depth under each
mask, taken at the capture time, gives the position, and a candidate becomes a target only after three
observations within two seconds, which limits false targets. Confirmed targets are never forgotten, so the
robot can still drive to an object inside the 0.3 m depth blind zone, and the coordinator records
attempts, done and unresolved states through a service. A replay with synthetic detections places the
object within 1 cm of its true position.

### Follow-ups
- #46 tunes confirmation, merge and timeout values against PER-03/04/05 on the robot.
- `numbat_mock` could publish `camera_link → camera_color_optical_frame` so mock runs need no extra TF (small, for #68).
