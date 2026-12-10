# #204 — [perception] Show detected objects on the map (RViz markers) with the pilot YOLO model

| Field | Value |
|---|---|
| Issue | #204 |
| PR | see the PR that closes #204 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | interim (home part done; the Friday checkbox is open) |

## Report

**Goal / acceptance:** §10, PER-01, NAV-06 — every object in `target_memory` visible on the map with class and box; model swap = one parameter.
**Result:** partial — marker node, launch, RViz config and the home replay pass; the Friday check on the real map (3 objects, error in cm) is open (#208).

### What we did
- `numbat_target_memory/markers.py` (`target_markers`): `TargetArray` → `MarkerArray` on `targets/markers` (LATCHED). `DELETEALL` first, so a target that leaves memory disappears. Label `#id class → box N · state · obs`; `Target` has no detector confidence, so the label shows the observation count instead of "conf". Stations with a measured pose in `arena.yaml` are drawn too (box 4 blue).
- `launch/objects_on_map.launch.py`: `yolo_seg` (`backend:=`, `weights:=`, default the pilot `.pt` under `~/numbat_models/`), `target_memory`, `target_markers`, optional RViz. `bag:=` replays a #43 capture: topic remaps, `--clock` + sim time, static `map → odom`, static `base_link → camera_link`.
- `rviz/numbat_map.rviz` (map, costmaps, robot model, TF, scan, Nav2 plan/goal, markers, camera).
- Pilot weights exported to ONNX (opset 17, 11.7 MB) for the home replay; not committed (`robot-captures/` is ignored).
- README: run, model swap, copy to the Jetson and optional TensorRT export.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Camera mount from the #43 depth: RANSAC floor plane on 44 registered depth frames (test layout B) | optical centre 0.174 m above the floor (IQR 0.006), pitch 2.2° up (IQR 0.4°), 97 % inliers | Used as the replay `base_link → camera_link`; the real mount is measured Friday |
| 2 | Replay test layout B (59 s, 44 frames) through the ONNX pilot, `target_memory` defaults | 95 detections, 1 target left (candidate) | The #43 recorder kept ≈ 0.75 frames/s: 3 frames within 2 s is impossible, candidates expire after 3 s |
| 3 | Same, replay only: `confirm_window_s` 6 s, `candidate_timeout_s` 6 s | 10 targets, 7 confirmed; 2σ spread 1.0–5.4 cm | Truth: 5 objects (screwdriver, eraser, glue stick, 2 small blocks) |
| 4 | Targets projected back into 6 colour frames from other robot poses | glue stick #14, screwdriver #18, eraser #19 land on their objects (`assets/204/replay-layoutB-reproject.jpg`) | Odom + depth + TF chain is consistent |

Per class (trial 3, confirmed): screwdriver 1 for 1 ✓; small_block 1 + 1 candidate for 2 ✓; eraser 2 for 1 (two clusters 12 cm apart, above `merge_distance_m` 0.10); glue_stick 3 for 1 — the purple test cube is read as glue_stick, the known pilot PER-01 failure (#44). Size estimates of 200–440 mm for objects ≤ 196 mm: the mask spills onto floor/background depth (PER-06, #46).

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Replay left 1 of 95 detections as a target | sparse frames in the #43 bags (trial 2) | replay-only confirm window / timeout 6 s; the robot keeps the defaults |
| No `base_link → camera_link` in the #43 bags | no robot description ran during capture | static TF from the floor fit (launch argument `camera_xyz_rpy`) |
| No RViz in the dev image | `numbat-dev:jazzy` has no `rviz2` | home evidence drawn headless (top-down + reprojection); the RViz config is checked Friday on the laptop |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Markers inside `numbat_target_memory` | new `numbat_viz` package | one node, same message owner, no new package | — |
| Replay check by reprojection into other frames | RViz screenshot only | checks the whole odom/TF/depth chain without ground-truth positions | — |

### Adjustments
- None to requirements. Open for #46: eraser duplicates (merge distance vs odom drift), size from mask + depth.

### Evidence
- `reports/assets/204/replay-layoutB-reproject.jpg`, `reports/assets/204/replay-layoutB-topdown.png`
- Tests: `numbat_target_memory/test/test_markers.py` (5).
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy` + `onnxruntime` (CPU), bag `2026-12-08_22-58-58-test-bright-lightfloor-layoutB`, pilot YOLO11n-seg b1 (ONNX 640, conf 0.25).

### Report-ready summary
We added a marker node that shows every remembered object on the map with its class, target box and state, and one launch file where the detector model is a single argument. Replaying a recorded test session through the pilot model put 7 confirmed objects on the map with 1–5 cm spread; projected back into camera frames from other robot poses, the screwdriver, eraser and glue stick markers land on the real objects. The extra markers come from the pilot model's colour confusion (purple cube read as glue stick), not from the mapping chain.

### Follow-ups
- Friday (#208): camera mount on the real robot (robot description or a static TF), markers on the real 3 × 3 m map, error in cm for 3 objects, RViz screenshot.
- Check that the Jetson image has `ultralytics` (pytorch backend) or `onnxruntime`; else use TensorRT.
