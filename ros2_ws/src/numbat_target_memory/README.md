# numbat_target_memory (#28, NAV-06)

Keeps every detected object's map position, class, state and attempts, also inside the 0.3 m depth blind
zone (context/01 §6 phases 2–4).

```bash
ros2 run numbat_target_memory target_memory
ros2 service call /target_memory/update numbat_interfaces/srv/UpdateTarget "{target_id: 1, state: attempted, increment_attempts: true}"
ros2 service call /target_memory/reset std_srvs/srv/Trigger
```

| | Topic / service | Type | QoS |
|---|---|---|---|
| in | `detections` | `numbat_interfaces/DetectionArray` | SENSOR |
| in | `camera/depth/image_raw` (aligned to colour; 16UC1 mm or 32FC1 m) | `sensor_msgs/Image` | SENSOR |
| in | `camera/color/camera_info` | `sensor_msgs/CameraInfo` | SENSOR |
| in | TF `map ← <camera optical frame>` at the capture stamp | | |
| out | `targets` (full list on every change) | `numbat_interfaces/TargetArray` | LATCHED |
| srv | `target_memory/update`, `target_memory/reset` | `UpdateTarget`, `Trigger` | |

**Per detection:** depth frame closest to the capture stamp (≤ `depth_sync_tolerance_s`); median depth of
the mask pixels with depth in 0.3–3 m (`robot.yaml sensors.depth`); mask centroid back-projected and
transformed to `map` at the capture time; longest side from the mask's 3D points (small blocks, PER-06).
Fewer than `min_mask_pixels` valid depths (blind zone, floor-only mask) → no observation.

**States:** a candidate becomes `confirmed` after `confirm_frames` observations within `confirm_window_s`
and is forgotten after `candidate_timeout_s` without observations (PER-04 false targets). Confirmed,
attempted, done and unresolved targets are never forgotten. The coordinator sets attempted (+1),
done and unresolved through `update`; an attempted target's position is frozen (the remembered position
is what the robot drives to). Observations join the nearest target of the same class within
`merge_distance_m`; targets that drift together are merged (older ID kept). `reset` clears all; IDs keep
increasing so an old ID never names a new target.

| Parameter | Default | Why |
|---|---|---|
| `confirm_frames` / `confirm_window_s` | 3 / 2.0 s | PER-03: confirmed within 2 s; 3 frames ≈ 0.3 s at 10 Hz |
| `merge_distance_m` | 0.10 | Objects ≤ 120 mm; PER-05 position tolerance 30 mm |
| `candidate_timeout_s` | 3.0 | A single false frame disappears; tuned in #46 (PER-04) |
| `depth_sync_tolerance_s` | 0.05 | Depth at 30 Hz = 33 ms apart |

All are starting values; #46 measures PER-03/04/05 on the robot and tunes them.

## Objects on the map (#204)

`target_markers` turns `targets` into `targets/markers` (`visualization_msgs/MarkerArray`, LATCHED): on every
change a `DELETEALL`, then per target a body (colour = class, faded = candidate, grey = done), a 2σ spread
ring and a label `#id class → box N · state · obs [· fails] [· size]`; plus the stations from
`config/arena.yaml` that have a measured pose (box 4 in blue). Colour is only for people.

```bash
# robot: camera driver + map (AMCL or SLAM) already running
ros2 launch numbat_target_memory objects_on_map.launch.py rviz:=true
# other model: only the weights (and the backend for .onnx / .engine)
ros2 launch numbat_target_memory objects_on_map.launch.py weights:=~/numbat_models/<new>.pt
ros2 launch numbat_target_memory objects_on_map.launch.py backend:=tensorrt weights:=~/numbat_models/<new>.engine
# home: replay a #43 capture bag (static map → odom, camera mount from the #43 floor fit)
ros2 launch numbat_target_memory objects_on_map.launch.py bag:=<capture>/bag backend:=onnx weights:=best.onnx
```

Pilot model on the Jetson (#44, PR #202), from the laptop:

```bash
ssh <robot> mkdir -p numbat_models
scp robot-captures/label-43-batch1/runs/yolo11n-seg-b1/weights/best.pt <robot>:numbat_models/yolo11n-seg-b1.pt
# optional, on the Jetson (TensorRT FP16; then backend:=tensorrt):
yolo export model=~/numbat_models/yolo11n-seg-b1.pt format=engine half=True imgsz=640
```

`rviz/numbat_map.rviz`: map, costmaps, robot model, TF, `/scan`, Nav2 plan and goal, `targets/markers`,
base camera; fixed frame `map`, top-down view centred on the 3 × 3 m arena.
