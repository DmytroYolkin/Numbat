# numbat_bringup

One launch file per layer (DEL-01, context/01 §10.5) plus the full stack (#68).

```bash
ros2 launch numbat_bringup drivers.launch.py mock:=true        # one layer
ros2 launch numbat_bringup bringup.launch.py mock:=true        # all six layers
ros2 launch numbat_bringup bringup.launch.py mock:=true manipulation:=false   # leave one out

./tools/lab_up.sh --mock perception                            # same through the lab bring-up script
./tools/lab_up.sh --mock --scenario failed_pick bringup
```

**`mock:=true`** runs every layer without a robot: `numbat_mock` stands in for the hardware, and the repo's own nodes run on top.
**`mock:=false`** (robot, the default) **fails closed** with an error for now. The robot bring-up is not verified yet: the `odom → base_footprint` owner is still open (#32, NAV-01, DEC-004), and no layer has been started on the robot.

## Layers

| Layer | Robot (context/01 §10.3) | `mock:=true` |
|---|---|---|
| `drivers` | LIMO base, LiDAR, base camera, wrist camera | `mock_base` (also stands in for AMCL's `map → odom` and Nav2's `navigate_to_pose`), `camera_replay`, `wrist_camera_replay` |
| `localization` | map server + AMCL (+ EKF, #32) | `map_server` with the `numbat_nav` test arena map + `lifecycle_manager_localization` |
| `navigation` | Nav2 + `search_planner` + `approach_planner` (+ `station_align`, #30) | `search_planner`, `approach_planner` (navigation itself from `mock_base`) |
| `perception` | `yolo_seg` + `target_memory` | the same nodes; `yolo_seg` with `backend: mock` |
| `manipulation` | `arm_driver` + `vla_adapter` + `vla_policy` process | `mock_arm` (joint states, `arm/carry_pose`; its own `manipulate` moved to `mock_arm/manipulate`), `vla_policy` dummy process, `vla_adapter` serving `manipulate` |
| `control` | `rosbridge` + `coordinator` + `metrics` | `mock_control_link` (the laptop server's heartbeat), `coordinator` (`require_localization: false`), `metrics` (`fake_tegrastats`), `rosbridge_websocket` |

The laptop control server (`laptop/`) is not a ROS node. It connects to `rosbridge_websocket` on `rosbridge_port`.

## Arguments

| Argument | Default | Meaning |
|---|---|---|
| `mock` | `false` | see above |
| `config_dir` | empty | folder with `objects.yaml` etc. Empty means `$NUMBAT_CONFIG_DIR`, else the repo's `config/` |
| `scenario`, `scenario_file` | `nominal`, empty | `numbat_mock` scenario for every mock node (`share/numbat_mock/config/scenarios`) |
| `log_level` | `info` | log level of every node |
| `camera_source`, `camera_path` | `synthetic`, empty | base-camera stand-in: `synthetic`, or a `folder` / `bag` to replay |
| `wrist_camera` | `true` | also start the wrist camera |
| `map` | empty | map yaml; empty means the `numbat_nav` test arena map |
| `pick_zone_override` | empty | `approach_planner` pick zone `[x0, y0, x1, y1, ...]` (m), only while `robot.yaml arm.pick_zone_polygon_m` is TBD (#21) |
| `fallback_range_m` | `0.0` | `search_planner` range (m) where `models.yaml detection_range_m` is TBD |
| `policy`, `policy_endpoint` | `dummy`, `unix:///tmp/numbat_vla.sock` | `vla_policy --policy` and the adapter ↔ policy IPC endpoint |
| `control_link` | `true` | `mock:=true` only: start `mock_control_link`; pass `control_link:=false` when the real laptop server (`numbat-control`) is connected so mock heartbeats do not mask SAF-03 contact loss |
| `rosbridge`, `rosbridge_port` | `true`, `9090` | start `rosbridge_websocket` and its port |
| `drivers` … `control` | `true` | `bringup.launch.py` only: start that layer |

**TBD values are never filled in here (DEC-010).** While `arena.yaml` docking poses (#11), the pick zone (#21) or the detection ranges are TBD, three nodes stop at start with their `TBD` error: `coordinator`, `approach_planner` and `search_planner`. Pass `config_dir` (a copy of `config/` with test docking poses), `pick_zone_override` and `fallback_range_m` to run them on mocks. `test/test_launch.py` passes the values the package tests already use.

## Domain, QoS, parameters

- **`ROS_DOMAIN_ID` (G-15):** set it to the robot's domain before launching. `tools/lab_up.sh` refuses to run without it in the lab container. In the dev container and on a laptop with `--mock`, any domain works; tests pick a random one.
- **QoS:** every node uses the profiles in [`docs/topics.md`](../../../docs/topics.md); the launch files change none of them.
- **Parameters:** object, box, arena and robot data come from `config/` through `numbat_config` (DEC-010). The launch files hold only topic names, node names and mock switches.
- The launch files find the repo through the `--symlink-install` build (lab rule) or `$NUMBAT_REPO_ROOT`. The manipulation layer needs it to start `vla/policy`.

## Tests

`test/test_launch.py` (colcon test, CI job `ros`):
- robot mode fails closed for every launch file;
- each layer starts alone and starts no other layer's nodes;
- the full stack starts, and one layer can be left out;
- one interface per layer is used as a client would: camera and odom topics, `/map`, planner services, perception services, the `manipulate` action, `/task_status` and `/metrics`.
