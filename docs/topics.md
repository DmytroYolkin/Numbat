# Topics, actions, services and QoS

Contract between the three tracks (#4; context/01 §10.2–§10.4, CTL-02, G-14). Message definitions: [`ros2_ws/src/numbat_interfaces`](../ros2_ws/src/numbat_interfaces). Changing a row or a message needs a review from one member of each track.

The mock robot (`numbat_mock`, #6) provides the driver, navigation and arm side of this table on a laptop.

Driver topic names (camera, LiDAR, base, wrist camera) are the expected defaults. **They are confirmed on the robot in EC-06 (#19)** and then fixed here. Nodes take every topic name as a parameter, so a different driver name only changes a launch file.

## QoS profiles

| Profile | Reliability | Durability | History | Used for |
|---|---|---|---|---|
| `SENSOR` | best effort | volatile | keep last 5 | Sensor streams: images, scans, detections (rclcpp/rclpy `SensorDataQoS`) |
| `RELIABLE` | reliable | volatile | keep last 10 | Commands, action chunks, odometry, joint states, metrics |
| `LATCHED` | reliable | transient local | keep last 1 | State that a late subscriber must get at once: task status, targets, interlock, map |
| `TF` | standard `tf2_ros` profiles | | | `/tf` (reliable, keep last 100), `/tf_static` (reliable, transient local) |

Compatibility rules:
- A **best-effort subscriber** matches every publisher. A **reliable subscriber gets nothing from a best-effort publisher**. So our own subscribers to sensor streams use `SENSOR`.
- Publishers we write for streams that third-party nodes read (e.g. `/joint_states` → `robot_state_publisher`) use `RELIABLE`.
- rosbridge publishes reliable by default. The coordinator subscribes `RELIABLE` to `/task_command`.

## Nodes (context/01 §10.3)

| Node | Track | Issue | Process / where |
|---|---|---|---|
| `rosbridge` (rosbridge_server) | C | #49 | Jazzy container, robot |
| `coordinator` | C | #67 | robot |
| `localization`: `ekf_filter_node` (robot_localization) + `amcl` | B | #25, #32, #33 | robot |
| `nav2`: planner, controller, costmaps, `collision_monitor`, `bt_navigator`, `map_server` | B | #25 | robot |
| `search_planner` | B | #27 | robot |
| `approach_planner` (approach-pose selection) | B | #29 | robot |
| `yolo_seg` | C | #41 | robot (GPU) |
| `target_memory` | B | #28 | robot |
| `station_align` (+ `apriltag_ros`) | B | #30 | robot |
| `vla_policy` (separate VLA env) + `vla_adapter` (ROS side) | A | #55, #56 | robot (GPU) |
| `arm_driver` | A | #17 | robot |
| `metrics` | C | #69 | robot |
| Drivers: base (LIMO), LiDAR, Orbbec camera, wrist camera, `robot_state_publisher` | B / A | #19, #22 | robot |

## Topics

| Topic | Type | Publisher | Subscribers | Rate | QoS |
|---|---|---|---|---|---|
| `/task_command` | `numbat_interfaces/msg/TaskCommand` | rosbridge (laptop control server, #49) | coordinator | on demand | `RELIABLE` |
| `/task_status` | `numbat_interfaces/msg/TaskStatus` | coordinator | rosbridge (control page, dashboard), metrics, arm_driver (chunk guards, #56) | on change + ≥ 1 Hz | `LATCHED` |
| `/task_report` | `numbat_interfaces/msg/TaskReport` | coordinator | rosbridge (control page) | end of task | `LATCHED` |
| `/control_heartbeat` | `std_msgs/msg/Header` | rosbridge (control server relays pings from open control pages, #126; none without a page) | coordinator (3 s silence → pause, SAF-03) | 2 Hz | `SENSOR` |
| `/scan` | `sensor_msgs/msg/LaserScan` | LiDAR driver | amcl, nav2 costmaps, slam_toolbox (mapping) | 6–12 Hz | `SENSOR` |
| `/odom` | `nav_msgs/msg/Odometry` | base driver | ekf_filter_node | driver rate (EC-06) | `RELIABLE` (sub: `SENSOR`) |
| `/imu` | `sensor_msgs/msg/Imu` | base driver | ekf_filter_node | driver rate (EC-06) | `SENSOR` |
| `/battery_state` | `sensor_msgs/msg/BatteryState` | base driver | coordinator (status: battery), metrics | 1 Hz | `SENSOR` |
| `/odometry/filtered` | `nav_msgs/msg/Odometry` | ekf_filter_node | nav2, coordinator, metrics | ≥ 30 Hz (NAV-01) | `RELIABLE` |
| `/amcl_pose` | `geometry_msgs/msg/PoseWithCovarianceStamped` | amcl | coordinator (pose confidence, phase 1) | on update | `LATCHED` |
| `/map` | `nav_msgs/msg/OccupancyGrid` | map_server | amcl, nav2 global costmap, search_planner, approach_planner | once (latched) | `LATCHED` |
| `/camera/color/image_raw` | `sensor_msgs/msg/Image` | Orbbec camera driver | yolo_seg, apriltag_ros, numbat_recording | 30 Hz | `SENSOR` |
| `/camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` | Orbbec camera driver | apriltag_ros, target_memory | 30 Hz | `SENSOR` |
| `/camera/depth/image_raw` | `sensor_msgs/msg/Image` (aligned to colour) | Orbbec camera driver | target_memory | 30 Hz | `SENSOR` |
| `/camera/depth/points` | `sensor_msgs/msg/PointCloud2` | Orbbec camera driver | nav2 costmaps (depth obstacle layer, NAV-09) | 30 Hz (or throttled) | `SENSOR` |
| `/capture/color/image_raw`, `/capture/depth/image_raw`, `/capture/color/camera_info` | `sensor_msgs/msg/Image`, `sensor_msgs/msg/Image`, `sensor_msgs/msg/CameraInfo` (same bytes as the `/camera/...` messages) | frame_capture (`numbat_capture`, only while `tools/record_frames.sh` / `--max-rate` records) | rosbag2 (dataset capture, #39 / #43) | ≤ `max_rate_hz` (1 Hz); the three share one stamp | `RELIABLE` |
| `/wrist_camera/image_raw` | `sensor_msgs/msg/Image` | wrist camera driver (#22) | vla_adapter, numbat_recording | 30 Hz | `SENSOR` |
| `/detections` | `numbat_interfaces/msg/DetectionArray` | yolo_seg | target_memory, metrics | ≤ 10 Hz; 0 Hz while paused (phases 4–5) | `SENSOR` |
| `/targets` | `numbat_interfaces/msg/TargetArray` | target_memory | coordinator, search_planner, approach_planner, metrics | on change | `LATCHED` |
| `/tag_detections` | `apriltag_msgs/msg/AprilTagDetectionArray` | apriltag_ros | station_align | camera rate | `SENSOR` |
| `/cmd_vel_nav` | `geometry_msgs/msg/Twist` | nav2 controller | velocity smoother | 20 Hz (NAV-08) | `RELIABLE` |
| `/cmd_vel_smoothed` | `geometry_msgs/msg/Twist` | velocity smoother; **station_align only while an AlignStation goal is active** | collision_monitor | 20 Hz | `RELIABLE` |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | collision_monitor (single owner of the wheels, §10.4) | base driver | 20 Hz (> 2 Hz lab timeout, G-10) | `RELIABLE` |
| `/joint_states` | `sensor_msgs/msg/JointState` (6 joints + `gripper` 0..1) | arm_driver | robot_state_publisher, vla_adapter, metrics | ≥ 10 Hz (EC-04) | `RELIABLE` (sub: `SENSOR`) |
| `/action_chunks` | `numbat_interfaces/msg/ActionChunk` | vla_adapter | arm_driver (chunk guards, #56) | per chunk (≈ 1–5 Hz) | `RELIABLE` |
| `/arm/joint_targets` | `trajectory_msgs/msg/JointTrajectory` (`joint1`…`joint6` + `gripper` 0..1) | vla_adapter (`look_pose`, #144), scripted expert (#140), `tools` replay | arm_driver (joint, workspace and interlock guards), mock_arm | per command | `RELIABLE` |
| `/recording/action_label` | `sensor_msgs/msg/JointState` (6 joints + `gripper` 0..1) | session_runner (#142) | numbat_recording (`action_source=label`, #143) | ≥ 10 Hz | `RELIABLE` |
| `/vla/active_goal` | `std_msgs/msg/String` (goal_id; `""` = none) | vla_adapter | arm_driver (chunk guards: only chunks of this goal may move the arm, #56) | on change | `LATCHED` |
| `/interlock/base_stopped` | `std_msgs/msg/Bool` | coordinator | arm_driver, vla_adapter (arm moves only when true, SAF-04) | on change | `LATCHED` |
| `/metrics` | `diagnostic_msgs/msg/DiagnosticArray` | metrics | rosbridge (dashboard) | 1–2 Hz | `RELIABLE` |
| `/tf` | `tf2_msgs/msg/TFMessage` | ekf or base driver (`odom → base_footprint`, one owner, #32), amcl (`map → odom`), robot_state_publisher (arm joints) | all | 20–50 Hz | `TF` |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | robot_state_publisher, static publishers (sensors, station frames under `map`) | all | once | `TF` |

`/cmd_vel` chain: one Collision Monitor protects both drivers of the wheels. The coordinator sends an `AlignStation` goal only while Nav2 is idle, so exactly one node publishes `/cmd_vel_smoothed` at any time. *To be confirmed in #25 / #30.*

`/metrics` uses `DiagnosticArray` (key/value per component) so #69 can add values without changing a message. Keys: [numbat_metrics README](../ros2_ws/src/numbat_metrics/README.md).

## Actions

| Action | Type | Server | Client | Timeout / notes |
|---|---|---|---|---|
| `navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | nav2 bt_navigator | coordinator | Phases 2, 3, 5, 6 |
| `manipulate` | `numbat_interfaces/action/Manipulate` | vla_adapter | coordinator | Phases 4–5, base stopped. `goal_id` copied into every `ActionChunk`. `carry_pose` handled via `arm/carry_pose`; `look_pose` (#144, before every pick) carries 6 joint targets in `joint_positions`, sent on `arm/joint_targets` with the gripper open; success when `/joint_states` is within 0.03 rad |
| `align_station` | `numbat_interfaces/action/AlignStation` | station_align | coordinator | Phases 5–6; result has the final error (NAV-12: ≤ 0.02 m, 3°) |

Action topics use the ROS 2 defaults (goal/result services reliable, feedback and status reliable).

## Services

| Service | Type | Server | Client |
|---|---|---|---|
| `next_lookout` | `numbat_interfaces/srv/NextLookout` | search_planner | coordinator |
| `approach_pose` | `numbat_interfaces/srv/ApproachPose` | approach_planner | coordinator |
| `target_memory/update` | `numbat_interfaces/srv/UpdateTarget` | target_memory | coordinator |
| `target_memory/reset` | `std_srvs/srv/Trigger` | target_memory | coordinator (new task) |
| `yolo_seg/set_paused` | `std_srvs/srv/SetBool` | yolo_seg | coordinator (pause in phases 4–5, §8.1) |
| `arm/carry_pose` | `std_srvs/srv/Trigger` | arm_driver | vla_adapter, coordinator |
| `recording/start` | `numbat_interfaces/srv/StartRecording` | numbat_recording | session_runner (#142, #143) |
| `recording/stop` | `std_srvs/srv/Trigger` | numbat_recording | session_runner (#142, #143) |
| `recording/discard` | `std_srvs/srv/Trigger` | numbat_recording | session_runner (#142, #143) |

## Rules

- Class names are **strings** from `config/objects.yaml`, never enums in messages (DEC-010).
- Image-derived messages carry the **capture** time: `DetectionArray.header.stamp`, `ActionChunk.image_stamp`. Latency and image age (PER-02, VLA-04) are computed from them.
- Every command (`TaskCommand`) has a unique `command_id` and the `task_id` it applies to (CTL-02).
- Units: SI in messages (m, rad, s) unless the field name says otherwise (`_mm`, `_deg`, `_ms`).
