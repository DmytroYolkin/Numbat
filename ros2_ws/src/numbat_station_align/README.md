# numbat_station_align

AprilTag-based station docking controller (`station_align` node, `#30`, `NAV-12`).

- Serves the `align_station` action (`numbat_interfaces/action/AlignStation`).
- Subscribes to `/tag_detections` (`apriltag_msgs/msg/AprilTagDetectionArray`) and `/camera/color/camera_info` (`sensor_msgs/msg/CameraInfo`), with TF2 fallback.
- Publishes `geometry_msgs/msg/Twist` to `/cmd_vel_smoothed` at `20 Hz` (`< 0.5 s` safety-layer timeout) **only while an `AlignStation` goal is active** (single wheel owner, `|v_x| ≤ 0.3 m/s` from `config/robot.yaml`).
- Reads station definitions, tag family/size, and docking tolerances (`≤ 0.02 m`, `≤ 3°`) from `config/arena.yaml` and `config/robot.yaml` via `numbat_config` (`DEC-010`).
