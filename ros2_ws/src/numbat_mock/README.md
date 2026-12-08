# numbat_mock

Mock robot for laptops and CI (#6): run the software stack without the robot.

```bash
docker compose run --rm mock                              # build + launch, nominal scenario
docker compose run --rm -e SCENARIO=failed_pick mock      # pick a scenario
ros2 launch numbat_mock mock_robot.launch.py scenario:=nav_abort camera_source:=bag camera_path:=/data/bag1
ros2 param set /mock_arm fail_picks 2                     # switch behaviour while running
```

| Node | Provides (names as in [docs/topics.md](../../../docs/topics.md)) | Switches (ROS parameters) |
|---|---|---|
| `mock_base` | `/odom`, TF `map → odom → base_footprint → base_link` (+ `laser`, `camera_link`, `imu`), `/battery_state`, action `navigate_to_pose` (drives to the goal at `nav_speed_mps`) | `nav_outcome` succeed/abort, `nav_abort_after_s`, `nav_speed_mps`, `nav_extra_delay_s`, start pose, `map_to_odom_*` |
| `mock_arm` | `/joint_states` (6 joints + `gripper`, 20 Hz), action `manipulate` (incl. `look_pose`), service `arm/carry_pose`, topic `arm/joint_targets` (moves to the last point, #144); listens to `/interlock/base_stopped` | `fail_picks`, `pick_outcome` / `place_outcome` success/failure/uncertain, `manipulate_duration_s`, `require_base_stopped` |
| `camera_replay` | `/camera/color/image_raw`, `/camera/depth/image_raw` (16UC1, mm), `/camera/color/camera_info` | `source` synthetic/folder/bag, `path`, `restamp` (false = original stamps), `delay_ms`, `rate_hz`, `playback_rate`, `loop` |
| `wrist_camera_replay` | `/wrist_camera/image_raw`, `/wrist_camera/camera_info` | same as `camera_replay` |
| `mock_control_link` | `/control_heartbeat` (2 Hz) | `disconnect_after_s`, `reconnect_after_s`, `connected` |
| `fake_tegrastats` (CLI, not a node) | tegrastats-format lines on stdout | `--profile idle/load/ramp`, `--interval`, `--replay <log>` |

**Scenarios** ([`config/scenarios/`](config/scenarios/)): `nominal`, `failed_pick`, `uncertain_pick`, `nav_abort`, `delayed_images` (600 ms > 500 ms limit), `disconnect` (heartbeat off 5–15 s), `arm_interlock`. A scenario is a ROS parameter file with only the overrides; add one by adding a file.

**Camera folder layout:** `<path>/color/<stamp_ns>.png|jpg`, optional `<path>/depth/<stamp_ns>.png` (16-bit, mm) and `<path>/stamps.csv` (`file,stamp_ns`). **Bags:** any rosbag2 (mcap/sqlite3) with `sensor_msgs/Image` on the colour/depth topics.

**Fake tegrastats with the benchmark harness / metrics node:**
`python3 -m numbat_bench run ... --tegrastats-cmd "ros2 run numbat_mock fake_tegrastats --interval 100 --profile load"`

All values (poses, joint angles, frame offsets, power) are **mock values, not measurements**.
