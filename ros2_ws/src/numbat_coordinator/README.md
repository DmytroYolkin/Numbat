# numbat_coordinator (#67)

Task logic: phases 0–6, Pause / Continue / Stop, interlocks, `/task_status` and `/task_report`.
State diagram and rules: [`docs/coordinator.md`](../../../docs/coordinator.md).

```bash
ros2 run numbat_coordinator coordinator                         # robot: needs station docking poses (arena.yaml, TBD until #11)
ros2 run numbat_coordinator coordinator --ros-args -p config_dir:=/path/to/test_config \
    -p require_localization:=false -p require_camera:=false      # mock stack without AMCL / camera
```

**Structure.** `core.py` is plain Python: the task is a generator that yields operations (`drive`, `align`,
`manipulate`, `carry_pose`, `next_lookout`, `approach_pose`, `target_update`, `target_reset`, `yolo_paused`,
`localize`, `camera_check`, `wait`) and receives their results. `node.py` executes the operations with the
ROS actions and services of [`docs/topics.md`](../../../docs/topics.md) in one single-threaded executor.
Pause and Stop drop the script and cancel the running motion goal; results of dropped operations are ignored.

| Config value | Used for |
|---|---|
| `objects.yaml` classes: `box`, `pick_instruction`, `place_instruction` | Manipulate goals, box per class |
| `arena.yaml` stations: `docking_pose` | Pre-dock drive target (`predock_distance_m` in front) and `align_station` |
| `robot.yaml navigation.max_repark_attempts` (2) | Picks per target = 1 + 2 re-parks, then unresolved |
| `robot.yaml timing.contact_loss_pause_s` (3 s) | Control-page watchdog (SAF-03) |
| `robot.yaml navigation.localization_tolerance` | Phase 1: AMCL position/yaw std limits |
| `robot.yaml arm.look_pose`, `arm.kinematics` (#144) | Look-pose joints before every pick (`numbat_kinematics.look`); TBD → every pick attempt fails with the reason |

Parameters (defaults): `lookout_dwell_s` 1.0, `predock_distance_m` 0.40, `max_nav_failures` 3,
`place_retries` 1, `manipulate_timeout_s` 60, `look_pose_timeout_s` 15, `align_timeout_s` 30, `stopped_speed_mps` 0.02,
`require_localization` true, `require_camera` true, `status_rate_hz` 1.

Missing collaborators: `yolo_seg/set_paused` absent → treated as nothing to pause (warning). Any other
service or action server absent → the operation fails → the coordinator pauses with `last_error`.

Tests: `test/test_scenarios.py` (scenarios on a simulated world, no ROS; the look-pose ones for #144 at the
end) and `test/test_node.py` (numbat_mock base + arm with fakes for #27/#28/#29/#30).
