# numbat_vla_adapter (#55)

The ROS side of the VLA (SYS-03, VLA-04, context/01 §8.3, §10.3). The node `vla_adapter` serves the
`manipulate` action for `pick` and `place`. It sends observations to the policy process (`vla/policy`) over
local IPC and publishes the replies as timestamped `ActionChunk` messages. The arm driver executes them,
and the chunk guards (#56) check them first. The package has no ML dependencies;
`tools/tests/test_vla_isolation.py` checks this.

```bash
numbat-vla-policy --policy dummy &                 # VLA environment (or the dummy, anywhere)
ros2 run numbat_vla_adapter vla_adapter            # ROS environment
```

## Behaviour

| Goal | What happens |
|---|---|
| `pick` / `place` | Requires `/interlock/base_stopped` = true (SAF-04). The observation is the latest wrist image (and the base image if `use_base_image`), joint states (6 joints + gripper), and the instruction: from the goal, or from `config/objects.yaml` (`pick_instruction` / `place_instruction`). The reply becomes an `ActionChunk` on `action_chunks` with goal_id, phase (4 or 5), `image_stamp` = capture time of the **oldest** image used, sequence, `inference_ms`, a trajectory (joint1..6, rad; de-normalised from the `robot.yaml` joint limits when the policy reports `units: normalized`) and gripper targets. |
| `carry_pose` | Forwarded to the arm driver's `arm/carry_pose` service. |
| `look_pose` (#144) | `joint_positions` (6 joints, rad) published once on `arm/joint_targets` with the gripper open (`look_pose_duration_s` 2 s); success when `/joint_states` is within `look_pose_tolerance_rad` (0.03) of all six, failure on timeout, cancel, interlock loss, a wrong size or a target outside the joint limits. |

- **Async chunking:** the next request goes out once the remaining time of the current chunk drops below
  `request_ahead_s`, so inference overlaps execution.
- **End:** the episode ends when the policy reports `done`, after the last chunk has played out; the
  policy's outcome is passed through (`success` / `failure` / `uncertain`). It also ends on cancel
  (Pause/Stop; a chunk that arrives after the cancel is never published), on timeout, on interlock loss,
  or on a policy or IPC error.
- **Active goal (#56):** `vla/active_goal` (`std_msgs/String`, LATCHED) carries the goal_id of the running
  pick/place, set at goal start. It is cleared to `""` on cancel or failure, and kept after success so the
  arm can finish the last chunk. The arm-side chunk guard executes only chunks of this goal.
- **Logging:** each inference logs image age (capture → request), policy time and adapter overhead.
  Feedback carries `last_image_age_ms`.

Images are subscribed as serialized messages and deserialized only for the frame an inference uses.
This saves Python time per frame, which the IPC thread otherwise competes with for the GIL (see
reports/55).

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `endpoint` | `unix:///tmp/numbat_vla.sock` | policy socket (`tcp://127.0.0.1:<port>` across containers) |
| `request_timeout_s` | 10.0 | per IPC request |
| `wrist_topic` / `base_topic` / `use_base_image` | `wrist_camera/image_raw` / `camera/color/image_raw` / false | image inputs (rgb8 or bgr8) |
| `joint_names` / `gripper_joint` | joint1..joint6 / gripper | names in `/joint_states` |
| `request_ahead_s` | 0.2 | ask for the next chunk when the current one has less than this left |
| `observation_timeout_s` | 2.0 | wait for the first wrist image and joint state |
| `default_timeout_s` | 60.0 | used when the goal's `timeout_s` is 0 |
| `config_dir` | `$NUMBAT_CONFIG_DIR` or repo `config/` | objects.yaml (instructions), robot.yaml (joint limits) |

## Tests

`colcon test --packages-select numbat_vla_adapter` (19 tests):

- **Adapter against the dummy policy over a real Unix socket:** chunk content and stamps, config
  instructions, async request lead, outcome pass-through, interlock, cancel, policy down or failing,
  timeout, carry pose, image conversion, de-normalisation.
- **Mock-stack round trip:** numbat_mock camera_replay as the wrist camera, MockArm joint states and
  carry pose, the dummy policy in its own process. Includes the delayed-camera scenario (image age logged
  at ≥ 300 ms).

Overhead benchmark: `reports/assets/55/bench_adapter.py`.
