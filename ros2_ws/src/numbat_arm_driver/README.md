# numbat_arm_driver (#17)

A single ROS node owns serial, publishes six joints plus normalized gripper state,
executes guarded joint targets and offers record/replay and deadman jogging. Default
backend: **mock**, with no serial device access. Do not run alongside another arm
owner (`numbat_mock/mock_arm` or a vendor driver) on the same topics/device.

## Build and run without hardware

The shared Python configuration loader lives outside colcon. Install it in the same
Python environment used by ROS before running the node:

```bash
pip install --no-build-isolation -e config
docker compose run --rm dev colcon build --packages-up-to numbat_arm_driver
docker compose run --rm dev bash -c 'colcon test --packages-select numbat_arm_driver && colcon test-result --verbose'
```

Inside the dev container shell, from `/group/ws` (install config **inside** this
container too; installing on the host does not install it in a new container):

```bash
pip install --no-build-isolation -e src/numbat/config
source install/setup.bash
ros2 run numbat_arm_driver arm_driver --ros-args \
  -p config_dir:=/group/ws/src/numbat/config -p backend:=mock -p joint_state_rate_hz:=20.0
```

Colcon tests make the repo config loader importable via their test fixture; runtime
requires the explicit install above. Mock mode uses labeled synthetic bounds/FK in
memory, never writes them into `config/robot.yaml`, and keeps a TBD carry pose rejected.

## Interfaces and ownership

| Interface | Type | Behavior |
|---|---|---|
| `joint_states` | `sensor_msgs/JointState` | `joint1`…`joint6` radians, then `gripper` open fraction 0..1; reliable; configurable 10..100 Hz, default 20 |
| `interlock/base_stopped` | `std_msgs/Bool` | Reliable/transient-local; motion refused until explicitly true; false cancels/stops active motion |
| `arm/joint_targets` | `trajectory_msgs/JointTrajectory` | Manual/replay position targets; exact six joint names then `gripper`; no velocity/effort fields |
| `arm/joy` | `sensor_msgs/Joy` | Six mapped axes and held deadman button; release cancels; all movements use the same guards |
| `action_chunks` | `numbat_interfaces/ActionChunk` | Refused unless a guard plugin is set (`chunk_guard_provider:=numbat_chunk_guard.plugin:guard`, #56); validates joint order, phase, sequence and image age; chunks arriving while one runs wait in a FIFO of `chunk_queue_depth` (default 2) |
| `arm/carry_pose` | `std_srvs/Trigger` | Execute configured carry pose while preserving gripper; fail if TBD/interlock/guards reject |
| `arm/manipulate` | `numbat_interfaces/Manipulate` | Local carry primitive with result; pick/place returns `uncertain` without moving |

The existing global `manipulate` action remains owned by `vla_adapter` as specified in
`docs/topics.md`. The namespaced driver action is a low-level integration endpoint;
it does not claim policy inference, grasp verification or successful sorting. It does
not replace coordinator task/goal lifecycle. Final integration with #56/#57 must be
reviewed with those owners. These new manual/debug interfaces are scoped to this package.

`time_from_start` is the software target **dispatch schedule**. It is not proof the
serial firmware reaches every target at that instant. Point intervals cannot exceed
the configured command rate, and separate jog requests share that rate limit. Late
points are stopped/rejected instead of burst-dispatched. Final success requires
feedback within one degree and 0.02 gripper fraction (implementation tolerances;
validate against hardware, not project success metrics). Serial delay can limit the
actual state/control rates; only mock publication has been measured here.

## Guards and results

- Whole-plan joint limits and workspace checks run before the first serial write.
  Checks run again against feedback before each target. Joint-space segments are
  sampled at no more than five-degree increments through the FK callback.
- Workspace checks constrain the **tool point** in `base_footprint`, not the complete
  swept robot geometry. They do not prove self-collision freedom or replace #56's
  collision, current-goal/phase and stale-chunk guards.
- Missing/non-numeric workspace bounds or missing FK are rejected. There is no
  permissive interpretation of `TBD`. False/unknown base interlock blocks motion.
- The base interlock is latched/on-change, matching the existing topic contract.
  This implementation does not invent a heartbeat timeout; coordinator/liveliness
  and task lifecycle validation remain integration work before physical deployment.
- Serial/guard failures stop execution; communication faults during motion latch
  until restart. Missing final feedback produces `uncertain`, never success based
  solely on a successful write. These outcomes do not verify object manipulation.

`chunk_guard_provider:=package.module:function` must be a trusted callable
`guard(ActionChunk, now_ros_ns) -> bool`, returning exactly `True` only for the current
authorized goal/phase and all #56 conditions. No provider means no VLA chunk execution,
including in mock mode. If the provider has `attach(node)`, the driver calls it once and
uses the returned guard (the #56 plugin subscribes to `task_status` and `vla/active_goal`
this way).

Chunk checks (#56, VLA-04/05/06):

- **On arrival and when a queued chunk starts:** image age 0–500 ms
  (`timing.image_age_reject_ms`) plus the full guard.
- **Before every dispatched point:** the guard's `authorised()` (goal, phase, task state;
  no age). A chunk that started with a fresh image therefore runs to its end, while a
  Pause, Stop, phase change or goal change still stops it at the next point.
- **Discarding the queue:** `clear_chunk_queue(reason)` discards queued chunks; the guard
  calls it on those changes, and the driver calls it on interlock loss.
- **Logging:** every refused, discarded or stopped chunk is logged as
  `Action chunk rejected: <goal>#<seq>: <reason>` and kept in `chunk_rejects`.

## Record, replay and jog

In a sourced ROS shell with the driver running:

```bash
ros2 run numbat_arm_driver arm_record_replay record /tmp/new-motion.json --duration 5
ros2 run numbat_arm_driver arm_record_replay replay /tmp/new-motion.json
```

Recording samples `joint_states` with original increasing stamps. JSON carries schema
version, joint order, radians, open fraction and relative seconds; existing files are
not overwritten. Replay submits one request to `arm/joint_targets`; inspect driver
logs for rejection/completion. Transport acknowledgement is not execution success.
Ensure the replay duration fits `timeout_s` (default 10 s) and the base-stopped
interlock is true. Every replay passes the ordinary motion guards again.

Gamepad hook: remap a standard `joy` publisher to `arm/joy`, configure six `joy_axes`
and `deadman_button` (default 0), and set bounded `jog_step_rad` (default 0.02, <=0.1).
Missing axes/buttons and non-normalized values are rejected. This is the #57 hook,
not a validated physical teleoperation setup.

## Physical integration gate (not performed)

Hardware startup requires all of:

- `backend:=hardware` and explicit `enable_hardware_motion:=true`;
- measured port and baud in `config/robot.yaml` (no auto-discovery);
- measured numeric workspace bounds plus trusted `fk_provider:=module:function`,
  `fk(joints_rad) -> (x_m,y_m,z_m)` calibrated into `base_footprint`;
- distinct measured `gripper_open_value` and `gripper_closed_value` in 0..100. No
  assumption about which endpoint opens the installed gripper;
- `numbat-config` and the hardware's compatible `pymycobot` installed in the ROS
  environment. The adapter uses the MyCobot280 adaptive-gripper API; verify actual
  gripper type, firmware/API version and endpoint calibration before connection.

The adapter serial timeout is 0.1 s per vendor request; firmware retries/USB overhead
can be longer. It converts radians to vendor degrees and maps calibrated gripper
values. Vendor implementation/semantics were inspected, but **no physical hardware
or real pymycobot serial session was tested**. Record hardware/library versions,
timing, measured FK, interpolation behavior and shutdown behavior in #20/#21/#56/#57.
Lab rules still apply: no sudo, group workspace only, an operator next to the power
switch. Do not use sampled tool-point bounds as physical collision certification.

Vendor sources: [MyCobot280 API](https://github.com/elephantrobotics/pymycobot/blob/main/docs/MyCobot_280_en.md),
[serial implementation](https://github.com/elephantrobotics/pymycobot/blob/main/pymycobot/mycobot280.py).
