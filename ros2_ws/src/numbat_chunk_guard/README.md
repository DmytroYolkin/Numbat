# numbat_chunk_guard (#56)

Chunk guards for VLA action chunks (VLA-04/05/06, SAF-04). The package is a plugin for
`numbat_arm_driver`; it has no node of its own:

```bash
ros2 run numbat_arm_driver arm_driver --ros-args -p chunk_guard_provider:=numbat_chunk_guard.plugin:guard
```

**Inputs** (subscribed on the arm driver's node):

| Topic | Type | QoS | From | Meaning |
|---|---|---|---|---|
| `task_status` | `numbat_interfaces/TaskStatus` | LATCHED | coordinator | state + phase |
| `vla/active_goal` | `std_msgs/String` | LATCHED | vla_adapter | goal_id of the running pick/place, `""` = none |

## When a chunk may move the arm

All of these must hold:

| Check | Reject reason (logged) | When it is checked |
|---|---|---|
| Image age 0 … 500 ms (`config/robot.yaml` `timing.image_age_reject_ms`) | `image age 612 ms …` / `image stamp … in the future` | On arrival and at execution start |
| `goal_id` is the active goal | `goal … is not the active goal …` / `no active manipulate goal` | Also before every dispatched point |
| TaskStatus fresh (< 3 s; the coordinator publishes at ≥ 1 Hz) | `no fresh task status from the coordinator` | Also before every point |
| `state == running` | `task pausing` / `paused` / `stopping` / `idle` | Also before every point |
| `chunk.phase == TaskStatus.phase`, and 4 or 5 | `chunk phase 4 != task phase 5` | Also before every point |

**Discarding queued chunks.** The arm driver's queue is cleared (`node.clear_chunk_queue(reason)`) when:

- the task leaves `running` (Pause, Stop);
- the phase changes while running;
- the active goal changes or ends.

The running chunk then stops at its next point, because its authorisation fails. Joint limits, workspace
and the base interlock are checked by the arm driver core on every command (#17).

**Fail closed.** Without `attach` the plugin refuses everything; without a provider the driver refuses
every chunk.

## Tests

`colcon test --packages-select numbat_chunk_guard` (39 tests):

- `test_core.py`: decisions without ROS.
- `test_arm_integration.py`: the real `ArmNode` (mock backend) with the plugin and synthetic stamps:
  - 20 delayed and 20 obsolete chunks;
  - queue discard on Pause, Stop, phase change, goal change and interlock loss;
  - too old at execution start;
  - queue full;
  - joint limit and workspace.

  Set `NUMBAT_GUARD_TABLE=<file>` to write the 40-case table.
- `test_end_to_end.py`: dummy policy → vla_adapter → arm driver with the guard → MockSerial, including
  a Pause mid-pick.
