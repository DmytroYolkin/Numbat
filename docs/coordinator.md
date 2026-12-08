# Coordinator state machine

Implementation: [`ros2_ws/src/numbat_coordinator`](../ros2_ws/src/numbat_coordinator) (#67).
Spec: context/01 §3.2 (commands), §6 (phases 0–6), §11.2 (safety); CTL-01/02/04, SAF-03/04.

## Task state (`TaskStatus.state`)

```mermaid
stateDiagram-v2
  [*] --> idle
  idle --> running: collect / sort (accepted)
  running --> pausing: pause, or control page silent 3 s (SAF-03)
  pausing --> paused: motion goals ended AND odometry says base stopped (CTL-04)
  running --> paused: uncertain pick, place not verified, localisation / navigation error (last_error set)
  paused --> running: continue (fresh localisation + camera check, same phase restarts)
  paused --> running: collect / sort = new task replaces the paused one (held object → own box first)
  running --> stopping: stop
  paused --> stopping: stop
  stopping --> paused: pause (stop flag kept)
  stopping --> idle: home reached, report sent (stopped_by_user); contact loss does not pause the return home
  running --> idle: phase 6 done, report sent
```

`collect`/`sort` while running, pausing or stopping → **busy**. A repeated `command_id` → **duplicate**
(ignored). Pause/Continue/Stop must name the current `task_id`, else **rejected** (late or stale command, CTL-02).

## Phases inside a task (`TaskStatus.phase`)

```mermaid
flowchart LR
  P1["1 · Where am I<br/>localize (AMCL covariance)"] --> P2["2 · Search<br/>confirmed target? else next_lookout → drive → dwell"]
  P2 -- "requested target confirmed<br/>(also interrupts a lookout drive)" --> P3["3 · Approach<br/>approach_pose(attempt) → drive"]
  P3 --> P4["4 · Pick<br/>manipulate look_pose → manipulate pick<br/>(base stopped, YOLO paused)"]
  P4 -- "look pose or pick failed: attempted +1,<br/>re-park attempt 1, 2" --> P3
  P4 -- "3rd failure" --> U["target unresolved"] --> P1
  P4 -- success --> P5["5 · Place<br/>drive to pre-dock → align_station → manipulate place"]
  P5 -- "place verified: target done" --> P1
  P2 -- "has_lookout = false" --> P6["6 · Return<br/>drive home pre-dock → align home → report"]
```

### Look pose before the pick (#144, DEC-018 §9)

The demonstrations start from a look pose (`docs/vla-scripted-collection.md` §4 step 2), so the deployed pick
does too. In phase 4, before `manipulate(pick)`:

1. The coordinator sends `manipulate` with primitive `look_pose` for the target's **latest** position in
   `target_memory` (map frame).
2. The node turns it into joints with `numbat_kinematics.look.LookPlanner`, the same function the scripted
   expert (#140) uses. It takes the robot pose from TF (`map → base_footprint`), the mount from #134 and the
   top-down IK (#138). The TCP goes `arm.look_pose.tcp_height_m` (0.12 m, proposal) above the target's floor
   point, with the gripper pointing down, the fingers' x axis along the target bearing (`gripper_yaw_deg`), and
   J1 aimed at the target. The joints go out in `Manipulate.Goal.joint_positions`.
3. `vla_adapter` sends them to the arm driver as one `arm/joint_targets` trajectory with the gripper open, so
   the driver's joint, workspace and interlock guards apply. The goal succeeds when `/joint_states` is within
   0.03 rad of the targets.
4. Only then does `manipulate(pick)` start.

If there is no look pose, the attempt counts as failed: the target is out of reach or too close, there is no
TF, the calibration is TBD, or the goal fails. The cause is `look_pose`, the target becomes `attempted +1` and
the robot re-parks from another side, exactly as after a failed pick. An `uncertain` look pose pauses with an
error. After Continue in phase 4 the look pose runs again before the pick. Place is unchanged: after
`align_station` the arm is in carry pose, which is how a place episode starts.

## Interlocks

| Rule | How |
|---|---|
| Base locked while the arm moves (SAF-04) | `/interlock/base_stopped` is false only while a `drive` or `align` goal runs; `manipulate` starts only after it is true again |
| Arm in carry pose while driving (SAF-04) | `arm/carry_pose` before every drive |
| One wheel owner (§10.4) | `navigate_to_pose` and `align_station` are sequential operations, never concurrent |
| YOLO paused in phases 4–5 (§8.1) | `yolo_seg/set_paused` true on entering 4/5, false on entering 1–3 |
| Pause | Running drive/align/manipulate goal cancelled; status `pausing` → `paused` after the goal ended and `|v| < 0.02 m/s` on `odom` |
| Stop | Goal cancelled, carry pose (held object kept), drive home, align, report |
