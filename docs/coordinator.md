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
  P3 --> P4["4 · Pick<br/>manipulate pick (base stopped, YOLO paused)"]
  P4 -- "failure: attempted +1,<br/>re-park attempt 1, 2" --> P3
  P4 -- "3rd failure" --> U["target unresolved"] --> P1
  P4 -- success --> P5["5 · Place<br/>drive to pre-dock → align_station → manipulate place"]
  P5 -- "place verified: target done" --> P1
  P2 -- "has_lookout = false" --> P6["6 · Return<br/>drive home pre-dock → align home → report"]
```

## Interlocks

| Rule | How |
|---|---|
| Base locked while the arm moves (SAF-04) | `/interlock/base_stopped` is false only while a `drive` or `align` goal runs; `manipulate` starts only after it is true again |
| Arm in carry pose while driving (SAF-04) | `arm/carry_pose` before every drive |
| One wheel owner (§10.4) | `navigate_to_pose` and `align_station` are sequential operations, never concurrent |
| YOLO paused in phases 4–5 (§8.1) | `yolo_seg/set_paused` true on entering 4/5, false on entering 1–3 |
| Pause | Running drive/align/manipulate goal cancelled; status `pausing` → `paused` after the goal ended and `|v| < 0.02 m/s` on `odom` |
| Stop | Goal cancelled, carry pose (held object kept), drive home, align, report |
