# #56 — Implement chunk guards (image age, obsolete chunks, joint limits)

| Field | Value |
|---|---|
| Issue | [#56](https://github.com/DmytroYolkin/Numbat/issues/56) |
| PR | See the linked pull request on issue #56 (stacked on #55, PR #117) |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** VLA-04/05/06, SAF-04 (context/01 §8.3, §9.2, §11.2): no outdated or unsafe arm
command ever reaches the arm.
- Tests: 20/20 delayed and 20/20 obsolete chunks rejected (VLA-05).
- Out-of-limit and out-of-workspace commands rejected; queue cleared on Pause, Stop and phase change.
- Every reject logged with its reason.

**Result:** pass. In `pytest` on the mock arm (real `ArmNode`, mock backend, synthetic image stamps):

| Requirement | Result |
|---|---|
| Delayed chunks rejected | **20/20**, with zero arm commands |
| Obsolete chunks rejected | **20/20**, with zero arm commands |
| Out-of-limit chunk | rejected, 0 commands |
| Out-of-workspace chunk | rejected, 0 commands |
| Queued chunks on Pause, Stop, phase change, goal change, interlock loss | discarded in all 5 cases, and the running chunk stopped before its end |

Every reject is logged as `Action chunk rejected: <goal>#<seq>: <reason>`. 39 guard tests, 27 arm-driver
tests and 21 adapter tests pass.

### What we did
- **New package `numbat_chunk_guard`** (ament_python, a plugin for `numbat_arm_driver`, no own node):
  - `core.py` `ChunkGuard` (no ROS) authorises a chunk only if:
    - its image age is 0 … 500 ms (`robot.yaml` `timing.image_age_reject_ms`);
    - goal_id == the active goal;
    - TaskStatus is fresh (< 3 s), with `state == running`;
    - `phase == TaskStatus.phase`, and the phase is 4 or 5.
  - It calls `on_clear(reason)` when the task leaves `running` (Pause, Stop), on a phase change, and when
    the active goal changes or ends.
  - Every reject is recorded with a category and logged with its detail.
  - `plugin.py` provides `guard.attach(node)`. The guard subscribes to `task_status` and
    `vla/active_goal` (both LATCHED) on the driver's node. `__call__` runs the full check;
    `authorised()` runs the check without image age. Unattached, it refuses everything.
- **`numbat_arm_driver` (#17) integration changes** (small, in `node.py`):
  - The provider's `attach(node)` is used when present.
  - **Chunk FIFO** (`chunk_queue_depth`, default 2): chunks that arrive while a chunk runs are queued
    instead of refused as "busy", because the adapter sends the next chunk before the current one ends.
    Each queued chunk is re-checked when it starts: image age **at execution start**.
  - Image age and the full guard run at arrival and at start; only `authorised()` runs before each
    dispatched point (see Errors and fixes).
  - `clear_chunk_queue(reason)` is called by the guard, and by the driver on interlock loss (before the
    running motion is cancelled).
  - Specific reject reasons: driver age check, guard reason, `discarded from queue: …`,
    `at execution start: …`, `stopped during execution: …`, and `arm guard: …` (joint limit, workspace,
    interlock and timeout from the driver core). The `chunk_rejects` list is kept for tests and evidence.
- **`numbat_vla_adapter` (#55):** publishes `vla/active_goal` (`std_msgs/String`, LATCHED). It is set at
  goal start, cleared on cancel or failure, and kept after success so the arm can finish the last chunk.
  2 new tests.
- **`docs/topics.md`:** new row `/vla/active_goal`; arm_driver added as a `/task_status` subscriber.
  READMEs of the arm driver, adapter and guard updated.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | 40-case VLA-05 test on the mock arm ([table](assets/56/forty_case_table.md)) | 20/20 delayed rejected (synthetic age 501–2401 ms; logged age 549–2648 ms); 20/20 obsolete rejected; 0 arm commands | Obsolete cases: 5 old goal_id, 5 wrong phase (task in place), 3 paused, 2 pausing, 3 stopping, 2 goal ended. Logged age is above the synthetic age by the delivery delay on this host (up to ≈ 580 ms). |
| 2 | Queue discard: 2 s chunk running + 2 queued, then each of the 5 triggers | 5/5: both queued chunks discarded, running chunk stopped (< 40 of 40 points sent), arm idle | The reason appears in the guard's clear log and in each chunk's reject |
| 3 | Queued chunk sent with 150 ms image age behind a 1.5 s chunk | Rejected `at execution start: image age ≈ 1650 ms` | VLA-04 is measured at execution start, not at arrival |
| 4 | Joint target 3.01 rad (limit ±165° = 2.88 rad) | Rejected `arm guard: Joint limit exceeded`, 0 commands | Driver core check (#17) |
| 5 | Workspace: chunk → points, driver core with a synthetic box (x ≤ 0.3 m) and FK | `failure: Workspace limit exceeded`, 0 commands | Real bounds are TBD (#21); the driver's mock mode uses a ±1 m box that cannot be reached within the joint limits, so this case runs on the core directly |
| 6 | End to end: dummy policy (process) → vla_adapter (process) → arm driver + guard → MockSerial | Pick 3/3 chunks; ≥ 1 chunk executed in full in every run, usually all 30 points; Pause mid-pick: arm stops, queue empty, no further commands after 1 s | 3/3 runs green after the fixes below |
| 7 | First version: image age re-checked before every point | A valid 10-point (0.5 s) chunk was cut after 8 points (`image age 534 ms`) | Wrong semantics, fixed (see Errors and fixes) |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Valid chunks stopped mid-motion | Image age was part of the per-point re-check, so a chunk aged past 500 ms while running | Age only at arrival and at execution start (as the issue states); per point only `authorised()` (goal, phase, task state) |
| Async chunks refused as "Arm is busy" | Driver (#17) did not queue; the adapter (#55) sends the next chunk before the current one ends | Bounded FIFO with a re-check at start; discarded on Pause, Stop, phase change, goal change and interlock loss |
| On interlock loss, a queued chunk could start, then fail with a different reason | Cancelling the motion ran its done-callback, which started the next queued chunk before the queue was cleared | Clear the queue first, then cancel |
| E2E: "no fresh task status" | The test published TaskStatus once; the adapter process took > 3 s to start | The test republishes at 1 Hz, like the coordinator |
| E2E: "base not stopped" / "no wrist image" | Goal sent before the adapter process had matched its subscriptions | Wait for subscription matches; `observation_timeout_s` 10 s in the test |
| E2E flaky on this host: `image age 512 ms` on arrival, `Motion deadline missed; refusing a late burst` | Host stalls (see #55: GIL / Docker Desktop) delay chunk delivery and point dispatch | Correct guard behaviour. The E2E test accepts such refusals as long as each is logged; the strict counts are in the 40-case test |
| Flaky case: 450 ms image arrived at 502 ms | Delivery delay pushed it over the limit before it was queued | Test uses 150 ms behind a longer chunk |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Active goal from a new LATCHED topic `vla/active_goal` (vla_adapter) | Track the newest goal_id seen in chunks; add goal_id to TaskStatus | "Newest seen" accepts a stale chunk of a cancelled goal that arrives before the next goal's first chunk. TaskStatus is the coordinator's and would need a message change. The adapter owns the Manipulate goal, so it is the authority. | none (interface addition documented in docs/topics.md; review with the #17 owner) |
| FIFO queue of depth 2 in the arm driver; each chunk re-checked at start | Preempt the running chunk with the newest; LeRobot-style overlap aggregation | Matches the adapter's timing model (sequential chunks) and VLA-06's "discards queued chunks". Aggregation can replace it in #60 once real policy timing is known. | none |
| Image age at arrival + execution start; authorisation (goal, phase, state) before every point | Age per point; age only at arrival | The issue specifies "at execution start". Per-point age would cut every chunk longer than ≈ 0.5 s. Authorisation per point gives Pause and Stop effect within one control period (50 ms). | none |
| TaskStatus older than 3 s → refuse | No freshness check | Coordinator publishes at ≥ 1 Hz; a dead coordinator must not leave the arm authorised | none |
| Keep `chunk_guard_provider` default empty (refuse) | Default to the #56 plugin | The #17 contract is "no provider, no VLA execution". Bring-up (`tools/lab_up.sh`) sets it explicitly when the VLA runs. | none |

### Adjustments
- `numbat_arm_driver` behaviour changes:
  - VLA chunks now queue (depth 2) instead of being refused while busy;
  - image age is no longer re-checked per point; only goal, phase and task state are.

  Affects VLA-04/06 and SAF-04 (context/01 §8.3). Needs review by the #17 owner.
- New topic `/vla/active_goal` (docs/topics.md).

### Evidence
- [40-case table](assets/56/forty_case_table.md), generated by
  `test_arm_integration.py::test_forty_outdated_chunks_rejected` with `NUMBAT_GUARD_TABLE`.
- Tests:
  - `ros2_ws/src/numbat_chunk_guard/test/` (core, arm integration, end to end);
  - `ros2_ws/src/numbat_arm_driver/test/` (27 existing tests still pass);
  - `ros2_ws/src/numbat_vla_adapter/test/`.
- Measurement setup: Windows 11 laptop, Docker Desktop (WSL2 kernel 6.6.87.2, 32 vCPU), image
  `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12.3). Mock arm backend only; no hardware.

### Report-ready summary
VLA action chunks pass guards in the arm driver before they can move the arm:

- **Image age:** ≤ 500 ms at arrival and at execution start.
- **Authorisation:** only the active goal, in the coordinator's current phase, while the task is running.
- **Every command:** joint-limit and workspace checks.
- **Discarding:** a small FIFO holds chunks that arrive early; it is discarded on Pause, Stop, a phase
  change, a goal change or interlock loss, and the running chunk stops at its next point.

On the mock arm, 20/20 delayed and 20/20 obsolete chunks were rejected, every reject logged with its
reason, and an end-to-end run from the dummy policy to the mock arm executes chunks and stops cleanly on
Pause.

### Follow-ups
- **Review with the #17 owner:** queueing and per-point authorisation semantics in `numbat_arm_driver`.
- **Hardware:** with real arm timing, the driver's "late burst" rule may refuse chunks under load.
  Measure it on the Jetson together with the #55 overhead follow-up (#60).
- **Report arm-side rejects to the coordinator:** `Manipulate.Result.chunks_rejected` is still 0 from the
  adapter. A small `arm/chunk_events` topic or counter would let the adapter report them.
- **Bring-up:** set `chunk_guard_provider:=numbat_chunk_guard.plugin:guard` in `tools/lab_up.sh` / the
  launch files once the VLA runs on the robot.
