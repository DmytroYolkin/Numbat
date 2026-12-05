# #67 — Implement coordinator state machine on mocks

| Field | Value |
|---|---|
| Issue | [#67](https://github.com/DmytroYolkin/Numbat/issues/67) |
| PR | See the linked pull request on issue #67 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** §6, CTL-01/02/04, SAF-03/04: run phases 0–6 for collect and sort-everything,
Pause/Continue/Stop, busy, replacing a paused task (held object first), duplicate/late command IDs ignored,
3 s contact loss → pause, interlocks (base locked while the arm moves, carry pose while driving, single
`/cmd_vel` owner, YOLO paused in 4–5), `/task_status` and the task report. Acceptance: scenario tests on the
mock robot (every command × phase, duplicate IDs, disconnect, failed pick → re-park max 2 → unresolved);
state diagram in `docs/`.

**Result:** pass — 53 tests pass in the Jazzy dev container: 50 scenario tests on a simulated world and 3
ROS tests on the `numbat_mock` base + arm. Pause → `paused` status took 62–488 ms (p50 239 ms, 10 runs)
on the mocks; CTL-01 asks ≤ 1 s for the base to stop (measured on the robot in #72). State diagram:
`docs/coordinator.md`.

### What we did
- New package `numbat_coordinator`: `core.py` (pure Python; the task is a generator that yields operations)
  and `node.py` (executes them with the actions/services of `docs/topics.md`, single-threaded executor).
- Commands: unique `command_id` (duplicate → ignored), Pause/Continue/Stop must name the current task
  (else rejected), collect while running → busy, collect/sort while paused → replaces the task (held object
  to its own box first; the old task gets a report with cause `replaced`).
- Pause cancels the running drive/align/manipulate goal; `pausing` becomes `paused` only after the goal
  ended and odometry shows the base stopped (CTL-04). Continue: localisation + camera check, then the same
  phase restarts (phase 4 retries the pick without re-parking). Stop: carry pose, home, report.
- Failed pick → target `attempted` (+1) → re-park with attempt 1, 2 → third failure → `unresolved`.
  Uncertain pick or unverified place → paused with `last_error`.
- Interlocks: carry pose before every drive; `/interlock/base_stopped` false only during drive/align;
  drive and align never overlap; YOLO paused in 4–5, resumed in 1–3. A confirmed requested target cancels
  a lookout drive.
- Config: classes, boxes, instructions (`objects.yaml`), station docking poses (`arena.yaml`, TBD until #11 →
  the node fails at start with `ConfigError`), re-park limit, contact-loss time and localisation tolerance
  (`robot.yaml`).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | 50 scenario tests (simulated world): whole tasks, failed/uncertain picks, command rules, pause/continue and stop in 10 phase × operation points, CTL-04, contact loss, interlocks, YOLO, errors | 50/50 in 0.4 s | First draft: an error-pause inside a generator let the script continue to the next yield; fixed with an internal exception that ends the script |
| 2 | ROS: collect on mocks (MockBase 4 m/s, MockArm 0.2 s, `require_base_stopped` true) | Report completed, box 2 = 1, phases 1–6 seen, `align` box_2 then home | MockArm accepted the pick → interlock was true |
| 3 | ROS: pause while driving, continue | paused within the 1.5 s test bound; task completes after continue | |
| 4 | ROS: duplicate id, busy, stop | duplicate/busy replies in `/task_status`; stop → report `stopped_by_user` | |
| 5 | Node tests repeated | 3/3 runs pass (24–26 s each) | |
| 6 | Pause → paused latency, 10 runs (mock base at 0.3 m/s) | 62, 68, 117, 165, 217, 261, 285, 288, 358, 488 ms; p50 239 ms | Dominated by the mock base's cancel check + odometry rate; CTL-01 measured on the robot in #72 |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Script continued after an error-pause | `_error_pause()` set state but the generator kept running until its next `yield` | `_error_pause()` raises an internal `_Halt`, caught by the driver |
| Station docking poses TBD in `arena.yaml` | #11 not built yet | Node test copies `config/` to a temp dir and fills test poses; the real node refuses to start with a clear `ConfigError` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Generator script + operation executor | `smach`/`py_trees` behaviour tree; hand-written state table | No extra dependency in the lab container; the task reads like §6; Pause/Stop = drop the generator; the same core runs in pure-Python tests (50 scenarios in 0.4 s) | No spec change |
| Continue restarts the current phase from its beginning | Resume the exact operation | Goals were cancelled on pause; restarting the phase re-plans from fresh localisation, as §3.2 asks | No spec change |
| Phase 4 on Continue retries the pick without re-parking | Re-approach | The base has not moved since the pause | No spec change |
| Pause allowed while stopping (stop flag kept) | Reject | Pause must always stop the base; the return home then still ends as "stopped by user" | No spec change |
| Contact loss (SAF-03) pauses only while running, not during the return home after Stop (Dmytro, 2026-12-05) | Pause in every moving state | After Stop the person wants the robot home; a page lost on the way must not leave it halfway. A user Pause still works while stopping. Found in the #126 test | SAF-03 refined: add a DEC line to context/04 once #110 adds context/ |
| Missing `yolo_seg/set_paused` = nothing to pause | Fail and pause | YOLO not running frees the GPU anyway; every other missing server fails the operation | No spec change |

### Adjustments
- SAF-03 applies while running only, not during the return home after Stop (decision above). Parameter defaults (dwell 1 s, pre-dock 0.40 m, 3 navigation failures, 1 place retry) are starting
  values for #72/#75.

### Evidence
- State diagram: [`docs/coordinator.md`](../docs/coordinator.md).
- Tests: `ros2_ws/src/numbat_coordinator/test/` (`colcon test` in CI).
- Measurement setup: `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12), AMD Ryzen 9 7940HX, `numbat_mock` base/arm.

### Report-ready summary
The coordinator runs the task as a script that yields drive, align, manipulate and planning operations, so the
same logic is tested in 50 deterministic scenarios and on the mock robot. It enforces the command rules (unique
IDs, busy, stale task IDs), pauses within about 0.25 s on the mocks and shows "paused" only after the base
reports stopped, keeps the arm in carry pose and the base locked while the arm moves, and re-parks a failed pick
at most twice before marking the object unresolved. A paused task can be continued, stopped (robot returns home
with any held object) or replaced by a new command, with the held object delivered first.

### Follow-ups
- #72 measures CTL-01 (base stopped ≤ 1 s) and SAF-03/04 on the robot.
- #68 adds the coordinator to the per-layer launch files; #30 provides the real `align_station`.
