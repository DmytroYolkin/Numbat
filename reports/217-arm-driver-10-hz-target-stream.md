# #217 — [vla] arm_driver refuses a 10 Hz target stream (busy / late burst), ~4 targets/s at best

| Field | Value |
|---|---|
| Issue | #217 |
| PR | see PR "Closes #217" |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | final (mock); robot check on 2026-12-11 |

## Report

**Goal / acceptance:** `arm_driver` follows a 10 Hz stream of small joint targets with the guards unchanged; mock jog ≥ 9 targets/s, 0 late-burst refusals; expert dry run 0 "Arm is busy".
**Result:** pass (mock) — jog 85–89 targets / 10 s with the recorder and 2 cameras (was 9), 0 busy and 0 late-burst refusals in the expert dry run (was 64 busy / 127 re-sends).

### What we did
- **Cause (found).** The driver ran one guarded motion at a time: a target that arrived while the previous one was still settling got "Arm is busy". A trajectory whose first point was already > 1 control period late was refused as a "late burst"; under load a 0.1 s single-point target often was.
- **Streaming mode** (`stream_targets`, default off in `arm_driver`, on in `recording_arm`): a single-point target on `arm/joint_targets` replaces the streamed motion in flight. The running motion ends with outcome `superseded` (before or after its dispatch, no stop command), waits ≤ `supersede_wait_s` 0.5 s, then the new target runs through the same validation (workspace box, #139 keep-out, joint speed, interlock, E-STOP). Non-streamed motions (action goals, chunks, carry pose) are never replaced: they still get "Arm is busy".
- **Late first point:** if the first point is late, the motion starts later instead of being refused (the whole trajectory shifts; it must still end before the request timeout). The late-burst check for later points stays.
- `recording_arm` treats `superseded` as a normal outcome (not a motion failure). Successful and superseded streamed targets are not logged (a log line per target cost the process time).
- Commits on branch `217-arm-driver-streaming`; files `numbat_arm_driver/core.py`, `node.py`, `numbat_recording/node.py`, tests.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Baseline (`reports/207-…md` trial 5): mock recorder + 2 cameras 30 Hz, 10 s jog | 9 ticks / 10 s, 10 late-burst refusals | — |
| 2 | Baseline (`reports/206-…md` trial 6): expert dry run, 3 episodes | 64 busy, 127 re-sends, 20 motion timeouts | — |
| 3 | Unit/ROS tests `numbat_arm_driver` | 30 passed | new: late first point starts later; supersede before/after dispatch sends no stop; 30 targets at 10 Hz → ≥ 28 dispatched, newest wins, 0 busy/late |
| 4 | Expert dry run (`run_session.py --mock --per-class 1`), streaming on, before the #216 recorder fix | 0 motion failures, 0 late, 32 busy | busy came from the slow recorder process (callbacks starved) |
| 5 | Same after #216 (recorder threads) | **0 busy, 0 late, 0 motion failures**, 3 episodes in 50 s wall | — |
| 6 | Jog (`arm_jog.py --mock`), cameras 30 Hz, 10 s held, after #216 | Ready 1.8–2.2 s; **85–89 ticks / 10 s**; 0 busy, 0 late | was 9 ticks, Ready 14 s |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| New supersede test kept superseding the final motion | the test clock hook stayed active | reset the hook and read function before the last assert |
| Remaining busy refusals in trial 4 | recorder process starved the executor (#216) | fixed in #216 |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Replace the in-flight streamed target (opt-in parameter) | lower expert/jog rate to 4 Hz; queue targets | 10 Hz is the dataset rate; a queue would lag behind the operator; guards unchanged, so no guard change | — (no guard change) |
| Shift a late first point instead of refusing | larger late tolerance | timing stays relative to the first point; later points keep the burst check | — |

### Adjustments
- `recording_arm` now streams targets by default → affects VLA-01/VLA-02 collection (#206, #207); no command change in `docs/friday-2026-12-11.md`.

### Evidence
- Tests: `ros2_ws/src/numbat_arm_driver/test/test_core.py`, `test/test_node.py::test_streamed_10hz_targets_are_all_dispatched`.
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy` (32 CPUs), mock serial backend, synthetic cameras.

### Report-ready summary
The arm driver refused most of a 10 Hz target stream because it ran one motion at a time and rejected late first points. A streaming mode lets each new single-point target replace the one in flight, with all guards still applied, and a late first point now shifts the motion instead of being refused. In the mock the jog page reached 85–89 targets per 10 s (was 9) and the scripted expert ran with 0 refused targets.

### Follow-ups
- Check busy / late counts in the `recording_arm` log on the robot (2026-12-11, `docs/friday-2026-12-11.md` §6).
