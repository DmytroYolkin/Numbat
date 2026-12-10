# #207 — [vla] Approach B: arm jog teleop page (IK, deadman, E-STOP, episode buttons)

| Field | Value |
|---|---|
| Issue | #207 |
| PR | see the PR that refers to #207 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | interim — home part done; the exported episode is blocked like #206 |

## Report

**Goal / acceptance:** a fallback for DEC-018. If the scripted expert fails on Friday, an operator records pick episodes by jogging the arm from a web page, with the same guards and recorder.
**Result:** partial —
- Jog page with deadman / E-STOP and tests for command → IK → joint targets: done, 8 tests pass.
- One teleop episode recorded on the mock: done (committed, `collection_method: teleop_jog`).
- Exported episode: **not reached**. The recorder drops frames, so the exporter rejects the episode; this is the same blocker as #206.
- Friday row open.

### What we did
- `vla/recording/arm_jog.py` (web page, stdlib HTTP, like the base web remote):
  - **Controls:** hold-to-move buttons, keyboard, and a browser gamepad (LB deadman); 0.3 s deadman; page E-STOP, plus `/teleop/estop` from the base remote.
  - **Arm buttons:** Ready (carry → staging, the expert's checked path), Carry; episode Start / Stop + save / Discard with class and specimen.
  - **Each step reuses the scripted expert's chain (#140):** FK → step (≤ 10 mm, ≤ 5°) → seeded top-down IK → #139 keep-out check → `arm/joint_targets` (guarded `arm_driver`) and the same target as `recording/action_label`.
  - **Step size:** speed × time since the last tick, because the tick rate is set by the driver confirming each target (see trials).
  - **Episode metadata:** from `config/objects.yaml`, with `collection_method: teleop_jog`. The recorder's `action_source` stays `label`: its allowed values are `dispatched` and `label`, and there is no `teleop` value.
- `vla/recording/tests/test_arm_jog.py` (robot-free, `MockArmTransport`), 8 tests:
  - x/y/z ±, one step along the base axis and no cross-talk;
  - yaw keeps the position;
  - step scales with tick time and is capped;
  - deadman, E-STOP and reset;
  - label = sent target;
  - a floor limit stops without sending;
  - episode start/stop with metadata, and an unknown class rejected.
- `run_session.go_to_carry_pose`: retries after a "late burst" refusal (#206 branch). The first mock jog run failed there under start-up load.
- `vla/recording/README.md`: jog section.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Unit tests (dev container) | 8 passed | IK chain, limits, deadman, E-STOP, metadata |
| 2 | `arm_jog.py --mock`, HTTP script: Ready → Start → x+, z−, close, z+, yaw → Stop | episode committed (`teleop_jog`); E-STOP blocks targets; 9 jog ticks in 8.5 s of holding | works end to end, but slow |
| 3 | Same, first try | `arm/carry_pose` failed: "late burst" | → carry-pose retry |
| 4 | Driver alone (`arm_driver` mock, no recorder or cameras), 10 s jog | Ready 2.8 s; **38 ticks / 10 s** | each target waits for the 0.1 s point + 20 Hz feedback: ~4 Hz at best |
| 5 | Mock recorder + 2 cameras at 30 Hz, 10 s jog | Ready 14.0 s; **9 ticks / 10 s**; episode 31 frames, 73 drops (`no_action_label` 38, scheduler 24); 10 late-burst refusals | the recorder process slows the driver (same as #206) |
| 6 | Same with cameras at 5 Hz | Ready 5.9 s; 20 ticks / 10 s | camera load explains part of it, not all |
| 7 | #206 transport: re-send after 0.3 s without progress (6 tries) instead of 3 × 1.5 s | 548 busy refusals (64 before), 698 re-sends | the driver is slow, not refusing: reverted |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Arm crawled at fixed 5 mm per tick | driver-bound tick rate of 1–4 Hz | step = speed × tick time (≤ 10 mm) |
| `carry_pose` refused at start | late first point under start-up load | 3 retries on "late burst" |
| SIGTERM left the process running | rclpy's SIGTERM handler only shuts the context down | own SIGINT/SIGTERM handler; clean exit |
| Exported episode | recorder slot drops; labels cleared on refused motions | **open** — same as #206 (recorder #143, driver #17) |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Jog in base_footprint axes, top-down only | free 6-DoF jog | IK and keep-outs are the scripted expert's (checked in #139/#140); a top-down grasp is what the episodes need | — |
| Mark episodes in metadata (`collection_method`) | a new recorder `action_source` value | the recorder and exporter are not changed here (#143 owner) | — |
| No hand-guiding | servos off, move by hand | the hand would be in the wrist-camera image (issue scope) | — |

### Adjustments
- Friday: approach B has the same recorder limitation as A. Check one episode's drop reasons on the robot before choosing.

### Evidence
- Test output: `test_arm_jog.py` 8 passed; `test_pick_expert.py` + `test_session_runner.py` unchanged and passing.
- Mock runs: jog status (ticks, TCP), episode JSON (frames, drop reasons), `recording_arm` / `arm_driver` logs (busy, late burst counts).
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy`, `numbat_recording` mock serial backend, mock cameras 640 × 400 at 30 Hz (5 Hz in trial 6).

### Report-ready summary
We built a fallback way to record arm demonstrations: a web page that moves the gripper in small steps from buttons, a keyboard or a gamepad. Every step uses the same inverse kinematics and collision checks as the scripted expert, and the arm moves only while a control is held. An emergency stop on the page, or the one on the base remote, halts it. On the simulated robot, the page recorded and saved a complete episode, and eight automated tests cover the motion chain and the safety rules. The test also showed that the arm driver confirms each step at no more than about 4 steps per second, and only 1–2 while the recorder runs. We therefore scale each step by the elapsed time. The same recorder problem that blocks the scripted approach also blocks this one.

### Follow-ups
- Recorder and driver throughput (#143, #17): the same proposed bug issues as #206.
- Friday (only if B is chosen): episodes recorded and p50 time per episode.
