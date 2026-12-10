# #206 — [vla] Scripted collection ready to run: end-to-end mock dry run, 1–3 test episodes on Friday

| Field | Value |
|---|---|
| Issue | #206 |
| PR | see the PR that refers to #206 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | interim — the dry run found blockers; export of mock episodes not reached |

## Report

**Goal / acceptance:** DEC-018 approach A starts within minutes on Friday because schedule → expert → recorder → export → load ran end to end on the mock.
**Result:** partial / blocked —
- One-command session and operator checklist: done.
- Pick chain on the mock (`run_session.py --mock`): runs end to end; 3/3 episodes are executed and committed.
- Exported, loadable episodes: **not reached** — no episode is `exportable`, and the exporter rejects any dropped frame (see trial 7).
- Place half: waits for #141 (place expert still open).

### What we did
- `vla/recording/run_session.py`: one command for a scripted session.
  - `--mock` starts the graph itself: `recording_arm` with `action_source:=label`, two synthetic 30 Hz cameras, and `interlock/base_stopped` = true.
  - Moves the arm to `carry_pose`; on the robot it asks first.
  - Then: seeded schedule inside `pick_zone_polygon_m`, `SessionRunner` + `ScriptedPickExpert` over `RosArmTransport`, park, and one JSON line per episode.
- Fixes in `RosArmTransport` (`pick_expert.py`), all found by the dry run:
  1. `start_recording` set `req.episode_json`; the service field is `metadata_json`. The first real episode would have died with `AttributeError`. The reply is now checked.
  2. Targets were fire-and-forget at 10 Hz, but `arm_driver` runs one guarded motion at a time and rejects the rest ("Arm is busy"). Now: wait until the arm reports the target (0.9°, inside the driver's own 1° check), re-send up to 3 times, top up the tick to 10 Hz.
  3. Episodes started without an action label, so the first frames dropped as `no_action_label`. Now a "hold current pose" label is seeded before `recording/start`.
  4. `stop` failed while the last motion was still confirming, and the next `start` then failed with "episode already active". Now `stop` retries for up to 12 s (more than `arm_driver timeout_s`) and raises on failure instead of returning silently.
- `vla/recording/README.md`: session command, operator checklist, A/B rule, known blockers.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `run_session.py --mock`, 1 per class | `recording_arm` exits: `No module named numbat_config` | the arm driver needs `config/` on `PYTHONPATH` (as the README says) → set by the script |
| 2 | + config path | `TimeoutError: /joint_states` | `read_joints` waits only 2 s right after node creation (DDS discovery) → 15 s warm-up |
| 3 | + warm-up | `Unreachable` from the arm's start pose | mock arm starts at 0 rad; the expert expects carry pose → `arm/carry_pose` first |
| 4 | + carry pose | `Unreachable` again on the way carry → staging | most 10 Hz targets rejected ("Arm is busy", "late burst"), so staging was never reached → transport fix 2 |
| 5 | + waiting transport | episode 0 ran; `start` of episode 1: "already active" | `stop` was refused while the last motion was confirming → fix 4 |
| 6 | + seeded label, 30 Hz cameras, raw root on the container disk | 3/3 executed, 3 committed, 5.0 min; 127 target re-sends, 20 motion timeouts | runs reliably |
| 7 | Same, per-episode quality | 54–60 frames recorded of 336–492 slots per episode; drops: scheduler 153–228, `no_action_label` 64–113, `receive_skew` 34–55, stale streams 8–26; `exportable: false` ×3 | exporter rejects any drop |
| 8 | Recorder alone, arm idle, 10 s episode | 40 frames, 24 drops (scheduler 8, `receive_skew` 13, stale state 2) | the recorder alone already drops ≈ 37 % of slots in the dev container (32 CPUs, so not CPU-bound) |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Wrong service field `episode_json` | typo vs `StartRecording.srv` | fixed (transport fix 1) |
| Expert targets rejected by `arm_driver` | one motion at a time; a 10 Hz stream is not a supported input; late-burst check (> 50 ms) under load | waiting + re-sending transport (fix 2); rejections still happen and the recorder counts them as motion failures → **open** |
| Recorder misses 10 Hz slots | suspected: synchronous JPEG encode + write under the session lock in the same executor as the arm driver (GIL), even with the arm idle | **open** — needs a recorder change (#143) |
| `arm/carry_pose` refused ("late burst") right after start-up (seen in the #207 mock run) | the first trajectory point is dispatched late under start-up load | `go_to_carry_pose` retries up to 3 times on that refusal |
| `max_skew_s` default 0.05 s in `numbat_recording/node.py`, 0.10 s in the README | doc/code mismatch | **open** — reported, not changed |
| No `no_action_label` drops expected after the seed, yet 64–113 per episode | suspected: every rejected/failed motion calls `session.invalidate`, which clears the label | **open** — same root cause as the rejections |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Fix only the transport (client side) now | change `arm_driver` guards or the exporter's zero-drop rule | guards (#17) and dataset quality rules (#143) are safety/data decisions for their owners; the dry run gives them the numbers | — |
| `place` not run | script a place stand-in | #141 (place expert) is open | — |

### Adjustments
- Friday: approach A is **at risk** until the recorder records drop-free 10 Hz episodes with the expert. The A/B rule is in the README. Approach B (#207) uses the same recorder, so the recorder drops affect B too.

### Evidence
- Mock run outputs (trials 6–8): per-episode JSON (frames, drop reasons, `exportable`), `recording_arm` logs (Result lines, rejections).
- Tests: `vla/recording/tests/test_pick_expert.py` + `test_session_runner.py` 17 passed in the dev container (the mock-transport tests are unchanged).
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy` (32 CPUs), `numbat_recording` mock serial backend, 2 synthetic cameras at 30 Hz (640 × 400), recorder 10 Hz JPEG, raw root on the container disk.

### Report-ready summary
We ran the scripted pick pipeline end to end on the mock robot before the lab session. The run found four integration faults between the pick expert and the recorder, and fixed them on the expert's side. The faults were a wrong service field, fire-and-forget targets that the guarded arm driver rejected, episodes that started without a label, and a stop that failed silently. The session now runs reliably (3/3 episodes executed and saved). However, no episode passes the exporter's zero-drop rule: the recorder misses about a third of its 10 Hz slots even with the arm idle, and rejected arm targets count as motion failures. These two issues decide whether approach A can be used on Friday.

### Follow-ups
- Recorder (#143): drop-free 10 Hz (encode/write off the session lock or in a writer thread), then re-run `run_session.py --mock`. Proposed as its own bug issue.
- Arm driver / expert (#17 / #140): streaming targets for a 10 Hz closed loop (replace the in-flight target instead of rejecting), or a lower expert rate. Proposed as its own bug issue.
- `max_skew_s` default vs README (0.05 vs 0.10 s).
- Export + load check of mock episodes in `vla/env/train` once episodes are exportable.
- Friday (#208): 1–3 test episodes on the robot; record the A/B decision with its reason.
