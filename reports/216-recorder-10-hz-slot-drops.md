# #216 — [vla] Recorder drops 10 Hz slots, so no episode is exportable

| Field | Value |
|---|---|
| Issue | #216 |
| PR | see PR "Part of #216" |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | interim — mock fixed; robot check on 2026-12-11 |

## Report

**Goal / acceptance:** recorder alone, arm idle, 10 s at 10 Hz with 2 cameras: 0 scheduler drops and `exportable: true`; expert dry run 3/3 exportable or each drop explained; a refused motion no longer causes `no_action_label` drops.
**Result:** partial — 0 scheduler drops in every run (was 8–228 per episode); 96–100 % of slots kept (was 11–60 %); recorder alone 179/179 (exportable) and 174/180 in the robot camera setup; expert dry run 1/3 exportable, the other two lost 2–5 slots to `receive_skew` / stale streams. No `no_action_label` drops any more.

### What we did
- **Profiled** the recorder with py-spy (`--threads`, 8–15 s): 75 % of samples in the arm `MultiThreadedExecutor` loop (`wait_for_ready_callbacks`), busy-polling for the 2 × 30 Hz image subscriptions. The 10 Hz record timer, the image callbacks and the joint-state timer all waited on that loop.
- **Cause (found):** (1) the record timer, camera callbacks and state timer shared the arm executor, so the timer fired late or not at all; a slot was taken from the moment the timer fired, so a late tick lost the slot (`scheduler`); (2) each stream's newest sample was taken at tick time, so free-running streams were often > 50 ms apart (`receive_skew`); (3) JPEG encode + write ran under the session lock in the tick; (4) `invalidate` (any refused motion) cleared the action label, so later slots became `no_action_label`.
- **Fix (`numbat_recording`):**
  - Cameras, labels and the record tick run on their own node (`recording_io`) and `SingleThreadedExecutor` thread; joint-state read/publish on its own thread with a monotonic schedule. The arm executor keeps only motion callbacks and services.
  - Slots on their own clock: slot k belongs to start + k/10 s. When the slot is 0.1 s old the session takes the base frame nearest that time (each base frame used once — no duplicate frames), the wrist frame and joint state nearest that base frame, and the action in effect at the slot time. Freshness (0.15 s) and skew (0.05 s) gates unchanged.
  - Image encode/write in 2 background threads; `stop` waits for them; a failed write fails the episode; > 40 pending writes count as `writer_backlog` drops.
  - `invalidate` keeps the expert label during an episode (the episode is already marked failed); image conversion with numpy.
- `arm_jog.py` destroyed its ROS node at exit, so Ctrl+C no longer ends with "Aborted (core dumped)".

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Baseline (`reports/206-…md` trial 7): recorder alone, 10 s | 40 frames, 24 drops (scheduler 8, skew 13) | — |
| 2 | Baseline (`reports/206-…md` trial 8): expert, 3 episodes | 54–60 frames of 336–492 slots; 0/3 exportable | — |
| 3 | #217 streaming + writer threads + callback groups, expert dry run | 33/143, 33/173, 24/193 frames; scheduler 84–134 | effective rate 1.3–2.3 Hz |
| 4 | Recorder alone, cameras 30 Hz, label only, 18 s (bench) | 66/101 frames; recorder 110 % CPU | py-spy: 75 % in executor polling |
| 5 | + own IO node / executor thread | 154/181; then 150/180 (scheduler 0, skew 22) | scheduler fixed, skew remains |
| 6 | + associate around the base frame | 170/180 (30 Hz cameras), 164/181 (15 Hz) | — |
| 7 | + slots on their own clock (nearest sample to slot time) | 172/180 (30 Hz), 177/180 (15 Hz); scheduler 0 | — |
| 8 | Expert dry run with 7 | 66/69, 58/61, 52/67; 0 busy, 0 late | jog: 96/103 frames, 85 ticks / 10 s |
| 9 | + quiet streamed-target logs (#217), then `sys.setswitchinterval(1 ms)` | 175/190, 177/199 | switch interval did not help: reverted |
| 10 | + each base frame used once, slot lag 0.1 s | 60/60 (exportable), 56/62, 64/71 | — |
| 11 | + joint state on its own thread | **56/58, 64/69, 60/60 (exportable)**: 180/187 slots | remaining: skew 4, stale base 2, stale state 1 |
| 12 | Recorder alone, 30/30 Hz; base 15 + wrist 30 Hz (robot setup) ×2 | 178/179; **179/179 (exportable)**, 174/180 | — |
| 13 | Jog, cameras 30 Hz, 10 s | **101/102 frames** (skew 1); 89 ticks / 10 s; clean exit | was 28/150 |
| 14 | Unit tests `numbat_recording` | 25 passed | new: late timer fills slots without duplicates, missing frame is dropped not duplicated, association around base frame, label kept on failure, encoding off the tick, failed write fails the episode |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| py-spy wrote nothing | no ptrace capability; then wrong `pgrep` pattern | `--cap-add SYS_PTRACE`; match `recording_arm --ros-args` |
| Separate callback groups did not help (trial 3) | the executor loop itself, not group exclusion, was the bottleneck | own executor thread (trial 5) |
| `arm_jog.py` aborted at exit | node left to interpreter teardown | destroy node + `rclpy.try_shutdown()` in `finally` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Keep the zero-drop export rule | allow ≤ 5 % drops | issue scope; training needs a uniform 10 Hz grid without filled gaps | — |
| Slot = nearest sample to its scheduled time, each base frame once | newest sample at tick time | trials 4–7: scheduler 0, no duplicated frames | — |
| Own threads for IO and state | `MultiThreadedExecutor` with more threads / callback groups | trials 3–5, py-spy | — |

### Adjustments
- Recording timing in `vla/recording/README.md` (association rule, background writes).
- `docs/friday-2026-12-11.md` §6: check `frames_recorded` / `scheduled_slots` / `drop_reasons` of the first 3 episodes on the robot.

### Evidence
- Profiles and bench scripts were run in the dev container (py-spy raw flamegraphs, not committed).
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy` (32 CPUs), mock serial backend, synthetic `camera_replay` cameras (640 × 400), recorder 10 Hz JPEG; the mock dry run runs the expert, arm, 2 cameras and recorder on one host.

### Report-ready summary
The recorder lost most 10 Hz slots because its timer, the camera callbacks and the joint-state timer shared the arm's executor, which spent 75 % of its time polling. Moving cameras, the record tick and state reads to their own threads, and taking each slot's samples nearest its scheduled time, brought scheduler drops to 0 and kept 96–100 % of slots in the mock. The remaining drops are 50 ms skew or stale-stream rejections on a fully loaded laptop; the robot run on 2026-12-11 decides whether more is needed.

### Follow-ups
- Robot check 2026-12-11: drop reasons of the first 3 episodes (#61 / #62 collection).
