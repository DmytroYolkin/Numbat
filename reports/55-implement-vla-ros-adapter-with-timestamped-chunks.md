# #55 — Implement VLA ROS adapter with timestamped chunks

| Field | Value |
|---|---|
| Issue | [#55](https://github.com/DmytroYolkin/Numbat/issues/55) |
| PR | See the linked pull request on issue #55 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** SYS-03, VLA-04 (context/01 §8.3, §10.3). The VLA runs as a separate process; the
ROS adapter exchanges observations and action chunks with it without mixing environments.
Acceptance: (1) round trip on the mock robot with the dummy policy, with image age logged per inference;
(2) adapter overhead measured in ms, p50/p99.

**Result:** pass, with one caveat for #56 and #60 (see below).

- **Round trip on the mock robot:** passes in CI form (`test_mock_stack.py`, 3 tests). The adapter logs
  image age on every inference.
- **Adapter overhead:** measured over 100 requests per run with 640 × 480 RGB frames, policy and adapter
  as separate processes, on the dev laptop:

| Metric | p50 | p99 |
|---|---|---|
| Adapter overhead | 1.7–8.1 ms | 239–771 ms |
| Image age at request | 32–58 ms | 209–615 ms |

- **Bare IPC transport alone:** 3.8 ms p50, 6.1 ms p99 for a 640 × 480 frame.
- **Cause of the p99 tail:** stalls in the adapter process. Python threads compete for the GIL: the rclpy
  executor uses 64 % of a CPU to handle 60 messages/s. Measurement setup is under Evidence.
- **Caveat:** the tail must be re-measured on the Jetson. At 500 ms of image age (VLA-04 guard, #56) it
  would reject about 1 chunk in 400 on this machine.

### What we did
- **`vla/policy/`: new pip package `numbat-vla-policy`, stdlib + numpy only.**
  - `ipc.py`: framed messages over a Unix socket, with TCP as an option.
    - Frame: length + JSON header + raw image blobs.
    - Message types: `info`, `reset`, `infer`, `chunk`, `error`.
    - Header and blob size checks.
  - `server.py`: `PolicyServer` and the `numbat-vla-policy` CLI. It loads `dummy` or any `module:Class`.
  - `dummy.py`: `DummyPolicy`.
    - Deterministic chunks.
    - Checks the observation: image H×W×3 uint8, 6 joints.
    - Gripper closed for pick, open for place.
    - Reports done after N chunks with a configurable outcome.
  - 8 tests. Added to `tools/ci/pytest_packages.sh`.
- **`ros2_ws/src/numbat_vla_adapter/`: new ament_python package, node `vla_adapter`.**
  - **`manipulate` action server:**
    - pick/place goals require `/interlock/base_stopped`.
    - `carry_pose` goals are forwarded to `arm/carry_pose`.
  - **Observation:**
    - latest wrist image (base image optional), rgb8/bgr8;
    - `/joint_states`: 6 joints + gripper;
    - instruction from the goal, or from `config/objects.yaml`.
  - **Output:** `ActionChunk` on `action_chunks` (RELIABLE).
    - `image_stamp` = capture stamp of the oldest image used.
    - `sequence` and `inference_ms`.
    - Trajectory points at `(i + 1)·dt_s`.
    - De-normalisation from the `robot.yaml` joint limits when the policy reports `units: normalized`.
  - **Async chunking:** the next request goes out when the running chunk has less than `request_ahead_s`
    left.
  - **The episode ends on:**
    - `done`, after the last chunk has played out. The outcome is passed through: success, failure or
      uncertain.
    - cancel. A chunk that arrives after a cancel is never published.
    - timeout.
    - interlock loss.
    - policy or IPC error.
  - **Per inference:** a log line (image age, policy ms, adapter overhead) and feedback with
    `last_image_age_ms`.
  - **Image subscriptions are raw (serialized).** Only the frame used for an inference is deserialized.
  - No ML dependencies. `tools/tests/test_vla_isolation.py` still passes.
  - Tests: 16 adapter tests with the dummy server on a real socket, plus 3 mock-stack tests (19 in total).
- **Evidence scripts:**
  - `reports/assets/55/bench_adapter.py`: adapter and policy as separate processes, as on the robot.
  - `reports/assets/55/ipc_gil_bench.py`: bare IPC, with and without busy threads.

### Trials
All runs used 100 inference requests, the dummy policy (5 steps × 0.02 s per chunk, policy time 0.1 ms)
and a wrist camera at 30 FPS. Overhead = round trip − policy `inference_ms`.

| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Policy server as a thread in the test process, 64 × 48 frames | overhead p50 2.5 ms, p99 463 ms | Big tail. The server shares the GIL with the ROS executor, so this is not representative. |
| 2 | Policy server as a subprocess, 640 × 480, adapter in the test process | p50 3.3–11.6 ms, p99 350–684 ms (4 runs) | Slowest requests at random positions (#3, #46, #65, #91…), so not warm-up. |
| 3 | Bare IPC, no ROS: client loop + server subprocess, 640 × 480 | p50 3.8 ms, p99 6.1 ms, max 9.6 ms (300 requests); second run p50 3.8, p99 6.6, max 7.4 (200 requests) | The transport itself is fast and stable. |
| 4 | Bare IPC + 1 / 3 busy Python threads in the client process | 1 thread: p50 24.2, p99 45.2 ms. 3 threads: p50 98.8, p99 561, max 695 ms | Reproduces the tail, so GIL starvation of the socket thread is the mechanism. |
| 5 | Separate processes (`bench_adapter.py`), 640 × 480, before raw subscriptions | p50 2.0 / 8.1 / 1.7 ms, p99 771 / 421 / 558 ms. Image age p50 32–58 ms, p99 293–615 ms | 13–15 % of requests > 100 ms. One request of 300 had image age > 500 ms. |
| 6 | Same as #5, 64 × 48 frames | p50 0.7 ms, p99 452 ms. Image age p99 231 ms | 3 % of requests > 100 ms: smaller frames help but do not remove the tail. |
| 7 | Adapter CPU: idle vs during a goal (`top`/`ps`) | 0 % idle, 64 % during a goal (main thread ≈ 73 %) | The executor dispatches only `/joint_states` and `/wrist_camera/image_raw` (≈ 50/50 by count); nothing is stuck. rclpy costs that much per message. |
| 8 | Raw (serialized) image subscriptions, deserialize on use (**kept**) | p50 3.7 / 7.5 ms, p99 239 / 422 ms | Small, noisy gain. Kept because it removes a 0.9 MB conversion per frame. |
| 9 | Variants on top of #8 (2 runs each) | 4 executor threads: p99 329 / 396 ms. 2 threads: p99 405 / 479 ms. `sys.setswitchinterval(0.5 ms)` + 4 threads: p99 154 / 341 ms. + 2 threads: p99 110 / 71 ms | Inconclusive with 2 runs on a noisy host. **Not adopted**; re-evaluate on the Jetson. |
| 10 | Unit + integration tests (dev container) | 19/19 adapter, 8/8 policy, 4/4 VLA isolation | |
| 11 | Async lead (`test_next_chunk_is_requested_before_the_current_one_ends`) | Every request after the first goes out 0–200 ms before the running chunk ends | Inference overlaps execution. |
| 12 | Delayed camera (camera_replay `delay_ms` 300) | Logged image age ≥ 300 ms on every inference | The value the #56 age guard will use. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `socket.AF_UNIX` missing on Windows broke the policy tests | Windows Python has no Unix sockets | `getattr(socket, "AF_UNIX", None)`; clear error that points to `tcp://` |
| Async-timing test flaky (wall-clock bounds) | Docker Desktop timing noise (a 100 ms sleep measured 180 ms) | Test the adapter's own decision instead: request lead time recorded per inference |
| In-process overhead test timed out once (100 requests at 640 × 480) | Same GIL / host load as trials #2 and #5 | CI keeps a 30-request smoke check at 320 × 240; numbers come from `bench_adapter.py` |
| Benchmark: later runs saw two `manipulate` servers | `ros2 run` leaves its child process alive after `terminate()` | Start the adapter with `python -m numbat_vla_adapter.node` |
| Overhead p99 tail of hundreds of ms | GIL starvation of the IPC thread by rclpy executor work (trials #3, #4, #7) | Raw image subscriptions (#8); rest is open (follow-ups) |
| Malformed policy reply could crash the goal | `_chunk` raised inside the execute callback | Caught; ends the goal with `failure: bad policy chunk: …` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| IPC = stream socket (Unix by default, TCP option) with a length-prefixed JSON header + raw blobs | ZeroMQ (pyzmq in both envs + rosdep key); shared memory (fastest, but needs its own synchronisation and lifetime handling); ROS 2 inside the VLA env (breaks SYS-03); gRPC (protobuf deps in both envs) | Stdlib + numpy only, so the ROS image needs nothing new. Bare transport 3.8 ms p50 / 6.1 ms p99 with 640 × 480 (trial #3), small next to VLA inference. The TCP option covers adapter and policy in separate containers. Shared memory can replace the transport later behind the same `Client` API if the Jetson shows it matters. | none (within the scope of #55, "choose and justify") |
| Image stamp = OLDEST image used; the age guard lives on the arm side (#56) | Guard in the adapter | The arm driver checks at execution start, which is the time VLA-04 defines | none |
| Async threshold as time left in the running chunk (`request_ahead_s`, 0.2 s) | Queue length in points | The policy's `dt_s` may change; time is what VLA-04 / §8.3 reason about | none |
| `pick`/`place` require the interlock; `carry_pose` is forwarded to the arm driver | Script carry pose in the adapter | One owner of scripted arm motions (arm driver / MockArm) | none |
| `failure`/`uncertain` → action status ABORTED, outcome in the result | Always SUCCEEDED | Same convention as MockArm; the coordinator reads `result.outcome` | none |

### Adjustments
- None to config or requirements. New parameter defaults (`request_ahead_s` 0.2 s,
  `observation_timeout_s` 2 s) are node parameters and not yet measured values; the pilot loop (#60) tunes
  them. Affects VLA-04.

### Evidence
- Tests: `ros2_ws/src/numbat_vla_adapter/test/` and `vla/policy/tests/`.
- Benchmark scripts:
  - [bench_adapter.py](assets/55/bench_adapter.py): separate processes.
  - [ipc_gil_bench.py](assets/55/ipc_gil_bench.py): bare IPC and the GIL test.
- Raw benchmark outputs (per request: image age, policy ms, overhead ms):
  - [bench55_1](assets/55/bench55_1.json), [bench55_2](assets/55/bench55_2.json) and
    [bench55_3](assets/55/bench55_3.json): 640 × 480, before raw subscriptions.
  - [bench55_small](assets/55/bench55_small.json): 64 × 48.
  - [bench55_raw1](assets/55/bench55_raw1.json) and [bench55_raw2](assets/55/bench55_raw2.json): 640 × 480,
    raw subscriptions (shipped code).
- **Measurement setup:**
  - Host: Windows 11 laptop, Docker Desktop (WSL2 kernel 6.6.87.2), VM with 32 vCPU and 15.6 GB RAM.
  - Other containers running on the same VM: a k3s cluster and qdrant.
  - Software: image `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12.3, default RMW with
    `RMW_IMPLEMENTATION` unset).
  - No GPU; dummy policy only. Not the target hardware: the Jetson numbers are open (follow-ups).

### Report-ready summary
The VLA runs in its own process and talks to ROS through a small stdlib-only socket protocol: a JSON
header plus raw image bytes. The ROS adapter turns `manipulate` goals into observations and publishes
timestamped `ActionChunk`s, and it requests the next chunk while the current one still runs. A mock-robot
round trip with a dummy policy passes in CI, and image age is logged on every inference.

The transport itself adds 3.8 ms p50 / 6.1 ms p99 for a 640 × 480 frame. In the full ROS process on a
loaded dev laptop, the adapter overhead was 2–8 ms p50 but 239–771 ms p99. The tail comes from Python
GIL contention with the rclpy executor, and it must be re-measured on the Jetson before the 500 ms
image-age guard is tuned.

### Follow-ups
- **Re-measure on the Jetson** (target power mode, real wrist camera rate) with `bench_adapter.py`. If the
  p99 overhead is still above ~50 ms, options in order of effort:
  - `sys.setswitchinterval` / fewer executor threads (trial #9);
  - a lower-rate or throttled image subscription;
  - moving the IPC client into a helper process;
  - a C++ adapter.

  This belongs with #56 (chunk guards) and #60 (pilot loop).
- **Real policy wrapper** (SmolVLA / X-VLA) implementing `info` / `reset` / `infer`, loaded with
  `--policy module:Class`. Comes with the fine-tuned model (#58 onward).
