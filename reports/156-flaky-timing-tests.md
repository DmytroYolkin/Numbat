# #156 — [infra] Fix flaky timing tests in numbat_capture and numbat_yolo_seg

| Field | Value |
|---|---|
| Issue | #156 |
| PR | #170 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** the three timing tests listed in #156 (`numbat_capture` `test_capture_throttles_mock_camera`, `numbat_yolo_seg` `test_rate_limit_caps_output_frequency`, `numbat_mock` `test_delayed_images_scenario` from the issue comment) pass 20/20 consecutive runs under a local CPU-stress loop **without changing what they protect**.
**Result:** pass. After the change each test passed **20/20 at both load levels** (2 CPUs + 4 busy loops, and 1 CPU + 8 busy loops). Before the change the same loop gave capture 19/20 and 2/20, yolo_seg 20/20 and 16/20, mock 19/20 and 19/20. A mutation check shows the new tests still fail when the protected behaviour breaks (7/7 mutants caught).

### What we did
- Reproduced the CI failures locally with a stress loop: the `numbat-dev:jazzy` container limited by `docker run --cpus N`, with `N` busy-loop shell processes competing for the CPU, each test run 20 times as its own `pytest` process.
- Changed **only the three tests** (no node code):
  - `ros2_ws/src/numbat_capture/test/test_node.py`: the 2 Hz cap is checked on **capture stamps** (as before; CPU load cannot change it). Changes:
    - The fixed ratio `color_in > 5 × pairs_out`, which needs the mock to really reach 30 Hz, is replaced by *the limit acted*: `not_due > 0` and `color_in > pairs_out`.
    - `max_skew_ms == 0` becomes `≤ max_pair_skew_ms` (the node's contract). The received triples are still checked to share one stamp.
    - A stamp step back is accepted only if the throttle counted a `stamp_reset` for it.
  - `ros2_ws/src/numbat_yolo_seg/test/test_node.py`: liveness uses a 15 s timeout instead of 3 s. The cap is checked on the **rate gate's own clock**: the test records `_last_infer_mono` each time the gate lets an inference through and asserts that consecutive gaps are ≥ `1/rate_hz`. An end-to-end bound on the whole test stays: detections ≤ gate passes ≤ `elapsed × rate_hz + 1`, and fewer detections than camera frames.
  - `ros2_ws/src/numbat_mock/test/test_nodes.py`: the image age is measured **inside the publisher** (`publish_ages` wraps `color_pub.publish`), so DDS delivery and executor delay drop out. Assertions:
    - With 600 ms delay: every published age is ≥ 600 ms and the smallest is < 650 ms (delay applied once).
    - The received median age is ≥ 600 ms (VLA-04 consumers see old stamps).
    - After switching the delay back to 0 at runtime: every published age is < 600 ms and the smallest is < 50 ms.

### Trials
Load profiles: **A** = `--cpus 2` + 4 busy loops, **B** = `--cpus 1` + 8 busy loops. Host: Windows 11, Docker Desktop 27.5.1 (WSL2 VM, 32 logical CPUs visible), image `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12, Fast DDS), 20 runs per test per row.

| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Old tests, profile A, first loop script | 0/20, 0/20, 0/20 | **Abandoned:** the script counted a pass only on `" 1 passed"` with a leading space; pytest prints `1 passed` at line start. A single run without load passed. Script fixed, rows 2–3 re-run. |
| 2 | Old tests, profile A | capture **19/20**, yolo_seg 20/20, mock **19/20** | Same messages as CI: `assert 34 > (5 * 7)` (capture), `assert 277.6 < 200` at the age check after switching the delay back to 0 (mock, line 208). |
| 3 | Old tests, profile B | capture **2/20**, yolo_seg **16/20**, mock **19/20** | capture: 16 × `color_in > 5·pairs_out` (e.g. `27 > 35`), 1 × `max_skew_ms 4.026 == 0.0`, 1 without an assertion line; once `AttributeError: 'NoneType' … 'handle'` printed during teardown next to a failure. yolo_seg: 3 × `wait_for(..., timeout=3.0)` timed out, 1 × `9 <= 8`. mock: median age `750.66 < 750` ms. |
| 4 | New tests v1, profile A | capture 20/20, yolo_seg 20/20, mock 20/20 | — |
| 5 | New tests v1, profile B | capture **19/20**, yolo_seg 20/20, mock 20/20 | New capture failure: one **negative** gap between output colour stamps (−51 ms). See row 6. |
| 6 | Diagnostic: `CameraReplay` 30 Hz + subscriber, 2 × 60 s, profile B; wall vs. monotonic clock sampled every 5 ms | 600 and 582 frames, **0 out of order**; wall clock **stepped back −148, −140, −140, −137 ms** (≈ 2 per minute) | The Docker Desktop VM's time sync steps the wall clock back under load. Mock stamps (ROS time) go back, and `PairThrottle` restarts its limit by design (`stamp_reset`, the bag-restart case). Capture test changed to accept a step back only with a counted reset. The mock test's received age uses the median for the same reason. |
| 7 | New tests v2, profile A | capture 20/20, yolo_seg 20/20, mock 20/20 | — |
| 8 | New tests v2, profile B | capture 20/20, yolo_seg 20/20, mock 20/20 | — |
| 9 | Mutation check on v2 (repo mounted read-only, mutant copy first on `sys.path`) | capture 2/2 caught, **yolo_seg 0/2 caught**, mock 3/3 caught | yolo_seg v2 used a count bound `detections ≤ elapsed × 4 + 1`. With the limit **removed**, the mock node still processed only 11 frames in 3.18 s (≈ 3.5 Hz: capture→detection latency up to ~1000 ms, best-effort drops), so the bound held. The test could not see a missing limiter. |
| 10 | yolo_seg v3: gaps between gate passes on the node's monotonic clock ≥ `1/rate_hz` | Mutants: capture 2/2, **yolo_seg 2/2**, mock 3/3 caught (7/7) | Mutants: capture limit off, capture limit halved (4 Hz); yolo limit off, yolo limit 8 Hz; mock delay ignored, delay applied twice, delay stuck at 600 ms after the switch. Smallest yolo gaps with mutants: 0.006 s and 0.155 s, both < 0.25 s. |
| 11 | yolo_seg v3, profile A | **20/20** | — |
| 12 | yolo_seg v3, profile B | **20/20** | — |

Rows 7–8 ran the final capture and mock tests; the yolo_seg test changed afterwards and was re-run alone (rows 11–12). Final code without load: `colcon test` of numbat_capture, numbat_yolo_seg and numbat_mock **136 tests, 0 failures**; `config/tests` + `tools/tests` 158 passed, 5 skipped.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Stress loop reported 0/20 for everything (row 1) | Pass detection grepped `" 1 passed"` with a leading space | Matched `1 passed` at line start; rows 2–3 re-run |
| First mutation run **edited three repo source files** (`core.py`, `node.py`, `camera_replay.py`, one line each) | The packages are symlink-installed; `cp -r` copied the symlink and `sed -i` wrote through it into the checkout | Found with `git status` right after the run; restored the three files with `git checkout --`. Stress rows 7–8 had finished before the mutation step, so they ran on clean code. The mutation script now mounts the repo **read-only** and copies with `cp -rL`. |
| Second mutation run: every mutant passed | `python3 -m pytest` puts the package source directory (cwd) first on `sys.path`, so the mutant copy was never imported | `python3 -P -m pytest`; the script prints the imported module path to prove the mutant is loaded |
| yolo_seg mutant copy failed to import (`IndexError: 4`) | `node.py` computes `REPO = Path(__file__).parents[4]` | Mutant copy placed four directories deep |
| Capture test: negative gap under load (row 5) | Wall-clock step back in the Docker Desktop VM, not reordering (row 6) | Accept a step back only with a counted `stamp_reset`; gaps checked between growing stamps |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Fix the tests, not the nodes | Change node timing (e.g. stamp-based yolo gate) | Every failure was a test assumption about wall-clock windows or input rate; the nodes behaved to contract (rows 3, 6) | — (test-only; follows DEC-016's CI-liveness precedent) |
| Check caps on clocks that load cannot shift: capture stamps (capture), gate times on the node's monotonic clock (yolo_seg), age inside the publisher (mock) | Longer windows / looser numeric bounds; fake clock (`use_sim_time` + `/clock`) | Looser bounds keep a residual flake rate and, as row 9 shows, can stop catching a broken limiter. A fake clock needs timer and clock plumbing in three packages for the same guarantee. | — |
| yolo_seg test reads the private `_last_infer_mono` via a `monkeypatch` of `_ensure_backend` | Count detections only (row 9: misses a removed limiter); add a public counter to the node | Test-only, no node change in a test-fix issue; `_ensure_backend` has exactly one call site, right after the gate | — |
| Capture: `max_skew_ms ≤ max_pair_skew_ms` instead of `== 0` | Keep `== 0` | Under load best-effort QoS drops the exact depth partner and late timer ticks arrive a few ms apart; pairing within the configured skew is the node's contract. Exact pairing of received triples is still asserted. | — |
| Fixed `test_delayed_images_scenario` too (named in the issue comment, not the title) | Separate issue | Same cause, listed in #156's comment | — |

### Adjustments
- None to parameters, thresholds or requirements. Real-rate checks remain robot measurements, as DEC-016 already states (EC-04 on the robot, liveness in CI). Affected IDs only through the tests: PER-01 (capture ≤ 1 Hz path), VLA-04 / PER-02 (delayed-images scenario).

### Evidence
- Stress-loop and mutation scripts were throwaway (not committed); commands and results are in the Trials table.
- CI runs on this PR: see the PR checks.
- Measurement setup: Windows 11 Home, Docker Desktop 27.5.1 (WSL2), `numbat-dev:jazzy`, Fast DDS (`rmw_fastrtps_cpp`), `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, random `ROS_DOMAIN_ID` per run (conftest).

### Report-ready summary
Three ROS timing tests failed on about every second CI run because they expected fixed message counts or ages inside wall-clock windows, and CPU contention on the shared runner changes those. A local stress loop reproduced every CI failure message: capture passed 2/20 and yolo_seg 16/20 at 1 CPU with 8 busy loops. The tests now check each cap on a clock that load cannot shift: capture stamps, the rate gate's own monotonic time, and the image age inside the publisher. They pass 20/20 under both load levels, and seven deliberately broken variants of the nodes are all still caught.

### Follow-ups
- None opened. Observation, not a bug: the Docker Desktop VM's wall clock steps back ~140 ms about twice a minute under load (row 6). Anything stamped with wall time on that host can see stamps go back.
