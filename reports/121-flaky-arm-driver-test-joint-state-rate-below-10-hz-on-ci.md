# #121 — Flaky arm_driver test: joint-state rate below 10 Hz on CI

| Field | Value |
|---|---|
| Issue | [#121](https://github.com/DmytroYolkin/Numbat/issues/121) |
| PR | See the linked pull request on issue #121 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** `test_joint_read_loop_rate_and_guarded_command` should stop failing by chance.
Pass mark: the test passes in 20 consecutive CI runs, **or** its rate check moves to an on-robot
measurement.

**Result:** pass, by the second option. The test now checks only that the joint-state read loop is
alive and periodic (≥ 5 Hz over 2 s, after start-up). The EC-04 ≥ 10 Hz minimum belongs to the
on-robot measurement in #20.

Under CPU starvation in the dev container (4 busy processes):

| Version | 2 CPUs | 1 CPU | Lowest rate measured |
|---|---|---|---|
| Old test | 20 / 20 pass | **18 / 20 pass** (7.85 and 8.83 Hz) | 7.85 Hz |
| New test | 20 / 20 pass | 20 / 20 pass | 10.04 Hz (2× the 5 Hz threshold) |

The 1-CPU failures of the old test reproduce the CI failure (9.10 Hz).

### What we did
- Changed [`numbat_arm_driver/test/test_node.py`](../ros2_ws/src/numbat_arm_driver/test/test_node.py)
  (test only, no driver code):
  - wait for 5 messages (executor start-up), then measure the mean rate over a fixed 2 s window;
  - assert ≥ 5 Hz (`MIN_LOOP_RATE_HZ`), with a message that names a stalled loop;
  - a comment says why the EC-04 ≥ 10 Hz minimum is not checked here.
- Added a stress harness under [`reports/assets/121/`](assets/121/):
  - `stress_rate_test.sh` runs the test N times next to busy CPU-bound processes;
  - `run_before_after.sh` runs the original test (kept as `test_node_before.py.txt`) or the new one.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Old test, `docker run --cpus=2`, 4 busy processes, 20 runs | 20 / 20 pass; 11.55–20.68 Hz | Did not reproduce the CI failure |
| 2 | First fix: skip start-up, 2 s window, **median rate ≥ 15 Hz** (75 % of the requested 20 Hz). Same load | **6 of 8 runs failed**, median 11.6–14.5 Hz. Stopped after 8 runs | Under CPU starvation the 20 Hz timer really runs slower. A check against the requested rate depends on the runner. **Abandoned** ([log](assets/121/stress_run1_cpus2_first_fix.txt)) |
| 3 | Final fix: skip start-up, 2 s window, mean ≥ 5 Hz. `--cpus=2`, 4 busy, 20 runs | 20 / 20 pass; 11.68–17.99 Hz | ([log](assets/121/stress_run2_final.txt)) |
| 4 | Old test, `--cpus=1`, 4 busy, 20 runs | **18 / 20**: failures at 7.85 Hz and 8.83 Hz | Reproduces the CI failure (9.10 Hz) |
| 5 | Final fix, `--cpus=1`, 4 busy, 20 runs | 20 / 20 pass; 10.04–16.10 Hz | Lowest rate is 2× the threshold |
| 6 | `colcon test --packages-select numbat_arm_driver`, no load | 27 / 27 pass | — |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| First stress run lost its output | Docker Desktop stopped (Windows update and reboot); the pipe through `tail` buffered everything | Restarted Docker Desktop; write to a file instead of piping |
| Second stress run did nothing | `set -u` before `source setup.bash` (`COLCON_TRACE: unbound variable`) | `set -u` after sourcing |
| First fix flakier than the original | It assumed the timer keeps 20 Hz under load (trial 2) | Check only that the loop is alive and periodic |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Move the rate check to the on-robot measurement (#20). The CI test checks ≥ 5 Hz (alive and periodic) | (a) Keep ≥ 10 Hz with warm-up skip and a longer window; (b) check against the requested 20 Hz with a tolerance | (a) Not enough: with 1 CPU the real rate fell to 10.04 Hz even in the new window, so ≥ 10 Hz would still fail sometimes. (b) Failed 6 of 8 runs (trial 2). The issue's acceptance allows this option | — (test change; EC-04 itself unchanged) |

### Adjustments
- None to requirements. EC-04 (≥ 10 Hz joint-state rate) stays as specified. It is measured on
  the robot in #20 and no longer checked indirectly by a CI timing test.

### Evidence
- Stress logs: [`stress_run1_cpus2_first_fix.txt`](assets/121/stress_run1_cpus2_first_fix.txt) and
  [`stress_run2_final.txt`](assets/121/stress_run2_final.txt).
- Harness: [`stress_rate_test.sh`](assets/121/stress_rate_test.sh),
  [`run_before_after.sh`](assets/121/run_before_after.sh).
- Original test: [`test_node_before.py.txt`](assets/121/test_node_before.py.txt).
- CI failure: run 47469179708 (job "ros (colcon build + test)", 9.10 Hz), quoted in #121. The job log
  has expired.
- Setup: `numbat-dev:jazzy` on Docker Desktop (Windows 11, 32 vCPU host), `--cpus=2` or `--cpus=1`,
  4 × `python3 -c "while True: pass"`. ROS 2 Jazzy, rclpy 7.1.13, Python 3.12.3.

### Report-ready summary
The arm-driver unit test failed by chance on shared CI runners because it checked the EC-04 ≥ 10 Hz
joint-state rate. Under CPU starvation that rate really drops: 7.85 Hz with one CPU in our stress
test. The test now skips start-up and checks only that the read loop stays periodic (≥ 5 Hz over
2 s). It passed 40 of 40 starved runs, where the old test failed 2 of 20. The 10 Hz requirement is
verified where it matters, on the robot (#20).

### Follow-ups
- #20 (EC-04): the ≥ 10 Hz joint-state rate is measured there; this test no longer covers it.
