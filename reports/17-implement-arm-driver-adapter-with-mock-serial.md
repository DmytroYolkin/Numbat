# #17 — Implement arm_driver adapter with mock serial

| Field | Value |
|---|---|
| Issue | #17 |
| PR | Linked from issue #17 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-04 |
| Status | final for robot-free implementation; physical integration unverified |

## Report

**Goal / acceptance:** EC-04 / SAF-04: mock serial joint read loop and command execution,
limit rejection, record/replay equivalence, configurable joint-state publication >=10 Hz.
**Result:** Robot-free acceptance passes: 27 tests, including ROS publication observed
at 19.907 Hz with a 20 Hz request. No physical arm or serial session was used.

### What we did
- Added `numbat_arm_driver`, a ROS-independent execution core, deterministic mock serial
  backend and optional MyCobot280 adapter with explicit endpoint calibration.
- Added whole-plan and per-dispatch joint/workspace guards, base interlock, cancellation,
  serial fault handling, cross-request rate limiting and feedback-based outcomes.
- Added carry service, namespaced low-level Manipulate result, guarded manual/replay
  trajectory input, deadman gamepad hook and a deliberately disabled-by-default VLA
  chunk hook for #56. Global `manipulate` stays with `vla_adapter`.
- Added telemetry recording/JSON replay, units/order checks and ROS integration tests.
- Kept synthetic mock FK/workspace separate from the unchanged real robot configuration.

### Trials
| # | Setup / change | Result | Observation |
|---|---|---|---|
| 1 | Host Python 3.12.4, initial core tests | 18 passed in 1.36 s | Command execution, guarded rejection, roundtrip replay and adapter mapping exercised without ROS/hardware. |
| 2 | ROS Jazzy colcon build, interfaces + arm | 2 packages built in 54.5 s | Existing interface definitions compile with the new ament Python package. |
| 3 | Added cross-request pacing/late-dispatch checks; rebuilt arm | 1 package built in 4.11 s | Prevent separate jog requests bypassing control-rate limits. |
| 4 | ROS/core tests | 24 passed in 3.02 s, 0 skipped | Observed mock joint-state rate 19.907 Hz; interlock loss stopped after first point, later point unsent; out-of-limit target produced zero writes. |
| 5 | Full ROS workspace build/test | Three packages built in 6.47 s; colcon reported 58 test entries, 0 failures in 26.6 s | Includes existing interface/mock tests and initial 24 arm cases. |
| 6 | Cancellation-before-start, deadline and TBD-workspace regression checks | 27 passed in 3.04 s; observed mock rate 19.973 Hz | Validation time counts against request timeout; a cancelled worker request cannot revive. |
| 7 | Final no-write rejection check | 27 passed in 2.96 s; observed short-window rate 21.140 Hz | Test teardown emitted a Destroyable warning; moved action-client destruction until after executor shutdown. Publication rate is a short fixture observation, not a physical timing guarantee. |
| 8 | Final test teardown and rejection verification | 27 passed in 3.45 s; observed short-window rate 20.651 Hz | No unhandled teardown warning; colcon reported 61 total test entries, 0 errors/failures/skips with existing workspace results. |
| 9 | First GitHub ROS CI run | 2 failures among 61 reported test entries | New interlock test dereferenced a not-yet-assigned future after observing an early worker command; existing mock camera replay timing also exceeded its upper bound (470.616 ms vs <400 ms). |
| 10 | Full local ROS rerun after future synchronization fix | 61 reported test entries, 0 failures in 26.5 s; 27 arm cases passed in 3.91 s | Existing camera timing test passed without changes; CI rerun still required. |

### Errors and fixes
- No failed test run in the initial arm trials. Review identified and fixed a potential
  rate-limit bypass between separate one-point jog jobs before ROS verification.
- Further review made cancellation generation explicit for submitted worker jobs and
  counted plan-validation time against the caller's deadline. Plan rejection does not
  issue motion/stop writes unless a command was attempted; partial serial failures do stop.
- CI exposed a test synchronization race: observing a worker command does not mean the
  submitting callback has already assigned its future. Wait for the non-None future
  before checking completion. Existing camera replay timing code is unchanged; rerun
  CI to distinguish its timing-dependent failure from a persistent regression.
- Vendor gripper state flags and position values must not be conflated. The adapter
  requires measured open/closed position endpoints instead of assuming 0 or 100 is open.
- Picking/placing cannot be declared successful from serial acknowledgements; unsupported
  policy primitives return an explicit `uncertain` result without motion.

### Decisions
| Decision | Alternative | Reason | DEC-ID |
|---|---|---|---|
| Mock backend default and explicit hardware gate | Auto-open first serial device | No measured port/FK/workspace/gripper calibration exists | No robot configuration change |
| Fail closed for TBD carry/workspace | Guess a folding pose or permissive box | Physical values are owned by lab checks | No approved specification change |
| Guard plugin required for VLA chunks | Accept any current-looking chunk | Current-goal/phase/collision guards belong to #56 | No change to global action ownership |
| Separate dispatch schedule from reached feedback | Treat write success as completion | Firmware timing and final position must be observed | No success-metric change |

### Adjustments
- Robot/model configuration unchanged. New package interfaces and implementation
  tolerances are documented for review; no physical operation or specification
  approval is implied. Reconcile missing full context after #2 lands.
- Sampled tool-point workspace checks are not self-collision/full swept-volume checks.

### Evidence
- [Package documentation and physical gate](../ros2_ws/src/numbat_arm_driver/README.md)
- [Core tests](../ros2_ws/src/numbat_arm_driver/test/test_core.py)
- [ROS rate/interlock/action tests](../ros2_ws/src/numbat_arm_driver/test/test_node.py)
- [ROS test log](assets/17/arm-tests.txt)
- [Full workspace test log after CI fix](assets/17/full-workspace-tests.txt)
- [First CI failure and diagnosis](https://github.com/DmytroYolkin/Numbat/actions/runs/47234233604)
- Setup: laptop CPU, ROS Jazzy/Ubuntu 24.04 dev image, Python 3.12, mock serial only;
  synthetic FK and bounded workspace fixtures. No Jetson/JetPack, physical power-mode,
  real serial latency, arm accuracy or grasp-success measurement was performed.

### Report-ready summary
The mock-first arm owner publishes joint/gripper state and executes guarded position
trajectories with explicit outcomes. Robot-free tests establish limit rejection,
interlock interruption, record/replay equivalence and publication above the requested
minimum. Unknown physical configuration remains blocked rather than guessed. Hardware
timing, calibrated geometry and the full VLA guard/teleoperation integration remain lab work.

### Follow-ups
- #20/#21: verify serial library/firmware, gripper type/endpoints, measured workspace,
  carry pose, FK, physical timing and stop behavior before enabling hardware.
- #56: supply current-goal/phase/collision/freshness guards and validate queue behavior.
- #57: review and validate the gamepad mapping/deadman/latency on the actual setup.
- Check the implementation against the full project context when #2 lands.
