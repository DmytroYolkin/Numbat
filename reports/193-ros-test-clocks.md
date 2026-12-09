# #193 — Stabilize ROS adapter and station cadence tests

| Field | Value |
|---|---|
| Issue | #193 |
| PR | Closes #193 |
| Author(s) | Maksym |
| Date | 2026-12-09 |
| Status | final |

## Report

**Goal / acceptance:** Use controlled time for adapter prefetch and station cadence while preserving the ROS and IPC paths, docking convergence, speed cap, idle silence, and cancellation tests.

**Result:** Pass. Controlled tests verify each post-initial adapter request occurs 200 ms before the previous chunk ends and that the station schedules a command every 50 ms during the loop. The live ROS action and mock plant still exercise docking. Production code and safety settings are untouched.

### Trials

| Trial | Setup | Result |
|---|---|---|
| 1 | Original adapter timing test on GitHub PR #185 | Only 2 of 5 subsequent chunks requested ahead. Failed the required 3 of 5. |
| 2 | Original station cadence test on GitHub PR #189 | Subscriber interval p95 585 ms, exceeding the test limit of 500 ms. |
| 3 | Original adapter timing test in local network-isolated Jazzy | Only 1 of 5 subsequent chunks requested ahead. |
| 4 | First controlled-clock prototype | Adapter passed. Station simulation hit its real 20 s test deadline under local load and the cadence fixture needed two more settled readings. |
| 5 | Final targeted tests in local network-isolated Jazzy | Each controlled-clock test passed 5/5 repeated invocations. |
| 6 | Full station alignment package in isolated Jazzy | 17 passed, including live ROS closed-loop docking, idle silence and cancellation. |
| 7 | Local full adapter suite, first attempt | Collection could not import the mock ROS package from the temporary source layout. Added the mock package to the container's Python path. |
| 8 | Local full adapter suite, with mock package available | 20 passed and 1 failed. The separate mock-stack test observed 616 ms and 404 ms image ages against its 400 ms wall-clock limit. |
| 9 | Targeted mock-stack retry, with OpenBLAS and OMP limited to one thread | 1 passed in 3.06 s. The mock-stack test and its 400 ms limit are unchanged. |

### Errors and fixes

The adapter previously timed sleeps with the host's monotonic clock. The revised test advances simulated schedule time, including a 50 ms inference delay, while retaining the real ROS action and Unix socket. The station cadence test clocks publishes at the controller, where scheduling can be checked independently of subscriber delivery. The ROS integration test integrates one controller step per received command and gives the simulated goal up to 45 s to complete on the runner.

### Decisions and adjustments

Assert the adapter's configured 200 ms overlap and the docking controller's 20 Hz nominal loop against their simulated clocks. The dock continues to have its speed, convergence and stop behavior checked through ROS. Real elapsed rate and p95 on the robot require the lab measurements.

### Evidence

- [Adapter regression](../ros2_ws/src/numbat_vla_adapter/test/test_adapter.py) and [station regressions](../ros2_ws/src/numbat_station_align/test/test_node.py).
- Measurement setup: Apple M4 with 24 GB RAM and AC power, Docker arm64 Ubuntu 24.04.5, ROS 2 Jazzy, Python 3.12.3, Docker networking disabled. No physical hardware connected.

### Report-ready summary

Both scheduling regressions now assert their exact timing contracts using controlled time. Real ROS actions, Unix socket communication and the station's simulated docking still run in the test suite.

### Follow-ups

- Repeat real docking publish-rate and VLA latency measurements in the lab.
