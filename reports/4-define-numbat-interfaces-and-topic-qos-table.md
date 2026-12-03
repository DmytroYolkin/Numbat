# #4 — [infra] Define numbat_interfaces and topic/QoS table

| Field | Value |
|---|---|
| Issue | #4 |
| PR | see PR "Closes #4" |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | final |

## Report

**Goal / acceptance:** §10.2, §10.3, CTL-02, G-14.
1. The package builds in CI and the Python and C++ types are importable.
2. The topic table covers all nodes of context/01 §10.3 and has a QoS column.
3. One member of each track approves.

**Result:** pass for 1 and 2. The package builds in 45 s (first build) and `colcon test` gives 8 tests, 0 failures. The table has 27 topics, 3 actions and 6 services, each with a QoS profile. Criterion 3 depends on the track reviewers (A: VLA & arm, B: navigation, C: perception & tooling), who comment in the PR.

### What we did
- `ros2_ws/src/numbat_interfaces` (ament_cmake + rosidl):
  - Messages:
    - `TaskCommand`: command_id, task_id, action, object_class, scope, source, stamp.
    - `TaskStatus`: state, paused, phase 0–6, per-box counts, battery, last error, last command reply (accepted/busy/rejected/duplicate).
    - `TaskReport`: TSK-02 report sent at task end.
    - `Detection` / `DetectionArray`: class, score, box, mask cropped to the box; header stamp = capture time.
    - `Target` / `TargetArray`: map pose, class, state, attempts, size.
    - `ActionChunk`: goal_id, phase, image_stamp, sequence, `JointTrajectory` in rad, gripper per point.
  - Actions: `Manipulate` (primitive, instruction, target or box, timeout → success / failure / uncertain + reason) and `AlignStation`.
  - Services: `NextLookout`, `ApproachPose`, `UpdateTarget`.
- Class names are strings everywhere. The field is called `object_class` because `class` is a reserved word in Python and C++.
- `docs/topics.md`:
  - QoS profiles (`SENSOR` best effort, `RELIABLE`, `LATCHED` transient local, `TF`) and the compatibility rule: our subscribers to sensor streams use best effort; our publishers that third-party nodes read use reliable.
  - Node list with track and issue.
  - Tables of topics (type, publisher, subscribers, rate, QoS), actions and services.
  - The single-owner `/cmd_vel` chain through the Collision Monitor.
- Tests (Python only, as agreed):
  - `test/test_python_types.py` (ament pytest, run by `colcon test`): constructs every type, checks the constants (phases 0–6 = §6) and checks that every generated C++ header is installed.
  - `tools/tests/test_topics_doc.py`: every §10.3 node is listed; every topic row is complete with a valid QoS; the G-14 rule holds; documented types = defined types; no class names hard-coded in messages.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `docker compose run --rm dev colcon build` (dev image of #3, Docker Desktop, 32 CPUs) | 1 package finished in 45.0 s | First package in the workspace |
| 2 | Same, with a C++ gtest + Python test | build OK | The C++ test was dropped on request: tests are Python-first |
| 3 | `colcon test` with the Python tests only | 8 tests, 0 errors, 0 failures, 0 skipped; rebuild 8.5 s | The header check ran (install path passed through `ENV`) |
| 4 | `pytest tools/tests` (laptop) | 24/24 passed | 5 new doc-consistency tests |
| 5 | CI `ros (colcon build + test)` on this PR | see PR checks | — |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| — | No failures in this issue | — |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| `object_class` instead of `class` | `class_`, `class_name` | `class` is reserved in the generated Python/C++; the name says what it is | — |
| Mask cropped to the box (mono8) | Full-frame mask; polygon | Full 640×640 masks = 410 kB per object at 10 Hz. A cropped mask stays exact for reading depth under the object | — |
| `ActionChunk` wraps `trajectory_msgs/JointTrajectory` + a gripper array | Flat float arrays | Standard type with joint names and `time_from_start`; plots in RViz/PlotJuggler | — |
| `TaskStatus.state` (idle/running/pausing/paused/stopping) **and** `phase` | Phase only | CTL-04 needs "pausing" vs "paused"; idle is not a §6 phase | — |
| Added `TaskReport`, `AlignStation`, `NextLookout`, `ApproachPose`, `UpdateTarget` | Leave them to #27–#30, #67 | Without them, nav and coordinator tracks cannot code against each other in parallel (issue goal) | — |
| `/metrics` = `diagnostic_msgs/DiagnosticArray` | Custom message | #69 can add values without changing a message | — |
| `/cmd_vel` chain through one Collision Monitor; station_align publishes on its input only during an AlignStation goal | twist_mux; separate topic | One wheel owner (§10.4); Collision Monitor also protects docking (NAV-10). To confirm in #25/#30 | — |
| Tests in Python, no C++ test | gtest per type | Team preference; the C++ type support is still compiled by rosidl, and the headers are checked | — |

### Adjustments
- None to the design. Contracts follow context/01 §6, §8, §10, §11.2.
- Driver topic names are assumptions until EC-06 (#19).

### Evidence
- Files: `ros2_ws/src/numbat_interfaces/`, `docs/topics.md`, `tools/tests/test_topics_doc.py`.
- Measurement setup: numbat-dev:jazzy image (#3), ROS 2 Jazzy snapshot 2026-11-16, Docker Desktop 27.5.1.

### Report-ready summary
All inter-node contracts are fixed in one ROS 2 interface package (`numbat_interfaces`) and one table (`docs/topics.md`), so the three tracks could develop in parallel. Messages carry the capture time of their source image, so latency and image-age checks are possible end-to-end. Commands carry unique command and task IDs, and class names are strings from the config. Every topic has a QoS profile: sensor streams best effort, commands reliable, state latched. Python tests keep the documentation and the message definitions consistent.

### Follow-ups
- #19 (EC-06): confirm the driver topic names and QoS; update the table.
- #25 / #30: confirm the `/cmd_vel` chain.
- #69: list the `/metrics` keys.
