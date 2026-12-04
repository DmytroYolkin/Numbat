# #57 — [vla] Build LeRobot recording with gamepad jogging

| Field | Value |
|---|---|
| Issue | #57 |
| PR | See linked pull request on #57 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-04 |
| Status | final for robot-free acceptance; physical pilot remains #60 |

## Report

**Goal / acceptance:** §9.1, DEL-06. Record gamepad demonstrations with both cameras,
joint/gripper feedback, dispatched targets, instruction and specimen/session metadata.
1. A recorded mock episode loads in the LeRobot training script: **pass** through its
`make_dataset` factory, with a real DataLoader batch and SmolVLA's 50-step action chunks.
2. Recording rate and dropped frames reported: **pass**; every committed episode
includes requested/effective rates, scheduled/recorded frames and categorized drops.

**Result:** mock acceptance passes. Two 12-frame episodes at 10 Hz export and load with
both 16×12 RGB camera fixtures, seven-value state/action vectors, instructions and
distinct specimen metadata. A deterministic 20-frame/2 s trial reports 10 Hz and zero
drops. These are synthetic data and do not establish physical robot capture quality.

### What we did
- Added `numbat_recording`: a specialization of the merged #17 arm node with rising-edge
  start/stop/discard, six joint axes and gripper buttons. Default backend remains mock.
- #17 still owns the serial port, interlocks, limits, cancellation and dispatch.
  The recorder observes successful backend writes, not attempted Joy targets. No base
  command publisher, hardware auto-enable, alternate serial owner or guard bypass.
- Stages bounded-cache receive-time-associated RGB/state/action samples on a fixed grid.
  Stores source image stamps and receive times explicitly; does not claim optical sync.
  Rejects stale/skewed inputs and counts skipped timer slots without filling gaps.
- Atomic episode commit, active-only discard, metadata validation and invalidation on
  motion failure. Targets from failed motions are cleared even between episodes.
- Added offline `vla/recording/export.py`: real LeRobot writer, continuous-episode
  validation, image storage, native instruction/task field and metadata/clock sidecar.
  Refuses existing output, failed/dropped/empty/mixed-format data; no uploads.
- Added VLA CI coverage and operator documentation. No existing environment pins,
  robot configuration, approved model, safety threshold or physical calibration changed.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Git fetch / initial Windows uv CPU install | failed before tests | Local issuer was unavailable to bundled TLS stores; Windows system trust fixed both |
| 2 | First ROS build, local isolated Jazzy container | 3 packages built, 44.2 s | No devices, no network; only local synthetic tests |
| 3 | Initial pinned LeRobot export/load trial | 11 pass, 1 assertion failure, 66.15 s | Export and loader succeeded; expected image shape omitted the observation time axis |
| 4 | Corrected loader assertions and initial recorder tests | 13 pass, 18.30 s (VLA); 13 pass, 2.46 s (ROS) | Batches include `[batch, time, channels, height, width]` |
| 5 | Expanded episode/export, existing public-dataset repair and lock tests | 33 pass, 22.96 s | Two episodes / 24 frames load; action chunk length 50; camera pixels, labels, metadata and boundaries checked |
| 6 | Full local ROS workspace + repo tools | 75 colcon test entries, 0 failures; 37 tool tests pass, 1.90 s | Includes recorder controls and guarded mock dispatch; SYS-03 isolation checks pass |

| 7 | Final recorder controls and failure-state regression | 14 pass, 2.38 s | Stop/discard suppress further jogging; failed targets cannot seed a later episode |

| 8 | First GitHub ROS run [47339762173](https://github.com/DmytroYolkin/Numbat/actions/runs/47339762173) | 13 recorder tests pass, 1 setup error (0.60 s) | New test conftest lacked the config import path; local PYTHONPATH masked it |

| 9 | CI-style colcon recorder test with no extra local PYTHONPATH | 14 tests, 0 errors, 0 failures | Config test import fix verified in a fresh network-isolated container |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Git/uv certificate error on Windows | Bundled trust store lacks local issuer | Git `http.sslBackend=schannel`; uv `--system-certs`; TLS verification preserved |
| Initial training batch assertion failed | SmolVLA observation history adds a length-one time dimension | Verified actual loader API and corrected expected image/state shapes; checked actual pixel/action values |
| TorchCodec warning on this Windows machine | FFmpeg libraries not found by optional decoder | Image-based storage needs no video decoder; export and training loader tests pass |
| Recorder setup error in first ROS CI | New test did not expose the external config package; the local command had supplied PYTHONPATH | Add repo config path in recorder conftest, as existing arm tests do; isolate DDS on localhost/domain 92; reproduce without extra PYTHONPATH |
| Read-only test mount warned about pytest cache | pytest tried writing beside tests | Final direct tests disable cache; no source writes needed |
| Potential timer-phase false drops | Timer start is independent of button press | First tick anchors the grid, nearest-grid selection tolerates sub-half-period jitter; skipped slots still counted |
| Failed motion could seed a later episode | Last dispatched target otherwise survives between episodes | Clear target on invalidation; regression test covers failure before start |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| ROS staging + offline LeRobot conversion in existing train environment | ML libraries in ROS; install current training stack on robot | SYS-03; keeps #15's environment isolation, works without Jetson ML runtime changes | No spec change |
| Observe guarded backend dispatch inside recorder specialization | Label attempted Joy commands; label measured joints as actions | Rejected commands are not demonstrations; actual dispatched targets remain distinct from feedback | No spec change |
| PPM staging, LeRobot image storage | Live video encoding; new codec dependencies in ROS | Standard-library capture, actual writer/loader verification, no FFmpeg requirement; larger disk usage documented | No spec change |
| Reject whole episodes with gaps/failures | Compress timestamps; repeat missing frames; silently skip bad episodes | Keeps fixed-rate action chunks and exposes capture faults | No spec change |
| Receive-time age/skew association with source clocks retained | Exact header matching; assert hardware synchronization | Independent cameras do not promise equal stamps; bounded software association is explicit and testable | No spec change |

### Adjustments
- No changes to approved config/spec or requirement thresholds. New recorder parameters
  are configurable acquisition settings; this PR does not certify VLA-04 latency or
  establish camera extrinsics, hardware time synchronization or measured joint limits.
- No changes bundled for other issues. #15 and #17 were closed before starting #57.
  #15's report still has Jetson-runtime follow-ups; offline dataset creation uses the
  existing laptop CPU environment and does not resolve those hardware/runtime items.

### Evidence
- [VLA tests](assets/57/lerobot-tests.txt), [ROS recorder tests](assets/57/ros-tests.txt),
  [full ROS and tool regression](assets/57/full-ros-tests.txt), [first CI failure](assets/57/ci-first-failure.txt), and [CI-style reproduction](assets/57/colcon-ci-repro.txt).
- [Recorder/tests](../ros2_ws/src/numbat_recording/), [export/tests and operator guide](../vla/recording/).
- Measurement setup: Windows laptop AMD Ryzen 9 7940HX, CPU tests (no GPU), Python
  3.12.4, pinned LeRobot 0.7.0 / PyTorch 2.14.1+cpu; local Docker `numbat-dev:jazzy`
  (Python 3.12.3 / Ubuntu 24.04 / ROS Jazzy). Laptop power mode not controlled; these
  times are verification durations, not performance or Jetson latency claims. Synthetic
  image fixture 16×12 for LeRobot, 4×3 for ROS integration; no physical camera/arm IO.

### Report-ready summary
The robot-free demonstration recorder now stages both camera streams, arm/gripper
feedback, guarded dispatched actions and complete episode metadata under gamepad
controls. Offline export writes actual LeRobot data and a mock dataset loads through
the training script's factory with SmolVLA action chunks. Rate and dropped-frame reports
are retained and invalid episodes are rejected. Physical pilot capture remains to be
validated after camera mounting and measured arm configuration are ready.

### Follow-ups
- #60: validate one real pilot episode and inspect observations/actions before bulk capture.
- Confirm secure wrist-camera mounting, view and timestamps; camera calibration remains
  a physical setup prerequisite, not proven by a live preview.
- Reconcile observed hardware joint values/limits, serial reset behavior, measured
  workspace/FK and gripper endpoints before enabling the inherited hardware backend.
- Transfer/export regularly: two raw 640×480 RGB streams at 10 Hz cost approximately
  18.4 MB/s (calculated), so staging must be budgeted; no physical storage-throughput
  benchmark was performed here.
