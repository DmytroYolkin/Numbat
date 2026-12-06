# #111 — Rate-limited frame capture option for the perception preset

| Field | Value |
|---|---|
| Issue | [#111](https://github.com/DmytroYolkin/Numbat/issues/111) |
| PR | See the linked pull request on issue #111 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** a rate-limited capture option for the perception preset (default 1 Hz),
keeping matching colour + depth + `camera_info` triples. Acceptance:
- capture at ≤ 1 Hz with matching colour/depth pairs;
- MB/min measured against the unthrottled preset in the dev container (mock camera);
- the #39 capture protocol and the #43 plan point to it.

**Result:** pass for the two measured items (the third is open, see below). On the same 30 Hz mock
camera stream over a 60 s window:
- **All pairs matched:** `tools/record_frames.sh` kept 56 / 56 triples with identical colour, depth
  and camera_info stamps. Pair spacing was 1.000–1.067 s (0.97 Hz) and no due frame went unmatched.
- **Volume:**

  | Recording | Raw camera data | Disk (zstd_fast) |
  |---|---|---|
  | `tools/record_perception.sh` (27 Hz achieved) | 2153 MB/min | 2.37 MB/min |
  | `tools/record_frames.sh` | 74.6 MB/min | 0.105 MB/min |
  | Reduction | **28.9×** | 22.6× |

- **Incompressible worst case (noise images):** 72.9 MB/min on disk at ≤ 1 Hz. Full rate, scaled to
  30 Hz, would be ≈ 2300 MB/min; the measured 1051 MB/min is at the 13.6 Hz the mock folder source
  reached.

Pointers from #39 and #43: their documents do not exist yet (both issues are open). Comments on both
issues point to `tools/record_frames.sh`.

### What we did
- **New package [`numbat_capture`](../ros2_ws/src/numbat_capture/README.md), node `frame_capture`.**
  - Subscribes raw (serialized) to the colour, depth and camera_info topics.
  - Reads only the CDR header stamp (bytes 4–12), so nothing is deserialized.
  - Republishes the same bytes on `/capture/{color/image_raw, depth/image_raw, color/camera_info}`
    (`RELIABLE`).
  - Pairing and rate limit live in `core.PairThrottle` (no ROS imports).
  - Rate limit by **capture stamp**: consecutive triples are ≥ 1/`max_rate_hz` apart in camera time,
    which is what "frames at least 1 s apart" means for the dataset. It holds for bag replay at any
    speed.
  - A colour frame is decided only once the depth stream has passed its stamp (see Errors).
  - camera_info: the one with the same stamp, else the latest, restamped.
  - Counters: `unmatched`, `not_due`, `no_info`, `stamp_reset`. They are logged every 30 s and at
    shutdown.
- **[`tools/bag_presets.sh`](../tools/bag_presets.sh) `--max-rate HZ` (perception only) and
  `--max-pair-skew-ms MS`.**
  - Starts the node with `python3 -m numbat_capture.node` in the background.
  - Waits until the node advertises `/capture/color/image_raw`, and fails (exit 1) if the node exits
    or does not come up within 20 s.
  - Records the three `/capture/*` topics in place of the three `/camera/*` topics and keeps every
    other perception topic.
  - Stops the node with SIGINT on exit; the node logs its final stats.
  - Bad input exits 2: `--max-rate` on nav/vla, a rate ≤ 0 or not a number, or the skew option
    without `--max-rate`.
- **New wrapper [`tools/record_frames.sh`](../tools/record_frames.sh)**
  (= `bag_presets.sh perception --max-rate 1`) and a `lab_up.sh record_frames` layer.
- **Docs:**
  - [`docs/topics.md`](../docs/topics.md): `/capture/*` row.
  - [`docs/lab-runbook.md`](../docs/lab-runbook.md): preset table row, record and replay examples
    (`ros2 bag play --remap`).
  - [`tools/README.md`](../tools/README.md) and the package README.
- **Tests.**
  - `numbat_capture`, 18 tests:
    - stamp parse/restamp (LE and BE);
    - 30 → 1 Hz, depth before or after colour;
    - skew in/out of tolerance, closest depth, waiting for the exact depth, depth stamped earlier;
    - no limit / colour only, camera_info restamp, stamp reset, fast bag replay;
    - the mock camera at 30 Hz through the node;
    - integer parameter accepted.
  - `tools/tests/test_lab_up_and_bags.py`: topic swap, dry-run commands, 8 bad-input cases,
    `record_frames` in the existing preset/layer tables.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `colcon test numbat_capture`, first version (pair on arrival) | 1 of 15 failed: `max_skew_ms` 14.47, expected 0 | Mock timer jitter: a colour frame took the previous depth frame, 14.5 ms away, before its own arrived |
| 2 | Pair only once depth has passed the colour stamp | 17 / 17 pass | Two tests added: waiting for the exact depth; depth stamped earlier than colour |
| 3 | First 60 s measurement, `record_frames.sh` | Throttled bag empty (0 messages); full bag 2.41 MB | The node crashed: `-p max_rate_hz:=1` arrives as INTEGER; `sleep 1` liveness check passed before the crash |
| 4 | Node: float parameters take integers. Script: wait for `/capture/color/image_raw`. Test: integer parameter | 18 / 18 pass. Unbuilt package → `error: ... exited`, exit 1 | — |
| 5 | Measurement, synthetic camera 640×400 rgb8 + 16UC1 at 30 Hz, 60 s, both recorders at once ([result](assets/111/result_synthetic.json)) | Full: 1557 colour / 1706 depth msgs, 2153 MB/min raw, 2.37 MB/min disk. Frames: 56 triples, 74.6 MB/min raw, 0.105 MB/min disk, gaps 1.000–1.067 s, 56/56 depth and info matched | Synthetic frames compress about 900× (flat grey), so disk numbers are a best case |
| 6 | Same, noise images (folder source, worst case for zstd; [result](assets/111/result_noise.json)) | Camera reached only 13.6 Hz. Full: 1051 MB/min disk. Frames: 55 triples, 72.9 MB/min disk, gaps 1.000–1.106 s, 55/55 matched | Disk ≈ raw: noise does not compress. Per-triple cost 1.28 MB raw at 640×400 |
| 7 | Replay of the frames bag with `--remap /capture/...:=/camera/...` | `/camera/{color,depth}/image_raw` and `camera_info` published; `ros2 topic echo` got a depth header | Runbook command verified |

Node counters for trials 5 and 6 ([log](assets/111/frame_capture_stats.txt)):
`unmatched=0`, `no_info=0`, `max_skew_ms=0.0`, `out_hz` 0.965 and 0.958. `pairs_out`=59 versus 56
in the bag because the node runs a few seconds before and after the recorder.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Wrong depth frame paired (14.5 ms skew) | Greedy pairing on arrival; mock timer jitter put a frame 14 ms after the previous one | Decide a colour frame only after a depth frame with stamp ≥ its own has arrived |
| Throttled bag empty | `max_rate_hz:=1` parsed as INTEGER → `InvalidParameterTypeException`; liveness check too early | `dynamic_typing` for float parameters; record only after the node advertises its output; test for integer values |
| `ros2 topic list` showed no topics right after `ros2 bag play` started | ROS daemon starting in a fresh container | None needed: `--no-daemon --spin-time 2` (and later calls) show the topics. The preset's readiness loop retries for 20 s |
| Tool tests fail on the Windows host | Host `bash` is not the Linux bash the tests expect (existing tests fail the same way) | Run in the dev container, as CI does: 82 / 82 pass |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Small capture node (`numbat_capture`) | `topic_tools throttle` on each topic | A per-topic throttle cannot keep colour and depth from the **same** frame: each topic is throttled on its own. `topic_tools` is also not in the image | — |
| Rate limit by capture stamp | By arrival (wall) time | The dataset needs frames ≥ 1 s apart in camera time. Works for bag replay at any speed | — |
| Raw (serialized) subscriptions | Deserialize, then republish | No CPU spent on 30 Hz images on the Jetson; output bytes are identical to the input | — |
| Record `/capture/*` names | Republish under `/camera/*` in another namespace | Keeps the full-rate and throttled data apart. Replay uses `--remap` (documented, trial 7) | — |
| `max_pair_skew_ms` default 20 ms | — | Slightly above half a 30 Hz frame period (16.7 ms). The closest depth frame is always chosen, so the tolerance only decides when a frame with dropped depth is skipped. **Not a robot spec:** check the Orbbec colour/depth stamp offset on the robot (EC-06 / #19) and set it in the session plan if needed | — |

### Adjustments
- None to requirements. `docs/topics.md` gains the `/capture/*` row; `lab_up.sh` gains a
  `record_frames` layer.

### Evidence
- [`reports/assets/111/measure_capture.sh`](assets/111/measure_capture.sh): runs the mock camera
  and both recorders at once.
- [`analyse_bags.py`](assets/111/analyse_bags.py): counts, raw bytes, disk size, pairing and gaps.
- [`make_noise_frames.py`](assets/111/make_noise_frames.py): generates the noise frames.
- Results: [`result_synthetic.json`](assets/111/result_synthetic.json),
  [`result_noise.json`](assets/111/result_noise.json),
  [`frame_capture_stats.txt`](assets/111/frame_capture_stats.txt).
- Measurement setup:
  - dev container `numbat-dev:jazzy` on Docker Desktop (Windows 11, 32 vCPU, 16 GB for Docker);
  - ROS 2 Jazzy, rclpy 7.1.13, rosbag2 0.26.11, Python 3.12.3;
  - MCAP + `zstd_fast`; mock camera (`numbat_mock/camera_replay`) at 640×400.
  - Not measured on the Jetson or with the real Orbbec camera.

### Report-ready summary
`tools/record_frames.sh` records colour, depth and camera_info at most once per second for dataset
capture. A small node pairs the three by stamp and forwards the original serialized messages, so it
never decodes an image. On a 30 Hz mock camera every recorded triple shared one stamp and frames were
1.00–1.07 s apart. Raw camera data fell from 2153 to 75 MB/min (29×). Even for incompressible
images the bag grows at only 73 MB/min, about 4.4 GB per hour of recording.

### Follow-ups
- On the robot, check the Orbbec colour/depth stamp offset against `max_pair_skew_ms` (EC-06 / #19).
- #39 / #43: point the capture protocol and the capture plan to `tools/record_frames.sh` (issue
  comments posted).
