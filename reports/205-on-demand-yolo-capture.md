# #205 — [data] On-demand YOLO capture: one command, autonomous random drive or remote-control drive on the map

| Field | Value |
|---|---|
| Issue | #205 |
| PR | see the PR that closes #205 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | interim (home part done; the Friday checkbox is open) |

## Report

**Goal / acceptance:** #43/#44 data with more variety, captured whenever the robot is free, by one command, in an autonomous or a remote-control mode.
**Result:** partial — start/stop/status and both modes pass on the mock; the session folders pass QA and `prepare_labelling.py` unchanged. The Friday sessions (≥ 3, ≥ 1 per split) are open (#208).

### What we did
- `tools/capture_yolo/capture_yolo.py`: `start --split --layout --minutes --mode {auto,teleop}`, `status`, `stop`. `start` writes the session folder and `session.yaml` (DEC-019 specimens from `config/specimens.yaml`) and returns. A detached supervisor records with `bag_presets.sh perception --max-rate 1` (colour, registered depth, `/tf` incl. AMCL's `map → odom`, `/odom`), runs the drive, then `bag-info.txt`, `SHA256SUMS`, `qa_bag.py`, `qa_select.py`. Progress goes to `status.json` / `capture.log`.
- `tools/capture_yolo/random_goals.py`: random Nav2 goals in `arena.yaml floor_polygon_m` (#203) with a 0.55 m wall margin, random yaw, 2.5 s look, `/speed_limit` 0.20 m/s. Stops on time, E-STOP, depth obstacle < 0.40 m (above the 0.3 m blind zone), 3 Nav2 failures; exit 5 while the polygon is TBD, and the supervisor then runs `auto_perimeter.py`.
- `tools/capture43/web_teleop.py`: `--map` (map PNG, robot pose from TF and its trail on the page, stdlib PNG encoder), `--auto-topic` (forwards Nav2 under the same caps / ramp / 0.3 s staleness; operator wins), `/teleop/estop` topic. Without the flags it behaves as in #43.
- `numbat_nav/launch/nav2.launch.py`: `cmd_vel_out:=` (collision_monitor output), so `web_teleop` stays the only `/cmd_vel` publisher during capture.
- `tools/capture_yolo/README.md` with the capture card (colour mix per split, cardboard walls, no floor tape, light/floor variety, safety).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Auto, mock, 24 s | 3 goals sent, then SIGINT traceback, no summary | recorder (24 s) ended before the drive (also 24 s, started 4 s later) |
| 2 | Drive ends 3 s before the recorder; SIGINT/SIGTERM → cancel goal, print summary | `goals_reached=2 exit=0`, 21 pairs, 15 kept | |
| 3 | Teleop, mock, `stop` after ≈ 15 s | phase `failed`: mcap "read failed" | `stop` signalled the process group; `timeout` in `bag_presets.sh` moves `ros2 bag` into its own group, so it was SIGKILLed after 30 s |
| 4 | Stop = SIGTERM to the whole session (`pkill -s`), like `--duration` | `done`, 8 pairs, recorder down in < 1 s | |
| 5 | Wait for children after the shell exits | +20 s per session | the `ros2` CLI daemon lives in the session; now only `bag record` is waited for |
| 6 | Manual: auto 0.5 min + teleop (no driving) 20 s, then `prepare_labelling.py` | auto 26 pairs / 19 kept; teleop 13 / 1 kept (12 duplicates — robot stood still); manifest train 19, val 1 | session folders accepted unchanged |
| 7 | `nav2.launch.py cmd_vel_out:=cmd_vel_auto` with `mock_base` | `/cmd_vel_auto` 1 publisher (collision_monitor), `/cmd_vel` 0 publishers | |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Unfinished mcap after `stop` | process-group signal did not reach `ros2 bag` (trial 3) | session-wide SIGTERM, then SIGKILL after 30 s |
| `stop` reported "still running" in the test | the supervisor was a zombie child of pytest | `alive()` treats state `Z` as finished |
| Drive traceback at the end | rclpy's own SIGINT handler | `SignalHandlerOptions.NO` + own handler |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| `web_teleop` owns `/cmd_vel` and forwards Nav2 | Nav2 drives the wheels directly; a `twist_mux` | the #43 caps, ramp, deadman and latched E-STOP stay the single safety layer for both modes; no new package on the robot | — |
| Plain scripts in `tools/` | ROS package | same as `tools/capture43`; runs inside the robot container, no build | — |
| Frames chosen offline (`qa_select.py`) | cut video into frames | already proven in #43 | — |

### Adjustments
- None to requirements. Known gap: low objects are not in the Nav2 costmap, so auto mode may push them (capture card says so).

### Evidence
- `tools/tests/test_capture_yolo.py`: 10 passed in the dev container (8 unit + auto and teleop end to end, 62 s); 8 passed + 2 skipped on the host.
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy`, `numbat_mock` base (NavigateToPose, 0.2 m/s) + synthetic camera, `bag_presets.sh perception --max-rate 1`.

### Report-ready summary
Data capture for the detector is now one command with two driving modes: random navigation goals inside the measured arena floor, or remote control with the map, robot pose and trail on the web page. Both modes keep the #43 safety layer (speed caps, deadman, latched E-STOP), because the web remote is the only node that drives the wheels and passes on Nav2's commands. On the mock robot both modes start, stop on command or time, and produce session folders that the existing QA and labelling tools accept unchanged.

### Follow-ups
- Friday (#208): ≥ 3 sessions (≥ 1 per split) with the new colour mix; frame counts per split; check the auto-mode goal margin on the real arena.
