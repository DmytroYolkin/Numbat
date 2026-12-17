# #229 — [infra] Mission Control demo site: voice → pick → sort runs with auto/manual steps

| Field | Value |
|---|---|
| Issue | #229 |
| PR | see the PR that closes #229 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-17 |
| Status | interim (fake robot done, real-robot check pending) |

## Report

**Goal / acceptance:** one site that runs the demo from a voice command; auto steps, interrupt → manual
from that step; VLA only for screwdriver and glue_stick; release skill; navigation and VLA code unchanged.
**Result:** partial — complete with the fake robot (17 new tests pass); not yet run on the robot.

### What we did
- `laptop/numbat_laptop/demo/`: server on :8765 (static site, SSE state, Whisper voice, proxy `/nav/*` → :8888,
  `/vla/*` → :8892, `/agent/*` → :8893), mission runner, skill registry, fake robot.
- `tools/demo/robot_agent.py`: Jetson process on :8893 — release (FK from `config/robot.yaml` + damped
  least-squares IK, straight-line path in 1 cm steps, gripper orientation kept), tegrastats power and
  energy, depth image (magma) and depth points for the 3D map.
- `laptop/pyproject.toml`: registers `numbat_laptop.demo` and the `numbat-demo` command.
- No change to `tools/live_nav/*` or `tools/friday/vla_dashboard.py`; the result of a navigation job is read
  from its `scan_status` text (checked against main after #228).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Release 5 cm forward from carry pose (IK, laptop) | reached, 2.1 mm off, gripper tilts 3.4°, J3 −56° → 0°, max 19.4° per 1 cm step | near full reach |
| 2 | Release 5 cm forward + 4 cm down | 0.1 mm off, 0.1° tilt, max 5.5° per 1 cm step | chosen default |
| 3 | Release 10 cm forward | refused (out of reach) | the agent refuses instead of moving |
| 4 | Full "collect all screwdrivers" run, fake robot | 3 objects, all steps AUTO, home | tests `test_full_automatic_run` |
| 5 | Interrupt during VLA pick / driving, fake robot | step marked interrupted, run MANUAL, VLA cancelled / base stopped | |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Interrupt returned before the VLA/nav job stopped | cancel is asynchronous on both pages | the step waits up to 8 s for the job to end (no 409 on the next start) |
| Queued command never started | the run ended just before "Queue" was pressed | queueing with no run starts the command at once |
| VLA close-up missed chunks | 1 Hz sampling vs ~3 chunks/s | separate 4 Hz chunk watcher, VLA page polled every 0.3 s |
| `test_tunnel.py` fails on the Windows laptop | test launches a shell script as an .exe (WinError 193) | unrelated to this issue, untouched |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| New site talks to existing pages over HTTP | editing the nav and VLA pages | nav and VLA already work; no risk of breaking them | — |
| Site runs on the laptop | serve from the Jetson | browser microphone needs localhost or HTTPS; Whisper already runs on the laptop | — |
| Release = 5 cm forward + 4 cm down | forward only | trial 1 vs 2 | — |
| After VLA chunks always "secure grip" | judge pick success | the VLA cannot tell if it holds the object | — |
| Loose command match after the parser | change `parser.py` | parser stays as is; e.g. "pick up the glue sticks" still works | — |

### Adjustments
- None to requirements. Release distances, grip value, stop gap and VLA timeout are settings on the Arm tab.

### Evidence
- Tests: `laptop/tests/test_demo_mission.py` (14), `tools/tests/test_demo_robot_agent.py` (3).
- Measurement setup: Windows laptop, Python 3.12, fake robot (`python -m numbat_laptop.demo --fake`).

### Report-ready summary
A single Mission Control website now runs the full demonstration from one voice command: the robot drives to
each object, picks it with the VLA, secures the grip, drives to the matching box and releases it, then returns
home. Every step is labelled automatic or manual; an interrupt or a failure hands the current step to the
operator, who can run, mark or skip it and resume automatic operation. A dashboard shows Jetson power and
energy coloured by phase, model timing and bandwidth, and a 3D map combines the LiDAR map with depth points.

### Follow-ups
- Run the release once by hand on the real arm with an empty gripper, then a full run.
- VLM vs action-expert timing needs per-stage timing from the policy server.
