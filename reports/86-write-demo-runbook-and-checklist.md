# #86 — [docs] Write demo runbook and checklist

| Field | Value |
|---|---|
| Issue | #86 |
| PR | #173 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-08 |
| Status | interim |

## Report

**Goal / acceptance:** SAF-02, CTL-05, DEL-08. A step-by-step demo-day plan with fallbacks: setup timeline, arena rebuild, re-mapping, command-path checks (tunnel → self-signed → dictation), e-stop person, roles, recovery steps, backup video. Acceptance: the runbook is **reviewed by all three** and **one rehearsal in the lab** follows it; rehearsal notes go in this report.
**Result:** partial (interim).
- **Runbook written:** [`docs/demo-runbook.md`](../docs/demo-runbook.md).
- **Desk rehearsal on the mock stack: pass.** Its command, Pause/Continue and contact-loss steps behave as written.
- **Open:** the review by all three team members and the lab rehearsal (human steps), plus the TBDs listed in the runbook's §8.

### What we did
- Wrote `docs/demo-runbook.md`, built only on tools that exist on main:
  - §1 roles: E-stop, Operator, Tech
  - §2 before demo day: backup video kept locally, frozen commit, laptop installs, certificate accepted on each phone, pack list
  - §3 setup table: rebuild the arena per §4.2 and `arena.yaml`, power and safety, snapshot, re-map, bring-up, control server, command paths, dry run, reset
  - §4 command-path checks without moving the robot
  - §5 demo run
  - §6 recovery table
  - §7 backup video
  - §8 open points
  - §9 printable checklist
- Linked it from `docs/README.md`.
- No number was invented: durations, role names, specimens, the time limit before switching to the video, and the procedures that depend on open issues (#31, #33, #75, #68 robot part, #30) are marked **TBD**, with their owner issue.
- **Desk rehearsal (robot-free).** I ran the real laptop control server (`numbat-control --no-whisper`) against `numbat_bringup bringup.launch.py mock:=true` (#68), and walked through §4 and §5 with the same API calls the control page makes.

### Trials
Desk rehearsal in the dev container `numbat-dev:jazzy` (ROS 2 Jazzy, Fast DDS, all processes on one machine), on Windows 11 + Docker Desktop. The mock stack used the TBD substitutes the #68 tests use: test station poses, test pick zone, `fallback_range_m` 2.5. Ack times are for the local mock and are **not** robot or Wi-Fi numbers.

| # | Runbook step | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | §3 step 6: server connected to rosbridge | `connected: true`, status age 0.78 s, state `idle`, battery shown | — |
| 2 | §4 speech half: "pause" with no task | HTTP **422**, `stage: parse`, "No current task: select a task before this command." | The first draft of §4 claimed this reaches the robot as `rejected`. It does not: the laptop parser answers. §4 was rewritten into a speech half and a robot half. |
| 3 | §5: "collect all erasers" (button) | `accepted`, ack **7.4 ms** after the request | — |
| 4 | §5: Pause | `accepted` ("pausing"), ack **4.6 ms**; then state `paused`, `paused: true` | Matches the page's "Pausing… until paused" rule |
| 5 | §5: Continue | `accepted`, ack **8.0 ms** | — |
| 6 | §5 / §6: Stop | `accepted`, ack **7.2 ms**; after 60 s still in phase `return`, state `paused` | The coordinator's own error pause: "alignment at home failed: action server align_station not available". station_align is #30, not implemented yet. Added to runbook §5 and §8. |
| 7 | §6: contact loss (SAF-03), first attempt | Not paused after 13.5 s and 25.9 s | **Abandoned:** two causes. (a) The mock control layer's `mock_control_link` keeps sending `/control_heartbeat` at 1.9 Hz: new bug **#172**. (b) My script left a second page-ping loop running. |
| 8 | §6: contact loss, 3 trials (mock heartbeat off, all page pings stopped) | Paused after **2.81 s, 2.77 s, 2.73 s**; `last_error: control page contact lost`; Continue `accepted` → `running` in all 3 | Within the 3.0 s limit (`robot.yaml timing.contact_loss_pause_s`); the timer starts when the ping loop is killed, up to 0.5 s after the last ping |
| 8b | §3 step 6: dashboard + metrics | `/dashboard` HTTP 200; `/api/metrics` connected, age 0.92 s, YOLO mock 4.95 Hz | — |

Not covered by a desk rehearsal: voice through Whisper (the server ran with `--no-whisper`), the tunnel and the self-signed certificate on a phone (done in #51), real driving and arm motion, re-mapping, and the backup video.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| §4 draft: "Pause with no task reaches the robot" | Wrong assumption; the parser needs a task ID for control commands | §4 split into a speech half (parser reply) and a robot half (link badge, Safety link); the full path is in the dry run |
| §4 draft: self-signed URL on port 8443 | Copied from the #51 test setup; the server uses `--port` (default 8080) | Corrected; the phone uses the printed URL / QR code |
| Rehearsal script: `set -u` | ROS setup scripts read unset variables | Removed `set -u` |
| Rehearsal teardown hung > 10 min | `ros2 launch` did not exit on SIGINT inside the script | Killed the container; later runs end with SIGINT, then SIGKILL after 5 s |
| SAF-03 not observed (row 7) | `mock_control_link` always on in mock mode (#172), plus a leftover ping loop in my script | Mock heartbeat switched off at runtime (`connected false`), script fixed; bug #172 opened, not fixed in this PR |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Write the runbook now as a draft (decided by Dmytro) | Wait for #75 and the robot bring-up | The command, safety and fallback parts exist already. Open parts are marked TBD with owner issues. | — |
| No durations, names, specimens or time limits filled in | Estimate them | Rule: never invent numbers; durations come from the rehearsal, the rest is a team decision | — |
| Check command paths without moving the robot | Start a real task in every check | Safer during setup; the full path is checked once in the dry run | — |

### Adjustments
- None to requirements, config or context. The runbook's §8 lists the dependencies on #30, #31, #33, #68, #75 and #172.

### Evidence
- Runbook: [`docs/demo-runbook.md`](../docs/demo-runbook.md)
- Desk-rehearsal numbers: Trials table above. The script was throwaway (scratch); its steps are the runbook's §4 and §5 API calls.
- Bug found: #172

### Report-ready summary
The demo-day runbook covers roles, a setup order from arena rebuild to dry run, command-path checks (tunnel, self-signed HTTPS, dictation, buttons), recovery steps and the switch to the backup video. Every value the team still has to decide or measure is marked TBD. A desk rehearsal on the mock stack, with the real laptop server, confirmed the command, Pause/Continue and contact-loss steps. Contact loss paused the robot after 2.73–2.81 s against a 3 s limit. The rehearsal also showed that returning home needs station_align (#30), and that the mock control layer can hide contact loss (#172). The team review and a rehearsal in the lab are still to do.

### Follow-ups
- #172 numbat_bringup mock control layer masks SAF-03 when the real laptop server is connected
- Team review of `docs/demo-runbook.md` and one lab rehearsal (this issue, #86)
