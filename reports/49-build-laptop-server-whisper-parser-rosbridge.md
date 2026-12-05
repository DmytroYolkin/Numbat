# #49 — Build laptop server: Whisper + parser + rosbridge

| Field | Value |
|---|---|
| Issue | [#49](https://github.com/DmytroYolkin/Numbat/issues/49) |
| PR | See the linked pull request on issue #49 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** SYS-02, SPE-02, §3.1: a laptop service that turns a clip or button press into a
robot command and relays robot status back. It covers:
- clip → faster-whisper → parser (#48) → `/task_command` via rosbridge;
- a status stream to the browser;
- a per-command timing log (end of speech → command → robot ack);
- an access-code check.

Acceptance: (1) end to end on the mock robot: clip in → command on ROS → ack back; (2) per-stage
timings in the log.

**Result:** pass.

1. **End to end, against a real `rosbridge_server` in the Jazzy container** (3/3 runs):
   - The clip comes in, becomes `/task_command` (`sort everything`), and the stand-in's ack on
     `/task_status` comes back in the HTTP response.
   - A second clip "pause" goes out with the robot's current `task_id`.
   - Publish → ack through rosbridge took **3.5–3.8 ms**.
2. **Per-stage timings** (received, decoded, transcribed, parsed, published, acked; ms after end of
   speech) go to every response, a JSON-lines log and `/api/timings`.

The e2e test uses a fake transcriber, because faster-whisper is not in the dev image. Real Whisper time
on the team laptop is in EC-10 (#18): `base.en` int8 **606 ms p50 / 634 ms p95** for a 3 s clip. The
server logs it per command as `transcribed − decoded`.

### What we did
- **`laptop/numbat_laptop/rosbridge.py`:** a stdlib-only WebSocket client (RFC 6455) and a rosbridge v2
  client.
  - WebSocket features: handshake with `Sec-WebSocket-Accept` check, masked frames, 16/64-bit lengths,
    fragmented messages, ping/pong, close.
  - Rosbridge ops: `advertise`, `publish`, `subscribe`.
  - Background reconnect that re-sends advertise/subscribe; `publish` raises while disconnected.
- **`laptop/numbat_laptop/control_server.py` (`numbat-control`):** stdlib `ThreadingHTTPServer`.
  - `POST /api/clip`: decode (WAV, or ffmpeg for browser formats), enforce the clip length from config
    (6 s), faster-whisper (model `speech.selected`, else `speech.default`; `--model` overrides), parser,
    publish, then wait for the ack (`TaskStatus.last_command_id == command_id`, `--ack-timeout-s` 3 s).
  - `POST /api/command`: buttons/text through the same parser. Control commands without a task ID use
    the current `task_id` from `/task_status`.
  - `GET /api/status`, `GET /api/events` (Server-Sent Events on every status change), and
    `GET /api/timings`.
  - Access code on all `/api/*` (header, or `?code=` for EventSource), compared in constant time; binds
    to 127.0.0.1 by default.
  - Command stamp = end of speech (`X-Speech-End-Ms`) or button time.
- **Tests:**
  - `test_control_server.py` (8, fake bridge and transcriber): clip → command → ack with timings, button
    with the current task, rejections (parse 422, clip > 6 s 413, missing task, bad JSON), access code,
    no ack 504, rosbridge down 503, status + SSE stream, config model, WebSocket framing.
  - `test_control_e2e.py` (1): real rosbridge + coordinator stand-in.
- `laptop/README.md`: control-server section. `pyproject.toml`: `numbat-control` script.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Unit tests (fake bridge, fake transcriber) | 8/8 pass; all laptop tests 112/112 | |
| 2 | E2E, first version: latched TaskStatus published once by the stand-in | Fail: no status reached the server | rosbridge subscribed before discovering the publisher, so with volatile durability it missed the single latched message |
| 3 | E2E: stand-in republishes at 1 Hz (as the coordinator does, "on change + ≥ 1 Hz") | 3/3 pass. Timings (ms after end of speech): received 28–31, decoded 79–88, parsed 79–88, published 79–88, acked 83–92 | Publish → ack 3.5–3.8 ms via rosbridge. `decoded` includes reading a 1 s WAV twice, about 50 ms (container on Windows). |
| 4 | `tools/ci/pytest_packages.sh` in the dev container | config 43, bench 28, laptop 112, tools 70: all pass | |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| E2E got no status through rosbridge | One latched message published before rosbridge's subscription matched (volatile) | The stand-in republishes at 1 Hz, matching the coordinator contract; the README notes that the coordinator must keep publishing at ≥ 1 Hz |
| A transcriber exception dropped the HTTP connection; the page saw only "Failed to fetch" (found in the #50 browser test) | `submit_clip` did not catch errors from the speech model | Caught: the page gets HTTP 500 `{"stage": "transcribe", "reason": …}` and the attempt is logged; `test_transcriber_error_answers_with_json` |
| `pause` without a task ID rejected by the parser (`task_required`) | Controls need a task; the phone does not know it | The server fills in the robot's current `task_id` from `/task_status` and re-parses |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Own stdlib rosbridge/WebSocket client (~250 lines) | `roslibpy`, `websocket-client`, tornado client | No new dependency on the laptop. The protocol subset is small and tested both offline (framing) and against the real rosbridge_server. | none |
| Ack = `TaskStatus.last_command_id == command_id` | A separate ack topic or service | Uses the existing TaskStatus fields (`last_command_reply` / `message`) that the coordinator fills (CTL-02) | none |
| Model = `speech.selected`, falling back to `speech.default` while selected is TBD | Refuse to start | `default: base.en` is the configured starting point (§8.2), not a guess. #53 sets `selected`; `--model` overrides for tests. | none |
| SSE for the status stream | WebSocket to the browser; polling | One-way stream, works through tunnels; the browser's `EventSource` reconnects by itself | none |
| Bind 127.0.0.1 by default, access code strongly recommended (warning without it) | Bind 0.0.0.0 | Phones reach the laptop through the tunnel (EC-10); nothing else should reach the API | none |

### Adjustments
- None to config or requirements.

### Evidence
- Tests: `laptop/tests/test_control_server.py`, `laptop/tests/test_control_e2e.py` (timings printed with
  `-s`).
- Measurement setup: Windows 11 laptop, Docker Desktop (WSL2), image `numbat-dev:jazzy` (ROS 2 Jazzy,
  rosbridge_server 2.7.1, Python 3.12). Fake transcriber; Whisper timing from EC-10 (#18).

### Report-ready summary
The laptop control server turns a phone clip or a button press into a robot command:

1. faster-whisper transcribes the clip;
2. the rule parser makes a TaskCommand;
3. a small built-in rosbridge client publishes it;
4. the server waits until the robot's status acknowledges that command and returns the result.

It also streams the robot status (phase, counts per box, battery, last error, paused) to the browser,
logs the end-of-speech → command → ack timing of every command, and requires an access code.
End-to-end tests against a real rosbridge server pass, with the rosbridge round trip at about 4 ms.

### Follow-ups
- #50 control page uses this API (`/api/clip`, `/api/command`, `/api/events`).
- SPE-02 measurement with real Whisper and phones through the tunnel once #50 exists (the timing log is
  ready).
- Start rosbridge in the robot bring-up (`tools/lab_up.sh`) when the control page is used in the lab.
