# #50 — Build control page UI (voice, buttons, status, report)

| Field | Value |
|---|---|
| Issue | [#50](https://github.com/DmytroYolkin/Numbat/issues/50) |
| PR | See the linked pull request on issue #50 (stacked on #49's PR #120) |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final for the automated part; mobile Safari voice check open (see Result) |

## Report

**Goal / acceptance:** CTL-04, CTL-06, TSK-02, DEL-04: one page for laptop and phone with
- push-to-talk, a button for every command and a text box fallback;
- a status panel where "Pausing" turns into "Paused" only after robot confirmation;
- a task report (objects per box, failures, duration), in a responsive layout.

Acceptance:
- (a) every command works by button and by voice on the mock robot;
- (b) CTL-04 verified with a delayed mock confirmation;
- (c) works in Chrome and mobile Safari.

Verification: screen recordings.

**Result:** (a) and (b) pass; (c) passes for Chrome and is **open for mobile Safari**.
**36 / 36 browser checks pass** ([checks.json](assets/50/checks.json)):
- **(a), desktop Chrome:**
  - every button command accepted by the robot side: all 4 collect buttons, Sort everything, Pause,
    Continue, Stop;
  - "busy" shown for a collect while running;
  - every voice command (push-to-talk with a real recorded clip) accepted: collect all, pause,
    continue, stop, sort everything;
  - text box works, and a question is rejected with the parser's message.
- **(b) CTL-04:** the mock confirms Pause after 2.5 s. The page showed **Pausing…** at once and
  **Paused** only after confirmation: 2.83 s after the click (desktop and phone), and 4.36 s after
  the start of a 1.5 s push-to-talk hold (voice). It never showed Paused earlier.
- **(c):** desktop Chrome 158, plus Chrome with iPhone 13 emulation (390 × 844, touch, mobile UA):
  buttons, CTL-04, voice in tap mode, task report.
  - **WebKit 27.2 (Safari's engine) with iPhone 13 emulation: 9 / 10**
    ([checks_webkit.json](assets/50/checks_webkit.json), [recording](assets/50/recording_webkit-iphone13.mp4)):
    - pass: buttons, busy, CTL-04 (Paused 3.08 s after the click, never earlier), Continue, Stop, task report,
      Sort everything;
    - **voice not testable:** Playwright's Windows WebKit build has no `navigator.mediaDevices` and no
      `MediaRecorder`. iOS Safari has both (MediaRecorder since iOS 14.3), so voice in Safari needs a real
      iPhone over the HTTPS tunnel (#51).

Screen recordings: [desktop](assets/50/recording_chromium.mp4) (58.6 s) and
[phone](assets/50/recording_chrome-iphone13.mp4) (29 s).

### What we did
- **Page:** [`laptop/numbat_laptop/static/control.html`](../laptop/numbat_laptop/static/control.html),
  one file with no external resources (works offline). Served by `numbat-control` at `/`.
  - **Voice:** hold to talk, or tap / tap. `MediaRecorder` with webm/opus or mp4, auto-stop at
    `max_clip_s`, `X-Speech-End-Ms` sent. Without a secure context the page says "Voice needs HTTPS"
    and the buttons still work.
  - **Commands:** one "Collect all <class>s" button per class from `config/objects.yaml` (via
    `/api/config`), Sort everything, Pause / Continue / Stop, and a text box. All buttons are always
    enabled; the robot answers busy or rejected (CTL-02) and the reply is shown with its message.
  - **Status (SSE):** state, phase, objects per box with each box's class, found, unresolved,
    retries, battery, last error. A link badge shows robot connected / status N s old / robot link
    down / laptop unreachable.
  - **CTL-04:** the page shows "Paused" only when `state == "paused"` **and** `paused == true`. After
    an accepted Pause it shows "Pause sent. Waiting for the robot…" until the robot moves on.
  - **Task report:** outcome pill, duration, objects per box, unresolved, interventions, failures
    by cause.
  - **Layout and accessibility:** two columns at ≥ 820 px, one column on phones (2 × 2 box counters,
    compact header), ≥ 48 px targets, safe-area insets, dark mode, `aria-live` status, keyboard
    push-to-talk (Space / Enter).
- **Server** (`control_server.py`, on top of #49):
  - `GET /` serves the page; `GET /api` lists the API;
  - `GET /api/config` returns classes, `max_clip_s` and whether speech is on;
  - subscribes to `/task_report` and adds the latest report to `/api/status` and `/api/events`;
  - `CommandParser.classes` gives the class list for the buttons;
  - package-data includes `static/*.html`.
- **Tests** in `laptop/tests/test_control_server.py`, 3 new:
  - page served without a code while the API needs it;
  - `/api/config` lists every class, and every button text it implies is accepted by the parser
    (CTL-06);
  - task report in status and SSE.
- **Browser test** in [`reports/assets/50/`](assets/50/):
  - `mock_coordinator.py`: coordinator stand-in with a delayed Pause confirmation;
  - `run_laptop_side.py`: the real server with a scripted transcriber;
  - `run_browser_test.py`: Playwright test with frame recording into mp4.
- Docs: [`laptop/README.md`](../laptop/README.md) "Control page" section; API table updated.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Playwright with its bundled Chromium | Did not start: bundled browser build missing | Switched to the installed Google Chrome (`channel="chrome"`). WebKit and Playwright's ffmpeg also need downloads, not done |
| 2 | Video via Playwright | Needs Playwright's ffmpeg | Own recorder: JPEG frames at ≤ 5 fps during the test, stitched by the system ffmpeg with real frame times |
| 3 | First full run | 27 / 35 checks | (i) The first collect was answered "busy": a task left over from an aborted run. (ii) Every voice clip failed with "Failed to fetch" |
| 4 | Diagnose (ii) | Server log: exception in the demo transcriber (a `→` printed to a cp1252 console) | It exposed a **real #49 server bug**: a transcriber exception dropped the HTTP connection instead of answering. Fixed on #49's branch (PR #120) with a test: the page now gets HTTP 500 with `stage: transcribe` |
| 5 | Test starts from Idle; demo log ASCII; phone voice by tap / tap (touch emulation has no hold) | 36 / 36 | — |
| 6 | Phone screenshot review | Header wrapped onto 2 lines; box counters 3 + 1 | Compact header on ≤ 520 px ("Code" button), 2 × 2 counters |
| 7 | Final run (fresh server and coordinator) | **36 / 36**. Ack after publish: median 6.7 ms (buttons, n = 20), 5.3 ms (voice, n = 8). Voice end-of-speech → published median 155 ms (decode + scripted transcriber, no Whisper) | [timing.jsonl](assets/50/timing.jsonl), [console](assets/50/browser_console.txt), [voice clips received](assets/50/laptop_voice_log.txt): 1.3–1.6 s clips |
| 9 | WebKit 27.2 (`playwright install webkit`), iPhone 13 emulation | 9 / 10; voice FAIL | WebKit on Windows has no media capture APIs. The page said "Voice needs HTTPS", which was wrong on a secure page. It now says "No voice in this browser" when the APIs are missing |
| 8 | `tools/ci/pytest_packages.sh` in `numbat-dev:jazzy` | config 43, bench 28, laptop 116 (incl. rosbridge e2e), tools 70: all pass | — |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Voice: "Failed to fetch" | Transcriber exception dropped the connection (#49 server) | Caught in `submit_clip`; HTTP 500 JSON. Committed to PR #120, not bundled here |
| Busy on the first command | Leftover task from an aborted test run | Test stops any running task before it starts |
| `playwright install` needed for its Chromium, WebKit and ffmpeg | Host Playwright 1.65 is newer than its downloaded browsers | System Chrome + own frame recorder; WebKit left open (download needs approval) |
| Port 8080 busy on the dev host | Another local service | Demo on port 8765 (`--port`) |
| Phone header on two lines | Long "Access code" button | Short "Code" label with `aria-label`, compact header on narrow screens |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Page served by the existing control server, one static file | Separate front-end build (npm), page on the robot | No toolchain, works offline (CTL-05 fallback), same origin as the API, so no CORS and no secrets in the page | — |
| All command buttons always enabled | Disable by state | The robot is the authority on what is allowed (busy / rejected with a message, CTL-02). A stale page must not hide Stop | — |
| "Paused" from robot state only (`state == paused` and `paused`) | From the command's ack | CTL-04: the ack says the command was accepted, not that the base has stopped | — |
| Hold-to-talk plus tap / tap | Hold only | On phones a long press can trigger selection or menus; tap mode also helps accessibility | — |
| Scripted transcriber in the demo | Whisper on the laptop | faster-whisper is not installed on this host. Model accuracy is #53. The browser → clip → decode path is real (1.3–1.6 s clips received) | — |

### Adjustments
- None to requirements or config. The server gains `GET /`, `GET /api`, `GET /api/config` and the
  `/task_report` subscription (documented in `laptop/README.md`).

### Evidence
- Recordings: [desktop](assets/50/recording_chromium.mp4), [phone](assets/50/recording_chrome-iphone13.mp4).
- Checks: [checks.json](assets/50/checks.json) (36 / 36); [browser console](assets/50/browser_console.txt).
- Screenshots: [`assets/50/screens/`](assets/50/screens/), for example:
  - ![desktop running](assets/50/screens/chromium_03_running.png)
  - ![phone paused](assets/50/screens/chrome-iphone13_02_paused.png)
- Timings: [timing.jsonl](assets/50/timing.jsonl); voice clips received: [laptop_voice_log.txt](assets/50/laptop_voice_log.txt).
- Setup:
  - robot side in `numbat-dev:jazzy`: `rosbridge_server` on port 9090 + `mock_coordinator.py`,
    Pause confirmed after 2.5 s, phases every 2 s;
  - laptop side on the Windows 11 host: `numbat_laptop` control server with a scripted transcriber
    and ffmpeg 8.1 for audio decoding;
  - browsers: Google Chrome 158 via Playwright 1.65.2 with a fake microphone, desktop 1180 × 860
    and iPhone 13 emulation.

### Report-ready summary
The control page is one offline-capable HTML file served by the laptop control server. It has:
- push-to-talk, with hold or tap;
- a button for every command (one per configured class, plus Sort everything, Pause, Continue,
  Stop) and a text box;
- live robot status and the end-of-task report.

In an automated browser test against a mock coordinator, every command worked by button, by voice
and by text, on desktop Chrome and with phone emulation (36 / 36 checks). With a 2.5 s delayed pause
confirmation, the page showed "Pausing…" at once and "Paused" only after the robot confirmed
(2.8 s after the click), as CTL-04 requires.

### Follow-ups
- Mobile Safari voice (acceptance c): check push-to-talk on a real iPhone over the HTTPS tunnel (#51).
  Everything else passed in WebKit.
- Real Whisper on the laptop (#53 model choice) instead of the scripted transcriber.
- SAF-03 heartbeat: nothing sends `/control_heartbeat` yet (see the PR description). Needs a decision
  whether the page or the server sends it.
