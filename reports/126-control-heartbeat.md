# #126 — Send control heartbeat from the open page (SAF-03)

| Field | Value |
|---|---|
| Issue | [#126](https://github.com/DmytroYolkin/Numbat/issues/126) |
| PR | See the linked pull request on issue #126 (stacked on #50's PR #125) |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final for Chrome (desktop); locked-phone and Safari checks open (see Follow-ups) |

## Report

**Goal / acceptance:** SAF-03: the robot pauses when the control page loses contact for 3 s.
- Page open → `/control_heartbeat` at about 2 Hz; page closed or offline → no heartbeat.
- With the real coordinator (#67) on the mock stack, a lost page pauses the task within 3 s of the last heartbeat.
- Docs agree on who sends the heartbeat.

**Result:** met in Chrome. 10 of 10 checks for scenarios S0–S4 pass ([checks.json](assets/126/checks.json)).
Measured on the robot clock ([summary.json](assets/126/summary.json)):
- with one or two pages open: 1.94–2.19 Hz, heartbeat gap median 0.51 s, max 0.59 s;
- with the page offline or no page open: 0 heartbeats;
- from the last heartbeat (or from task start, with no page) to the watchdog firing (`pausing`): 3.02–3.16 s;
  to the confirmed `paused`: 3.10–3.35 s;
- measured on the laptop, from the network cut or tab close to the paused status: 2.98–3.26 s.

**Hidden page (S5):** a plain Chrome window with the page minimized for 6 min (`visibilityState: hidden`)
while a task ran ([s5_hidden_page.py](assets/126/s5_hidden_page.py), [summary_s5.json](assets/126/summary_s5.json)):
- the task kept running and there was no contact-loss pause;
- the robot got 718 heartbeats at 2.0 Hz, gap median 0.50 s, p95 0.61 s, max 0.87 s.

A main-thread 500 ms probe timer in the same hidden page fired only 259 of 720 times, with gaps up to 60 s
(Chrome's intensive throttling). A main-thread heartbeat would have paused the robot, so the Web Worker
timer is needed.

The S5 check in [checks.json](assets/126/checks.json) is **not valid**: Playwright keeps its pages
`visible`. The valid S5 result is the one above. See Trials 3–6.

### What we did
- **Server** (`control_server.py`):
  - `POST /api/heartbeat {"page": id}` (access code required);
  - each ping is relayed as `/control_heartbeat` (`std_msgs/Header`, `frame_id: control_page`), at most 4 Hz;
  - the server never sends a heartbeat on its own;
  - if the robot link is down, the next ping retries at once;
  - `pages_open` is added to the status.
- **Page** (`control.html`):
  - pings every 500 ms from a Web Worker timer, with a main-thread fallback;
  - a 2 s timeout per ping;
  - shows **Safety link: on** (with the number of open pages) or **off**, with a warning.
- **Tests:** 5 server tests (17/17 pass).
- **Browser test** in [`assets/126/`](assets/126/):
  - `robot_side.py`: the real coordinator from PR #116 with mock base and arm, fake planners and a log monitor;
  - `run_browser_test.py`;
  - `analyze.py`.
- **Docs:** `docs/topics.md`, `docs/lab-runbook.md`, `laptop/README.md`.

### Trials
| # | Setup / change | Result | Observation |
|---|---|---|---|
| 1 | S0–S4, headless Chrome | 10 / 10 | Pause 2.89–3.03 s after the cut or close (laptop clock) |
| 2 | S0–S5, headed | Crashed in S2 | The window was disturbed during the run. Rerun |
| 3 | S0–S5, headed, rerun | 11 / 11, but S5 not valid | `visibilityState` stayed `visible`: Playwright opens pages in separate windows and keeps them visible |
| 4 | S5 with a minimized window via CDP, then without Playwright's no-throttling flags | Still `visible` | Playwright emulates focus on its pages, also over `connect_over_cdp` |
| 5 | Plain Chrome, raw CDP (no Playwright) | `hidden` when minimized or covered by other windows | Chrome's occlusion detection works there. Used for S5 |
| 6 | S5: plain Chrome, window minimized 6 min, task running | Task running throughout; heartbeat max gap 0.87 s; main-thread probe max gap 60 s | The worker is needed and works |

### Decisions
| Decision | Alternatives | Reason |
|---|---|---|
| The page drives the heartbeat; the server only relays it (Dmytro, 2026-12-05) | The server alone | SAF-03 is about contact with the page: a closed tab or a lost phone must pause the robot |
| One heartbeat per ping, ≥ 0.25 s apart | A server timer while any page is alive | No extra delay: the robot's 3 s window starts at the page's last ping |
| Timer in a Web Worker | Main-thread `setInterval` | Measured: in a page hidden for 6 min, the main-thread timer had gaps up to 60 s; the worker's heartbeat had a max gap of 0.87 s |
| No auto-resume after reconnect | Resume when the link returns | The robot stays paused until a person presses Continue |

### Adjustments
- `/control_heartbeat` publisher in `docs/topics.md`: the control server relays pings from open pages; it sends nothing without a page.
- No config change.

### Evidence
- [recording](assets/126/recording_chrome_heartbeat.mp4), [events](assets/126/events.jsonl), [robot log](assets/126/robot126.jsonl)
- ![offline](assets/126/s2_offline_safety_off.png) ![two pages](assets/126/s4_phone_two_pages.png)
- Setup:
  - robot side in `numbat-dev:jazzy`: rosbridge 9090 + `robot_side.py`, with no `mock_control_link`;
  - laptop side: `numbat_laptop` control server on the Windows host;
  - browser: Chrome 158 via Playwright 1.65.

### Report-ready summary
Every open control page pings the laptop server at 2 Hz. The server relays each ping to the robot as
`/control_heartbeat`, so the robot hears a heartbeat only while a page is alive. With the real coordinator on
the mock robot, cutting the page's network or closing its tab paused the task 3.0–3.3 s later. A second open
page kept the task running, and the robot stayed paused after reconnecting until Continue was pressed.

### Follow-ups
- Locked phone: iOS and Android suspend the page, so the robot pauses 3 s later (by design). Check it on a
  real phone over the tunnel (#51), and keep the laptop page open during runs.
- Seen in S5: the coordinator also paused on contact loss while **stopping** (returning home after Stop).
  Decision (Dmytro, 2026-12-05): the return home is not paused. Changed in #67 (PR #116): the watchdog
  now acts only while running. These measurements were taken before that change.
- Safari / WebKit run (issue #50 follow-up).
