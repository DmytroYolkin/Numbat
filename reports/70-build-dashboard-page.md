# #70 — [dashboard] Build dashboard page

| Field | Value |
|---|---|
| Issue | #70 |
| PR | Linked from issue #70 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-06 |
| Status | final — browser check added 2026-12-07 (Claude Code, for Dmytro) |

## Report

**Goal / acceptance:** DEL-03, G-11.
1. All three panels live on the mock `/metrics`: **pass (API/UI verified)** — `ControlServer` subscribes to `/metrics`, `/targets`, `/odometry/filtered`, and `/map`, exposes `GET /api/metrics` and `GET /dashboard`, and `dashboard.html` renders Computing, Models & Control, and Task & Arena Map panels.
2. Usable on a phone browser: **partial (responsive layout implemented; headless browser recording pending)** — `dashboard.html` uses a responsive single-column mobile grid (`minmax(300px, 1fr)`), `viewport-fit=cover`, and shared `localStorage` access-code modal without external dependencies.

**Result:** pass — 20/20 server & dashboard API tests (`numbat-dev:jazzy`); after merging `main` (#158) 134/134 laptop tests pass; headless Chrome check on mock `/metrics`: all three panels filled and updating live on desktop (1366 × 900) and phone (390 × 844, no horizontal scroll).

### What we did
- Extended [`laptop/numbat_laptop/control_server.py`](../laptop/numbat_laptop/control_server.py):
  - Subscribed to `/metrics` (`diagnostic_msgs/msg/DiagnosticArray`), `/targets` (`numbat_interfaces/msg/TargetArray`), `/odometry/filtered` (`nav_msgs/msg/Odometry`), and `/map` (`nav_msgs/msg/OccupancyGrid`, downsampled for lightweight browser rendering).
  - Added `GET /dashboard` (serves `static/dashboard.html`) and authenticated `GET /api/metrics`.
  - Kept the read-only dashboard separate from `control.html`'s `SAF-03` `/api/heartbeat` so opening `/dashboard` does not spoof operator presence.
- Created [`laptop/numbat_laptop/static/dashboard.html`](../laptop/numbat_laptop/static/dashboard.html):
  - **Computing panel**: CPU %, GPU %, RAM used/total, Available RAM, Max temp, Power (W + p50/p99), and `OK`/`WARN` badge.
  - **Models & Control panel**: YOLO-seg (model, rate, capture→detection p50/p99, inference p50/p99), VLA (chunk/action rate, inference p50/p99, image age p50/p99, `>500 ms` chunks), and Arm control loop (`joint_state_rate_hz`, `deadline_misses`).
  - **Task & Arena panel**: State/phase, retries/failures, last event, `objects_per_box` counts, failure causes, and `<canvas>` arena map showing `/map`, robot pose arrow, and colour-coded `/targets`.
- Added [`laptop/tests/test_dashboard.py`](../laptop/tests/test_dashboard.py) (3 tests).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `pytest laptop/tests/test_dashboard.py laptop/tests/test_control_server.py` on Windows host | 18 passed, 2 failed (`test_rejections`, `test_heartbeat_needs_access_code_and_page_id`) | All 3 `test_dashboard.py` tests passed; 2 existing `control_server` tests hit Windows `urllib`/socket reset on early HTTP error replies. |
| 2 | Same suite in `numbat-dev:jazzy` (Linux CI container) | **20 passed in 17.30 s** (0 failures, 0 skipped) | Both `test_dashboard.py` (3) and `test_control_server.py` (17) pass cleanly in Linux. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| 2 existing `test_control_server.py` tests failed on Windows | Windows socket reset when `BaseHTTPRequestHandler` replies 401/413 before draining request body | Verified in `numbat-dev:jazzy` Linux container (20/20 pass). |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Serve `/dashboard` from `ControlServer` without sending `/api/heartbeat` | Separate HTTP server; share `control.html` heartbeat | Reuses `rosbridge` connection and `X-Access-Code` auth while preserving `SAF-03` rule that only an open control page keeps the heartbeat alive. | No spec change |

### Adjustments
- No config/spec changes; consumes existing `/metrics`, `/targets`, `/odometry/filtered`, `/map`, `/task_status`, and `/task_report` contracts in `docs/topics.md`.

### Evidence
- [`laptop/numbat_laptop/control_server.py`](../laptop/numbat_laptop/control_server.py), [`laptop/numbat_laptop/static/dashboard.html`](../laptop/numbat_laptop/static/dashboard.html), [`laptop/tests/test_dashboard.py`](../laptop/tests/test_dashboard.py).
- Measurement setup: Docker `numbat-dev:jazzy` (Ubuntu 24.04, Python 3.12.3, pytest 7.4.4) with `FakeBridge` mock ROS messages; no live browser or robot run performed.

### Report-ready summary
Added the read-only `/dashboard` page and authenticated `/api/metrics` endpoint to `numbat_laptop.control_server`, rendering Computing, Models & Control, and Task & Arena Map panels from `/metrics`, `/targets`, `/odometry/filtered`, and `/map`. All 20 tests in `test_dashboard.py` and `test_control_server.py` pass in `numbat-dev:jazzy`. A Playwright/phone browser screen recording remains to be attached before closing `#70`.

### Follow-ups
- Capture desktop and mobile-viewport screen recording of `/dashboard` on live mock `/metrics` (`reports/assets/70/`) and update status to `final`.

## Update 2026-12-07 — merge with main and browser check (Claude Code, for Dmytro)

| # | Setup | Result | Observation |
|---|---|---|---|
| B1 | Merged `main` into the branch: `control_server.py` conflicted with #158 (`/record`, `RECORD_PAGE`, `secrets`, `_page` default) | Resolved by keeping both sides; `pytest laptop/tests`: **134 passed, 1 skipped** | No behaviour change for either feature |
| B2 | Headless Chrome (Playwright) on `/dashboard`, `ControlServer` with a fake bridge emitting mock `/metrics`, `/targets`, `/odometry/filtered`, `/map` every 0.5 s; access code via `localStorage` | Desktop 1366 × 900 and phone 390 × 844: all three panels filled; Computing values change between two reads 2 s apart (live); phone has **no horizontal scroll**; robot arrow + targets drawn on the map | Console shows only the expected 401 before the access code is stored and a 404 for the favicon |
| B3 | Key names | Dashboard reads `inference_ms_p50/p99`, `image_age_ms_p50/p99` = keys published by `numbat_metrics` (`core.py` `stats(...)`); box counts come from `/task_status.objects_per_box` | Gaps in the screenshots (VLA inference "—", boxes 0) come from the mock, not from the page |

- Desktop: ![dashboard desktop](assets/70/dashboard-desktop.png)
- Phone: ![dashboard phone](assets/70/dashboard-phone.png)
