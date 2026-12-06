# #51 — [control-page] Add quick tunnel, QR + access code, offline fallbacks

| Field | Value |
|---|---|
| Issue | #51 |
| PR | Linked from issue #51 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-06 |
| Status | interim — server + tunnel + QR + self-signed TLS fallback tested (21/21 pass); physical phone screenshots remain |

## Report

**Goal / acceptance:** CTL-05, R-11, DEL-04.
1. One command starts server + tunnel + QR: **pass** (`numbat-control --tunnel` starts the HTTP server, launches `cloudflared tunnel --url`, auto-generates an 8-hex-char access code if omitted, and prints the `https://.../?code=...` URL + UTF-8 QR code in the terminal).
2. Phone microphone works through the tunnel URL and through the self-signed fallback without internet: **partial (server/TLS/URL verified; physical phone screenshots pending)** — `--tls` (and automatic fallback when `--tunnel` is offline) generates/reuses a self-signed X.509 cert (`openssl`, SANs for `localhost`, `127.0.0.1`, and detected LAN IP) so `window.isSecureContext` is `true` for phone microphone access without internet; `control.html` also retains keyboard-dictation text input as Fallback 2.

**Result:** partial (21/21 tests pass in `numbat-dev:jazzy` covering QR matrix rendering, self-signed TLS serving of `control.html` + `/api/status`, and `QuickTunnel` URL extraction/lifecycle; physical phone screenshots over live `cloudflared` + LAN TLS remain to be captured).

### What we did
- Created [`laptop/numbat_laptop/tunnel.py`](../laptop/numbat_laptop/tunnel.py):
  - `QuickTunnel`: starts `cloudflared tunnel --url http://127.0.0.1:<port>`, parses `https://*.trycloudflare.com` from output, and terminates cleanly on shutdown.
  - `ensure_self_signed_cert` + `wrap_server_tls` + `detect_lan_ip`: generates/caches a 365-day self-signed RSA-2048 cert (`~/.cache/numbat/tls/`) with SANs for `localhost`, `127.0.0.1`, and the laptop's LAN IP so phones only accept it once.
  - `qr_matrix` + `render_qr_terminal`: pure-Python QR encoder (Byte mode, ECC-L, Versions 1–5) rendering compact UTF-8 half-block QR codes in the terminal (with `qrencode` fallback for > 106-byte payloads).
- Updated [`laptop/numbat_laptop/control_server.py`](../laptop/numbat_laptop/control_server.py):
  - Added `--tunnel`, `--tls`, `--no-tunnel-fallback`, `--tunnel-timeout-s`, `--cert-dir`, and `--no-qr`.
  - Auto-generates an 8-hex-char access code when `--tunnel` or `--tls` is active without `--access-code`, prints the `/?code=...` phone URL and QR code, and falls back to `--tls` if `cloudflared` is unavailable/offline.
- Updated [`laptop/numbat_laptop/static/control.html`](../laptop/numbat_laptop/static/control.html):
  - Reads `?code=...` from the URL on load, saves it to `localStorage.numbat_code`, and strips it from the address bar via `history.replaceState`.
- Added [`laptop/tests/test_tunnel.py`](../laptop/tests/test_tunnel.py) (4 tests).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `pytest laptop/tests/test_tunnel.py laptop/tests/test_control_server.py -v` in `numbat-dev:jazzy` | **21 passed in 18.92 s** (0 failures, 0 skipped) | Verified QR matrix/terminal output, self-signed TLS cert caching + HTTPS serving of `/` and `/api/status`, mock `cloudflared` URL parsing, and missing-binary `TunnelError`. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None in `numbat-dev:jazzy` | — | All 21 tests passed on first run. |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Pure-Python QR encoder (Versions 1–5, Byte mode, ECC-L) with `qrencode` fallback | Add `qrcode` / `segno` pip dependency | Keeps `numbat-laptop` dependency-free (`stdlib` + `numbat-config`) and works identically on Linux, Windows, and Docker CI. | No spec change |
| Cache self-signed cert in `~/.cache/numbat/tls/` | Ephemeral `/tmp` cert per run | Reusing the same cert lets each phone accept the self-signed certificate once across sessions (Issue #51 scope). | No spec change |

### Adjustments
- No config/spec changes.

### Evidence
- [`laptop/numbat_laptop/tunnel.py`](../laptop/numbat_laptop/tunnel.py), [`laptop/numbat_laptop/control_server.py`](../laptop/numbat_laptop/control_server.py), [`laptop/numbat_laptop/static/control.html`](../laptop/numbat_laptop/static/control.html), [`laptop/tests/test_tunnel.py`](../laptop/tests/test_tunnel.py).
- Measurement setup: Docker `numbat-dev:jazzy` (Ubuntu 24.04, Python 3.12.3, OpenSSL, pytest 7.4.4) with mock `cloudflared` script and real `ssl` + `ThreadingHTTPServer`; no live phone or Cloudflare network run performed here.

### Report-ready summary
Added `QuickTunnel` (`cloudflared`), pure-Python terminal QR rendering, auto-generated access codes, `?code=` one-scan login in `control.html`, and automatic self-signed HTTPS fallback (`--tls`) to `numbat-control`. All 21 tests in `test_tunnel.py` and `test_control_server.py` pass in `numbat-dev:jazzy`. Physical phone screenshots over both the tunnel URL and offline self-signed HTTPS remain to be attached before closing `#51`.

### Follow-ups
- Capture phone screenshots over both `trycloudflare.com` and offline self-signed LAN HTTPS (`reports/assets/51/`) and update status to `final`.
