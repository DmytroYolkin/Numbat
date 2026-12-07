# #51 — [control-page] Add quick tunnel, QR + access code, offline fallbacks

| Field | Value |
|---|---|
| Issue | #51 |
| PR | Linked from issue #51 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-06 |
| Status | final |

## Report

**Goal / acceptance:** CTL-05, R-11, DEL-04.
1. One command starts server + tunnel + QR: **pass** (`numbat-control --tunnel` starts the HTTP server, launches `cloudflared tunnel --url`, auto-generates an 8-hex-char access code if omitted, and prints the `https://.../?code=...` URL + UTF-8 QR code in the terminal).
2. Phone microphone works through the tunnel URL and through the self-signed fallback without internet: **pass** — verified on a physical iPhone over both `https://10.10.0.36:8443/?code=...` (offline self-signed TLS) and `https://*.trycloudflare.com/?code=...` (Cloudflare quick tunnel), with `Safety link: on`, QR auto-login, and active iOS microphone recording (`Recording... 5.7 s` / `1.4 s`); `control.html` also retains keyboard-dictation text input as Fallback 2.

**Result:** pass (21/21 automated tests pass in `numbat-dev:jazzy`, and both physical iPhone paths—offline self-signed TLS and live `trycloudflare.com` quick tunnel—verified with screenshots).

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
| `openssl req` failed on Windows (`Can't open .../openssl.cnf`) | Anaconda OpenSSL on Windows expects a system `openssl.cnf` unless `-config` is passed | `ensure_self_signed_cert` now writes a temporary minimal `openssl.cnf` with SANs and passes `-config` |
| `/api/clip` returned `[WinError 2]` after phone upload in Windows host test | `ffmpeg` was not installed on the Windows test host | `ptt_server.decode_audio_to_pcm16_wav` requires `ffmpeg` (present in `numbat-dev:jazzy` / robot laptop setup); phone mic capture, HTTPS upload, and tunnel delivery succeeded |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Pure-Python QR encoder (Versions 1–5, Byte mode, ECC-L) with `qrencode` fallback | Add `qrcode` / `segno` pip dependency | Keeps `numbat-laptop` dependency-free (`stdlib` + `numbat-config`) and works identically on Linux, Windows, and Docker CI. | No spec change |
| Cache self-signed cert in `~/.cache/numbat/tls/` | Ephemeral `/tmp` cert per run | Reusing the same cert lets each phone accept the self-signed certificate once across sessions (Issue #51 scope). | No spec change |

### Adjustments
- No config/spec changes.

### Evidence
- [`laptop/numbat_laptop/tunnel.py`](../laptop/numbat_laptop/tunnel.py), [`laptop/numbat_laptop/control_server.py`](../laptop/numbat_laptop/control_server.py), [`laptop/numbat_laptop/static/control.html`](../laptop/numbat_laptop/static/control.html), [`laptop/tests/test_tunnel.py`](../laptop/tests/test_tunnel.py).
- Physical iPhone screenshot over offline self-signed HTTPS (`10.10.0.36:8443`, `Safety link: on`, active `Recording... 5.7 s` with iOS mic indicator): ![Phone self-signed TLS recording](assets/51/phone-tls.jpg)
- Physical iPhone screenshot over Cloudflare quick tunnel (`trycloudflare.com`, `Safety link: on`, active `Recording... 1.4 s` with iOS mic indicator): ![Phone quick tunnel recording](assets/51/phone-tunnel.jpg)
- Measurement setup: Docker `numbat-dev:jazzy` (Ubuntu 24.04, Python 3.12.3, OpenSSL, pytest 7.4.4) with mock `cloudflared` script and real `ssl` + `ThreadingHTTPServer`; physical iPhone tests over LAN `https://10.10.0.36:8443/?code=...` and `https://slight-differences-additionally-air.trycloudflare.com/?code=...` against Windows host.

### Report-ready summary
Added `QuickTunnel` (`cloudflared`), pure-Python terminal QR rendering, auto-generated access codes, `?code=` one-scan login in `control.html`, and automatic self-signed HTTPS fallback (`--tls`) to `numbat-control`. All 21 automated tests pass in `numbat-dev:jazzy`, and physical iPhone tests confirm QR auto-login, `Safety link: on`, and active microphone recording over both the Cloudflare quick tunnel and offline self-signed LAN HTTPS.

### Follow-ups
- None for `#51`; unblocks `#86` (demo runbook and checklist).
