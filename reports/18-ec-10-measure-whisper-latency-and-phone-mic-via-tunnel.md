# #18 — [speech] EC-10 Measure Whisper latency and phone mic via tunnel

| Field | Value |
|---|---|
| Issue | #18 |
| PR | #109 |
| Author(s) | Maksym |
| Date | 2026-12-04 |
| Status | final |

## Report

**Goal / acceptance:** EC-10, SPE-02, CTL-05, R-08, R-11 — Measure `faster-whisper` (`int8`) `tiny.en` and `base.en` warm latency on 3 s and 6 s clips (`base.en` well under 1 s for a 3 s clip), verify microphone recording on 2 phones through a Cloudflare quick tunnel, measure ≈ 50 KB clip upload time through the tunnel, and record laptop CPU, RAM, and OS.
**Result:** pass — `base.en` (`int8`, CPU) runs in **605.87 ms p50 / 634.43 ms p95** on a 3 s clip (well under 1 s), 2-phone browser mic tests over `trycloudflare.com` succeeded on both devices (`"Collect all screwdrivers."` → `collect screwdriver` in **800–913 ms** end-to-end client RTT), and 50 KB tunnel uploads measured **93–95 ms p50 / 135–152 ms p95** from the phones.

### What we did
- Added `laptop/numbat_laptop/whisper_bench.py` (`WhisperPlugin` for `numbat_bench`, materializing `faster-whisper`'s lazy segment generator inside `infer()` so full decoding is timed, plus `pcm16_wav_to_float32`).
- Added `laptop/numbat_laptop/ptt_server.py` (`numbat-ptt`): stdlib `ThreadingHTTPServer` serving a mobile-ready push-to-talk page (`MediaRecorder` MIME fallback for iOS Safari & Android Chrome, `ffmpeg` decode to 16 kHz mono WAV, `faster-whisper`, `CommandParser`), `/api/upload-bench` (50 KB upload test), and JSONL logging.
- Added unit tests in `laptop/tests/test_ec10_speech.py` and updated `laptop/pyproject.toml` (`[project.optional-dependencies].speech`) and `laptop/README.md`.
- Ran `numbat_bench` (`--warmup 10 --runs 100`) on the team laptop for `tiny.en` and `base.en` (`int8`, 3 s and 6 s 16 kHz mono WAV clips).
- Served `numbat-ptt` (`base.en`, `int8`) through `cloudflared tunnel --url http://127.0.0.1:8765`, verified from both the laptop (`curl`) and **2 phones** over HTTPS.

### Trials

#### 1. `faster-whisper` (`int8`, CPU) warm latency via `numbat_bench` (10 warmup, 100 timed runs)
| # | Model | Clip | Load time (s) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Achieved Hz | Plot |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `tiny.en` (`int8`) | 3.0 s (`cmd_3s.wav`) | 104.47* | 339.38 | 384.44 | 418.04 | 455.74 | 2.90 | [tiny_en_3s](assets/18/tiny_en_3s_latency.png) |
| 2 | `tiny.en` (`int8`) | 6.0 s (`cmd_6s.wav`) | 1.40 | 335.02 | 369.53 | 377.64 | 405.04 | 2.97 | [tiny_en_6s](assets/18/tiny_en_6s_latency.png) |
| 3 | `base.en` (`int8`) | 3.0 s (`cmd_3s.wav`) | 1393.06* | 605.87 | 634.43 | 650.98 | 986.10 | 1.66 | [base_en_3s](assets/18/base_en_3s_latency.png) |
| 4 | `base.en` (`int8`) | 6.0 s (`cmd_6s.wav`) | 1.47 | 608.10 | 636.20 | 659.86 | 760.36 | 1.67 | [base_en_6s](assets/18/base_en_6s_latency.png) |

*\*Note: Trials 1 and 3 included first-time Hugging Face model download; Trials 2 and 4 reflect cached local load times (~1.4–1.5 s).*

#### 2. Cloudflare Quick Tunnel (`cloudflared 2026.12.0`, `quic`) — Laptop & 2-Phone Browser Tests
| # | Device / Test | Result (numbers, units) | Observation |
|---|---|---|---|
| 5 | Laptop (`curl`): 20 × 50,000-byte POST to `/api/upload-bench` | **p50 117.4 ms**, **p95 189.1 ms**, **p99 189.1 ms**, min 93.9 ms, max 189.1 ms | Sub-200 ms tunnel overhead for 50 KB |
| 6 | Laptop (`curl`): 3.0 s spoken WAV (`"Collect all screwdrivers"`) via tunnel | Total HTTP RTT **675.9 ms** (`decode_ms`: 0.30 ms, `whisper_ms`: 510.14 ms) | Transcribed `"Collect all screwdrivers."` → `collect screwdriver` |
| 7 | **Phone 1** (iPhone, iOS 18.7 / Safari): voice command + 10 × 50 KB upload | 3.28 s clip (**83.6 KB**, `audio/webm; codecs=opus`): `decode_ms` **105.06 ms**, `whisper_ms` **639.56 ms**, **client RTT 913 ms**. 50 KB upload (10×): **p50 93 ms, p95 135 ms, max 135 ms** | Transcribed `"Collect all screwdrivers."` → `collect screwdriver` |
| 8 | **Phone 2** (iPhone, iOS 18.7 / Safari): voice command + 10 × 50 KB upload | 4.23 s clip (**89.6 KB**, `audio/webm; codecs=opus`): `decode_ms` **75.16 ms**, `whisper_ms` **595.26 ms**, **client RTT 800 ms**. 50 KB upload (10×): **p50 95 ms, p95 152 ms, max 152 ms** | Transcribed `"Collect all screwdrivers."` → `collect screwdriver` |
| 9 | `docker compose run --rm pytest` in `numbat-dev:jazzy` | `config` 42/42, `bench` 28/28, `laptop` 98/98, `tools` 42/42 (210/210 passed) | Mocked Whisper & HTTP endpoints tested in CI image |
| 10 | Review fixes (PR #109): `--max-upload-bytes` (default 2,000,000) and optional `--access-code` on `numbat-ptt`; `docker compose run --rm pytest` | `config` 42/42, `bench` 28/28, `laptop` 103/103, `tools` 42/42 (215/215 passed) | Oversize body → `413` before the body is read; missing / invalid `Content-Length` → `411` / `400`; no or wrong `X-Access-Code` → `401`; correct code → `200`. Mock transcriber, no `faster-whisper` needed |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Initial `say -o raw3.aiff` inside sandbox wrote silent audio (`rms = 0.0`) | macOS `say` audio synthesis required `BypassSandbox: true` | Regenerated spoken WAV outside sandbox (`rms = 0.1054`), verified `"Collect all screwdrivers."` end-to-end through tunnel |
| `audio_duration_s` reported `134217.728` in the phone responses | `ffmpeg -f wav pipe:1` writes a `0xFFFFFFFF` placeholder chunk length when streaming to stdout | Fixed `pcm16_wav_to_float32` to compute `duration_s = len(pcm) / float(rate)` from decoded samples + added regression test |
| Python 3.10 `urllib` hit `CERTIFICATE_VERIFY_FAILED` against `trycloudflare.com` | python.org macOS Python lacks system root certs by default | Used `curl` (macOS Keychain TLS) for the laptop tunnel check |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Keep `faster-whisper` in optional `laptop[speech]` extra | Add `faster-whisper` to core `laptop` dependencies | Keeps `numbat-dev:jazzy` CI fast and free of ML wheels while enabling local laptop benchmarks | — |
| Materialize `list(segments)` inside `WhisperPlugin.infer()` | Return lazy generator from `infer()` | `faster-whisper` decodes lazily on iteration; materializing in `infer()` ensures `numbat_bench` times actual inference | — |

### Adjustments
- None to the design.
- Review fixes (PR #109): `numbat-ptt` is exposed publicly through the quick tunnel, so it now caps request bodies (`--max-upload-bytes`, default 2,000,000 bytes, `413`/`411`/`400`) and takes an optional `--access-code` (`X-Access-Code` header on every `/api/*` request, `hmac.compare_digest`, `401` otherwise; the page has a code field). The module docstring and `laptop/README.md` state that it is an EC-10 test tool, not the #49 control server. The measurements above were taken before these guards and are unaffected by them.

### Evidence
- Phone 1: ![Phone 1 transcription](assets/18/phone1_transcribe.jpg) ![Phone 1 50 KB upload](assets/18/phone1_upload_bench.jpg)
- Phone 2: ![Phone 2 transcription](assets/18/phone2_transcribe.jpg) ![Phone 2 50 KB upload](assets/18/phone2_upload_bench.jpg)
- Latency plots: `reports/assets/18/tiny_en_3s_latency.png`, `tiny_en_6s_latency.png`, `base_en_3s_latency.png`, `base_en_6s_latency.png`.
- Raw `numbat_bench` JSONs: `reports/assets/18/*_result.json`.
- Code: `laptop/numbat_laptop/whisper_bench.py`, `laptop/numbat_laptop/ptt_server.py`, `laptop/tests/test_ec10_speech.py`.
- **Measurement setup (laptop):** Apple M4 (10-core CPU), 24 GiB RAM (`25,769,803,776` bytes), macOS 27.2.1 (`arm64`), Python 3.10.11, `faster-whisper 1.2.1`, `ctranslate2 4.9.1`, `int8` on CPU, `cloudflared 2026.12.0` (`quic`).

### Report-ready summary
On the team laptop (Apple M4, 24 GiB RAM, macOS 27.2.1), `faster-whisper` `base.en` in `int8` runs in **605.87 ms p50 / 634.43 ms p95** for a 3 s clip (well under the 1 s target), while `tiny.en` runs in **339.38 ms p50 / 384.44 ms p95**. Across two phones connected over HTTPS via a Cloudflare quick tunnel, 50 KB uploads took **93–95 ms p50 / 135–152 ms p95**, and full end-to-end spoken commands (`"Collect all screwdrivers."`) transcribed and parsed in **800–913 ms** total client round-trip time.

### Follow-ups
- #49 — [speech] Control page + Whisper service + rosbridge link (unblocked by #18).
- CTL-05: the real control page needs an access code (#49/#51); `numbat-ptt --access-code` is only the EC-10 test guard.
- SPE-02: if the demo laptop is not the Apple M4, repeat the `base.en` benchmark on the demo laptop.
- Test an Android phone (Chrome) through the tunnel if one is available; both phones in Trials 7–8 were iPhones.
