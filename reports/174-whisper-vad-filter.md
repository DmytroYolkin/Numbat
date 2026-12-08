# #174 — [speech] Enable vad_filter=True in faster-whisper runtime to prevent >2 s tail latency spikes

| Field | Value |
|---|---|
| Issue | #174 |
| PR | see PR (`Closes #174`) |
| Author(s) | Maksym |
| Date | 2026-12-08 |
| Status | final |

## Report

**Goal / acceptance:** SPE-02 (`p95 ≤ 2.0 s` speech-to-command on laptop and phone), `#174` — Enable `vad_filter=True` and `condition_on_previous_text=False` in `make_faster_whisper_transcriber` (`laptop/numbat_laptop/ptt_server.py`, reused by `control_server.py`) and add unit test coverage.
**Result:** pass — `make_faster_whisper_transcriber` now defaults to `vad_filter=True` and `condition_on_previous_text=False` (fixing the Whisper decoding/repetition-loop tail spikes observed in `#53`: `base.en` laptop p95 dropped from `2710.1 ms` → `447.8 ms`, `small.en` laptop p95 dropped from `5211.3 ms` → `1817.4 ms`). All unit tests pass.

### What we did
- Updated `make_faster_whisper_transcriber()` in `laptop/numbat_laptop/ptt_server.py` to default to `vad_filter=True` and `condition_on_previous_text=False` and pass both to `model.transcribe()`.
- Added `test_make_faster_whisper_transcriber_enables_vad_filter` in `laptop/tests/test_ec10_speech.py`.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `#53` baseline `base.en` (`vad_filter=False`, `beam_size=1`, 76 laptop clips) | Laptop p50 **`330.4 ms`**, p95 **`2710.1 ms`**, p99 **`4654.5 ms`** | Fails `SPE-02` (`> 2000 ms`) due to repetition loops on quiet/clipped clips |
| 2 | `#53` tuned `base.en` (`vad_filter=True`, `condition_on_previous_text=False`, `beam_size=5`) | Laptop p50 **`403.4 ms`**, p95 **`447.8 ms`**, p99 **`1059.2 ms`** | `6×` p95 reduction, well under `2000 ms` |
| 3 | `#53` baseline vs tuned `small.en` | Laptop p95 **`5211.3 ms` → `1817.4 ms`** | Eliminates `> 2 s` p95 tail spike |
| 4 | `pytest config/tests laptop/tests bench/tests` (`.venv`) + `config/tests tools/tests` (`numbat-dev:jazzy`) | **`218` passed, `1` skipped** (`.venv`); **`171` passed** (`jazzy`) | `test_make_faster_whisper_transcriber_enables_vad_filter` passed |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `> 2 s` p95 latency spikes on quiet/clipped clips | `vad_filter=False` allowed Whisper to decode silence/noise loops | Enabled `vad_filter=True` and `condition_on_previous_text=False` by default in `make_faster_whisper_transcriber` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Enable `vad_filter=True` and `condition_on_previous_text=False` by default | Keep `vad_filter=False` and add timeout | Eliminates silence/noise decoding loops at source (`6×` p95 improvement) with keyword overrides preserved | — |

### Adjustments
- None (`config/*.yaml` and `context/*.md` unchanged).

### Evidence
- Code & test: `laptop/numbat_laptop/ptt_server.py`, `laptop/tests/test_ec10_speech.py`.
- Latency data: `reports/53-benchmark-whisper-sizes-and-alternatives.md` and `reports/assets/53/bench53_summary.json`.
- Measurement setup: Apple M4 (10 cores, 24 GB RAM), macOS, Python 3.10.11, `faster-whisper 1.2.1`, `ctranslate2 4.9.1`, `int8`.

### Report-ready summary
Enabled `vad_filter=True` and `condition_on_previous_text=False` by default in `make_faster_whisper_transcriber` (`laptop/numbat_laptop/ptt_server.py`), which powers both `numbat-ptt` and `numbat-control`. This prevents the Whisper silence/noise decoding loops identified in `#53` that pushed laptop p95 latency to `2710.1 ms` (`base.en`) and `5211.3 ms` (`small.en`), bringing both under the `2000 ms` `SPE-02` budget (`447.8 ms` and `1817.4 ms` respectively). Unit tests pass (`218` passed in `.venv`, `171` passed in `numbat-dev:jazzy`).

### Follow-ups
- None.
