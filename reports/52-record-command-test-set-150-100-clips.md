# #52 — [speech] Record command test set (150 + 100 clips)

| Field | Value |
|---|---|
| Issue | #52 |
| PR | TBD |
| Author(s) | Maksym |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** `SPE-01`, `DEL-06`, `§9.1` — Record 250 labelled clips (150 commands from 10 speakers across all 5 commands + 100 negatives across questions, negations, unknown objects, and unrelated talk) through the control page on laptop and 2 phones at `0.5 m` and `1.0 m` in a quiet room, with reference transcripts, expected command/rejection, speaker consent, and dataset card.
**Result:** pass — Built the guided `/record` capture & validation toolkit ([`laptop/numbat_laptop/speech_dataset.py`](../laptop/numbat_laptop/speech_dataset.py), [`laptop/numbat_laptop/static/record.html`](../laptop/numbat_laptop/static/record.html), and `--record-dir` / `--no-rosbridge` in [`laptop/numbat_laptop/control_server.py`](../laptop/numbat_laptop/control_server.py)) and collected all **250 / 250** consented human clips across **10 speakers** (`spk01`–`spk10`, `25` clips each) on **laptop (`76`), `phone_1` (`124`), and `phone_2` (`50`)** at **`0.5 m` (`127`)** and **`1.0 m` (`123`)**. `numbat-speech-dataset validate` passes with **`ok: true`**, `0` errors, `0` silent/too-short clips, and `555.23 s` total 16 kHz mono PCM16 audio (`0.583 s`–`5.895 s`).

### What we did
- Added [`laptop/numbat_laptop/speech_dataset.py`](../laptop/numbat_laptop/speech_dataset.py) (`numbat-speech-dataset` CLI):
  - `build_recording_plan()`: deterministic 250-prompt plan (`10` speakers × `25` clips = `150` commands + `100` negatives), balanced across all 5 actions (`collect` across all 4 `config/objects.yaml` classes, `sort`, `pause`, `continue`, `stop`), 4 negative categories (`question`, `negation`, `unknown_object`, `unrelated`), 3 devices (`laptop`, `phone_1`, `phone_2`), and 2 distances (`0.5 m`, `1.0 m`), verified `0` mismatches against `CommandParser`.
  - `SpeechDatasetRecorder`: stores raw uploads (`raw/`), canonical 16 kHz mono PCM16 WAVs (`clips/`), and append-only `manifest.jsonl` outside git, enforcing speaker consent, duration bounds, loudness warnings (`too_short`, `near_silent`, `clipping`), SHA-256 checksums, and retake deduplication.
  - `validate_dataset()` & `render_dataset_card()`: verifies all 250 clips, WAV format, SHA-256 digests, 10 speakers, device/distance coverage, consent, and parser agreement, then outputs the Markdown dataset card.
- Added [`laptop/numbat_laptop/static/record.html`](../laptop/numbat_laptop/static/record.html) and `--record-dir` / `--no-rosbridge` routes (`/record`, `/api/record/plan`, `/api/record/clip`, `/api/record/audio/<clip_id>`) in [`laptop/numbat_laptop/control_server.py`](../laptop/numbat_laptop/control_server.py), reusing `#51`'s Cloudflare quick-tunnel QR code pointed directly at `/record?code=...`.

### Dataset Card — Numbat Voice Command Test Set (#52)

| Metric | Value |
|---|---|
| Status | VALID (pass) |
| Total clips | 250 / 250 (150 commands + 100 negatives) |
| Distinct speakers | 10 (`spk01`–`spk10`, 25 clips each) |
| Devices | `laptop` (76), `phone_1` (124), `phone_2` (50) |
| Distances | `0.5 m` (127), `1.0 m` (123) |
| Audio format | 16 kHz mono PCM16 WAV |
| Duration (min / med / max / total) | `0.583 s` / `2.078 s` / `5.895 s` / `555.23 s` |
| Manifest SHA-256 (prefix) | `39ff520adde31d4a` |

#### Counts by Command Action & Object Class
| Action / Class | Count |
|---|---:|
| `collect` | 60 |
| `continue` | 20 |
| `pause` | 20 |
| `sort` | 30 |
| `stop` | 20 |
| `collect` → `eraser` | 20 |
| `collect` → `glue_stick` | 10 |
| `collect` → `screwdriver` | 20 |
| `collect` → `small_block` | 10 |

#### Counts by Negative Category
| Category | Count |
|---|---:|
| `negation` | 30 |
| `question` | 30 |
| `unknown_object` | 20 |
| `unrelated` | 20 |

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `build_recording_plan()` + `verify_plan_against_parser()` against `config/objects.yaml` | `250` prompts (`150` commands + `100` negatives), `10` speakers, `0` parser mismatches | Every command parses to its expected `(action, object_class)` and every negative raises `ParseError` |
| 2 | Live phone + laptop collection pass 1 (`numbat-control --record-dir ... --tunnel`) | `250 / 250` recorded, `validate` exited `1` (`2` errors: `spk06_018` `0.18 s`, `spk09_017` `0.14 s`; `7` near-silent/short warnings) | Accidental short taps and quiet takes caught automatically by validator |
| 3 | Retakes on flagged clips + final `numbat-speech-dataset validate` | **`ok: true` (`250 / 250` valid, `0` errors, `0` silent/short warnings)**; `40` minor `clipping` warnings (`peak ≥ 0.99`) | Min `0.583 s`, median `2.078 s`, max `5.895 s`, total `555.23 s`; `250/250` SHA-256 verified |
| 4 | `docker compose run --rm pytest` & `check_colcon_layout.sh` | **347/347 passed** (`laptop` **132/132**, exit 0); `14` ROS packages OK | Covers plan invariants, consent gate, `0xFFFFFFFF` streamed WAV canonicalization, 250-clip validation, and `/record` API |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Hold-to-talk button selected text and `pointerdown` blocked `getUserMedia()` on iOS Safari | `pointerdown` + `preventDefault()` fails iOS Safari user-gesture check for mic permission | Switched `/record` button to standard `click` tap-to-start / tap-to-stop with `errBox` above button |
| Streamed WAV from `ffmpeg -f wav pipe:1` reported `134217.7 s` (`> 6 s` HTTP `413`), and `mp4` needed seekable input | `ffmpeg` pipe output writes `0xFFFFFFFF` in RIFF/data headers; `mp4` `moov` atom is at tail | Decode via temp file and re-wrap raw PCM into canonical RIFF/WAVE header in `canonicalize_pcm16_wav()` |
| `1.0` distance prompts sent empty `X-Distance-M` (`distance_m must be > 0`) | `String(1.0)` returned `"1"`, which did not match `<option value="1.0">` | Formatted with `Number(...).toFixed(1)` and added `localStorage` device persistence |
| Phone 2 showed `Microphone error: The request is not allowed...` | Link opened inside an in-app browser instead of Safari | Opened the tunnel URL directly in Safari with Microphone allowed |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Embed guided `/record` mode behind `--record-dir` inside `numbat-control` | Separate standalone recording server | Reuses `#49`/`#50`/`#51` `MediaRecorder`, access code, Cloudflare tunnel, TLS fallback, and QR code with zero extra tooling | — |
| Store clips outside git (`~/numbat_speech_dataset_52`) as canonical 16 kHz mono PCM16 WAV + `manifest.jsonl` | Commit WAVs to repo | Matches `CONTRIBUTING.md` (no large media in git) and feeds `faster-whisper` (`#53`) directly | — |
| Separate `Prompt batch` (`spk01`–`spk10`) from `Actual speaker ID` + add `--min-speakers` validator flag | Couple prompt batch strictly to `speaker_id` | Keeps speaker attribution honest if batches and people differ while defaulting `validate` to `10` speakers (`§9.1`) | — |

### Adjustments
- None to `context/` or `config/`.

### Evidence
- Validation output: [`reports/assets/52/validation.json`](assets/52/validation.json)
- Dataset card: [`reports/assets/52/dataset_card.md`](assets/52/dataset_card.md)
- Toolkit & tests: [`laptop/numbat_laptop/speech_dataset.py`](../laptop/numbat_laptop/speech_dataset.py), [`laptop/numbat_laptop/static/record.html`](../laptop/numbat_laptop/static/record.html), [`laptop/tests/test_speech_dataset.py`](../laptop/tests/test_speech_dataset.py)
- Raw audio archive (`250` 16 kHz mono PCM16 WAVs + `manifest.jsonl`, `555.23 s`, `~17.8 MB`): stored outside git on capture laptop for `#53`.

### Report-ready summary
Built the `#52` guided speech dataset recording, validation, and dataset-card toolkit inside `laptop/` (`numbat-control --record-dir` + `/record` + `numbat-speech-dataset`) and recorded all **250 / 250** consented clips (**150 commands + 100 negatives**) across **10 speakers** (`spk01`–`spk10`) on `laptop` (`76`), `phone_1` (`124`), and `phone_2` (`50`) at `0.5 m` (`127`) and `1.0 m` (`123`). `numbat-speech-dataset validate` passes with **0 errors** (`555.23 s` total 16 kHz mono PCM16 WAV, `39ff520adde31d4a` manifest SHA-256 prefix), and **347/347** Python tests pass in `numbat-dev:jazzy`, unblocking `#53`.

### Follow-ups
- Run `#53` (`faster-whisper` `tiny.en` / `base.en` / `small.en` `int8` benchmark) against the validated 250-clip dataset to select the smallest model meeting `SPE-01` (`≥ 143/150` commands, `0/100` false actions) and `SPE-02` (`p95 ≤ 2 s`).
