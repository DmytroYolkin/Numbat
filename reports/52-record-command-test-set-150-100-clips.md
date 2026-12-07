# #52 — [speech] Record command test set (150 + 100 clips)

| Field | Value |
|---|---|
| Issue | #52 |
| PR | TBD |
| Author(s) | Maksym |
| Date | 2026-12-07 |
| Status | interim |

## Report

**Goal / acceptance:** `SPE-01`, `DEL-06`, `§9.1` — Record 250 labelled clips (150 commands from 10 speakers across all 5 commands + 100 negatives across questions, negations, unknown objects, and unrelated talk) through the control page on laptop and 2 phones at `0.5 m` and `1.0 m` in a quiet room, with reference transcripts, expected command/rejection, speaker consent, and dataset card.
**Result:** interim — Built and verified the `#52` guided recording, validation, and dataset-card toolkit ([`laptop/numbat_laptop/speech_dataset.py`](../laptop/numbat_laptop/speech_dataset.py), [`laptop/numbat_laptop/static/record.html`](../laptop/numbat_laptop/static/record.html), and `--record-dir` / `--no-rosbridge` support in `numbat-control`). **0 / 250 human clips recorded yet**; ready to collect all 250 clips across 10 speakers on laptop + 2 phones via `--tunnel` QR.

### What we did
- Added [`laptop/numbat_laptop/speech_dataset.py`](../laptop/numbat_laptop/speech_dataset.py) (`numbat-speech-dataset` CLI):
  - `build_recording_plan()`: deterministic 250-prompt plan (`10` speakers × `25` clips = `150` commands + `100` negatives), balanced across all 5 actions (`collect` across all 4 `config/objects.yaml` classes, `sort`, `pause`, `continue`, `stop`), 4 negative categories (`question`, `negation`, `unknown_object`, `unrelated`), 3 devices (`laptop`, `phone_1`, `phone_2`), and 2 distances (`0.5 m`, `1.0 m`).
  - `SpeechDatasetRecorder`: stores raw uploads (`raw/`), 16 kHz mono PCM16 WAVs (`clips/`), and append-only `manifest.jsonl` outside git, enforcing consent, duration bounds, loudness warnings (`too_short`, `near_silent`, `clipping`), and retake deduplication.
  - `validate_dataset()` & `render_dataset_card()`: verifies all 250 clips, WAV format, SHA-256 digests, 10 speakers, device/distance coverage, consent, and `CommandParser` agreement, then outputs the Markdown dataset card.
- Added [`laptop/numbat_laptop/static/record.html`](../laptop/numbat_laptop/static/record.html) and `--record-dir` / `--no-rosbridge` routes (`/record`, `/api/record/plan`, `/api/record/clip`, `/api/record/audio/<clip_id>`) in [`laptop/numbat_laptop/control_server.py`](../laptop/numbat_laptop/control_server.py), reusing `#51`'s quick-tunnel QR code pointed directly at `/record?code=...`.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `build_recording_plan()` + `verify_plan_against_parser()` against `config/objects.yaml` | `250` prompts (`150` commands + `100` negatives), `10` speakers, `0` parser mismatches | Every command parses to its expected `(action, object_class)` and every negative raises `ParseError` |
| 2 | `docker compose run --rm pytest` (incl. `test_speech_dataset.py`) | **345/345 passed** across 7 packages (`laptop` **130/130**, exit 0) | Covers plan invariants, consent gate, retakes, 250-clip validation, dataset card, and `/record` HTTP API |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None | — | — |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Embed guided `/record` mode behind `--record-dir` inside `numbat-control` | Separate standalone recording server | Reuses `#49`/`#50`/`#51` `MediaRecorder`, access code, Cloudflare tunnel, TLS fallback, and QR code with zero extra tooling | — |
| Store clips outside git (`~/numbat_speech_dataset_52`) as 16 kHz mono PCM16 WAV + `manifest.jsonl` | Commit WAVs to repo | Matches `CONTRIBUTING.md` (no large media in git) and feeds `faster-whisper` (`#53`) directly | — |

### Adjustments
- None to `context/` or `config/`.

### Evidence
- Toolkit: [`laptop/numbat_laptop/speech_dataset.py`](../laptop/numbat_laptop/speech_dataset.py), [`laptop/numbat_laptop/static/record.html`](../laptop/numbat_laptop/static/record.html), [`laptop/tests/test_speech_dataset.py`](../laptop/tests/test_speech_dataset.py).
- Human recordings: pending (`0 / 250` recorded so far).

### Report-ready summary
Built the `#52` guided speech dataset recording, validation, and dataset-card toolkit inside `laptop/` (`numbat-control --record-dir` + `/record` + `numbat-speech-dataset`). The 250-prompt plan (`150` commands + `100` negatives across 10 speakers, laptop + 2 phones, `0.5 m` and `1.0 m`) is verified 100% against `CommandParser`; human recording is ready to begin.

### Follow-ups
- Record all 250 clips with 10 speakers (laptop + 2 phones, `0.5 m` and `1.0 m`, quiet room).
- Run `numbat-speech-dataset validate` and paste `numbat-speech-dataset card` output into this report before opening the `Closes #52` PR (unblocks `#53`).
