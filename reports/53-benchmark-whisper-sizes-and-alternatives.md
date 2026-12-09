# #53 — [speech] Benchmark Whisper sizes and alternatives

| Field | Value |
|---|---|
| Issue | #53 |
| PR | see PR (`Part of #53`) |
| Author(s) | Maksym |
| Date | 2026-12-08 |
| Status | interim |

## Report

**Goal / acceptance:** SPE-01 (`≥ 143/150` = `95%` commands correct, `0/100` false actions), SPE-02 (`p95 ≤ 2.0 s` speech-to-command on laptop and phone incl. tunnel), SPE-03 (smallest passing model kept), G-04 (`p50/p95/p99`, 95% Wilson CI).
**Result:** fail (interim) — **none** of the tested `faster-whisper` (`int8`) models (`tiny.en`, `base.en`, `small.en`, `distil-small.en`) met `≥ 143/150` or `0/100` false actions on the `#52` 250-clip dataset. Best accuracy was **`small.en` tuned** (`beam_size=5`, `vad_filter=True`, domain `initial_prompt`, `condition_on_previous_text=False`) at **`125/150` (`83.3%`, 95% Wilson CI `[76.6%, 88.4%]`)**, `8/100` false actions, laptop `p95 = 1817.4 ms`, phone+tunnel `p95 = 1743.0 ms` (phone clips alone: `96/104` = `92.3%`, laptop clips: `29/46` = `63.0%`). `config/models.yaml` keeps `speech.selected: TBD` (`default: base.en`).

### What we did
- Added `laptop/numbat_laptop/speech_bench.py` (`numbat-speech-bench`), unit tests (`laptop/tests/test_speech_bench.py`), and registered the CLI entry point in `laptop/pyproject.toml`.
- Evaluated all 250 unique validated clips from `#52` (`150` commands + `100` negatives across `10` speakers, `3` devices: `laptop` 76, `phone_1` 124, `phone_2` 50, distances `0.5 m` and `1.0 m`) across 3 decoding configurations:
  1. **Baseline** (`beam_size=1`, `vad_filter=False`, matching current `ptt_server.py` / `control_server.py`): `tiny.en`, `base.en`, `small.en`.
  2. **VAD-only** (`beam_size=1`, `vad_filter=True`, `condition_on_previous_text=False`): `tiny.en`, `base.en`, `small.en`, `distil-small.en`.
  3. **Tuned** (`beam_size=5`, `vad_filter=True`, `condition_on_previous_text=False`, domain `initial_prompt`: `"Collect all screwdrivers, erasers, glue sticks, small blocks. Sort everything. Pause. Continue. Resume. Stop. Cancel."`): `tiny.en`, `base.en`, `small.en`, `distil-small.en`.
- Ran `numbat_bench` (`--warmup 10 --runs 100`) on `small.en` (`int8`) and `distil-small.en` (`int8`) with a `3.015 s` `#52` clip (`spk04_022`) to complement `#18`'s `tiny.en`/`base.en` warm-latency runs.
- Phone+tunnel `p95` adds `257.0 ms` (`152 ms` phone p95 50 KB upload + `105 ms` Opus→WAV decode) measured on the same tunnel stack in `#18`.
- Filed `#174` for the `vad_filter=False` tail-latency bug in `ptt_server.py`.

### Trials

#### 1. Full 250-Clip Dataset Evaluation (`faster-whisper 1.2.1`, `ctranslate2 4.9.1`, `int8`, CPU, 10 warmups)

| # | Config & Model | Params (M) | Commands | Acc (95% Wilson CI) | False Actions (95% CI) | WER (Cmd / All) | Laptop p50 / p95 / p99 (ms) | Phone+Tunnel p95 (ms) | Result |
|---|---|---:|---:|---|---:|---:|---:|---:|:---:|
| 1 | Baseline `tiny.en` | 39 | `62/150` | `41.3%` `[33.8%, 49.3%]` | `4/100` `[1.6%, 9.8%]` | `73.0% / 51.7%` | `150.8 / 693.4 / 738.3` | `900.9` | **FAIL** |
| 2 | Baseline `base.en` | 74 | `64/150` | `42.7%` `[35.0%, 50.7%]` | `4/100` `[1.6%, 9.8%]` | `65.5% / 42.5%` | `330.4 / 2710.1 / 4654.5` | `1671.1` | **FAIL** |
| 3 | Baseline `small.en` | 244 | `89/150` | `59.3%` `[51.3%, 66.9%]` | `5/100` `[2.2%, 11.2%]` | `43.0% / 29.7%` | `1194.0 / 5211.3 / 6693.0` | `4818.8` | **FAIL** |
| 4 | VAD-only `tiny.en` | 39 | `66/150` | `44.0%` `[36.3%, 52.0%]` | `4/100` `[1.6%, 9.8%]` | `68.5% / 51.9%` | `153.2 / 682.6 / 1321.9` | `869.4` | **FAIL** |
| 5 | VAD-only `base.en` | 74 | `68/150` | `45.3%` `[37.6%, 53.3%]` | `4/100` `[1.6%, 9.8%]` | `58.8% / 42.8%` | `338.3 / 2297.1 / 4514.5` | `835.5` | **FAIL** |
| 6 | VAD-only `small.en` | 244 | `93/150` | `62.0%` `[54.0%, 69.4%]` | `4/100` `[1.6%, 9.8%]` | `42.7% / 30.1%` | `1230.6 / 5340.5 / 5529.9` | `2619.8` | **FAIL** |
| 7 | VAD-only `distil-small.en` | 166 | `76/150` | `50.7%` `[42.7%, 58.6%]` | `3/100` `[1.0%, 8.5%]` | `47.0% / 34.0%` | `1144.2 / 1199.2 / 2443.7` | `1448.9` | **FAIL** |
| 8 | Tuned `tiny.en` | 39 | `106/150` | `70.7%` `[62.9%, 77.4%]` | `7/100` `[3.4%, 13.7%]` | `44.5% / 32.1%` | `205.3 / 395.9 / 1127.6` | `489.9` | **FAIL** |
| 9 | Tuned `base.en` | 74 | `107/150` | `71.3%` `[63.6%, 78.0%]` | `9/100` `[4.8%, 16.2%]` | `42.1% / 29.7%` | `403.4 / 447.8 / 1059.2` | `694.4` | **FAIL** |
| 10 | Tuned `small.en` | 244 | `125/150` | `83.3%` `[76.6%, 88.4%]` | `8/100` `[4.1%, 15.0%]` | `33.6% / 21.3%` | `1389.1 / 1817.4 / 6376.9` | `1743.0` | **FAIL** |
| 11 | Tuned `distil-small.en` | 166 | `78/150` | `52.0%` `[44.1%, 59.8%]` | `4/100` `[1.6%, 9.8%]` | `44.8% / 34.4%` | `1213.1 / 1270.7 / 1376.4` | `1537.6` | **FAIL** |

#### 2. `numbat_bench` 100-Run Warm Latency (`3.015 s` clip `spk04_022`, `int8`, 10 warmups)

| # | Model | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Achieved Hz | Reference |
|---|---|---:|---:|---:|---:|---:|---|
| 12 | `tiny.en` (`int8`, 3.0 s) | `339.38` | `384.44` | `418.04` | `455.74` | `2.90` | From `#18` |
| 13 | `base.en` (`int8`, 3.0 s) | `605.87` | `634.43` | `650.98` | `986.10` | `1.66` | From `#18` |
| 14 | `small.en` (`int8`, 3.015 s) | `1266.43` | `1399.28` | `1464.13` | `1535.81` | `0.79` | This run |
| 15 | `distil-small.en` (`int8`, 3.015 s) | `1128.32` | `1415.96` | `1587.65` | `1623.13` | `0.85` | This run |

#### 3. Tuned `small.en` Breakdown by Device, Distance, Action, and Class

- **By device:** `phone_1` **`69/74` (`93.2%`)**, `phone_2` **`27/30` (`90.0%`)**, `laptop` **`29/46` (`63.0%`)**.
- **By distance:** `0.5 m` **`66/76` (`86.8%`)**, `1.0 m` **`59/74` (`79.7%`)**.
- **By action:** `stop` **`20/20` (`100.0%`)**, `pause` **`18/20` (`90.0%`)**, `continue` **`17/20` (`85.0%`)**, `sort` **`25/30` (`83.3%`)**, `collect` **`45/60` (`75.0%`)**.
- **By object class:** `small_block` **`9/10` (`90.0%`)**, `glue_stick` **`8/10` (`80.0%`)**, `eraser` **`14/20` (`70.0%`)**, `screwdriver` **`14/20` (`70.0%`)**.

### Root-Cause Analysis & Errors
1. **`vad_filter=False` causes `> 2 s` tail latency spikes (`#174`):** Quiet/truncated laptop clips caused baseline `base.en` (`2710.1 ms` p95) and `small.en` (`5211.3 ms` p95) to exceed SPE-02 (`2000 ms`). Enabling `vad_filter=True` + `beam_size=5` brought `base.en` p95 to `447.8 ms` and `small.en` p95 to `1817.4 ms`.
2. **Short 1-word commands fail without domain context:** Without `initial_prompt`, `"Pause"` scored **`1/20`** on `base.en` and `small.en` (transcribed as `"Both"`, `"Bose"`, `"BOWLS"`, `"or a boss."`) and `"Sort everything"` often became `"Start/Source/Swords everything"`. Adding `initial_prompt` raised `small.en` from `89/150` (`59.3%`) to `125/150` (`83.3%`), and `"Pause"` from `1/20` to `18/20`, **but** nudged 4 noisy/question negatives into `"Pause."`, increasing false actions from `4–5/100` to `8/100`.
3. **100% of baseline false actions (`4–5/100`) are single-word `"Stop?"` / `"Pause?"` prompts:** Text-only Whisper drops rising-pitch `?` on isolated words (`"Stop?"` → `"Stop."` / `"Stop!"`). On all **95 multi-word negatives**, baseline false actions were **`0/95`** across `tiny.en`, `base.en`, and `small.en`.
4. **Clipped/low-level laptop recordings (`spk06`, `spk09`, `spk10`):** Laptop accuracy on tuned `small.en` was `29/46` (`63.0%`) vs `96/104` (`92.3%`) on phones (e.g., `spk06_001` `"Collect all screwdrivers"` → `"drivers."`, `spk10_001` `0.78 s` `rms=0.014` → `"Shh."`).
5. **`distil-small.en` underperforms on short commands:** `52.0%` tuned (`vs 83.3%` for `small.en`) because Distil-Whisper is distilled on longer-form segments and drops/truncates isolated 1–3 word phrases.

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Keep `config/models.yaml` `speech.selected: TBD` and report `#53` as `interim` (`Part of #53`) | Select `small.en` or `base.en` despite failing `SPE-01` | Neither accuracy (`83.3% < 95%`) nor false actions (`8/100 > 0`) passes `SPE-01` on the `#52` dataset; selecting a failing model violates `SPE-01`/`SPE-03`. | — |

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed.

### Evidence
- Accuracy comparison (95% Wilson CI): ![Accuracy comparison](assets/53/accuracy_wilson.png)
- Latency percentiles (`vad_filter` effect vs SPE-02): ![Latency percentiles](assets/53/latency_percentiles.png)
- Confusion matrix (`small.en` tuned): ![Confusion matrix](assets/53/confusion_selected.png)
- Aggregate metrics & confusion tables (anonymized): [bench53_summary.json](assets/53/bench53_summary.json)
- Measurement setup: Apple M4 (10 CPU cores, 24 GB RAM), macOS, Python `3.10.11`, `faster-whisper 1.2.1`, `ctranslate2 4.9.1`, `int8`, CPU, `10` warmups, `#52` validated 250-clip dataset (`150` commands, `100` negatives).

### Report-ready summary
Benchmarking `faster-whisper` (`int8`, CPU) on the 250-clip `#52` dataset showed that none of `tiny.en`, `base.en`, `small.en`, or `distil-small.en` met `SPE-01` (`≥ 143/150` commands, `0/100` false actions), so `speech.selected` remains `TBD`. With baseline `ptt_server.py` settings (`beam_size=1`, `vad_filter=False`), `small.en` scored `89/150` (`59.3%`) with `5/100` false actions and `5211.3 ms` laptop p95 latency; adding `vad_filter=True`, `beam_size=5`, and a domain `initial_prompt` raised `small.en` to `125/150` (`83.3%`, `96/104 = 92.3%` on phone clips vs `29/46 = 63.0%` on clipped laptop clips) and cut laptop p95 to `1817.4 ms`, with `8/100` false actions. Enabling `vad_filter=True` in production was filed as `#174`.

### Follow-ups
- `#174` — Enable `vad_filter=True` in `faster-whisper` runtime to prevent `> 2 s` tail latency spikes.
- Team decision on `#52`/`#53`: (a) re-record clipped laptop clips (`spk06`/`spk09`/`spk10`) and review single-word `"Stop?"`/`"Pause?"` negatives (which lack prosodic `?` in text-only ASR), and/or (b) test `medium.en` or `small.en` with `vad_filter=True` + tuned parser/prompt before finalizing `speech.selected`.

## Update 2026-12-09

### Tuned medium.en on the original corpus

Replayed the full #52 corpus: 150 command clips and 100 negatives. Used `medium.en` with INT8, beam size 5, VAD enabled, previous-text conditioning disabled, and the same domain prompt as the tuned `small.en` run above. The harness warmed up on 10 clips before recording timings.

| Model | Params (M) | Commands | Acc (95% Wilson CI) | False Actions (95% CI) | WER (Cmd / All) | Laptop p50 / p95 / p99 (ms) | Phone+Tunnel p95 (ms) | Pass |
|---|---:|---:|---|---:|---:|---:|---:|:---:|
| `medium.en` | — | 125/150 | 83.3% [76.6%, 88.4%] | 10/100 [5.5%, 17.4%] | 25.5% / 17.4% | 4100.8 / 4423.4 / 5854.0 | 4549.1 | FAIL |

The tuned `medium.en` run matched the previous tuned `small.en` total of 125/150 correct. It lowered command WER from 33.6% to 25.5%, increased false actions from 8 to 10, and exceeded the 2,000 ms p95 budget on both clip groups. The laptop recording group scored 30/46 and the phone groups scored 95/104 combined. All 10 false actions came from questions: 6 predicted `pause` and 4 predicted `stop`. Of these, 8 used single-word questions and 2 used multi-word questions.

### Evidence and limitations

- [Aggregate results and confusion table](assets/53/medium-en-summary.json) contain no clips, speaker IDs, or per-clip transcripts.
- Measurement setup: Apple M4 with 24 GB RAM and AC power (Low Power Mode off), macOS 27.2.1, Python 3.10.11, faster-whisper 1.2.1, CTranslate2 4.9.1, INT8 CPU. The laptop also ran development tasks during replay.
- The harness measures clip decode, inference and command parsing. Phone p95 is 4,292.1 ms for replay plus 257.0 ms tunnel/decode overhead from #18, giving an estimated 4,549.1 ms. The raw replay p95 alone exceeds the threshold.
- NumPy emitted runtime warnings during feature extraction. Evaluation returned results for all 250 clips.

### Result and follow-ups

`medium.en` fails SPE-01 and SPE-02. Keep `speech.selected: TBD` while the three speakers' clipped laptop recordings and the policy for ambiguous single-word questions are resolved. The original recordings and labels are preserved.
