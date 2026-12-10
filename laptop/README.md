# Laptop tools

The rule parser (#48, CTL-02/03) runs without ROS, Whisper, a GPU or a robot.
It loads validated class names and synonyms from `config/objects.yaml` using
`numbat_config` (`NUMBAT_CONFIG_DIR` or an explicit configuration directory).

From the repository root:

```bash
python -m pip install -e config -e laptop
python -m pytest -q laptop/tests
numbat-parse "collect all glue sticks"
numbat-parse "resume" --task-id current-task-id
```

The existing `docker compose run --rm pytest` service installs and tests this package
automatically, after `numbat-config`, using the Jazzy Python libraries.

## Accepted grammar

| Complete utterance | Action | Object class | Scope |
|---|---|---|---|
| `collect all <configured name or synonym>` | `collect` | Canonical configured name | `all` |
| `sort everything` | `sort` | Empty | `all` |
| `pause` | `pause` | Empty | Empty |
| `continue` or `resume` | `continue` | Empty | Empty |
| `stop` or `cancel` | `stop` | Empty | Empty |

Matching ignores case and repeated whitespace, and allows terminal periods and
exclamation marks. The complete utterance must match. Questions (including `stop?`),
negations, unknown classes, multiple commands, quoted commands, polite wrappers and
unrelated speech are rejected with a message. The parser does not fuzzy-match,
extract commands from sentences or invent plural forms. Add vocabulary to the config.
Optional object classes are accepted when present in the configuration.

## Integration contract

```python
from numbat_laptop import CommandParser, ParseError

parser = CommandParser()
try:
    command = parser.parse("resume", task_id="current-task-id", source="voice")
except ParseError as error:
    show_rejection(str(error))  # Application-owned UI; no command to publish
else:
    payload = command.to_dict()  # Fields match numbat_interfaces/msg/TaskCommand
```

Every accepted request receives a UUID4 `command_id`. Rejections create no command.
Controls require a nonempty `task_id`; collect/sort may leave it empty to request a
new task, as specified by `TaskCommand.msg`. The caller owns task IDs and lifecycle:
the parser does not infer a current task, authorize a transition or deduplicate delivery.
Retry delivery with the same accepted payload/ID; parsing again creates a new request.
The coordinator must reject stale task IDs and deduplicate command IDs.

`source` is `voice`, `text` or `button`. `timestamp_ns` optionally supplies the Unix
end-of-speech/request time; otherwise the timestamp is the parser entry time. Serialized
`stamp` has ROS `sec`/`nanosec` fields. `to_dict()` returns fields only, not a rosbridge
transport envelope. CLI success prints JSON and exits 0; rejection/configuration errors
print an error message without a command and exit 2.

This issue provides parsing and a local inspection CLI. Whisper, control-page transport
and actual ROS publication belong to subsequent integration work (#49). The full context
spec documents are still pending #2; the current issue and existing ROS message define
the implemented contract.

## EC-10 Whisper benchmark & Push-to-Talk server (#18)

- `numbat_laptop.whisper_bench:WhisperPlugin`: `numbat_bench.ModelPlugin` for `faster-whisper` (`tiny.en`, `base.en`, `small.en` in `int8`).
- `numbat-ptt` (`python -m numbat_laptop.ptt_server`): minimal push-to-talk + 50 KB upload test page for Cloudflare quick tunnels (`pip install -e "laptop[speech]"`).

`numbat-ptt` is an EC-10 measurement tool only. It is **not** the #49 control server and
publishes nothing to ROS. A quick tunnel makes it public, so it has two guards:

- `--max-upload-bytes N` (default `2000000`): `/api/transcribe` and `/api/upload-bench`
  reject a larger body with `413` before reading it, a missing `Content-Length` with `411`
  and an invalid one with `400`.
- `--access-code CODE` (default: none): every `/api/*` request must send the header
  `X-Access-Code: CODE`, otherwise `401`. The page has a field for the code. Use one
  whenever the tunnel is up.

```bash
numbat-ptt --model base.en --access-code "$(openssl rand -hex 4)"
cloudflared tunnel --url http://127.0.0.1:8765
```

CTL-05 requires an access code on the real control page; that belongs to #49/#51, not to
this tool.

## Control server (#49)

`numbat-control` is the laptop service between the phone or browser (control page, #50) and the robot.
It takes a clip or a button press and returns the robot's acknowledgement:

```bash
pip install -e config -e "laptop[speech]"                  # faster-whisper for voice; --no-whisper for buttons only
numbat-control --rosbridge ws://<robot>:9090 --access-code "$(openssl rand -hex 4)" --timing-log timings.jsonl
```

On the robot, rosbridge must run: `ros2 run rosbridge_server rosbridge_websocket` (port 9090).

**Voice path:**

1. The clip (16 kHz mono WAV, or anything ffmpeg reads; ≤ `speech.input.max_clip_s` = 6 s) is
   transcribed by faster-whisper. The model is `speech.selected` from `config/models.yaml`, or
   `speech.default` (`base.en`) while `selected` is TBD (#53).
2. The parser (#48) turns the text into a TaskCommand.
3. The command is published on `/task_command` via rosbridge.
4. The server waits until `/task_status.last_command_id` equals the new `command_id`, which is the
   coordinator's ack.

Control commands without a task ID use the robot's current `task_id`.

| Endpoint | Request | Response |
|---|---|---|
| `POST /api/clip` | audio body; `X-Speech-End-Ms` (phone's end of speech, Unix ms), optional `X-Task-Id` | transcript, command, `reply` / `message` from the robot, `timing_ms` |
| `POST /api/command` | `{"text": "pause", "source": "button"}` (or `"text"`), optional `task_id` | as above, without the transcript |
| `GET /api/status` | | `connected`, `status_age_s`, status: phase (+ name), counts per box, battery, last error, paused, state, last command reply |
| `GET /api/events` | Server-Sent Events | the same status on every change; keep-alive every 10 s |
| `GET /api/timings` | | last 50 timing records |
| `GET /api/config` | | classes (name, label, box) for the buttons, `max_clip_s`, speech on/off, `tts`, `tts_voices` |
| `GET /api/tts` | `?text=...&voice=female\|male` | offline neural WAV (`audio/wav`) when `--tts-female-model` / `--tts-male-model` is passed (`pip install -e "laptop[tts]"`), else `503` |
| `POST /api/heartbeat` | `{"page": "<random id per tab>"}`, sent by every open control page at 2 Hz | `heartbeat`: `sent` / `rate_limited` / `not_sent`, open `pages`, `robot_link` (#126) |
| `GET /` | (no code needed) | the control page (#50) |

**Errors** come back as `ok: false` with `stage` and `reason`:

| HTTP | Meaning |
|---|---|
| 422 | parse rejection |
| 413 | clip too long |
| 503 | rosbridge down, or no speech model |
| 500 | the speech model raised an error (`stage: transcribe`) |
| 504 | no acknowledgement within `--ack-timeout-s` |
| 401 | missing or wrong access code |

**Access code:** every `/api/*` request needs the `X-Access-Code` header, or `?code=` for `EventSource`.
The comparison is constant-time. The server binds to 127.0.0.1 by default; put the tunnel or reverse
proxy in front.

**Timing log:** one JSON line per command (`--timing-log`, `/api/timings`). Stages are `received`,
`decoded`, `transcribed`, `parsed`, `published`, `acked`, in ms after the end of speech (voice) or the
request (buttons). SPE-02 reads speech → command as `published` and speech → ack as `acked`.

**rosbridge client** (`numbat_laptop/rosbridge.py`): stdlib only (WebSocket RFC 6455 + rosbridge v2
`advertise`/`publish`/`subscribe`). It reconnects in the background and re-sends its subscriptions.

**Tests:**

- `laptop/tests/test_control_server.py`: fake bridge and fake transcriber.
- `laptop/tests/test_control_e2e.py`: real `rosbridge_server` + a coordinator stand-in. It runs where
  ROS 2 and numbat_interfaces are sourced (dev container, CI pytest step) and is skipped elsewhere.

## Control page (#50)

`numbat-control` serves the page at `/`: <http://127.0.0.1:8080/> on the laptop, or the tunnel's
HTTPS URL on phones (#51). It is one file, [`numbat_laptop/static/control.html`](numbat_laptop/static/control.html),
with no external resources, so it also works offline. It asks once for the access code and keeps it
in the browser.

| Part | What it does | Requirement |
|---|---|---|
| Voice | **Hold to talk**, or tap once to start and once to send. Records with `MediaRecorder` (webm/opus or mp4), stops by itself at `max_clip_s`, posts the clip to `/api/clip` with the end-of-speech time. Needs HTTPS or localhost; otherwise the page says so and the buttons still work | CTL-05, SPE-02 |
| Audio feedback | **Sound: on/off** and **Voice: Female/Male** toggles (`localStorage`). Sequential non-overlapping speech queue + Web Audio chimes for command acks, rejections, confirmed pause, task report, and safety/robot link loss; uses `/api/tts` (Piper) when enabled, or browser `speechSynthesis` offline fallback | CTL-05 |
| Commands | One button per class from `config/objects.yaml` ("Collect all erasers" …), **Sort everything**, **Pause**, **Continue**, **Stop**, and a text box (fallback, e.g. phone dictation) | CTL-06 |
| Status | Live through `/api/events`: state, phase, objects per box (with each box's class), found, unresolved, retries, battery, last error. The link badge turns amber when the status is > 3 s old and red when the robot link is down | §3.1 |
| Pause | Shows **Pausing…** (with "waiting for the robot") until the robot reports `state: paused` **and** `paused: true`; never Paused from the command ack alone | CTL-04 |
| Commands sent | Each reply (accepted / busy / rejected / duplicate / error) with the robot's message and the ack time | CTL-02, CTL-03 |
| Task report | Last `/task_report`: outcome, duration, objects per box, unresolved, interventions, failures by cause | TSK-02 |
| Safety link | While the page is open it pings `/api/heartbeat` at 2 Hz (timer in a Web Worker, so a background tab keeps it). Shows **on** (and how many pages are open) or **off** with a warning | SAF-03 |

**Safety heartbeat (SAF-03, #126).** The robot hears `/control_heartbeat` only while at least one control
page is open and reaching the laptop: the server relays each page ping (at most 4 Hz) and never sends
one on its own. Tab closed, phone offline, tunnel or laptop down → no heartbeat → the coordinator pauses
3 s later (`robot.yaml timing.contact_loss_pause_s`) and waits for **Continue**. Consequences:
- a task needs an open control page (laptop or phone); any one page is enough;
- a locked phone stops its page: keep the laptop page open if the phone may lock;
- coming back online does not resume the task: the robot stays paused until Continue.

Responsive: two columns on a laptop, one on a phone (≥ 48 px touch targets, safe-area insets, dark mode).
The browser test (Chrome desktop + iPhone 13 emulation) is in `reports/assets/50/`.

## Speech test-set recording (#52)

`numbat-control --record-dir <dir>` adds a guided `/record` page and `/api/record/*` endpoints for
recording the 250-clip command test set (`150` valid commands + `100` negatives across `10`
speakers on laptop and 2 phones at `0.5 m` and `1.0 m`, stored outside git):

```bash
# Laptop + 2 phones via Cloudflare quick tunnel + QR (robot-free)
numbat-control --record-dir ~/numbat_speech_dataset_52 --no-rosbridge --tunnel
# Faster without Whisper preview on each take:
numbat-control --record-dir ~/numbat_speech_dataset_52 --no-rosbridge --no-whisper --tunnel

# Check progress, validate completeness, and generate the report dataset card:
numbat-speech-dataset status   --dataset-dir ~/numbat_speech_dataset_52
numbat-speech-dataset validate --dataset-dir ~/numbat_speech_dataset_52
numbat-speech-dataset card     --dataset-dir ~/numbat_speech_dataset_52
```
