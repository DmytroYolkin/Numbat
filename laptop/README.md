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
