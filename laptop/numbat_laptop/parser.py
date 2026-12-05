"""Strict whole-utterance grammar for CTL-02/03 and TaskCommand.msg."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from uuid import uuid4

from numbat_config import ConfigError, load_file


class ParseError(ValueError):
    """Rejected input; no command or robot side effect has been produced."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class Stamp:
    sec: int
    nanosec: int


@dataclass(frozen=True)
class TaskCommand:
    command_id: str
    task_id: str
    action: str
    object_class: str
    scope: str
    source: str
    stamp: Stamp

    def to_dict(self) -> dict:
        """ROS message fields suitable for a later rosbridge publisher (#49)."""
        return asdict(self)


def _words(text: str) -> str:
    return " ".join(text.casefold().split())


class CommandParser:
    """Read validated objects.yaml once; create a UUID4 only for accepted input.

    This parser does not own task lifecycle or publish commands. The caller supplies
    the current task ID for controls and, optionally, for collect/sort. Empty task ID
    on collect/sort requests a new task, as defined in TaskCommand.msg.
    """

    def __init__(self, config_dir: Path | str | None = None):
        objects = load_file("objects", config_dir)
        # [{"name", "label", "box"}] in config order: the control page makes one button per class (CTL-06).
        self.classes = [{"name": o["name"], "label": o["name"].replace("_", " "), "box": o["box"]}
                        for o in objects["classes"]]
        self._aliases: dict[str, str] = {}
        for obj in objects["classes"]:
            name = obj["name"]
            for term in [name, name.replace("_", " "), *obj["synonyms"]]:
                alias = _words(term)
                owner = self._aliases.get(alias)
                if owner is not None and owner != name:
                    raise ConfigError([f"Ambiguous parser synonym {alias!r}: {owner}, {name}"])
                self._aliases[alias] = name

    def parse(
        self, transcript: str, *, task_id: str = "", source: str = "voice",
        timestamp_ns: int | None = None,
    ) -> TaskCommand:
        """Parse one command, or raise ParseError with a user-facing message.

        timestamp_ns may carry the end-of-speech/request time (Unix nanoseconds).
        Otherwise the timestamp is the parser entry time, not an STT measurement.
        """
        created_ns = time.time_ns() if timestamp_ns is None else timestamp_ns
        if not isinstance(transcript, str) or not transcript.strip():
            raise ParseError("empty", "Say one supported command.")
        if source not in ("voice", "text", "button"):
            raise ParseError("source", "Command source must be voice, text or button.")
        if not isinstance(task_id, str) or (task_id and task_id != task_id.strip()):
            raise ParseError("task_id", "Task ID must be a string without surrounding whitespace.")
        if isinstance(created_ns, bool) or not isinstance(created_ns, int) or created_ns < 0:
            raise ParseError("timestamp", "Timestamp must be non-negative Unix nanoseconds.")
        if "?" in transcript or "？" in transcript:
            raise ParseError("question", "Questions are not commands. Say one supported command.")
        # Only terminal sentence punctuation is tolerated. Internal punctuation,
        # quotes, extra clauses, negations and polite questions never get stripped.
        text = _words(transcript.strip().rstrip(".!"))
        controls = {"pause": "pause", "continue": "continue", "resume": "continue",
                    "stop": "stop", "cancel": "stop"}
        object_class = ""
        scope = ""
        if text in controls:
            action = controls[text]
            if not task_id:
                raise ParseError("task_required", "No current task: select a task before this command.")
        elif text == "sort everything":
            action, scope = "sort", "all"
        elif text.startswith("collect all "):
            alias = text[len("collect all "):]
            if alias not in self._aliases:
                raise ParseError("unknown_object", "Unknown or unclear object. Use one configured class name.")
            action, scope, object_class = "collect", "all", self._aliases[alias]
        else:
            raise ParseError("unsupported", "Unclear command. Use collect all <class>, sort everything, "
                             "pause, continue/resume, or stop/cancel.")
        sec, nanosec = divmod(created_ns, 1_000_000_000)
        if sec > 2_147_483_647:
            raise ParseError("timestamp", "Timestamp exceeds the ROS Time seconds range.")
        return TaskCommand(str(uuid4()), task_id, action, object_class, scope, source, Stamp(sec, nanosec))
