"""Acceptance cases and false-action regressions using real and changed config."""
import json
from pathlib import Path
from uuid import UUID

import pytest
import yaml

from numbat_config import ConfigError, load_file
from numbat_laptop import CommandParser, ParseError
from numbat_laptop.__main__ import main


CONFIG = Path(__file__).resolve().parents[2] / "config"
OBJECTS = load_file("objects", CONFIG)
ALIASES = [(obj["name"], alias) for obj in OBJECTS["classes"]
           for alias in {obj["name"], obj["name"].replace("_", " "), *obj["synonyms"]}]


@pytest.fixture
def parser():
    return CommandParser(CONFIG)


@pytest.mark.parametrize("name,alias", ALIASES)
def test_every_configured_class_and_synonym(parser, name, alias):
    result = parser.parse(f"collect all {alias}")
    assert (result.action, result.object_class, result.scope, result.task_id) == ("collect", name, "all", "")


@pytest.mark.parametrize("spoken,action", [
    ("pause", "pause"), ("continue", "continue"), ("resume", "continue"),
    ("stop", "stop"), ("cancel", "stop"), ("sort everything", "sort"),
])
def test_actions_and_aliases(parser, spoken, action):
    result = parser.parse(spoken, task_id="task-123", source="text", timestamp_ns=1_234_567_890)
    assert result.to_dict() == {
        "command_id": result.command_id, "task_id": "task-123", "action": action,
        "object_class": "", "scope": "all" if action == "sort" else "", "source": "text",
        "stamp": {"sec": 1, "nanosec": 234_567_890},
    }
    assert UUID(result.command_id).version == 4


@pytest.mark.parametrize("spoken", ["pause", "continue", "resume", "stop", "cancel"])
def test_controls_require_task(parser, spoken):
    with pytest.raises(ParseError, match="No current task") as error:
        parser.parse(spoken)
    assert error.value.code == "task_required"


def test_sort_starts_new_task_and_collect_can_target_existing(parser):
    assert parser.parse("sort everything").task_id == ""
    assert parser.parse(f"collect all {ALIASES[0][1]}", task_id="existing").task_id == "existing"


@pytest.mark.parametrize("spoken", [" PAUSE! ", "pause.", "PaUsE", "\t pause\n", "pause!!"])
def test_sentence_case_and_whitespace(parser, spoken):
    assert parser.parse(spoken, task_id="active").action == "pause"


@pytest.mark.parametrize("spoken", [
    "don't stop", "don’t stop", "do not stop", "never pause", "not sort everything",
    "stop?", "stop？", "can you stop", "should I pause?", "what is pause",
    "collect all unknown widgets", "collect all", "collect everything", "hello", "",
    "stop and continue", "pause then stop", "please stop", "I said stop", '"stop"',
    "stop; cancel", "stop\ncontinue", "sort everything except erasers", "stop. continue",
    "resume the task", "cancel the noise", "sort everything?", "pause! now", "?stop!",
    "collect all erasers and screwdrivers", "collect all erasers, please", "do not collect all erasers",
])
def test_rejects_negations_questions_unknown_objects_and_unrelated_talk(parser, spoken):
    with pytest.raises(ParseError) as error:
        parser.parse(spoken, task_id="active")
    assert str(error.value)


@pytest.mark.parametrize("name,alias", ALIASES)
def test_class_mention_in_other_speech_never_triggers_collect(parser, name, alias):
    for spoken in [f"don't collect all {alias}", f"collect all {alias}?",
                   f"can you collect all {alias}", f"collect all {alias} then stop"]:
        with pytest.raises(ParseError):
            parser.parse(spoken, task_id="active")


def test_unique_request_ids_even_with_same_transcript_and_timestamp(parser):
    results = [parser.parse("sort everything", timestamp_ns=0) for _ in range(1000)]
    assert len({result.command_id for result in results}) == 1000


@pytest.mark.parametrize("kwargs", [
    {"task_id": None}, {"task_id": " "}, {"task_id": " task "}, {"source": "other"},
    {"timestamp_ns": -1}, {"timestamp_ns": 1.5}, {"timestamp_ns": True},
    {"timestamp_ns": 2_147_483_648_000_000_000},
])
def test_invalid_metadata_is_rejected(parser, kwargs):
    with pytest.raises(ParseError):
        parser.parse("sort everything", **kwargs)


def test_missing_config_fails_clearly(tmp_path):
    with pytest.raises(ConfigError):
        CommandParser(tmp_path)


def test_classes_are_only_from_config_and_env_override(tmp_path, monkeypatch):
    objects = load_file("objects", CONFIG)
    obj = objects["classes"][0]
    old_alias = obj["synonyms"][0]
    obj.update(name="test_token", synonyms=["test tokens", "test items"])
    (tmp_path / "objects.yaml").write_text(yaml.safe_dump(objects), encoding="utf-8")
    monkeypatch.setenv("NUMBAT_CONFIG_DIR", str(tmp_path))
    changed = CommandParser()
    assert changed.parse("collect all TEST   ITEMS").object_class == "test_token"
    assert changed.parse("collect all test_token").object_class == "test_token"
    with pytest.raises(ParseError):
        changed.parse(f"collect all {old_alias}")


def test_normalized_alias_collision_fails_closed(tmp_path):
    objects = load_file("objects", CONFIG)
    objects["classes"][0]["synonyms"].append("shared   term")
    objects["classes"][1]["synonyms"].append("shared term")
    (tmp_path / "objects.yaml").write_text(yaml.safe_dump(objects), encoding="utf-8")
    with pytest.raises(ConfigError, match="Ambiguous parser synonym"):
        CommandParser(tmp_path)


def test_cli_acceptance_and_rejection(capsys):
    assert main(["sort everything", "--config-dir", str(CONFIG)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["action"] == "sort"
    assert result["source"] == "text"
    assert main(["don't stop", "--task-id", "active", "--config-dir", str(CONFIG)]) == 2
    rejected = json.loads(capsys.readouterr().out)
    assert "message" in rejected and "command_id" not in rejected


def test_serialized_fields_match_ros_interface(parser):
    interface = CONFIG.parent / "ros2_ws/src/numbat_interfaces/msg/TaskCommand.msg"
    fields = {line.split("#", 1)[0].split()[1] for line in interface.read_text().splitlines()
              if line.split("#", 1)[0].strip() and "=" not in line.split("#", 1)[0]}
    assert set(parser.parse("sort everything").to_dict()) == fields
