"""docs/topics.md stays complete and consistent with numbat_interfaces (#4, G-14)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = (ROOT / "docs" / "topics.md").read_text(encoding="utf-8")
PKG = ROOT / "ros2_ws" / "src" / "numbat_interfaces"

# context/01 §10.3 nodes (+ approach_planner and vla_adapter, which split §10.3 rows)
NODES = ["rosbridge", "coordinator", "ekf_filter_node", "amcl", "nav2", "collision_monitor", "search_planner",
         "approach_planner", "yolo_seg", "target_memory", "station_align", "vla_policy", "vla_adapter",
         "arm_driver", "metrics"]
PROFILES = {"SENSOR", "RELIABLE", "LATCHED", "TF"}


def section(title: str) -> str:
    return DOC.split(f"## {title}", 1)[1].split("\n## ", 1)[0]


def table_rows(text: str) -> list[list[str]]:
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    return [[c.strip() for c in r.strip("|").split("|")] for r in rows]


def test_every_node_listed():
    missing = [n for n in NODES if f"`{n}`" not in DOC and n not in DOC]
    assert not missing, f"nodes missing from docs/topics.md: {missing}"


def test_every_topic_has_type_publisher_subscriber_rate_and_qos():
    rows = table_rows(section("Topics"))
    assert len(rows) >= 20
    for topic, typ, pub, subs, rate, qos in rows:
        assert topic.startswith("`/"), topic
        assert "/msg/" in typ, f"{topic}: type {typ}"
        assert pub and subs and rate, f"{topic}: empty cell"
        assert set(re.findall(r"`([A-Z]+)`", qos)) <= PROFILES and re.search(r"`[A-Z]+`", qos), f"{topic}: QoS {qos}"


def test_qos_rule_of_g14():
    rows = {r[0].strip("`"): r[5] for r in table_rows(section("Topics"))}
    for t in ("/scan", "/camera/color/image_raw", "/detections", "/wrist_camera/image_raw"):
        assert rows[t].startswith("`SENSOR`"), t            # sensor streams best effort
    for t in ("/task_command", "/action_chunks", "/cmd_vel"):
        assert rows[t].startswith("`RELIABLE`"), t          # commands reliable
    for t in ("/task_status", "/targets"):
        assert rows[t].startswith("`LATCHED`"), t           # status reliable + latched


def test_numbat_types_exist_and_are_documented():
    doc_types = set(re.findall(r"numbat_interfaces/(msg|srv|action)/(\w+)", DOC))
    files = {(p.parent.name, p.stem) for p in PKG.glob("*/*") if p.suffix in (".msg", ".srv", ".action")}
    assert doc_types - files == set(), f"documented but not defined: {doc_types - files}"
    # every message used on a topic, every service and action is documented (nested Detection/Target are fine)
    undocumented = files - doc_types - {("msg", "Detection"), ("msg", "Target")}
    assert not undocumented, f"defined but not in docs/topics.md: {undocumented}"


def test_no_class_enum_in_messages():
    """Class names are strings from config/objects.yaml (DEC-010), never constants in messages."""
    for f in PKG.glob("*/*"):
        if f.suffix in (".msg", ".srv", ".action"):
            text = f.read_text(encoding="utf-8").lower()
            for cls in ("screwdriver", "eraser", "glue_stick", "small_block"):
                assert not re.search(rf"=\s*\"?{cls}", text), f"{f.name} hard-codes class {cls}"
