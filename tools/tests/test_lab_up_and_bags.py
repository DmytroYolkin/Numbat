"""Unit tests for tools/lab_up.sh, tools/bag_presets.sh, and docs/lab-runbook.md (#10)."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
DOCS_DIR = REPO_ROOT / "docs"


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)


def _documented_topics() -> set[str]:
    text = (DOCS_DIR / "topics.md").read_text(encoding="utf-8")
    return set(re.findall(r"`(/[a-z0-9_/*]+)`", text))


def test_lab_up_help_and_dry_run():
    res_help = _run(["bash", str(TOOLS_DIR / "lab_up.sh"), "--help"])
    assert res_help.returncode == 0
    assert "mock" in res_help.stdout

    res_dry = _run(["bash", str(TOOLS_DIR / "lab_up.sh"), "--dry-run", "--no-pull", "mock"])
    assert res_dry.returncode == 0
    assert "colcon build --packages-up-to numbat_mock" in res_dry.stdout
    assert "ros2 launch numbat_mock mock_robot.launch.py scenario:=nominal" in res_dry.stdout

    res_scen = _run(
        ["bash", str(TOOLS_DIR / "lab_up.sh"), "--dry-run", "--no-pull", "--no-build", "--scenario", "failed_pick", "mock"]
    )
    assert res_scen.returncode == 0
    assert "colcon build" not in res_scen.stdout
    assert "scenario:=failed_pick" in res_scen.stdout


def test_lab_up_unknown_layer_fails_cleanly():
    res = _run(["bash", str(TOOLS_DIR / "lab_up.sh"), "nonexistent_layer"])
    assert res.returncode != 0
    assert "unknown layer" in res.stderr


@pytest.mark.parametrize(
    "script, preset",
    [
        ("record_nav.sh", "nav"),
        ("record_perception.sh", "perception"),
        ("record_vla.sh", "vla"),
    ],
)
def test_bag_presets_dry_run_and_topics_documented(script: str, preset: str):
    res_dry = _run(["bash", str(TOOLS_DIR / script), "--dry-run", "--duration", "5"])
    assert res_dry.returncode == 0
    assert "--storage mcap" in res_dry.stdout
    assert "zstd_fast" in res_dry.stdout
    assert "--topics" in res_dry.stdout
    assert f"numbat_{preset}_" in res_dry.stdout

    res_topics = _run(["bash", str(TOOLS_DIR / script), "--list-topics"])
    assert res_topics.returncode == 0
    topics = [ln.strip() for ln in res_topics.stdout.splitlines() if ln.strip()]
    assert len(topics) >= 5
    documented = _documented_topics()
    for topic in topics:
        assert topic in documented, f"Preset {preset} topic {topic!r} not in docs/topics.md"


def test_no_sudo_in_lab_scripts():
    for name in ("lab_up.sh", "bag_presets.sh", "record_nav.sh", "record_perception.sh", "record_vla.sh"):
        text = (TOOLS_DIR / name).read_text(encoding="utf-8")
        # Allow explanatory comment mentioning "no sudo", forbid any sudo command call
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or "no sudo" in stripped.lower():
                continue
            assert not re.search(r"\bsudo\b", stripped), f"sudo invocation found in {name}: {line}"


def test_runbook_and_session_template_cover_required_items():
    runbook = (DOCS_DIR / "lab-runbook.md").read_text(encoding="utf-8")
    for needle in ("2.5 h", "nvpmodel", "jetson_clocks", "ROS_DOMAIN_ID", "lab_up.sh", "record_nav", "record_perception", "record_vla", "rsync"):
        assert needle in runbook, f"Missing {needle!r} in docs/lab-runbook.md"

    template = (DOCS_DIR / "session-plan-template.md").read_text(encoding="utf-8")
    for needle in ("ROS_DOMAIN_ID", "E-stop", "Issue #", "Data to Bring Back"):
        assert needle in template, f"Missing {needle!r} in docs/session-plan-template.md"
