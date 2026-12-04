"""Verify context/ spec set completeness, versions, changelogs, and ID resolution (#2)."""
from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEXT_DIR = REPO_ROOT / "context"

CONTEXT_FILES = (
    ("01-numbat-context.md", "v1.3"),
    ("02-service-specs.md", "v1.0"),
    ("03-methods.md", "v1.0"),
    ("04-decisions-and-reporting.md", "v1.1"),
)

REQUIRED_IDS = (
    [f"NAV-{i:02d}" for i in range(1, 13)]
    + [f"PER-{i:02d}" for i in range(1, 9)]
    + [f"SPE-{i:02d}" for i in range(1, 4)]
    + [f"CTL-{i:02d}" for i in range(1, 7)]
    + [f"VLA-{i:02d}" for i in range(1, 8)]
    + [f"SYS-{i:02d}" for i in range(1, 4)]
    + [f"SAF-{i:02d}" for i in range(1, 5)]
    + [f"TSK-{i:02d}" for i in range(1, 3)]
    + [f"EC-{i:02d}" for i in range(1, 11)]
    + [f"R-{i:02d}" for i in range(1, 12)]
    + [f"G-{i:02d}" for i in range(1, 16)]
    + [f"DEL-{i:02d}" for i in range(1, 11)]
    + [f"DEC-{i:03d}" for i in range(1, 11)]
)


def test_context_files_have_versions_and_changelogs():
    for filename, expected_ver in CONTEXT_FILES:
        path = CONTEXT_DIR / filename
        assert path.is_file(), f"Missing {path}"
        text = path.read_text(encoding="utf-8")
        assert f"**Version:** `{expected_ver}`" in text, f"{filename} missing version {expected_ver}"
        assert "## Changelog" in text, f"{filename} missing ## Changelog"


def test_every_required_id_resolves_to_table_row():
    combined = "\n".join((CONTEXT_DIR / name).read_text(encoding="utf-8") for name, _ in CONTEXT_FILES)
    defined = set(re.findall(r"^\|\s*\*\*([A-Z]+-\d{2,3})\*\*\s*\|", combined, flags=re.MULTILINE))
    missing = [req_id for req_id in REQUIRED_IDS if req_id not in defined]
    assert not missing, f"IDs missing from context/ definition tables: {missing}"


def test_dec_007_to_010_have_status_and_affected_ids():
    dec_text = (CONTEXT_DIR / "04-decisions-and-reporting.md").read_text(encoding="utf-8")
    for dec_id in ("DEC-007", "DEC-008", "DEC-009", "DEC-010"):
        match = re.search(rf"^\|\s*\*\*{dec_id}\*\*\s*\|[^|]+\|\s*accepted\s*\|.+\|\s*`[^`]+`", dec_text, flags=re.MULTILINE)
        assert match is not None, f"{dec_id} missing accepted status or affected IDs"
