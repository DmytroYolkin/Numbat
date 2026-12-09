"""Verify the context/ spec set: files, versions, changelogs, ID resolution (#2).

context/01 and context/04 are mirrors of the project docs (claude.ai project "Numbat"); 02 and 03 are
the repo's engineering versions. Versions are read from each doc's own header format.
"""
from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTEXT_DIR = REPO_ROOT / "context"

# file -> regex that must match its version header
CONTEXT_FILES = {
    "01-numbat-context.md": r"\|\s*Context version\s*\|\s*\*\*1\.8\*\*",
    "02-service-specs.md": r"\*\*Version:\*\*\s*`v1\.1`",
    "03-methods.md": r"\*\*Version:\*\*\s*`v1\.1`",
    "04-decisions-and-reporting.md": r"\|\s*Doc version\s*\|\s*\*\*1\.6\*\*",
}

LAST_DEC = 20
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
    + [f"DEC-{i:03d}" for i in range(1, LAST_DEC + 1)]
)
ROW_ID = re.compile(r"^\|\s*(?:\*\*)?([A-Z]+-\d{2,3})(?:\*\*)?\s*\|", flags=re.MULTILINE)


def _text(name: str) -> str:
    return (CONTEXT_DIR / name).read_text(encoding="utf-8")


def test_context_files_have_versions_and_changelogs():
    for filename, version in CONTEXT_FILES.items():
        assert (CONTEXT_DIR / filename).is_file(), f"Missing context/{filename}"
        text = _text(filename)
        assert re.search(version, text), f"{filename}: version header does not match {version}"
        assert re.search(r"^(## Changelog|\*\*Changelog\*\*)", text, flags=re.MULTILINE), f"{filename} has no changelog"


def test_every_required_id_resolves_to_table_row():
    combined = "\n".join(_text(name) for name in CONTEXT_FILES)
    defined = set(ROW_ID.findall(combined))
    missing = [req_id for req_id in REQUIRED_IDS if req_id not in defined]
    assert not missing, f"IDs missing from context/ definition tables: {missing}"


def test_decision_log_rows_are_complete_and_unique():
    rows = [line for line in _text("04-decisions-and-reporting.md").splitlines() if re.match(r"^\|\s*DEC-\d{3}\s*\|", line)]
    ids = [re.match(r"^\|\s*(DEC-\d{3})", r).group(1) for r in rows]
    assert ids == [f"DEC-{i:03d}" for i in range(1, LAST_DEC + 1)], f"Decision log must list DEC-001…DEC-{LAST_DEC:03d} once, in order: {ids}"
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 7 and all(cells), f"Incomplete row (ID, date, decision, reason, source, applied to, status): {row[:80]}"
        assert re.match(r"(decided|to verify|open)", cells[6]), f"{cells[0]}: unknown status {cells[6]!r}"


def test_saf03_documents_return_home_exception():
    saf03 = next((line for line in _text("01-numbat-context.md").splitlines() if line.startswith("| SAF-03 |")), "")
    assert "return home" in saf03.lower() and "stop" in saf03.lower() and "DEC-013" in saf03


def test_dec012_is_the_spec_freeze_used_by_config():
    assert "(DEC-012)" in (REPO_ROOT / "config" / "objects.yaml").read_text(encoding="utf-8")
    row = next(line for line in _text("04-decisions-and-reporting.md").splitlines() if line.startswith("| DEC-012 |"))
    assert "spec v1" in row
