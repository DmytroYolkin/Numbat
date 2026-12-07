"""Unit tests for tools/report_check.py."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_check as rc  # noqa: E402


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "TEMPLATE.md").write_text("# template\n")
    return tmp_path


def add_report(repo: Path, name: str, text: str = "# report\n") -> None:
    (repo / "reports" / name).write_text(text)


@pytest.mark.parametrize(
    "body, expected",
    [
        ("Closes #1", [1]),
        ("closes #12\n\nSome text", [12]),
        ("Fixes: #3", [3]),
        ("Resolved #7 and resolves #7", [7]),
        ("Relates to #4, see #5", []),
        ("Closes #<!-- N: exactly one issue per PR -->", []),
        ("<!-- Closes #9 -->", []),
        ("Closes #2\nCloses #3", [2, 3]),
        ("", []),
        (None, []),
    ],
)
def test_closed_issues(body, expected):
    assert rc.closed_issues(body) == expected


def test_fails_without_report(repo):
    passed, msgs = rc.check("Closes #1", [], repo)
    assert not passed
    assert "reports/1-<slug>.md" in msgs[0]


def test_passes_with_report(repo):
    add_report(repo, "1-bootstrap-repo-layout.md")
    passed, msgs = rc.check("Closes #1", [], repo)
    assert passed
    assert "reports/1-bootstrap-repo-layout.md" in msgs[0]


def test_other_issue_report_does_not_count(repo):
    add_report(repo, "11-build-arena.md")  # 11-* must not satisfy issue #1
    passed, _ = rc.check("Closes #1", [], repo)
    assert not passed


def test_empty_report_does_not_count(repo):
    add_report(repo, "1-empty.md", text="")
    passed, _ = rc.check("Closes #1", [], repo)
    assert not passed


def test_template_does_not_count(repo):
    passed, _ = rc.check("Closes #1", [], repo)
    assert not passed


def test_fails_without_closing_reference(repo):
    passed, msgs = rc.check("Small cleanup", [], repo)
    assert not passed
    assert "closes no issue" in msgs[0]


def test_fails_with_two_issues(repo):
    add_report(repo, "2-a.md")
    add_report(repo, "3-b.md")
    passed, msgs = rc.check("Closes #2\nCloses #3", [], repo)
    assert not passed
    assert "One PR solves exactly one issue" in msgs[0]


def test_skip_label(repo):
    passed, _ = rc.check("Small cleanup", [rc.SKIP_LABEL], repo)
    assert passed


def test_main_reads_event_file(repo, tmp_path):
    add_report(repo, "5-config.md")
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"body": "Closes #5", "labels": []}}))
    assert rc.main(["--event", str(event), "--repo-root", str(repo)]) == 0
    event.write_text(json.dumps({"pull_request": {"body": "Closes #6", "labels": []}}))
    assert rc.main(["--event", str(event), "--repo-root", str(repo)]) == 1


@pytest.mark.parametrize("body", ["Part of #21", "part of #21\n\nInterim lab report", "Refs #21", "Ref: #21"])
def test_interim_reference_passes_with_report(repo, body):
    add_report(repo, "21-arm.md")
    passed, msgs = rc.check(body, [], repo)
    assert passed
    assert "interim report found" in msgs[0] and "stays open" in msgs[0]


def test_interim_reference_fails_without_report(repo):
    passed, msgs = rc.check("Part of #21", [], repo)
    assert not passed
    assert "Issue #21 has no report" in msgs[0]


def test_interim_reference_to_two_issues_fails(repo):
    add_report(repo, "21-a.md")
    add_report(repo, "22-b.md")
    passed, msgs = rc.check("Part of #21, part of #22", [], repo)
    assert not passed
    assert "One PR solves exactly one issue" in msgs[0]


def test_closing_keyword_wins_over_interim_reference(repo):
    add_report(repo, "5-done.md")
    passed, msgs = rc.check("Closes #5\n\nPart of #21", [], repo)
    assert passed
    assert msgs == ["Issue #5: report found (reports/5-done.md)."]


def test_interim_inside_html_comment_ignored(repo):
    add_report(repo, "21-a.md")
    passed, _ = rc.check("<!-- Part of #21 -->", [], repo)
    assert not passed
