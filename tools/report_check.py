#!/usr/bin/env python3
"""CI report-check: a PR may only close an issue that has a report in reports/.

Rules (DEC-006, DEC-007, CONTRIBUTING.md):
  * The PR body names exactly one issue with a closing keyword (``Closes #N``).
  * ``reports/<N>-*.md`` exists in the PR head for that issue.
  * Interim report PRs (context/04 §1.1 rule 8) may instead say ``Part of #N`` (or ``Refs #N``):
    they pass when the report exists, and the issue stays open. A closing keyword wins.
A PR labelled ``skip-report-check`` passes (for repo chores without an issue).

Usage:
  python tools/report_check.py --event "$GITHUB_EVENT_PATH" --repo-root .
  python tools/report_check.py --body "Closes #12" --repo-root .
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SKIP_LABEL = "skip-report-check"

# GitHub closing keywords: close/closes/closed, fix/fixes/fixed, resolve/resolves/resolved.
CLOSING_RE = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\b\s*:?\s+#(\d+)\b",
    re.IGNORECASE,
)
INTERIM_RE = re.compile(r"\b(?:part\s+of|refs?)\b\s*:?\s+#(\d+)\b", re.IGNORECASE)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _issues(body: str | None, pattern: re.Pattern) -> list[int]:
    if not body:
        return []
    text = HTML_COMMENT_RE.sub("", body)
    seen: list[int] = []
    for match in pattern.finditer(text):
        number = int(match.group(1))
        if number not in seen:
            seen.append(number)
    return seen


def closed_issues(body: str | None) -> list[int]:
    """Issue numbers the PR body closes, in order of appearance, without duplicates."""
    return _issues(body, CLOSING_RE)


def interim_issues(body: str | None) -> list[int]:
    """Issue numbers referenced with ``Part of #N`` / ``Refs #N`` (interim report PRs)."""
    return _issues(body, INTERIM_RE)


def find_reports(repo_root: Path, issue: int) -> list[Path]:
    """Report files for one issue: reports/<N>-*.md (the template never counts)."""
    reports_dir = repo_root / "reports"
    if not reports_dir.is_dir():
        return []
    return sorted(
        p for p in reports_dir.glob(f"{issue}-*.md") if p.is_file() and p.stat().st_size > 0
    )


def check(body: str | None, labels: list[str], repo_root: Path) -> tuple[bool, list[str]]:
    """Return (passed, messages)."""
    if SKIP_LABEL in labels:
        return True, [f"Label '{SKIP_LABEL}' set: report check skipped."]

    issues = closed_issues(body)
    interim = False
    if not issues:
        issues = interim_issues(body)
        interim = True
    if not issues:
        return False, [
            "The PR body closes no issue. Add 'Closes #N' (one issue per PR), 'Part of #N' for an "
            f"interim report, or label the PR '{SKIP_LABEL}' for a chore without an issue."
        ]
    if len(issues) > 1:
        listed = ", ".join(f"#{n}" for n in issues)
        return False, [f"The PR closes several issues ({listed}). One PR solves exactly one issue."]

    issue = issues[0]
    found = find_reports(repo_root, issue)
    if not found:
        return False, [
            f"Issue #{issue} has no report. Add reports/{issue}-<slug>.md "
            "(copy reports/TEMPLATE.md). No report = not done."
        ]
    rel = ", ".join(p.relative_to(repo_root).as_posix() for p in found)
    if interim:
        return True, [f"Issue #{issue}: interim report found ({rel}); the issue stays open."]
    return True, [f"Issue #{issue}: report found ({rel})."]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--event", type=Path, help="GitHub event JSON (pull_request event)")
    src.add_argument("--body", help="PR body text (local use)")
    parser.add_argument("--label", action="append", default=[], help="PR label (repeatable, local use)")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args(argv)

    if args.event:
        event = json.loads(args.event.read_text(encoding="utf-8"))
        pr = event.get("pull_request") or {}
        body = pr.get("body")
        labels = [lbl.get("name", "") for lbl in pr.get("labels", [])]
    else:
        body, labels = args.body, args.label

    passed, messages = check(body, labels, args.repo_root.resolve())
    for msg in messages:
        # ::error / ::notice annotate the PR checks page on GitHub Actions.
        print(f"::{'notice' if passed else 'error'}::{msg}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
