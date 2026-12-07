# #165 — [infra] Let report-check accept interim report PRs (Part of #N)

| Field | Value |
|---|---|
| Issue | #165 |
| PR | see the PR that closes #165 |
| Author(s) | Claude Code (for Dmytro) |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** DEC-006/007, `context/04` §1.1 rule 8. Interim PR with a report passes; without a report fails; `Closes` unchanged; unit tests.
**Result:** pass — 27/27 `test_report_check.py` tests (9 new cases).

### What we did
- `tools/report_check.py`: if no closing keyword is present, `Part of #N` / `Refs #N` is accepted when `reports/<N>-*.md` exists; message says the issue stays open. One issue per PR still enforced; closing keyword wins.
- Tests, `CONTRIBUTING.md` step 5/6, PR template hint.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `pytest tools/tests/test_report_check.py` | 27 passed | New: 4 interim bodies, missing report, two issues, closing wins, HTML comment |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| PRs #160–#163 failed `report-check` | Interim PRs cannot use `Closes` (they must not close the issue) | This change |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Accept `Part of #N` with an existing report | Label interim PRs `skip-report-check` | The label is for chores without an issue and would skip the report check entirely | — |

### Adjustments
- None to config or context.

### Evidence
- This PR; unblocks #160–#163.
- Measurement setup: laptop, Python 3.12.

### Report-ready summary
The CI report check now accepts interim report pull requests that reference their issue with "Part of #N", provided the issue already has a report file; such issues stay open. This matches the rule that long issues publish an interim report after each trial batch, while one-issue-per-PR and the report requirement stay enforced.

### Follow-ups
- None.
