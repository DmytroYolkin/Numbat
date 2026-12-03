# #1 — [infra] Bootstrap repo layout, templates and report check

| Field | Value |
|---|---|
| Issue | #1 |
| PR | #88 |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | final |

## Report

**Goal / acceptance:** DEL-10, DEC-006, DEC-007 — fixed layout and templates on `main`; branch protection requires a PR and 1 review; a PR without `reports/<N>-*.md` fails `report-check`, with it passes; new-issue form offers task, experiment and bug.
**Result:** pass — all three criteria met. The new-issue chooser only reads templates from `main`, so the reviewer confirms that one after the merge.

### What we did
- Initial commit on `main` (README stub, `.gitignore`, `.gitattributes` with `eol=lf` — robot, CI and container are Linux, devs partly on Windows).
- Layout: `context/`, `reports/` (+ `TEMPLATE.md`, `assets/`), `config/`, `ros2_ws/src/`, `vla/`, `laptop/`, `perception/`, `bench/`, `tools/`, `docs/`. Each non-ROS folder has `COLCON_IGNORE` and a one-paragraph `README.md`.
- `reports/TEMPLATE.md` = context/04 §1.2 template plus a header table (issue, PR, author, date, final/interim) and the §1.1 rules as a comment.
- `.github/ISSUE_TEMPLATE/` task, experiment, bug with Goal · Context · Scope · Acceptance · Verification · Dependencies · Report; `config.yml` disables blank issues.
- `.github/pull_request_template.md`: `Closes #N`, report path, "bugs found → new issue", "config/spec + DEC updated".
- `report-check`: workflow `.github/workflows/report-check.yml` runs `tools/report_check.py` on the PR event. Fails when (a) the body closes no issue, (b) it closes more than one issue (one issue per PR), (c) `reports/<N>-*.md` is missing or empty. Closing keywords inside HTML comments are ignored, so an unfilled template fails. Label `skip-report-check` lets chore PRs pass.
- `README.md` (layout table, colcon note) and `CONTRIBUTING.md` (branch `<N>-<slug>`, ≥ 1 review by another teammate, squash merge, design-change rule, lab rules).
- GitHub settings on `main`: PR with 1 approval required, required status check `report-check`, linear history, no force-push/deletion. Repo: squash merge only, branches deleted after merge.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `pytest tools/tests` (laptop, Windows 11, Python 3.12.3, pytest 7.4.4) | 19/19 passed, 0.18 s | Covers keywords, HTML comments, other-issue reports (`11-*` ≠ `1-*`), empty report, template, 0 and 2 closed issues, skip label, event-file input |
| 2 | PR #88 pushed **without** report | `report-check` **fail** in 5 s — "Issue #1 has no report. Add reports/1-&lt;slug&gt;.md" | [run 47127537629](https://github.com/DmytroYolkin/Numbat/actions/runs/47127537629) |
| 3 | PR #88 **with** this report | `report-check` **pass** in 5 s — "Issue #1: report found" | [run 47127741611](https://github.com/DmytroYolkin/Numbat/actions/runs/47127741611) |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| PRs could not be opened at the start | `main` had no commit | Pushed a minimal initial commit directly to `main` before protection was enabled |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Report check parses the PR body with a script, not GitHub's `closingIssuesReferences` | GraphQL query of linked issues | No token scope or API call needed; testable offline; same keywords as GitHub | — |
| report-check also fails on 0 or ≥ 2 closed issues | Only check issues that are named | Enforces "one PR solves only this issue"; `skip-report-check` label for chores | — |
| `enforce_admins` off | On | Owner can repair `main` in an emergency; normal flow still needs a review | — |
| Markdown issue templates | YAML issue forms | Same sections as the existing issues; easier to edit | — |
| Linear history required | Allow merge commits | Matches squash-only merging | — |

### Adjustments
- None to the design.

### Evidence
- PR #88; failing run [47127537629](https://github.com/DmytroYolkin/Numbat/actions/runs/47127537629); passing run [47127741611](https://github.com/DmytroYolkin/Numbat/actions/runs/47127741611).
- Branch protection: `gh api repos/DmytroYolkin/Numbat/branches/main/protection` → 1 review, `report-check`, linear history.
- Measurement setup: GitHub Actions `ubuntu-latest`, Python 3.12.

### Report-ready summary
The repository was given a fixed layout in which every non-ROS folder carries `COLCON_IGNORE`, so the repo can be cloned straight into the robot's colcon workspace. Issue and PR templates, a report template and a CI `report-check` enforce the rule "no report = not done": a PR fails unless the single issue it closes has a `reports/<N>-*.md`. Branch protection on `main` requires one teammate review and a passing report check before a squash merge.

### Follow-ups
- After merge: reviewer opens "New issue" and confirms the task / experiment / bug chooser.
- #3 adds the build/test CI jobs; add them as required checks on `main` then.
