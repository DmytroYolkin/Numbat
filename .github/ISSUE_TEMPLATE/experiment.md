---
name: Experiment
about: Trial, benchmark or comparison that produces numbers and a decision
title: "[area] "
labels: ["type/experiment"]
---

## Goal
<!-- One or two sentences: what changes for the project when this is done. -->

## Context
<!-- Requirement / decision IDs and context sections, e.g. NAV-03, DEC-004 · context/01 §7 -->

## Scope / constraints
- <candidates compared, protocol (trials, pass mark), measurement setup: hardware, power mode, precision, versions>
- Robot-free unless labelled `needs-robot`: where testing applies, use mocks, replays or public data.

## Acceptance criteria
- [ ] <pass mark with units, e.g. p95 ≤ 200 ms over 100 runs; ≥ 16/20 successes>

## Verification
<!-- How a reviewer checks the acceptance criteria: CI job, trial protocol, numbers with units. -->

## Dependencies
**Blocked by:** <!-- #N or "none — can start now" -->

**Unblocks:** <!-- #N, #M -->

## Report (required)
- Write `reports/<N>-<slug>.md` from `reports/TEMPLATE.md`; images in `reports/assets/<N>/`.
- Report failed and abandoned attempts too. **No report in `/reports` = not done.**
- One PR solves only this issue (`Closes #N`). Bugs found on the way → new `type/bug` issue.
- Approved parameter/model/threshold/architecture change → update `config/` or `context/` + a `DEC-xxx` line in `context/04`.
