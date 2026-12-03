---
name: Task
about: Feature, setup or documentation work with a clear deliverable
title: "[area] "
labels: ["type/feature"]
---

## Goal
<!-- One or two sentences: what changes for the project when this is done. -->

## Context
<!-- Requirement / decision IDs and context sections, e.g. NAV-03, DEC-004 · context/01 §7 -->

## Scope / constraints
- <what to build, files/packages touched, interfaces used>
- Robot-free unless labelled `needs-robot`: where testing applies, use mocks, replays or public data.

## Acceptance criteria
- [ ] <observable result, e.g. CI job passes, node publishes X at Y Hz>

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
