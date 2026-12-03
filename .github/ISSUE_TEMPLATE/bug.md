---
name: Bug
about: Something that worked, or should work, does not
title: "[area] "
labels: ["type/bug"]
---

## Goal
<!-- The correct behaviour, in one sentence. -->

## Context
<!-- Found while working on #N. Affected IDs and context sections. -->
- **Observed:** <!-- what happens; logs, screenshots, bag -->
- **Expected:** <!-- what should happen -->
- **Steps to reproduce:** <!-- commands, launch files, config, robot or mock -->
- **Environment:** <!-- laptop / dev container / robot; commit; JetPack; power mode -->

## Scope / constraints
- Fix only this bug; other problems found → new `type/bug` issue.

## Acceptance criteria
- [ ] Reproduction steps no longer show the bug.
- [ ] A test (unit, launch or replay) covers the case, where feasible.

## Verification
<!-- How a reviewer confirms the fix. -->

## Dependencies
**Found in:** #
**Blocked by:** <!-- #N or none -->

## Report (required)
- Write `reports/<N>-<slug>.md` from `reports/TEMPLATE.md`: cause (found or suspected), fix, evidence.
- **No report in `/reports` = not done.** One PR solves only this issue (`Closes #N`).
