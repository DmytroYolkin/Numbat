# Report — #145 Rewrite demonstration protocol for the scripted method

**Status:** Done (documentation + checklist)
**PR / Issue:** Closes #145
**Date:** 2026-12-07

---

## Summary

Created the printable operator protocol and pre/post-session checklist in `docs/demonstration-protocol.md` (and linked it in `docs/README.md`) to replace the closed gamepad protocol (`#58` / PR `#129`) under `DEC-018` (`docs/vla-scripted-collection.md`).

---

## Result vs acceptance

| Criterion | Target | Status | Location |
|---|---|---|---|
| Protocol + session checklist in `docs/` | Printable, covers `DEC-018` §4, §6, §7, §11 | Created & linked | `docs/demonstration-protocol.md`, `docs/README.md` |
| Preserved rules from `#58` | No operator/tools in view; split `1-3 / 4 / 5-6`; `165 + 165` (+ `20` pilot, `110` opt.); `25-30 %` distractors; `10-15 %` recoveries | Included | `docs/demonstration-protocol.md` §1–§2 |
| Replaced gamepad/template workflow | Session runner, operator prompts, focus-mark & view-video check, light per session, failure handling | Included | `docs/demonstration-protocol.md` §3–§4 |
| Session schedule with pace | `~70 min` robot time for 165 picks, `~80 min` for 165 places | Included | `docs/demonstration-protocol.md` §5 |

---

## Trials and measurements

- Documentation-only PR (`area/docs`, `no-robot`). Verified markdown links and alignment with `docs/vla-scripted-collection.md` and `config/objects.yaml`.

---

## Errors and fixes

None.

---

## Decisions and alternatives

- Placed the protocol at `docs/demonstration-protocol.md` (matching the `#58` target filename) so references to the demonstration protocol resolve cleanly under `docs/`.

---

## Measurement setup

- Local repository inspection against `docs/vla-scripted-collection.md` and `config/objects.yaml`.

---

## Follow-ups

- Team review on PR and first live walkthrough during pilot Gate G2 (`10 + 10` episodes).
