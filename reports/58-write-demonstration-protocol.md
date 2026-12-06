# #58 — [vla] Write demonstration protocol

| Field | Value |
|---|---|
| Issue | #58 |
| PR | Linked from issue #58 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-06 |
| Status | final — ready for team review in PR |

## Report

**Goal / acceptance:** G-13, DEC-009, §9.1, R-02.
1. Printable protocol + position grid, reviewed by the team: **pass** (`docs/demonstration-protocol.md` includes anti-shortcut rules, printable 3×4 pick-zone grid `A1`–`C4`, and printable session tally sheet; team review happens in the PR).
2. Recording schedule that fits the planned lab sessions: **pass** (5 required sessions for `#60`–`#62` plus 1 optional `#66` session, budgeted with raw PPM storage estimates from `#57`).

**Result:** pass (documentation deliverable). The protocol defines position/orientation coverage, NAV-11/NAV-12 docking jitter (`±0.02 m`, `±3°`), distractor/recovery quotas, strict specimen/session isolation (`#13`), exact `config/objects.yaml` instructions, `numbat_recording` / `vla/recording/export.py` workflow (`#57`), and a 6-session lab schedule.

### What we did
- Created [`docs/demonstration-protocol.md`](../docs/demonstration-protocol.md) with:
  - Anti-shortcut rules (operator/tools out of view, fixed camera mounts, interleaved class/box order, base pose jitter within `±0.02 m` / `±3°`, 25–30 % distractors with overlap `≤ 25 %`, 10–15 % clean recoveries, strict train/val/test specimen isolation).
  - Printable 3×4 pick-zone position grid (`A1`–`C4`) and printable session tally sheet.
  - Episode counts matching `#60` (20 pilot), `#61` (50+5 per required class = 165), `#62` (50+5 per required box = 165), and `#66` (optional `small_block`/`box_4` = 110).
  - Recording checklist and lab session schedule accounting for `~18.4 MB/s` (`~1.1 GB/min`) raw PPM staging at 10 Hz (`#57`).
- Linked `demonstration-protocol.md` from [`docs/README.md`](../docs/README.md).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Cross-checked protocol against `config/objects.yaml`, `config/arena.yaml`, `docs/topics.md`, and `vla/recording/README.md` | All 4 class instructions, 4 box stations, NAV-12 tolerances (`0.02 m`, `3°`), and `18.4 MB/s` staging rate match repo specs | No code or config changes required. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None | — | — |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| 3×4 (`12`-cell) printable pick-zone grid (`A1`–`C4`, 4 episodes/cell per 50-ep block) | Free-form placement without a grid; 2×2 coarse grid | Ensures even spatial coverage across the entire reachable zone without clustering in the center. | No spec change |
| Split bulk collection into 45–90 min blocks with mid-session offload | Single continuous recording session | Raw two-camera 10 Hz PPM staging is ~1.1 GB/min (~22–23 GB per 85-ep session); mid-session offload + `export.py` verification prevents disk exhaustion and catches drops early. | No spec change |

### Adjustments
- No config/spec changes; aligns with frozen `config/objects.yaml` v1 (`#12` / `#104`), `config/arena.yaml`, `docs/topics.md`, and `vla/recording/README.md` (`#57`).

### Evidence
- [`docs/demonstration-protocol.md`](../docs/demonstration-protocol.md), [`docs/README.md`](../docs/README.md).
- Measurement setup: documentation/protocol deliverable; no robot or GPU run performed. Storage estimates (`18.4 MB/s` at 10 Hz, two 640×480 RGB streams) are carried from `#57` (`vla/recording/README.md`).

### Report-ready summary
Added the printable VLA demonstration protocol (`docs/demonstration-protocol.md`) covering anti-shortcut rules, a 3×4 pick-zone position grid (`A1`–`C4`), episode/split targets (300 train + 30 val required across `#61`/`#62`, plus 20 pilot `#60` and 110 optional `#66`), a session tally sheet, and a lab recording schedule. All instructions, tolerances, and storage budgets match the frozen object spec and `#57` recorder. Ready for team review in the PR.

### Follow-ups
- #60: validate the 20-episode pilot and measure exact metric bounds of the 3×4 pick-zone template within the calibrated arm workspace.
- #61 / #62: execute the scheduled pick and place recording sessions using `numbat_recording` and `vla/recording/export.py`.
