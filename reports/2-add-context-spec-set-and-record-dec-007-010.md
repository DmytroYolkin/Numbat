# #2 — [docs] Add context spec set and record DEC-007–010

| Field | Value |
|---|---|
| Issue | #2 |
| PR | #110 |
| Author(s) | Maksym |
| Date | 2026-12-04 |
| Status | final |

## Report

**Goal / acceptance:** DEC-007…DEC-010; G-04, G-05, G-07, G-09…G-15 — Put the project specs in `context/` as the single reference for every ID used in issues (`REQ`, `EC`, `R`, `G`, `DEC`, `DEL`), record `DEC-007`–`DEC-010` with status and affected IDs, and ensure every context doc carries a version and a changelog.
**Result:** pass — Added `context/01-numbat-context.md` (`v1.3`), `context/02-service-specs.md` (`v1.0`), `context/03-methods.md` (`v1.0`), and `context/04-decisions-and-reporting.md` (`v1.1`). Automated verification confirms **90/90 unique IDs** cited across all 89 GitHub issues (and 101 total IDs in `context/`) resolve cleanly, and **210/210** repo Python tests pass in `numbat-dev:jazzy`.

### What we did
- Added [`context/01-numbat-context.md`](../context/01-numbat-context.md) (`v1.3`): system overview (`§1`), objects (`§2`), control page & commands (`§3`), scope & arena (`§4`), hardware (`§5`), 7-phase operational flow (`§6`), navigation algorithms (`§7`), learned models (`§8`), datasets & trials (`§9`), ROS 2 integration (`§10`), dashboard & safety (`§11`), `EC-01`–`EC-10` & `R-01`–`R-11` (`§12`), and master requirements register (`§13`: `NAV-01`–`12`, `PER-01`–`08`, `SPE-01`–`03`, `CTL-01`–`06`, `VLA-01`–`07`, `SYS-01`–`03`, `SAF-01`–`04`, `TSK-01`–`02`).
- Added [`context/02-service-specs.md`](../context/02-service-specs.md) (`v1.0`): service boundaries (`§1`), deliverables `DEL-01`–`DEL-10` (`§2`), adopted specs `G-01`–`G-15` (`§3`), and lab safety layer `G-10` (`§5`).
- Added [`context/03-methods.md`](../context/03-methods.md) (`v1.0`): roofline/memory (`§1`), nav/perception/speech/VLA evaluation (`§2`–`§5`), benchmarking protocol (`§6`), ROS 2 methods (`§7`), VLA optimization (`§8`), and formula sheet (`§9`).
- Added [`context/04-decisions-and-reporting.md`](../context/04-decisions-and-reporting.md) (`v1.1`): reporting rules (`§1.1`), template reference (`§1.2`), and decision log `DEC-001`–`DEC-010` (`§2`).
- Updated [`context/README.md`](../context/README.md) and added [`tools/tests/test_context_specs.py`](../tools/tests/test_context_specs.py).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Automated scan of all 89 GitHub issues (`#1`–`#107`) vs `context/0*.md` | **90/90 unique cited IDs** resolved (`101` total IDs defined, `0` missing) | Every `NAV`, `PER`, `SPE`, `CTL`, `VLA`, `SYS`, `SAF`, `TSK`, `EC`, `R`, `G`, `DEC`, `DEL` ID resolves to a Markdown table row |
| 2 | `docker compose run --rm pytest` in `numbat-dev:jazzy` | `config` 42/42, `bench` 28/28, `laptop` 95/95, `tools` 45/45 (**210/210 passed**, exit 0) | Includes `test_context_specs.py` (versions, changelogs, 101 IDs, `DEC-007`–`010`) |
| 3 | `tools/ci/check_colcon_layout.sh src/numbat` | Exit 0 (3 ROS packages under `ros2_ws/src`) | `context/COLCON_IGNORE` intact |
| 4 | `tools/report_check.py --body "Closes #2" --repo-root .` | Exit 0 | Report found and valid |

**Spot-check across 5 issues:**
- `#18` (`EC-10`, `SPE-02`, `CTL-05`, `R-08`, `R-11`) → all resolve in `01` (`§12.1`, `§12.2`, `§13`).
- `#25` (`NAV-03`, `NAV-07`–`NAV-10`, `SAF-01`, `G-09`, `G-10`, `01 §7`) → all resolve in `01` (`§7`, `§13`) and `02` (`§3`, `§5`).
- `#48` (`CTL-02`, `CTL-03`, `01 §3`) → all resolve in `01` (`§3.2`, `§13`).
- `#69` (`DEL-03`, `G-04`, `G-11`) → all resolve in `02` (`§2`, `§3`).
- `#76` (`VLA-07`, `G-05`, `G-07`) → all resolve in `01` (`§13`) and `02` (`§3`).

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None | — | — |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Align section numbers (`§1`–`§13`, `02 §5 G-10`, `03 §1/§6/§8/§9`, `04 §1.1/§1.2/§2`) to existing repo citations | Re-number sections freely | Preserves every existing link in `config/*.yaml`, `docs/topics.md`, `bench/`, `numbat_interfaces`, and `reports/TEMPLATE.md` | — |

### Adjustments
- None to the design; synthesized `context/01`–`04` to match the proposal, existing repo citations, and all 89 GitHub issues.

### Evidence
- Files: `context/01-numbat-context.md`, `context/02-service-specs.md`, `context/03-methods.md`, `context/04-decisions-and-reporting.md`, `context/README.md`, `tools/tests/test_context_specs.py`.
- Measurement setup: `numbat-dev:jazzy` container (Ubuntu 24.04.5 LTS `aarch64`, Python 3.12.3).

### Report-ready summary
Added the four-document `context/` specification set (`01-numbat-context.md` v1.3, `02-service-specs.md` v1.0, `03-methods.md` v1.0, `04-decisions-and-reporting.md` v1.1) with version headers, changelogs, `DEC-001`–`DEC-010`, `DEL-01`–`DEL-10`, `G-01`–`G-15`, `EC-01`–`EC-10`, `R-01`–`R-11`, and all requirement IDs. Automated verification against all 89 GitHub issues confirms 90/90 cited IDs resolve cleanly, and 210/210 tests pass in `numbat-dev:jazzy`.

### Follow-ups
- Record `DEC-011` in `context/04` once PR `#104` (`#12`) is approved and merged.

## Interim — Sync with `main` (2026-12-06)
- Rebased `2-context-spec-set` onto `main` (`8dcc02a`) and updated `context/01-numbat-context.md` to `v1.4` and `context/04-decisions-and-reporting.md` to `v1.2`.
- Recorded **`DEC-011`–`DEC-017`** from merged PRs `#94`, `#104`, `#106`, `#113`–`#127`, including the **`SAF-03` return-home exception (`DEC-013`)**: contact-loss pause (> 3.0 s without `/control_heartbeat`) triggers only while `running`, not during return home after `Stop` (manual `Pause` still works while stopping).
- Updated [`tools/tests/test_context_specs.py`](../tools/tests/test_context_specs.py) to check `v1.4` / `v1.2`, `DEC-001`–`DEC-017`, and the `SAF-03` refinement.
- Re-verified in `numbat-dev:jazzy`: `docker compose run --rm pytest` passed **340/340** across 7 packages (`config` 45, `bench` 28, `laptop` 121, `perception` 18, `perception/detection_eval` 17, `vla/policy` 8, `tools` 103; exit 0).

## Update 2026-12-07 — decision logs reconciled (Claude Code, for Dmytro)

**Why:** the PR's `context/01` and `context/04` had been rewritten and no longer matched the project docs that issue #2 asks for ("current project versions"). The two decision logs gave DEC-002, 003, 005 and 008 different meanings, and the repo log was missing DEC-018 (#137).

| Change | Detail |
|---|---|
| `context/01` | Replaced with the project doc **v1.7** (identical copy). v1.7 adds DEC-012 (spec v1, §2) and DEC-013 (SAF-03 return-home exception, §11.2 + register) to the project doc |
| `context/04` | Replaced with the project doc **v1.4**: project wording of DEC-001…011 kept, **DEC-012…017 adopted from this PR's log** (same numbers and meaning, so `config/objects.yaml` "DEC-012" stays valid), DEC-018 added |
| `context/02`, `03` → v1.1 | Kept from this PR; references fixed: old `DEC-005` → `DEC-001`/`DEC-014`; `DEC-002` → `SYS-02`/`DEC-008`; G-13 / demos → scripted expert (`DEC-018`) |
| `tools/tests/test_context_specs.py` | Reads each doc's own version header; IDs may be bold or plain in tables; DEC-001…018 listed once, in order, with all 7 cells; SAF-03 and DEC-012 checks kept |
| `context/README.md` | 01 and 04 are mirrors of the project docs: change both sides in the same PR |

**Check:** `pytest tools/tests/test_context_specs.py`: 5 passed. Code references (DEC-001, 004, 006, 007, 009, 010, 012, 018) all keep their meaning.
