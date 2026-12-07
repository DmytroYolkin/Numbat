# #137 — [vla] Decide scripted-expert VLA data collection (DEC-018)

| Field | Value |
|---|---|
| Issue | #137 |
| PR | see the PR that closes #137 |
| Author(s) | Dmytro (proposal), Claude Code (repo write-up) |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** §9.1, DEC-009, G-13, R-02, EC-09, VLA-01, VLA-02. (1) All three members agree. (2) DEC-018 in `context/04`, context 01 → v1.6. (3) `docs/vla-scripted-collection.md` merged.
**Result:** pass: (1) agreed by the team (confirmed by Dmytro, 2026-12-07); (2) DEC-018 recorded in project doc `context/04` v1.3 and `context/01` v1.6; (3) this PR.

### What we did
- Wrote the proposal of 7 Dec 2026 into [`docs/vla-scripted-collection.md`](../docs/vla-scripted-collection.md) and linked it from `docs/README.md`.
- Numbered DEC-018, not DEC-013: the repo decision log in PR #110 already uses DEC-012…017.
- No gamepad is available → gamepad teleop dropped; #58 and PR #129 closed as not planned; reusable rules moved to #145.
- Split the missing software (§10 of the doc) into issues #138–#145; #134 extended with the arm frame; #60/#61/#62 updated to the scripted method; #58 closed.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| — | No robot or GPU trial | — | Documentation and planning only |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None | — | — |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Scripted expert with self-reset as the main collection method (proposed) | Gamepad teleop (#57/#58), rejected: no gamepad; drag-and-teach; scripted expert without noise / look-pose error | Known object pose per episode, even coverage of zone and yaws, ≈ 25 s per episode, same loop gives automatic evaluation and DAgger (R-02); noise + look-pose error against compounding error | DEC-018 |

### Adjustments
- context 01 v1.6: §9.1 collection method, §6 phase 4 + §10.2 (look-pose step, #144), R-02 mitigation; DEC-009 amended (pick template no longer needed). No `config/` change yet.
- Repo decision log (PR #110) still needs the DEC-018 row; its DEC-001…010 wording differs from the project doc 04 → reconcile.

### Evidence
- [`docs/vla-scripted-collection.md`](../docs/vla-scripted-collection.md); issues #134, #138–#145, #60–#62.
- Measurement setup: none (no measurements).

### Report-ready summary
VLA demonstrations will be produced by a scripted expert with self-reset: the arm puts each object down at a sampled pose inside the measured grasp-feasibility zone and picks it up again from a look pose with injected aiming error, while the recorder stores the expert's clean joint targets as labels. Noise injection (DART) and recovery starts add correction behaviour; continuous stratified sampling covers the whole zone and all yaws. Gates G0–G4 (hardware, calibration, expert reliability, recording, pilot) must pass before the 330 bulk episodes. The same loop gives automatic per-region evaluation and DAgger rounds.

### Follow-ups
- #134 FK · #138 IK · #139 feasibility map · #140 pick expert · #141 place expert · #142 session runner · #143 recorder · #144 coordinator look pose · #145 protocol.
