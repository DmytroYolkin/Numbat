# #12 — [data] Freeze object and box spec v1

| Field | Value |
|---|---|
| Issue | #12 |
| PR | #104 |
| Author(s) | Maksym |
| Date | 2026-12-04 |
| Status | interim — awaiting all-3 teammate approvals in PR and `DEC-012` in `context/04` after #2 merges |

## Report

**Goal / acceptance:** §2, §5.2, EC-01, EC-02, EC-05, DEC-010 — Freeze `config/objects.yaml` as `spec_version: 1` (approved by all three members in the PR and recorded as a DEC line), verify every class fits the estimated gripper opening with margin and weighs ≤ 70 g, and provide a local shopping list.
**Result:** partial (code & datasheet analysis complete; awaiting teammate PR approvals) — `config/objects.yaml` is frozen at `spec_version: 1` with zero `TBD` fields, datasheet calculations confirm gripper clamping (20–45 mm) and payload margin (≥ 35 g on arm, 80 g on gripper) while flagging floor reach (EC-01) as tight/borderline for #21, and all repo tests pass in `numbat-dev:jazzy`.

### What we did
- Updated `config/objects.yaml`: bumped `spec_version` from `draft` to `1` and set `small_block.grasp_part` to `any parallel opposite faces (width 22–38 mm)` (2 mm margin above the 20 mm gripper minimum) so `objects.yaml` has zero `TBD` fields.
- Added `test_objects_spec_v1_frozen` in `config/tests/test_config.py` verifying `spec_version == 1` and zero `TBD` paths under `objects.yaml`.
- Computed datasheet and kinematic estimates for gripper clamping (EC-02), payload margin, floor reach (EC-01), and box drop height (EC-05).
- Compiled a Belgian local shopping list (Howest Kortrijk/Bruges & online BE) for ≥ 6 specimens per core class + optional small blocks + 4 sorting boxes.

### Datasheet & Kinematics Estimates

#### 1. Gripper clamping fit (EC-02)
- **Gripper:** Elephant Robotics Adaptive Gripper (for myCobot 280 M5): electric gear + connecting rod, clamping width **20–45 mm**, mass **~110 g** (100–110 g range), max gripping payload **150 g**.
- **Fit check against `config/objects.yaml`:**

| Class | Box | Grasp dimension (mm) | Gripper range (mm) | Margin (lower / upper) | Notes |
|---|---|---|---|---|---|
| `screwdriver` | 1 | Handle width **25–35** | 20–45 | +5 mm / +10 mm | Matte handle ≥ 30 mm long; avoid slim <25 mm handles and heavy ratcheting stubbies >70 g |
| `eraser` | 2 | Width **25–35** (height **18–25**) | 20–45 | +5 mm / +10 mm | ≥ 18 mm height lets fingers clear the floor |
| `glue_stick` | 3 | Barrel Ø **25–35** | 20–45 | +5 mm / +10 mm | Target **20–22 g** sticks (≈ 25–27 mm Ø, ~42–48 g gross); reject 11 g sticks (<25 mm Ø) and 40–43 g jumbo sticks (risk >70 g gross) |
| `small_block` (optional) | 4 | Faces **22–38** (<40 max) | 20–45 | +2 mm / +7 mm | Wooden 25–35 mm cubes or LEGO Duplo 2×2 (32×32×20 mm) |

#### 2. Payload margin
- **myCobot 280 M5 rated payload:** **250 g** (includes gripper).
- **Attached end-effector mass:** Adaptive Gripper **~110 g** + ET-S231 wrist camera & mount **~30–35 g** (estimated, #14) = **~140–145 g**.
- **Remaining arm payload capacity:** **~105–110 g**.
- **At `max_weight_g = 70 g`:** arm margin = **35–40 g (~33%)**; gripper gripping-force margin (150 g − 70 g) = **80 g (~53%)**. All specimens in #13 must be weighed and rejected if > 70 g.

#### 3. Floor reach estimate (EC-01 risk flag)
- **LIMO Pro base:** 322 × 220 × 251 mm (ground clearance 24 mm; top deck ~210–250 mm above floor; front bumper ~130–180 mm ahead of arm base center).
- **myCobot 280 M5 Modified DH parameters:** $d_1 = 131.22\text{ mm}$, $|a_2| = 110.4\text{ mm}$, $|a_3| = 96.0\text{ mm}$, $d_4 = 63.4\text{ mm}$, $d_5 = 75.05\text{ mm}$, $d_6 = 45.6\text{ mm}$; Adaptive Gripper length **~110 mm**.
- **Estimate:** J2 shoulder sits ~340–380 mm above the floor. With J2/J3/J4 angled forward and downward so the gripper points vertically down (wrist + gripper drop ≈ 155–230 mm), the reachable horizontal radius in front of the bumper is **~150–230 mm** — **borderline/tight**. **EC-01 in #21 must measure exact floor reach** on the physical robot before recording demonstrations, keeping the 5–10 cm platform fallback ready.

#### 4. Box mapping & drop height (EC-05)
- **Mapping:** `screwdriver` → Box 1, `eraser` → Box 2, `glue_stick` → Box 3, `small_block` (optional) → Box 4.
- **Planned box height:** **≈ 10 cm (100 mm)** open trays/boxes along one arena wall. Dropping from ~150–200 mm above the floor keeps J2–J4 comfortably mid-workspace (far easier than floor reach); exact `arena.yaml: box_height_m` remains `TBD` until confirmed in #21.

### Belgian Shopping List (≥ 6 distinct brands/colours per core class)

| Category | Store (BE) | Candidate items (distinct brands/colours) | Est. dims / gross weight | Qty | Est. price (EUR) |
|---|---|---|---|---:|---:|
| `screwdriver` (Box 1) | Hubo, Gamma, Action, Bol.com | Kreator stubby SL/PH (Hubo), GAMMA short PH1/SL (Gamma), Werckmann compact stubby (Action), Stanley multibit stubby (check ≤70 g!), 2× coloured stubby SL/PH (Bol.com) | 75–115 mm long, 25–34 mm handle, ~40–65 g | 6 | €25–€45 |
| `eraser` (Box 2) | AVA, HEMA, Action, Bol.com | Staedtler Mars Plastic, Faber-Castell Dust-Free, Milan 430/4024, Maped Technic, HEMA large block, Action multi-pack block | 45–65 × 25–35 × 18–25 mm, ~18–35 g | 6 | €8–€15 |
| `glue_stick` (Box 3) | AVA, Action, Bol.com | Pritt Original 22 g (AVA ~€3.61), Action house-brand 20–21 g (3-pack €0.99), UHU stic 21 g, Bic 21 g, Scotch 21 g, Tesa 20 g (all distinct cap/barrel colours) | 95–110 mm long, 25–28 mm Ø, ~42–48 g | 6 | €12–€20 |
| `small_block` (Box 4, opt.) | Action, AVA, HEMA | 25–35 mm wooden cubes + LEGO Duplo 2×2 bricks (32×32×20 mm) | < 40 mm, ~10–25 g | 6 | €5–€10 |
| Sorting boxes (1–4) | Action, HEMA, IKEA | 4 open matte cardboard/plastic trays (~10 cm wall height, ≥ 15×15 cm opening) | ~100 mm high | 4 | €5–€12 |
| **Total estimate** | | | | **28** | **€55–€102** |

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `python3 -m numbat_config --tbd` in `numbat-dev:jazzy` | Exit 0; 4 files, 4 classes, 5 stations, 87 `TBD` values | Zero `TBD` values in `objects.yaml`; remaining 87 are in `arena.yaml`, `robot.yaml`, `models.yaml` |
| 2 | `docker compose run --rm pytest` in `numbat-dev:jazzy` | `config` 43/43, `bench` 28/28, `laptop` 95/95, `tools` 33/33 (199/199 total) | All existing and new `test_objects_spec_v1_frozen` tests pass |
| 3 | `tools/report_check.py --body "Closes #12" --repo-root .` | Exit 0 | Report found and valid |
| 4 | Lab check 2026-12-04 (team, qualitative) | The objects at hand were grasped across width and thickness; some could not be grasped along their length | Consistent with the 20–45 mm clamping range |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| None | — | — |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Freeze `config/objects.yaml` at `spec_version: 1` with `small_block.grasp_part` filled | Keep `small_block.grasp_part` as `TBD` | Removing `TBD` from `objects.yaml` ensures #13 and #39 have a complete frozen object spec; faces 22–38 mm fit the 20–45 mm gripper with ≥ 2 mm margin | `DEC-012` (proposed; record in `context/04` once #2 merges) |
| Target 20–22 g glue sticks (≈ 25–27 mm Ø, ~42–48 g gross) | 11 g (~18 mm Ø) or 40–43 g (~31 mm Ø, ~75 g gross) | 11 g falls below the 20 mm gripper minimum; 40–43 g risks exceeding the 70 g limit | — |

### Adjustments
- Review fixes (PR #104):
  - DEC number changed from `DEC-012` to `DEC-012`, because `DEC-012` is already used in the decision log ("PR review optional", `context/04` v1.2, PR #94).
  - `config/objects.yaml` header comment made final: `# Status: spec v1, frozen by #12 (DEC-012).`
  - Report header `PR` field set to #104.
  - `small_block.grasp_part` narrowed from width 20–38 mm to 22–38 mm, keeping a 2 mm margin above the 20 mm gripper minimum; fit table updated.
  - Lab check of 2026-12-04 added to Trials.
- Proposed `DEC-012` line to add to `context/04-decisions-and-reporting.md` once #2 merges:
  `DEC-012 | Freeze object and box spec v1 (config/objects.yaml spec_version: 1; 3 core classes + optional small_block; max 70 g; boxes 1–4 @ ~10 cm planned height) | proposed | §2, §5.2, EC-01, EC-02, EC-05, DEC-010`

### Evidence
- Modified: `config/objects.yaml`, `config/tests/test_config.py`.
- Datasheet sources: Elephant Robotics myCobot 280 M5 specs & Modified DH table, Elephant Robotics Adaptive Gripper (20–45 mm, 110 g, 150 g payload), AgileX LIMO Pro specs (322 × 220 × 251 mm).
- Measurement setup: `numbat-dev:jazzy` container (Ubuntu 24.04.5 LTS `aarch64`, Python 3.12.3).

### Report-ready summary
Object and box specification v1 (`config/objects.yaml`, `spec_version: 1`) has been frozen with zero remaining `TBD` entries, defining three core classes (`screwdriver` → box 1, `eraser` → box 2, `glue_stick` → box 3) and optional `small_block` (→ box 4), all capped at 70 g. Datasheet estimates confirm every class fits the myCobot 280 M5 Adaptive Gripper (20–45 mm clamping width) with ≥ 5 mm lower margin for the core classes (≥ 2 mm for the optional `small_block`) and ≥ 7–10 mm upper margin, and leaves ≥ 35 g arm payload margin, while flagging floor reach (EC-01) as borderline for physical verification in #21. A local Belgian shopping list (€55–€102 total) is ready for #13 once all three teammates approve the PR.

### Follow-ups
- All three teammates approve PR for #12; record `DEC-012` in `context/04` once #2 merges.
- #13 — [data] Buy, weigh and split specimens.
- #21 — [vla] EC-01/02/03/05 Measure reach, gripper, view, drop height.
