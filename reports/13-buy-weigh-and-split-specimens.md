# #13 — [data] Buy, weigh and split specimens

| Field | Value |
|---|---|
| Issue | #13 |
| PR | TBD |
| Author(s) | Maksym |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** `§2`, `§9.1` — Catalogue the purchased physical specimens (`config/specimens.yaml`) with ID, class, brand, colour, measured dimensions (`mm`), weight (`≤ 70 g`), `train`/`val`/`test` split, and photo evidence (`reports/assets/13/`), validated by `numbat_config`.
**Result:** pass (with **proposed `DEC-019` / `spec_version: 2`**) — Created [`config/specimens.yaml`](../config/specimens.yaml), [`config/numbat_config/schemas/specimens.schema.json`](../config/numbat_config/schemas/specimens.schema.json), and cross-file validation in [`config/numbat_config/loader.py`](../config/numbat_config/loader.py) covering all **11 purchased specimens** (`3` erasers, `2` screwdrivers, `2` glue sticks, `4` small blocks) and the **2 collection box types** (`195 × 142 × 80 mm`, white & dark blue). Updated [`config/objects.yaml`](../config/objects.yaml) (`spec_version: 2`), [`config/arena.yaml`](../config/arena.yaml) (`box_height_m: 0.08`), and [`config/robot.yaml`](../config/robot.yaml) (`min_obstacle_height_mm: 15`) to match the actual purchased items.

### What we did
- Catalogued and photographed all purchased items (`57` raw photos captured; `13` canonical photos resized to `≤ 800 px` + [`specimen_sheet.jpg`](assets/13/specimen_sheet.jpg) committed under [`reports/assets/13/`](assets/13/)).
- Added [`config/specimens.yaml`](../config/specimens.yaml) + [`specimens.schema.json`](../config/numbat_config/schemas/specimens.schema.json) and wired `"specimens"` into `numbat_config` (`CONFIG_FILES`, `_check_specimens`, cross-file checks against `objects.yaml` & `robot.yaml`, `cfg.specimen()`, `cfg.specimens_for_class()`).
- Updated [`config/objects.yaml`](../config/objects.yaml) (`spec_version: 2`, `min_specimens_per_class: 2`, measured `size_mm` ranges), [`config/arena.yaml`](../config/arena.yaml) (`box_height_m: 0.08`), and [`config/robot.yaml`](../config/robot.yaml) (`min_obstacle_height_mm: 15`).

### Specimen & Box Table

| ID | Class | Brand / Type | Colour | Measured Size (mm) | Weight | Split | Photo |
|---|---|---|---|---|---|---|---|
| `screwdriver_01` | `screwdriver` | `unbranded_small` | `orange_black_silver` | `152` L (`77` handle + `75` shaft, handle W `13–21`, shaft W `3`) | `< 70 g` (`TBD` exact g) | `train` | [screwdriver_01.jpg](assets/13/screwdriver_01.jpg) |
| `screwdriver_02` | `screwdriver` | `unbranded_big` | `orange_black_silver` | `196` L (`97` handle + `99` shaft, handle W `18–30`, shaft W `4`) | `< 70 g` (`TBD` exact g) | `test` | [screwdriver_02.jpg](assets/13/screwdriver_02.jpg) |
| `eraser_01` | `eraser` | `slider_eraser` | `green` | `90` L × `25–35` W × `15` H | `< 70 g` (`TBD` exact g) | `train` | [eraser_01.jpg](assets/13/eraser_01.jpg) |
| `eraser_02` | `eraser` | `slider_eraser` | `purple` | `90` L × `25–35` W × `15` H | `< 70 g` (`TBD` exact g) | `val` | [eraser_02.jpg](assets/13/eraser_02.jpg) |
| `eraser_03` | `eraser` | `slider_eraser` | `pink` | `90` L × `25–35` W × `15` H | `< 70 g` (`TBD` exact g) | `test` | [eraser_03.jpg](assets/13/eraser_03.jpg) |
| `glue_stick_01` | `glue_stick` | `BISON` | `white_yellow_blue` | `114` L × `29` Ø | `< 70 g` (`TBD` exact g) | `train` | [glue_stick_01.jpg](assets/13/glue_stick_01.jpg) |
| `glue_stick_02` | `glue_stick` | `unbranded_glue_stick` | `white_blue` | `107` L × `25` Ø | `< 70 g` (`TBD` exact g) | `test` | [glue_stick_02.jpg](assets/13/glue_stick_02.jpg) |
| `small_block_01` | `small_block` | `wooden_cube` | `wood` | `30 × 30 × 30` | `< 70 g` (`TBD` exact g) | `train` | [small_block_01.jpg](assets/13/small_block_01.jpg) |
| `small_block_02` | `small_block` | `wooden_cube` | `green` | `30 × 30 × 30` | `< 70 g` (`TBD` exact g) | `train` | [small_block_02.jpg](assets/13/small_block_02.jpg) |
| `small_block_03` | `small_block` | `wooden_cube` | `cyan` | `30 × 30 × 30` | `< 70 g` (`TBD` exact g) | `val` | [small_block_03.jpg](assets/13/small_block_03.jpg) |
| `small_block_04` | `small_block` | `wooden_cube` | `purple` | `30 × 30 × 30` | `< 70 g` (`TBD` exact g) | `test` | [small_block_04.jpg](assets/13/small_block_04.jpg) |
| `boxes` | `box_1..4` | storage bins | `white`, `dark_blue` | `195 × 142 × 80` | — | — | [box_white.jpg](assets/13/box_white.jpg), [box_dark_blue.jpg](assets/13/box_dark_blue.jpg) |

![Specimen photo sheet](assets/13/specimen_sheet.jpg)

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Compare purchased items against frozen `spec_version: 1` (`DEC-012`) | `small_block` (`30 mm`) & `glue_stick` (`107–114 × 25–29 mm`) fit v1; `eraser` (`90 × 15 mm`) & `screwdriver` (`152 / 196 mm`, handle `13–30 mm`) out of v1; counts `2–4`/class (`< 6`) | Team chose to adjust specs (`spec_version: 2`) to match purchased hardware rather than re-buy |
| 2 | `docker compose run --rm pytest` + `colcon test` (`numbat_nav`, `numbat_coordinator`, `numbat_search_planner`) + `check_colcon_layout.sh` | **359/359** Python tests passed (`config` **51/51**, `tools` **104/104**, `perception` **19/19**, exit 0); all **3** ROS packages passed (`numbat_coordinator` **54/54**, `numbat_nav` **10/10**, `numbat_search_planner`); `14` ROS packages in layout | Validates `config/specimens.yaml`, schema, `spec_version: 2` cross-file checks, `DEC-012` reference, and downstream packages |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Purchased erasers (`90 × 15 mm`), screwdrivers (`152 / 196 mm`), and specimen counts (`2–4`/class) did not match `spec_version: 1` | Hardware availability at purchase | Updated `objects.yaml` (`spec_version: 2`), `arena.yaml` (`box_height_m: 0.08`), and `robot.yaml` (`min_obstacle_height_mm: 15`) under proposed `DEC-019` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Update `objects.yaml` to **`spec_version: 2`** (`min_specimens_per_class: 2`, measured dimensions) and align `arena.yaml` (`0.08 m`) & `robot.yaml` (`15 mm`) | Reject purchased items and buy 6+/class matching v1 | Team confirmed purchased items will be used as-is (`11` total across 4 classes) | **`DEC-019`** *(proposed; add to `context/04` on approval)* |
| Record `weight_below_70g: true` + `weight_g: TBD` | Guess gram weights | Verified all items `< 70 g`; exact gram scale readings stay `TBD` per `config/README.md` `"never guess a value"` | — |

### Adjustments
- **`objects.yaml` (`spec_version: 2`, `DEC-019` proposed):** `min_specimens_per_class: 2`, `screwdriver` `152–196 mm` (`13–30 mm` handle), `eraser` `90 × 25–35 × 15 mm`, `glue_stick` `107–114 × 25–29 mm`. Affects `§2`, `§9.1`, `PER-01` (2-specimen `train`/`test` split for `screwdriver` & `glue_stick`), `EC-01`, `EC-02`.
- **`arena.yaml`:** `box_height_m: 0.08` (`80 mm` measured; affects `EC-05`).
- **`robot.yaml`:** `sensors.min_obstacle_height_mm: 15` (matches `15 mm` eraser height; affects `NAV-09`, consistent with `numbat_nav` `0.015 m`).

### Evidence
- Configs: [`config/specimens.yaml`](../config/specimens.yaml), [`config/objects.yaml`](../config/objects.yaml), [`config/arena.yaml`](../config/arena.yaml), [`config/robot.yaml`](../config/robot.yaml)
- Photo sheet & resized specimen photos: [`reports/assets/13/specimen_sheet.jpg`](assets/13/specimen_sheet.jpg)
- Raw 57-photo archive: stored outside git (`LimoCobotphotos`).

### Report-ready summary
Catalogued all **11 purchased specimens** (`3` erasers, `2` screwdrivers, `2` glue sticks, `4` small blocks) and the `195 × 142 × 80 mm` collection boxes in [`config/specimens.yaml`](../config/specimens.yaml) with JSON schema + cross-file `numbat_config` validation, resized photos, and [`specimen_sheet.jpg`](assets/13/specimen_sheet.jpg). Proposed **`DEC-019` (`spec_version: 2`)** aligning `objects.yaml`, `arena.yaml` (`box_height_m: 0.08`), and `robot.yaml` (`min_obstacle_height_mm: 15`) to the measured hardware.

### Follow-ups
- Log exact scale readings (`weight_g`) in `config/specimens.yaml` once weighed.
- Verify in `#21` (`EC-01`/`EC-02`/`EC-05`): `13–21 mm` small screwdriver handle grip and diagonal drop of the `196 mm` big screwdriver into the `195 × 142 × 80 mm` box.
- Record `DEC-019` in `context/04-decisions-and-reporting.md` once teammates approve this PR.
