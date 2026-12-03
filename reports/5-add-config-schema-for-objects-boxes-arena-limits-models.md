# #5 — [infra] Add config schema for objects, boxes, arena, limits, models

| Field | Value |
|---|---|
| Issue | #5 |
| PR | #89 |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | final |

## Report

**Goal / acceptance:** §2, §4.2, §5, §11.2, SAF-01, DEC-010. The loader validates all four files and an invalid value fails with a clear message. Unit tests: valid files pass, and each file has at least one invalid case that fails. Values match context/01 §2, §4.2, §5, §8, §11.2.
**Result:** pass. 42/42 tests pass on the library versions shipped with ROS 2 Jazzy and on the latest ones. Every file has 7 or more invalid cases, plus 2 cross-file cases. 88 values are marked `TBD`, waiting for measurements or decisions.

### What we did
- `config/objects.yaml`: 4 classes with id, name, YOLO index 0–3, box 1–4, size ranges (mm), max 70 g, grasp part, pick/place instructions, parser synonyms and an optional flag (`small_block`). Also scene limits: ≤ 12 objects, overlap ≤ 25 %, ≥ 6 specimens per class. Marked `spec_version: draft` until #12 freezes v1.
- `config/arena.yaml`: 4 × 4 m arena, walls, ≥ 0.8 m corridors. Five stations (`home`, `box_1`…`box_4`) with frame, tag ID, pose and docking pose, plus 10 floor marks. All measured values are `TBD` until #11.
- `config/robot.yaml`:
  - Platform and base: 0.3 m/s cap, plus the lab safety layer of G-10 (0.4 m/s, 1.5 rad/s, 0.5 s timeout).
  - Arm: 250 g payload incl. gripper, 70 g object limit, 280 mm reach, J1–J5 ±165° / J6 ±179°, 115 200 baud.
  - `TBD` until #21 or #17: workspace box, pick-zone polygon, carry pose and gripper opening.
  - Sensor ranges, NAV-03/NAV-12 tolerances, max 2 re-parks.
  - Timing: 20 Hz loop, ≥ 1 GB free RAM, image age 200/500 ms, 3 s contact loss, 1 s pause.
- `config/models.yaml`: candidates with roles and selection rules for YOLO-seg (5), Whisper (3) and VLA (2). `selected` is `TBD`.
- Package `numbat_config` (`config/pyproject.toml`):
  - JSON Schemas in `numbat_config/schemas/`, with shared definitions in `common.schema.json`.
  - `load_config()` / `load_file()` collect every error from every file into one `ConfigError`.
  - Helpers: `object_class`, `class_for_term`, `box_station`, `tbd_paths`, `require`.
  - CLI: `python -m numbat_config --tbd`.
- Checks on top of the schema:
  - Unique id, name, box and YOLO index, with YOLO indices 0..n-1 and no gaps.
  - Synonyms not shared between classes; the place instruction names the class's box.
  - Unique station names, frames and AprilTag IDs; a home station exists; `box_<n>` stations carry box n.
  - min ≤ max for every range; joint count = DOF; carry pose within joint limits; workspace min < max; pick-zone area > 0.
  - Speed cap ≤ top speed and ≤ lab limit; object limit < arm payload; image age p95 ≤ reject limit.
  - `selected` / `default` model is one of the candidates, with one baseline per family.
  - Cross-file: every class box has a station and every box station has a class; class weight ≤ arm limit.
- CI workflow `python` (`.github/workflows/python.yml`): validate the repo config, then `pytest config/tests` and `tools/tests` under two dependency sets: `jazzy` (jsonschema 4.10.3, PyYAML 6.0.1) and `latest`.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `python -m numbat_config --tbd` on the repo config | OK: 4 files, 4 classes, 5 stations, 88 TBD values | TBD list = open measurements (#11, #21) and decisions (#12, #45, #53, #59) |
| 2 | `pytest config/tests`, jsonschema 4.26.0, PyYAML 6.0.4 (Windows 11, Python 3.12.3) | 42/42 passed, 5.5 s | — |
| 3 | Same tests with jsonschema 4.10.3, PyYAML 6.0.1 (= Ubuntu 24.04 / Jazzy packages) | **42/42 failed** | `KeyError: 'numbat/numbat/objects.schema.json'`, see errors table |
| 4 | Trial 3 after the fix | 42/42 passed, 5.8 s | Both version sets now run in CI |
| 5 | CI `python` workflow on PR #89 (`ubuntu-24.04`, Python 3.12) | jazzy: pass 16 s; latest: pass 16 s | [run 47129795943](https://github.com/DmytroYolkin/Numbat/actions/runs/47129795943) |

Invalid cases covered (each fails with file + path + reason):

| File | Cases |
|---|---|
| objects.yaml | weight 80 g > 70 g; duplicate YOLO index; YOLO index gap; two classes in one box; place instruction names the wrong box; synonym shared by two classes; size min > max; class name not snake_case |
| arena.yaml | duplicate AprilTag ID; no home station; `box_1` with box 3; non-numeric pose (message says `or "TBD"`); negative tag size |
| robot.yaml | speed cap 0.5 m/s > 0.3 m/s; joint min > max; 5 joint limits for 6 DOF; image age p95 600 ms > 500 ms reject; carry pose outside J5 limits; pick zone with 2 points; pick zone of zero area; workspace min.x > max.x; unknown key `image_age_reject_msec` |
| models.yaml | selected model not a candidate; duplicate candidate; unknown role |
| cross-file | class box 4 without station `box_4`; class weight 70 g > arm limit 50 g |
| files | missing file; YAML syntax error; errors in two files reported together |

Example message: `objects.yaml: classes[0].max_weight_g: 80 is greater than the maximum of 70`.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| All tests fail under jsonschema 4.10.3 (trial 3) | Old `RefResolver` joins a relative `$id` (`numbat/objects.schema.json`) with itself and then tries to fetch it as a URL | Absolute `$id` URIs (`https://numbat.invalid/schemas/…`). They are never fetched: refs resolve inside the document. CI now runs the Jazzy versions too. |
| setuptools warned that `numbat_config.schemas` was missing from `packages` | Folder of JSON files is importable as a namespace package | Listed it as a package with `*.json` package data |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Unknown values are the string `TBD`, accepted by the schema and listed by `tbd_paths()`. `require()` fails if a needed value is still TBD. | `null`; leave keys out; placeholder numbers | Issue rule "never guessed". Makes open items visible and stops nodes from running on missing values. | — |
| Shared `$defs` are merged in Python, not referenced across files | Cross-file `$ref` with a registry | Cross-file refs need `referencing` (jsonschema ≥ 4.18). Jazzy ships 4.10.3. | — |
| Python package lives in `config/`, installed with `pip install -e config` | A ROS package in `ros2_ws/src`; a folder in `tools/` | Used by laptop, VLA, bench and ROS nodes alike; schemas sit next to the data | — |
| AprilTag family, tag IDs and sizes left `TBD` | Pre-assign tag36h11 IDs 0–4 | They are chosen and printed in #11; the config must not decide them in advance | — |
| Lab safety layer values (G-10) stored next to the 0.3 m/s cap, and the cap is checked against them | Leave them out | G-10 asks to document them; the check catches a cap above the lab limit | — |
| Unknown keys rejected (`additionalProperties: false`) | Allow extra keys | A typo such as `image_age_reject_msec` would otherwise be ignored silently | — |

### Adjustments
- None to the design. All numbers are taken unchanged from context/01 v1.2 (§2, §4, §5, §7, §8, §11.2, §13) and context/02 G-10.

### Evidence
- Files: `config/*.yaml`, `config/numbat_config/`, `config/tests/test_config.py`, `.github/workflows/python.yml`.
- CI: [run 47129795943](https://github.com/DmytroYolkin/Numbat/actions/runs/47129795943) — `pytest (jazzy)` and `pytest (latest)` pass.
- Measurement setup: Windows 11 laptop, Python 3.12.3; CI on `ubuntu-24.04`, Python 3.12.

### Report-ready summary
All object, arena, robot-limit and model data is kept in four YAML files under `config/`. The `numbat_config` package validates them against JSON Schemas plus semantic and cross-file checks, and reports every problem with file, path and reason. Values that are not measured or decided yet are marked `TBD` rather than guessed. They are listed by the loader and refused when a node needs them. The loader is tested on both the Jazzy library versions and the latest ones, so it runs unchanged on the robot.

### Follow-ups
- #12 sets `spec_version: 1` in `objects.yaml` after approval.
- #11 and #21 fill the `TBD` values: arena poses and tags; gripper opening, workspace and pick zone.
- #13 adds `specimens.yaml` to the loader (steps in `config/README.md`).
- After merge: add `python / pytest (jazzy)` and `python / pytest (latest)` as required checks on `main`.
