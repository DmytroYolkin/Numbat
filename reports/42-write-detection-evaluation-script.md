# #42 — Write detection evaluation script

| Field | Value |
|---|---|
| Issue | [#42](https://github.com/DmytroYolkin/Numbat/issues/42) |
| PR | See the linked pull request on issue #42 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** one script that scores any model on held-out frames against PER-01
(recall ≥ 90 %, precision ≥ 95 % per class at box IoU ≥ 0.5), plus mask IoU, false targets on empty
frames (PER-04), size error for small blocks (PER-06), Wilson CI and per-specimen / per-condition
breakdowns. Acceptance: tested on a small hand-labelled fixture with known scores; output table per
class in PER-01 format.

**Result:** pass — 17 pytest cases pass in the Jazzy dev container; the hand-labelled fixture gives
exactly the hand-computed TP/FP/FN, recall, precision, Wilson bounds and empty-frame counts, and the
CLI prints the per-class PER-01 table.

### What we did
- New installable package `perception/detection_eval` (`numbat-detection-eval` CLI). Kept separate
  from `perception/numbat_perception` because draft PR #101 (#39) creates `perception/pyproject.toml`;
  a sub-package avoids a merge conflict and either can move later.
- Inputs are the formats the pipeline already produces: YOLO-seg ground truth (#39 export) and
  Ultralytics `save_txt` + `save_conf` predictions, so any candidate of #45 is scored the same way.
- Class names, YOLO indices, pass marks (`models.yaml perception.selection`) and the small-block limit
  (`objects.yaml size_mm.longest_side.max`) come from `config/` (DEC-010); nothing hardcoded.
- Wilson 95 % intervals reuse `numbat_bench.stats.wilson_ci` (#7).
- Size from mask + depth: mask pixels back-projected with pinhole intrinsics, longest side = extent
  along the first principal axis + one pixel footprint.
- Added the package to `tools/ci/pytest_packages.sh`, so the `ci` workflow tests it with the Jazzy
  libraries.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Hand-labelled fixture: 5 frames (2 empty), 100 × 100 px, conf 0.25 | screwdriver TP 1 / FP 1 / FN 1 → R 50 %, P 50 %; eraser 1/1/0 → R 100 %, P 50 %; glue stick 1/2/0 → R 100 %, P 33.3 %; 2 empty frames, 1 false detection | Equal to the hand calculation in the test docstring; Wilson 1/2 = [9.5 %, 90.5 %] |
| 2 | Same, mask IoU | screwdriver 1.000, eraser 0.615 | Box IoU of the shifted eraser is 0.600; mask IoU differs by the rasterised outline pixels (≤ 1 px per edge) |
| 3 | First run, small_block with no GT | small_block reported FAIL → overall FAIL even if main classes passed | Fixed: optional class absent from the test set is n/a, not judged; a main class without GT still fails (test added) |
| 4 | Synthetic flat block 20 × 10 px at 1.0 m, f = 500 px | 40.0 mm (true 40 mm) | Without the +1 px footprint the extent was 38 mm (pixel centres) |
| 5 | End-to-end size: polygon mask + `.npy` depth | |error| < 3 mm | Polygon rasterisation adds ≤ 1 px per side |
| 6 | Full `tools/ci/pytest_packages.sh` in `numbat-dev:jazzy` | 5 packages, exit 0 | config, bench, laptop, detection_eval, tools |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `summary.json` would contain `NaN` (invalid strict JSON) for classes without GT | `json.dumps` writes NaN floats without calling `default=` | Recursive clean: NaN/inf → `null`, numpy scalars → Python |
| Optional class failed the overall verdict | See trial 3 | `pass = None` for optional classes absent from the test set |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Greedy match by descending score, best box IoU ≥ 0.5, same class | Hungarian assignment; pycocotools | Same rule as VOC/COCO AP matching; no extra dependency in the Jazzy image | No spec change |
| Default score threshold 0.25 (CLI `--conf`) | Sweep thresholds / PR curve | Ultralytics `predict` default; the operating point is chosen in #45 and recorded in `summary.json` | No spec change |
| Frame-level false detections on empty frames | Full PER-04 confirmed-target count | PER-04 needs multi-frame confirmation in target_memory (#28); this gives the per-frame input to that test | No spec change |
| Separate sub-package `perception/detection_eval` | Add to `numbat_perception` (#101) | Avoid conflicting with the open draft PR | No spec change |

### Adjustments
- None (no parameter, threshold or requirement changed).

### Evidence
- Tests: `perception/detection_eval/tests/test_evaluate.py` (fixture in `tests/fixture/`).
- Fixture output: [`assets/42/fixture-report.md`](assets/42/fixture-report.md).
- Measurement setup: `numbat-dev:jazzy` image (Ubuntu 24.04, Python 3.12, numpy/Pillow from apt), CPU only.

### Report-ready summary
`numbat-detection-eval` scores any YOLO-seg candidate on held-out frames with one command: per-class
recall and precision at box IoU ≥ 0.5 with Wilson 95 % intervals, mask IoU, false detections on empty
frames, small-block size error from mask + depth, and per-specimen / per-condition breakdowns. Pass marks
and class names come from `config/`. A hand-labelled fixture with hand-computed scores verifies every
number, so the 600-frame test of #45 can be run and compared across models without extra code.

### Follow-ups
- #45 uses it for model selection; #44 should emit the `frames.csv` / `instances.csv` (specimen per
  instance) sidecars so the per-specimen breakdown works on the real test split.
