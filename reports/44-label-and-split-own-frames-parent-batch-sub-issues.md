# #44 — [data] Label and split own frames (parent; batch sub-issues)

| Field | Value |
|---|---|
| Issue | #44 |
| PR | see the PR that adds this file ("Part of #44") |
| Author(s) | Dmytro Yolkin (with Claude) |
| Date | 2026-12-09 |
| Status | interim |

## Report

**Goal / acceptance:** ≈ 2,400 labelled frames (1,500 train / 300 val / 600 test) split by specimen, no specimen leakage, review error rate per batch (DEL-06, PER-01).
**Result:** partial. Batch 1 has 739 frames (393 train / 194 val / 152 test) with draft labels from a model pipeline. Claude then reviewed every frame; **no human has reviewed them yet**. A pilot YOLO11n-seg trained on these labels fails PER-01 on the test split for all four classes. Recall is 48–89 % against the ≥ 90 % mark, and precision is 46–86 % against ≥ 95 %. The main cause is specimen colours that appear in test but never in train.

### Interim 2026-12-09: batch 1 (#43 session of 2026-12-08, bright light, light floor)

#### What we did
1. **Extract.** `tools/capture43/prepare_labelling.py` turned the #43 sessions into `robot-captures/label-43-batch1`, using the #39 `numbat-dataset extract`, the QA exclusions from #43 and the session split from DEC-019. That gives 739 frames in 3 CVAT batches.
2. **Draft labels.** `prelabel.py` finds proposals (saturated or dark floor blobs, plus YOLO-World `yolov8x-worldv2` boxes). SAM 2.1-b masks each proposal, and CLIP ViT-B/32 picks the class or background. Result: 2,434 polygons.
3. **Depth filter.** `depth_filter.py` fits a RANSAC floor plane to the registered depth and drops any polygon whose 90th-percentile height above the floor is more than 0.14 m (the tallest specimen is a 114 mm upright glue stick). It dropped 240 polygons that were furniture or people; 531 polygons had too little depth and were kept.
4. **Review.** `review_sheets.py` renders 93 numbered review sheets (8 frames each). Claude went through all 739 frames, zooming in on unclear objects with a frame-coordinate grid. Corrections were written in the short edit format in `review/edits.txt`. `apply_review.py` applied them and used SAM for added objects. The output is `review/final.json`, `cvat/batch-1-reviewed-coco.json` (for the human pass in CVAT) and `yolo/`.
5. **Pilot.** `train_pilot.py` fine-tuned YOLO11n-seg from the COCO weights and scored `best.pt` on the test split with `numbat-detection-eval` (#42).

#### Review edits (batch 1, by Claude, not human)
| Edit | Count |
|---|---|
| Frames with at least one edit | 596 / 739 |
| Draft polygons kept as is | 1,023 |
| Class changed | 322 |
| Deleted (furniture, chair feet, floor tape, duplicates, split parts) | 849 |
| Rejected candidates accepted | 155 |
| Added (SAM from a box) | 404 |

The recurring draft errors were:
- black/yellow floor tape and chair feet labelled as screwdrivers or erasers;
- screwdrivers split into handle and shaft;
- upright erasers and glue sticks seen end-on getting the wrong class;
- clusters merged into one polygon (glue + eraser, screwdriver + cube, glue + cube);
- far cubes and the thin pink upright eraser missed entirely.

Spot check of reviewed masks: ![spot check](assets/44/reviewed-labels-spotcheck.jpg)

#### Split (batch 1) and specimen leakage
| Split | Sessions | Frames | screwdriver | eraser | glue_stick | small_block |
|---|---|---|---|---|---|---|
| train | 8 | 393 | 302 | 269 | 272 | 333 |
| val | 5 | 194 | 96 | 103 | 109 | 105 |
| test | 4 | 152 | 56 | 65 | 72 | 122 |
| total | 17 | 739 | 454 | 437 | 453 | 560 |

Target: 1,500 / 300 / 600. This batch has 26 % / 65 % / 25 % of those targets.

The split is by session, and every session uses only the specimens of its split (`config/specimens.yaml`). As a script check, the hue of each small_block mask (median hue of the saturated pixels) gives:

| Split | Cube hue counts |
|---|---|
| train | wood 169, green 103, unsaturated 52, cyan 8, purple 1 |
| val | cyan 105 |
| test | purple 60, wood 44, unsaturated 18 |

The test wood cube is `small_block_06`, a different physical cube from the train wood cubes `_01` and `_05`. The 9 cyan/purple hits in train are probably hue noise on green or wood cubes under shadow. **Not yet run:** the per-frame `specimen_id` check. 1,547 polygons still lack a `specimen_id`, which the human reviewer has to fill in.

#### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | YOLO11n-seg from COCO weights, 100 epochs, imgsz 640, batch 16, default augmentation, seed 0 | Training took 989 s (16.5 min); peak VRAM 2.91 GB. Best val mask mAP50 = 0.698 | Val recall for small_block was 0.28: the val cube is cyan, a colour train never has |
| 2 | Trial 1 `best.pt` on test (152 frames, conf ≥ 0.25, box IoU ≥ 0.5) | Box mAP50 0.718, mask mAP50 0.771 (mAP50-95 0.388 / 0.426) | PER-01 table below |

PER-01 on test (`numbat-detection-eval`; Wilson 95 %):

| Class | GT | TP | FP | FN | Recall (≥ 90 %) | Wilson 95 % | Precision (≥ 95 %) | Wilson 95 % | Mask IoU | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| screwdriver | 56 | 45 | 21 | 11 | 80.4 % | [68.2, 88.7] | 68.2 % | [56.2, 78.2] | 0.793 | FAIL |
| eraser | 65 | 38 | 6 | 27 | 58.5 % | [46.3, 69.6] | 86.4 % | [73.3, 93.6] | 0.773 | FAIL |
| glue_stick | 72 | 64 | 75 | 8 | 88.9 % | [79.6, 94.3] | 46.0 % | [38.0, 54.3] | 0.806 | FAIL |
| small_block | 122 | 58 | 11 | 64 | 47.5 % | [38.9, 56.3] | 84.1 % | [73.7, 90.9] | 0.742 | FAIL |

There were 37 empty frames, 8 of them with at least one false detection.

**Error breakdown** (own script over `pred-test/`):
- **Purple cube (`small_block_04`, test only):** recall is 3/60 (5 %). The cubes are detected but classified as glue_stick: 42 cases, which are 43 of the 75 glue_stick FPs. On cubes whose colours appear in train, recall is 55/62 (89 %).
- **glue_stick:** precision is 67 % (64 TP / 32 FP) once the cube confusions are removed. The remaining FPs are background.
- **Eraser:** the test eraser is pink (`eraser_03`), and the train erasers are only green (`_01`, `_04`). Of the 27 misses, 20 are not detected at all (about half of them smaller than 25 px), and 5 are read as screwdriver.

![purple cubes read as glue_stick](assets/44/test-purple-cubes-read-as-glue.jpg)
![confusion matrix](assets/44/test-confusion-matrix.png)
![training curves](assets/44/train-curves.png)

#### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| The draft labelled the far black/yellow floor tape as a screwdriver or an eraser | Thin dark-and-saturated strip; CLIP cannot tell it apart at 20 px | Deleted during review after a zoom check. Suggestion: remove the tape from the arena |
| Drafts on furniture and people | YOLO-World low threshold | `depth_filter.py` (more than 0.14 m above the floor) plus review |
| Training crashed on Windows at `freeze_support` | Dataloader workers re-import the script | `if __name__ == "__main__":` guard in `train_pilot.py` |
| NumPy 2 has no `ndarray.ptp` | API change | `np.ptp` |
| `bottleneck` import warning (built for NumPy 1.x) | Old Anaconda package | Harmless; training runs |

#### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Machine review by Claude before the human pass | Human-only review in CVAT from the raw drafts | The drafts had 849 deletions and 404 additions. Correcting those by hand in CVAT is slow, and the human pass now starts from cleaner labels | — |
| Keep the DEC-019 specimen split for the pilot | Random frame split; moving test sessions into train | A frame split leaks near-duplicate frames from the same session and inflates the test score. A session split keeps the test honest | — (no change) |

#### Adjustments
- None to config. The finding affects PER-01 and DEC-019: with only one test specimen per class, an unseen colour decides the score. Future captures should vary colour within each class across splits (for example, another purple or cyan cube in train), and the arena floor tape should be removed (PER-01 precision).

#### Evidence
- Data (not in git): `robot-captures/label-43-batch1/` (`review/edits.txt`, `review/final.json`, `review/apply-summary.json`, `cvat/batch-1-reviewed-coco.json`, `yolo/`, `runs/yolo11n-seg-b1/{weights,eval-test,val-test,traininfo.json}`)
- Scripts: `tools/capture43/{prepare_labelling,prelabel,depth_filter,review_sheets,apply_review,train_pilot}.py`
- Measurement setup:
  - hardware: Windows 11 laptop, RTX 4070 Laptop GPU (8 GB), AC power;
  - software: torch 2.9.1+cu126, Ultralytics 8.4.231, Python 3.12.3;
  - training: AMP (fp16 mixed precision);
  - eval: `numbat-detection-eval` (#42) at conf 0.25 and box IoU 0.5.
  - These are not Jetson numbers.

#### Report-ready summary
We extracted batch 1 of our own floor frames (739 frames, bright light, light floor). An automatic pipeline produced draft polygons: blob and YOLO-World proposals, SAM 2.1 masks, CLIP classes and a depth height filter. Claude then reviewed every frame (596 frames edited, 404 objects added, 849 false drafts removed); a human review is still needed. A pilot YOLO11n-seg trained in 16.5 min on an RTX 4070 reached a test mask mAP50 of 0.77 but failed PER-01 for all classes. The main cause was specimen colours that appear only in test: the purple cube had 5 % recall and was read as glue_stick, and the pink eraser had 58 % recall. Cubes in colours seen in train reached 89 % recall, so more colour variety per class in train is the first fix.

#### Follow-ups
- Human review of `cvat/batch-1-reviewed-coco.json` in CVAT (10 % cross-check, per the #44 scope); fill in `specimen_id` and report the review error rate.
- Friday robot session: capture with cardboard walls, all cube and eraser colours across the splits, more light and floor conditions, and more far/small objects; remove the floor tape.
- Retrain with the same pipeline (`train_pilot.py`); optionally try strong hue augmentation (`hsv_h`) as a cheap test of colour dependence.
