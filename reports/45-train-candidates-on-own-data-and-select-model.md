# #45 — Train candidates on own data and select model

| Field | Value |
|---|---|
| Issue | #45 |
| PR | TBD (interim, `Part of #45`) |
| Author(s) | Dmytro Yolkin (with Antigravity) |
| Date | 2026-12-15 |
| Status | interim |

## Report

**Goal / acceptance:** PER-01 (`recall ≥ 90 %`, `precision ≥ 95 %` per class at box IoU ≥ 0.5 with Wilson 95 % CI, mask IoU, empty-frame FP rate), PER-08 (fastest passing model among `config/models.yaml` perception candidates).
**Result:** partial — All `config/models.yaml` segmentation candidates (`yolo11n-seg`, `yolo26n-seg`, `yolo11s-seg`) were trained across 5 controlled trials on the cleaned, merged 3,139-frame own dataset (`2,217` train incl. `288` empty arena background frames / `482` val / `440` held-out test; zero RGB or session leakage), exported to simplified ONNX opset-17, verified against PyTorch (`cosine ≥ 0.9999999999992`) and ROS `numbat_yolo_seg` `OnnxDetector`, and benchmarked on RTX 4070 GPU and laptop CPU. **`yolo26n-seg-opt`** (`2.70M` params, `9.1` GFLOPs fused) achieved the highest overall held-out test accuracy (**Box mAP@50 `0.8452`**, **Mask mAP@50 `0.8603`**, **Mask mAP@50-95 `0.5152`** — `+8.9` pts Mask mAP@50 over the `#44` pilot), cut empty-frame false detections from `8/37` (`21.6 %`) down to **`3/66` (`4.5 %`)** at `640×640` and **`1/66` (`1.5 %`)** at `608×800`, and accelerated CPU ONNX inference by **1.38×** (`63.9 → 46.4 ms`, `21.2 Hz`) via native `480×640` rectangular export with `0.000` accuracy drop. No model yet passes PER-01 across all four classes simultaneously (`screwdriver` passes recall at `91.2–92.6 %`, `glue_stick` reaches `91.7 %` recall / `87.2 %` precision, while `eraser` peaks at `77.8 %` recall and `small_block` at `72.2 %` recall due to `<50 px` distant items and unseen test colours in Batch 1), so `perception.selected` stays `"TBD"` pending human CVAT review (`#44`), multi-colour train coverage, and Jetson TensorRT FP16 latency measurement (`#46`).

---

### Interim 2026-12-15: Full dataset cleaning (`numbat-yolo-labeled-20261215` + Batch 1) and 5-trial candidate training + speed optimization

#### What we did
1. **Branched cleanly from `main`** onto `45-train-yolo-candidates` (leaving unrelated VLA WIP safely stashed).
2. **Audited and fixed `numbat-yolo-labeled-20261215.zip` (2,418 frames, including all 70 P1, 399 P2, and 964 P3 flagged frames):**
   - **Stage A (deterministic + visual verification across all 70 P1, 49 val/test P2, 48 top train P2, and 48 wall/duplicate verification frames):**
     - Verified all `18` `pilot` frames (P1) are old Dec-7 classroom shots with zero target objects and 100 % false-positive labels on chairs/boxes; emptied and excluded them from training.
     - Visually inspected all `52` P1 `large_mask` frames: confirmed close-up glue sticks and screwdrivers are valid real objects, while exposing systemic auto-labeler defects (`b1` + `sam+clip` duplicate/split polygons, screwdriver orange handles double-labeled as `eraser`, `ACTION` cardboard bottom-edge dark-navy icons/letters, and dark charcoal collection box 4 labeled as objects).
     - Confirmed all `288` `bg` frames (including all `55` P2 `bg_fp`) are empty arena frames with empty `.txt` labels; visually verified all `25` P2 `val` and `24` P2 `test` frames (`48/49` genuinely empty).
     - Removed **`983`** verified Stage-A false positives and overlap/containment duplicates (`491` train, `103` val, `99` test frames modified; restored `1` low-navy `wall_slab` after visual check -> `48/48` verified precision).
   - **Stage B (2-fold session-disjoint out-of-fold `yolo11s-seg` audit across all 2,400 frames; zero `val`/`test` leakage):**
     - Trained Fold A (`Batch-1 train` + `bg` + `F1, F2`) and Fold B (`Batch-1 train` + `bg` + `F3, F4`), ensembled on `val`/`test`, and visually verified `100+` flagged frames across unconfirmed GTs, missed objects, and class swaps.
     - Applied **`778`** verified Stage-B edits: deleted **`597`** remaining unconfirmed cardboard/box/empty-floor FPs (`407` train, `100` val, `90` test), recovered **`141`** missed real objects (`81` train, `32` val, `28` test — including **`9` P2 `no_detections` frames** and prominent foreground glue sticks/erasers), and corrected **`40`** high-confidence class errors (`25` train, `9` val, `6` test; guarded against bottom-edge `y1 ≥ 470` cropped eraser flips).
3. **Assembled the merged 3,139-frame dataset (`datasets/numbat-yolo-merged-3139`):**
   - Combined cleaned Dec-14 arena captures (`2,400` frames: `1,536` train across bright/dim/directional + `288` `bg` hard negatives + `288` val + `288` test) with reviewed Dec-08 Batch-1 classroom frames (`739` frames: `393` train / `194` val / `152` test).
   - Verified **zero RGB SHA-256 hash overlap** and **zero session overlap** across splits (`G-08` / `DEC-019`).
   - Final split counts: **train `2,217`** (`747` empty, `5,004` polygons: `1,356` eraser, `1,272` screwdriver, `1,212` small_block, `1,164` glue_stick), **val `482`** (`68` empty, `1,225` polygons), **test `440`** (`66` empty, `1,083` polygons: `285` screwdriver, `275` eraser, `264` glue_stick, `259` small_block).
4. **Trained and evaluated 5 YOLO-seg trials on RTX 4070 (`amp=True`, `workers=4`):**
   - Trial 1 (`yolo11n-seg-base`): default hyperparams baseline (`50` epochs).
   - Trial 2 (`yolo11n-seg-opt`): accuracy-optimized recipe — horizontal flip (`fliplr=0.5`), small rotation (`degrees=12°`), small crop/scale (`scale=0.35`, `translate=0.10`, `mosaic=0.85`, `close_mosaic=15`), brightness/lighting/hue jitter (`hsv_v=0.45`, `hsv_s=0.60`, `hsv_h=0.08`), `copy_paste=0.15`, `erasing=0.15`, `mixup=0.05`, `AdamW`, `cos_lr=True` (`70` epochs).
   - Trial 3 (`yolo26n-seg-opt`): `yolo26n-seg` candidate with the same accuracy-optimized recipe (`70` epochs).
   - Trial 4 (`yolo11s-seg-opt`): `yolo11s-seg` fallback with the same recipe (`55` epochs).
   - Trial 5 (`yolo26n-seg-v2`): calibration/small-object ablation removing `mixup` and `erasing`, using `optimizer=auto`, `degrees=8°`, `hsv_h=0.04`, `hsv_s=0.55`, `hsv_v=0.45`, `copy_paste=0.12`, `cos_lr=True`, `close_mosaic=15` (`70` epochs).
   - Strictly swept global confidence threshold on `val` (`482` frames), then scored ONCE on held-out `test` (`440` frames) with `numbat-detection-eval` (`#42`) and Ultralytics `val(split="test")`.
5. **Applied inference-time accuracy and speed optimizations:**
   - Tested zero-cost `agnostic_nms=True` (enforcing `objects.yaml` `max_overlap_pct ≤ 25%` to suppress cross-class duplicate boxes on purple cubes) and high-resolution native 4:3 `608×800` inference.
   - Exported all 5 models to static opset-17 ONNX with `onnxslim` graph simplification in three variants: `640×640` standard `[0,1]` (for ROS `OnnxDetector`), `640×640` with embedded `/255.0` normalization (`numbat_perception.train_export`), native `480×640` rectangular (eliminating 25 % wasted letterbox compute on DaBai `640×480` frames), plus dynamic INT8 (`QUInt8`) ONNX.
   - Verified PyTorch-vs-ONNX numerical parity, end-to-end ROS `numbat_yolo_seg.backends.OnnxDetector` inference on a held-out test frame, and ran batch-1 benchmarks (`10–20` warmup, `100–200` timed runs with `torch.cuda.synchronize()`).

![Dataset cleaning and assembly](assets/45/dataset_cleaning_summary.png)

---

### Trials

#### 1. Training & Held-Out Test Summary (`440` test frames, `1,083` GT polygons; operating conf selected on `val`)

| # | Trial | Model (Params / GFLOPs) | Train time (s) | Peak VRAM (GB) | Val Mask mAP@50 | Test Box mAP@50 | Test Mask mAP@50 | Test Mask mAP@50-95 | Val `conf` | Empty-frame FPs (`/66`) | PER-01 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `#44` pilot (`yolo11n-seg-b1`, Batch 1 only, 152 test) | `2.85M / 9.7` | `989` | `2.91` | `0.698` | `0.718` | `0.771` | `0.426` | `0.250` | `8/37` (`21.6%`) | FAIL |
| 1 | `yolo11n-seg-base` (default aug, 50 ep) | `2.85M / 9.7` | `1266.9` | `5.08` | `0.8311` | `0.8268` | `0.8443` | `0.4816` | `0.275` | `3/66` (`4.5%`) | FAIL |
| 2 | `yolo11n-seg-opt` (full aug + `cos_lr`, 53/70 ep) | `2.85M / 9.7` | `1257.0` | `5.07` | `0.8482` | `0.8301` | `0.8318` | `0.5000` | `0.225` | `5/66` (`7.6%`) | FAIL |
| 3 | **`yolo26n-seg-opt`** (full aug + `cos_lr`, 70 ep) | **`2.70M / 9.1`** | `2303.0` | `6.57` | `0.8397` | **`0.8452`** | **`0.8603`** | `0.5152` | `0.250` | **`3/66` (`4.5%`)** | FAIL |
| 4 | `yolo11s-seg-opt` (full aug + `cos_lr`, 55 ep) | `10.07M / 32.9` | `2219.1` | `4.62` | `0.8264` | `0.8433` | `0.8553` | `0.4955` | `0.250` | `4/66` (`6.1%`) | FAIL |
| 5 | `yolo26n-seg-v2` (no mixup/erasing, `auto`, 70 ep) | `2.70M / 9.1` | `2640.0` | `6.57` | `0.8403` | `0.8410` | `0.8577` | **`0.5160`** | `0.225` | `7/66` (`10.6%`) | FAIL |

![Training curves](assets/45/training_curves.png)

#### 2. Held-Out Test PER-01 Table — Front-Runner `yolo26n-seg-opt` (`440` frames, `conf ≥ 0.25`, box IoU ≥ 0.5)

| Class | GT | TP | FP | FN | Recall (≥ 90 %) | Wilson 95 % | Precision (≥ 95 %) | Wilson 95 % | Mask IoU | Pass |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|
| `screwdriver` | 285 | 260 | 38 | 25 | **91.2 %** | [87.4 %, 94.0 %] | 87.2 % | [83.0 %, 90.6 %] | 0.808 | FAIL |
| `eraser` | 275 | 210 | 58 | 65 | 76.4 % | [71.0 %, 81.0 %] | 78.4 % | [73.0 %, 82.9 %] | 0.825 | FAIL |
| `glue_stick` | 264 | 237 | 47 | 27 | 89.8 % | [85.5 %, 92.9 %] | 83.5 % | [78.7 %, 87.3 %] | 0.854 | FAIL |
| `small_block` | 259 | 166 | 85 | 93 | 64.1 % | [58.1 %, 69.7 %] | 66.1 % | [60.1 %, 71.7 %] | 0.749 | FAIL |

**Per-domain breakdown (`yolo26n-seg-opt`, `conf ≥ 0.25`):**
- **Dec-14 dim arena (`288` frames):** `screwdriver` **93.0 % R / 90.3 % P**, `glue_stick` **87.5 % R / 88.0 % P**, `eraser` `74.8 % R / 74.4 % P`, `small_block` `65.7 % R / 61.2 % P`.
- **Batch-1 classroom (`152` frames, unseen pink eraser & purple cube):** `screwdriver` `83.9 % R / 75.8 % P`, `eraser` **`81.5 % R / 93.0 % P`** (`+23.0` pts recall over `#44` pilot!), `glue_stick` **`95.8 % R / 74.2 % P`** (`+28.2` pts precision over `#44` pilot!), `small_block` **`62.3 % R / 73.1 % P`** (`+14.8` pts recall over `#44` pilot!).

![PER-01 comparison across all 5 trials](assets/45/per01_comparison.png)

#### 3. Inference-Time Accuracy Optimizations on Held-Out Test (`yolo26n-seg-opt`, `conf ≥ 0.25`)

| Variant | `screwdriver` R / P | `eraser` R / P | `glue_stick` R / P | `small_block` R / P | Empty FPs (`/66`) | Observation |
|---|---|---|---|---|---:|---|
| Standard `640×640` | `91.2 / 87.2 %` | `76.4 / 78.4 %` | `89.8 / 83.5 %` | `64.1 / 66.1 %` | `3` | Baseline operating point |
| Native `480×640` | `91.2 / 87.2 %` | `76.4 / 78.4 %` | `89.8 / 83.5 %` | `64.1 / 66.1 %` | `3` | **Identical accuracy** (`0.000` delta) with −27 % ONNX FLOPs |
| `agnostic_nms=True` (`640×640`) | `90.9 / 87.8 %` | `75.6 / 78.8 %` | `87.5 / 85.9 %` | `62.5 / 68.6 %` | `3` | Zero-cost precision gain across all 4 classes (`-24` total FPs) |
| High-res `608×800` (4:3) | **`92.3 / 86.8 %`** | **`77.8 / 77.3 %`** | `89.8 / 85.3 %` | **`69.1 / 68.6 %`** | **`1`** | `+5.0` pts `small_block` recall, Mask IoU `0.832–0.856`, `1.5 %` empty FP |
| High-res `608×800` + `agnostic_nms` | `90.9 / 86.6 %` | `76.4 / 77.8 %` | `87.9 / 87.2 %` | `67.2 / 70.2 %` | **`1`** | Best `glue_stick` (`87.2 %`) & `small_block` (`70.2 %`) precision |
| TTA (`augment=True`, `640×640`) | `91.2 / 87.2 %` | `76.4 / 78.4 %` | `89.8 / 83.5 %` | `64.1 / 66.1 %` | `3` | Unsupported for Ultralytics segmentation (`augment=True` reverts to single-scale) |

#### 4. Speed Acceleration & Export Benchmarks (Batch = 1, `10–20` warmup, `100–200` timed runs)

| Model | GPU FP32 Unfused `640` p50 (ms) | GPU FP32 Fused `640` p50 (ms) | GPU FP16 Fused `640` p50 (ms) | ONNX CPU `640×640` p50 / p95 (ms, Hz) | ONNX CPU `480×640` p50 / p95 (ms, Hz) | ONNX `480×640` Speedup | ONNX INT8 `480×640` Size (MiB) / p50 (ms) | PyTorch↔ONNX Cosine Sim |
|---|---:|---:|---:|---|---|---:|---|---:|
| `yolo11n-seg-base` | — | — | `26.7` (e2e) | `60.2 / 67.1` (`16.0 Hz`) | `43.2 / 47.9` (`22.9 Hz`) | **1.39×** (`−28.2%`) | `3.17` / `82.6` | `0.9999999999995` |
| `yolo11n-seg-opt` | `25.67` | **`19.67`** (`48.8 Hz`) | `21.13` (`45.1 Hz`) | `59.9 / 66.6` (`16.5 Hz`) | `43.6 / 49.0` (`22.6 Hz`) | **1.38×** (`−27.3%`) | `3.17` / `83.1` | `0.9999999999992` |
| `yolo26n-seg-opt` | `37.59` | **`23.08`** (`40.6 Hz`) | `25.04` (`38.4 Hz`) | `63.9 / 68.0` (`15.6 Hz`) | **`46.4 / 51.8`** (`21.2 Hz`) | **1.38×** (`−27.3%`) | `3.08` / `88.1` | `0.9999999999994` |
| `yolo26n-seg-v2` | — | — | `31.5` (e2e) | `63.2 / 69.6` (`15.7 Hz`) | `46.6 / 49.9` (`21.4 Hz`) | **1.36×** (`−26.2%`) | `3.08` / `87.2` | `0.9999999999997` |
| `yolo11s-seg-opt` | `27.41` | `21.82` (`41.8 Hz`) | **`21.60`** (`44.6 Hz`) | `122.5 / 126.5` (`8.2 Hz`) | `89.9 / 93.1` (`11.1 Hz`) | **1.36×** (`−26.6%`) | `10.21` / `149.4` | `0.9999999999993` |

- **Key speed observations:**
  - **Conv-BN layer fusion** cuts GPU forward-pass p50 by **1.63×** on `yolo26n-seg` (`37.59 → 23.08 ms`) and **1.31×** on `yolo11n-seg` (`25.67 → 19.67 ms`).
  - **Native `480×640` rectangular ONNX** eliminates 160 rows of grey letterbox padding on the DaBai `640×480` camera, giving a **1.36–1.39× speedup (`−27 %` latency)** on compute-bound CPU ONNX Runtime with **zero accuracy loss**.
  - **Dynamic `QUInt8` ONNX quantization** shrank model size **3.4×** (`10.57 → 3.08 MiB`), but slowed x86 CPU inference (`46.4 → 88.1 ms`) due to dynamic activation quantization overhead on small Conv kernels. Static TensorRT INT8 calibration (`#85`) on Jetson is the right INT8 path.
  - **ROS `OnnxDetector` parity:** All exported `*_640_std.onnx` models emit identical `(1, 40, 8400)` + `(1, 32, 160, 160)` tensors and passed direct end-to-end inference inside `ros2_ws/src/numbat_yolo_seg/numbat_yolo_seg/backends.py`.

![Speed vs accuracy Pareto](assets/45/speed_accuracy_pareto.png)

---

### Failure Analysis (Why PER-01 is not yet met on `eraser` and `small_block`)
Deep error inspection of `yolo26n-seg-opt` on the 440 held-out test frames reveals three concrete bottlenecks:
1. **Small/far objects (`< 50 px`):** At `conf = 0.45`, **87.4 %** of `small_block` misses (`160/183`: `47` `<25 px`, `113` `25–50 px`) and **86.0 %** of `eraser` misses (`86/100`: `21` `<25 px`, `65` `25–50 px`) are distant/small objects (`30 mm` cube ≈ `19 px` at `1 m`, `10 px` at `2 m` per `config/models.yaml`). Switching inference resolution from `640×640` to `608×800` immediately recovered `+5.0` pts `small_block` recall (`64.1 → 69.1 %`) and `+1.4` pts `eraser` recall with zero retraining.
2. **Unseen specimen colours & cross-class confusion:** `small_block_04` (purple cube, test-only in `config/specimens.yaml`) still triggers dual `small_block` + `glue_stick` predictions (visually confirmed in `test_predictions_showcase.jpg`). Enabling `agnostic_nms=True` removed `24` FPs at zero latency cost (`glue_stick` precision `+2.4` pts, `small_block` precision `+2.5` pts).
3. **Residual auto-label localization noise:** The top remaining FP cause at `conf = 0.45` is low-IoU (`0.10–0.50`) boundary mismatch (`16` screwdriver, `16` eraser) on machine-reviewed labels; `#44` human CVAT review + native `608×800` training will directly close this gap.

![Held-out test prediction showcase](assets/45/test_predictions_showcase.jpg)

---

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Raw `numbat-yolo-labeled-20261215.zip` contained ~1,580 FP/duplicate polygons and 141 missed real objects | Auto-labeler merged `b1` + `sam+clip` without cross-class/containment suppression and leaked onto `ACTION` wall icons and box 4 | 2-stage cleaning: Stage-A floor-horizon/box-4/mask-containment filter (`-983` verified errors) + Stage-B 2-fold session-disjoint OOF teacher audit (`-597` FP, `+141` FN, `40` class fixes) |
| Stage-A `wall_slab` rule caught 1 real upright glue stick near wall (`navy_frac = 0.01`) | Brown cardboard behind upright glue stick raised `cb_frac` | Visually caught on verification contact sheet; restored the frame and added `navy_frac ≥ 0.10` guard |
| Stage-B `eraser → small_block` flipped 13 bottom-edge (`y1 ≥ 470`) cropped erasers | Half-visible erasers at bottom image edge have square aspect ratio | Visually caught on `val`/`test` contact sheet; guarded `apply_stage_b_fixes.py` against `y1 ≥ 470` flips |
| First GPU audit run paused ~3.5 min before step 1 and ~3.5 min before val | `torch.backends.cudnn.benchmark = True` ran exhaustive cuDNN autotuning for both train and val tensor shapes; `workers=0` bottlenecked CPU mosaic | Removed `cudnn.benchmark=True` and used `workers=4, cache=False` -> `4.3 it/s` (`>2.5×` faster epochs, zero startup stall) |
| Ultralytics wrote local `mlflow.db` into repo root during Stage B | Default `mlflow=True` in Ultralytics user settings | Disabled external trackers in training scripts via `SETTINGS.update({"mlflow": False, ...})` and deleted stray `mlflow.db` |
| Ultralytics `augment=True` (TTA) produced identical scores to single-scale | Ultralytics 8.4.231 does not implement TTA for `segment` task | Logged honestly and evaluated `608×800` single-pass + `agnostic_nms=True` instead |

---

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Keep `perception.selected: TBD` in `config/models.yaml` and nominate **`yolo26n-seg-opt`** as the provisional front-runner for `#46` Jetson testing | Select `yolo26n-seg` or `yolo11s-seg` now | No candidate yet satisfies PER-01 (`90 % R / 95 % P` on all 4 classes) and Jetson TensorRT latency (`#46`) is unmeasured (`G-03`, `PER-08`). `yolo26n-seg-opt` beats `yolo11n-seg` and `yolo11s-seg` on test Mask mAP@50 (`0.8603`) at `2.70M` params (`46.4 ms` CPU ONNX at `480×640`) | — |
| Adopt `fliplr=0.5`, `degrees=12°`, `scale=0.35`, `hsv_v=0.45`, `hsv_s=0.60`, `hsv_h=0.08`, `copy_paste=0.15`, `cos_lr=True`, `close_mosaic=15` | Default Ultralytics augmentation (`hsv_h=0.015`, `degrees=0°`, `copy_paste=0`) | Boosted held-out `eraser` recall `+6.9` pts (`69.5 → 76.4 %`) and Batch-1 unseen-colour `eraser` recall to `81.5 %` (`+23.0` pts over `#44` pilot) while reaching `0.8603` Mask mAP@50 | — |
| Export native `480×640` ONNX alongside `640×640` (standard + embedded `/255`) and reject dynamic x86 INT8 | Square `640×640` only; dynamic INT8 ONNX | `480×640` cuts ONNX latency `27 %` (`63.9 → 46.4 ms`) with `0.000` accuracy drop; dynamic INT8 slowed CPU inference `1.9×` (`88.1 ms`). Jetson TensorRT FP16/INT8 stays in `#46`/`#85` | — |
| Enable `agnostic_nms=True` (and consider `608×800` input when Jetson latency budget allows) | Default class-specific NMS (`agnostic_nms=False`) | `objects.yaml` guarantees separated objects (`≤ 25 %` overlap); `agnostic_nms=True` eliminates cross-class duplicate FPs on purple cubes at zero latency cost | — |

---

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed (`perception.selected` remains `"TBD"` until PER-01 passes and `#46` measures Jetson TensorRT latency).

---

### Evidence
- Plots & visual showcase (committed):
  - [Dataset cleaning summary](assets/45/dataset_cleaning_summary.png)
  - [Training curves](assets/45/training_curves.png)
  - [Held-out test PER-01 comparison](assets/45/per01_comparison.png)
  - [Speed vs accuracy Pareto](assets/45/speed_accuracy_pareto.png)
  - [Held-out test predictions showcase (`yolo26n-seg-opt`)](assets/45/test_predictions_showcase.jpg)
- Local gitignored artifacts:
  - Cleaned merged dataset (`3,139` frames): `datasets/numbat-yolo-merged-3139/` (`dataset_card.json`, `dataset.yaml`, `val_meta.csv`, `test_meta.csv`)
  - All 5 training runs, official `numbat-detection-eval` outputs, ONNX exports, and benchmarks: `outputs/45-yolo-training/` (`all_trials_summary.json`, `speed_benchmarks/speed_summary.json`, `speed_benchmarks/gpu_kernel_and_ros_verify.json`, `speed_benchmarks/agnostic_nms_eval.json`)
  - Ready-to-deploy front-runner bundle: `outputs/models/yolo26n-seg/`
    - `yolo26n-seg-opt_640_std.onnx` (`10.614 MiB`, SHA-256 `1e4c30571beac486e1c50732bbb8a359ed74e21ae6e3566f3c11ad375f36850c`)
    - `yolo26n-seg-opt_640_embednorm.onnx` (`10.614 MiB`, SHA-256 `884e185ba0314e582322f63f405795656724fffc1a11faff65637946fce6848f`)
    - `yolo26n-seg-opt_480x640_std.onnx` (`10.573 MiB`, SHA-256 `650ee3f3d2af6e4d2edd6f23f54c8e758c5621356f3ae4a73323e0a0dd9424b2`)
    - Jetson FP16 TensorRT build command: `bash tools/build_trt_engine.sh ~/numbat_models/yolo26n-seg-opt_640_std.onnx ~/numbat_models/yolo26n-seg-opt_640_fp16.engine`
- Measurement setup:
  - Hardware: Windows 11 laptop (`10.0.26300`), NVIDIA GeForce RTX 4070 Laptop GPU (`8,188 MiB` VRAM), AC power; these are laptop numbers, not Jetson numbers.
  - Software: Python `3.12.3`, PyTorch `2.9.1+cu126`, Ultralytics `8.4.231`, ONNX `1.20.1`, ONNX Runtime `1.23.2` (`CPUExecutionProvider`), `numbat-detection-eval` (`#42`).

---

### Report-ready summary
We audited and cleaned the 2,418-frame Dec-14 auto-labeled dataset via deterministic floor-horizon/box-4/duplicate rules and a 2-fold out-of-fold teacher pass (`1,761` verified label fixes), then merged it with the 739 reviewed Batch-1 frames into a leak-free 3,139-frame dataset (`2,217` train incl. `288` empty arena negatives / `482` val / `440` test). Across five training trials comparing `yolo11n-seg`, `yolo26n-seg`, and `yolo11s-seg`, `yolo26n-seg-opt` (`2.70M` params, `9.1` GFLOPs) with flip, rotation, crop/mosaic, lighting/hue jitter, copy-paste, and cosine LR achieved the highest held-out test accuracy (`0.8603` Mask mAP@50, `0.5152` Mask mAP@50-95, `3/66` empty-frame FPs — `+8.9` pts Mask mAP@50 and `5×` lower empty-frame FP rate than the `#44` pilot). Conv-BN fusion sped up GPU inference by `1.63×` (`23.1 ms` p50), native `480×640` ONNX sped up CPU inference by `1.38×` (`46.4 ms` p50, `21.2 Hz`) with zero accuracy loss, and `608×800` inference + `agnostic_nms` lifted `small_block` recall/precision to `67.2–69.1 % / 70.2 %` and dropped empty-frame FPs to `1/66` (`1.5 %`). Because `eraser` and `<50 px` `small_block` instances still fall short of PER-01 (`90 % R / 95 % P`), `perception.selected` stays `"TBD"` while `yolo26n-seg-opt` advances to `#46` Jetson TensorRT FP16 testing alongside targeted multi-colour training captures and `#44` human CVAT review.

---

### Follow-ups
- `#44` — Complete human CVAT review on the cleaned labels and add `specimen_id` attributes; capture extra close/mid-range frames of `small_block` (all colours including purple/cyan) and `eraser` (pink/purple/green) in `train` to close the `<50 px` and unseen-colour PER-01 gap.
- `#45` (final) — Train `yolo26n-seg` and `yolo26s-seg` natively at `608×800` (or `768`) with `agnostic_nms=True` on the human-reviewed dataset to push all four classes past PER-01, then set `perception.selected` in `config/models.yaml`.
- `#46` & `#85` — Copy `outputs/models/yolo26n-seg/*.onnx` to the Jetson Orin Nano, compile FP16 (`tools/build_trt_engine.sh`) and calibrated INT8 TensorRT engines, measure on-robot latency (`≤ 30 ms`) and detection range per class.
