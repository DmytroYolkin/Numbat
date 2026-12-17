# SmolVLA Pick Training Report (2026-12-14)

Offline LoRA fine-tuning of `lerobot/smolvla_base` (LeRobot 0.7.0) on Numbat `kinesthetic_hybrid` pick demonstrations (`base` + `wrist` RGB cameras, 6 joints + gripper, recorded pick instructions).

> **Note:** Holdout `eval_loss` measures offline action-chunk imitation on held-out episodes (15% whole-episode split), not physical pick success on the robot.

## 1. Run Comparison

| Metric | Run 1 (`20261214-105409` Pilot) | Run 2 (`20261214-193151-10k` Full 4-Class) | Run 3 (`20261215-105208-wrist-5k` Wrist-Only Direct) | Run 4 (`20261215-193847-front-wrist-20k` Front Wrist-Only 20k) |
|---|---|---|---|---|
| **GPU / Precision** | Tesla T4 (15360 MiB), `bf16` | NVIDIA A100, `bf16` | NVIDIA L4 (23034 MiB), `bf16` | **NVIDIA A100-SXM4-40GB, `bf16`** |
| **Duration** | ~3 h | **1 h 38 m 33 s** | **41 m 28 s** (`2.01 step/s`) | **1 h 53 m 19 s** (`3.94 step/s` train) |
| **Cameras** | `base` + `wrist` | `base` + `wrist` | **`wrist` only** | **`wrist` only (`empty_cameras=2`)** |
| **Dataset Bundle** | `numbat-pilot-input.zip` | `numbat-full-330-input.zip` | `numbat-wrist-direct-92-input.zip` | **`numbat-front-wrist-192-input.zip`** |
| **Classes** | 2 (`cube`, `glue_stick`) | **4 (`cube`, `glue_stick`, `screwdriver`, `eraser`)** | **4 (`cube`: 35, `glue_stick`: 20, `screwdriver`: 20, `eraser`: 17)** | **2 (`screwdriver`: 165 [70 big, 95 small], `glue_stick`: 17 [small])** |
| **Episodes (accepted / screened)** | 180 / 188 | **297 / 330** | **92 / 297** (direct-approach, `max \|dJ1\| <= 30.0°`, no spin) | **182 / 192** (front-placed, `15,482` frames; 10 glitch eps excluded) |
| **Steps / Epochs** | 1,000 (~0.5 epochs) | **10,000 (4.25 epochs)** | **5,000 (8.20 epochs)** | **20,000 (12.19 epochs)** |
| **LoRA / Batch / Seed** | `r=16`, `alpha=16`, `bs=8`, `seed=1000` | `r=16`, `alpha=16`, `bs=8`, `seed=1000` | `r=16`, `alpha=16`, `bs=8`, `seed=1000` | `r=16`, `alpha=16`, `bs=8`, `seed=1000` |
| **Eval Split / Freq** | `0.15`, every 100 steps | `0.15`, every 500 steps | `0.15`, every 250 steps | `0.15` (`154/28`), every 500 steps |
| **Final Train Loss** | Not captured (no tee log) | **`0.4060`** (vs `0.6200` at step 1,000) | **`0.3810`** | **`0.2180`** *(steps 19.75k–19.95k: `0.198–0.210`)* |
| **Final Holdout `eval_loss`** | Not captured (no tee log) | **`0.4133`** (vs `0.5903` at step 1,000 — **-30%**) | **`0.4151`** (best `0.4086` at step 4,000) | **`0.2109`** *(best **`0.2107`** at step 17,500 — **-49% vs prior runs!**)* |
| **Reload & ONNX Verified** | Yes (`PeftModel`) | Yes (`PeftModel` + TRT) | Yes (`PeftModel` + TRT) | **Yes (`PeftModel` + ORT parity `max_err = 0.000001`)** |
| **GitHub Release** | [`vla-pick-pilot-20261214`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-pilot-20261214) | [`vla-pick-full-10k-20261214`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-full-10k-20261214) | [`vla-pick-wrist-5k-20261215`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-wrist-5k-20261215) | [`vla-pick-front-wrist-20k-20261215`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-front-wrist-20k-20261215) |

## 2. Dataset Screening (`330 -> 297 accepted, 33 excluded`)

All 330 raw episodes from `/home/agilex/recordings/demos-raw` passed `exportable: true` with `0` dropped frames. Screening ([`20261214-193151-10k-manifest.json`](metrics/20261214-193151-10k-manifest.json)) additionally rejected episodes with adjacent-frame joint jumps `> 45.0°`:

- **Accepted (`297`):**
  - `cube`: **95** (`cyan`: 37, `purple`: 26, `wood`: 32)
  - `glue_stick`: **85** (`big`: 39, `small`: 46)
  - `screwdriver`: **63** (`big`: 33, `small`: 30)
  - `eraser`: **54** (`green`: 27, `purple`: 27)
- **Excluded (`33`):**
  - **29 / 33:** Single-frame `J6` wrist `±180°` wrap-around jumps (`346°–359°` in 0.1 s; mostly `eraser`: 16, `screwdriver`: 8, `glue_stick`: 5).
  - **4 / 33:** Single-frame `J2` / `J4` serial/encoder glitches (`78.2°–113.7°`).

## 3. Loss Progression (`20261214-193151-10k`)

Full 200 train points and 20 eval points are stored in [`20261214-193151-10k-metrics.json`](metrics/20261214-193151-10k-metrics.json).

| Step | Epochs | Train Loss | Holdout `eval_loss` | LR |
|---:|---:|---:|---:|---:|
| 500 | 0.21 | 0.7910 | 0.7539 | `9.9e-5` |
| 1,000 | 0.43 | 0.6200 | 0.5903 | `9.8e-5` |
| 2,000 | 0.85 | 0.5510 | 0.5024 | `9.1e-5` |
| 3,000 | 1.28 | 0.4960 | 0.4763 | `8.0e-5` |
| 5,000 | 2.13 | 0.4240 | 0.4326 | `5.2e-5` |
| 6,500 | 2.77 | ~0.42 | 0.4195 | `3.0e-5` |
| 8,500 | 3.62 | ~0.41 | 0.4180 | `~8e-6` |
| **10,000** | **4.25** | **0.4060** | **0.4133** | `2.5e-6` |

**Takeaway:**
- No overfitting (`train_loss 0.4060` vs `eval_loss 0.4133`).
- Holdout loss plateaued between step 6,500 (`0.4195`) and step 10,000 (`0.4133`) as cosine LR decayed to `2.5e-6`, so additional steps on the same 297 episodes are unlikely to help without real-robot testing first.

## 4. Loss Progression (`20261215-105208-wrist-5k` Wrist-Only Direct)

Full 100 train points and 20 eval points are stored in [`20261215-105208-wrist-5k-metrics.json`](metrics/20261215-105208-wrist-5k-metrics.json).

| Step | Epochs | Train Loss | Holdout `eval_loss` | LR |
|---:|---:|---:|---:|---:|
| 250 | 0.41 | 0.9270 | 0.8305 | `1.0e-4` |
| 500 | 0.82 | 0.6760 | 0.6604 | `9.8e-5` |
| 1,000 | 1.64 | 0.5070 | 0.5123 | `9.1e-5` |
| 2,000 | 3.28 | 0.4670 | 0.4492 | `6.7e-5` |
| 3,000 | 4.92 | 0.4090 | 0.4173 | `3.7e-5` |
| 4,000 | 6.56 | 0.3910 | **0.4086** | `1.2e-5` |
| 4,750 | 7.79 | 0.3870 | 0.4092 | `3.2e-6` |
| **5,000** | **8.20** | **0.3810** | **0.4151** | `2.5e-6` |

## 5. Loss Progression (`20261215-193847-front-wrist-20k` Front-Placed Wrist-Only 20k)

Full 400 train points and 40 eval points are stored in [`20261215-193847-front-wrist-20k-metrics.json`](metrics/20261215-193847-front-wrist-20k-metrics.json) (screening manifest: [`20261215-193847-front-wrist-20k-manifest.json`](metrics/20261215-193847-front-wrist-20k-manifest.json)).

| Step | Epochs | Train Loss | Holdout `eval_loss` | LR |
|---:|---:|---:|---:|---:|
| 500 | 0.30 | 0.7660 | 0.7199 | `7.1e-5` |
| 1,000 | 0.61 | 0.4720 | 0.4349 | `9.9e-5` |
| 2,000 | 1.22 | 0.3600 | 0.3157 | `9.8e-5` |
| 3,000 | 1.83 | 0.3190 | 0.2930 | `9.5e-5` |
| 5,000 | 3.05 | 0.2740 | 0.2635 | `8.6e-5` |
| 7,000 | 4.27 | 0.2500 | 0.2352 | `7.4e-5` |
| 10,000 | 6.09 | 0.2260 | 0.2197 | `5.1e-5` |
| 13,500 | 8.23 | 0.2280 | 0.2113 | `2.6e-5` |
| 15,000 | 9.14 | 0.2060 | 0.2192 | `1.7e-5` |
| 17,500 | 10.66 | 0.2180 | **0.2107** | `6.3e-6` |
| 18,000 | 10.97 | 0.2010 | 0.2153 | `4.9e-6` |
| 19,000 | 11.58 | 0.2060 | 0.2131 | `3.1e-6` |
| **20,000** | **12.19** | **0.2180** | **0.2109** | `2.5e-6` |

**Takeaway & ONNX Export Verification:**
- Replacing wide right→left sweeps with front-placed direct demos + keeping fingers powered open + focusing on 2 classes (1-cam wrist-only) cut holdout `eval_loss` nearly in half (**`0.2107–0.2109`** vs `0.4086–0.4133` previously) with **zero overfitting** across 12.19 epochs.
- Merged `step020000` LoRA (`vision_encoder` diff vs `smolvla_base` = `0.00000000`, reusing Jetson's existing `vision_encoder_fp32.engine`) and exported static opset-17 ONNX graphs (`vlm_prefix.onnx`, `denoise_step.onnx`, `prompts.json`, `export_meta.json`, `ref_io.npz`, `build_trt_engines.sh`) passing ONNX Runtime parity with **`actions_max_abs_err = 0.000001`** (`vis_err = 0.000076`, all finite).
- **2026-12-16 Jetson TensorRT 8.5 Hybrid deployment (`step010000` & `step015000`) and live trials:**
  - Merged & exported static opset-17 ONNX for both `step010000` (10k) and `step015000` (15k) (`vision_encoder` diff = `0.00000000`, ORT `actions_max_abs_err = 0.000002`, `vis_err = 0.000076`), compiled both on Jetson Orin Nano TensorRT 8.5 (`vlm_prefix_fp32.engine` + `denoise_step_fp16.engine` + symlinked `vision_encoder_fp32.engine`), and verified Jetson parity & latency:
    - **`10k` (`smolvla-front-wrist-10k`):** `finite=True`, `max_err=0.003383`, `mean_err=0.000653`, **`407.8 ms`** p50 (10 steps) / **`308.3 ms`** p50 (5 steps).
    - **`15k` (`smolvla-front-wrist-15k`):** `finite=True`, `max_err=0.002348`, `mean_err=0.000418`, **`402.9 ms`** p50 (10 steps) / **`306.2 ms`** p50 (5 steps).
  - Live robot tests on `http://10.32.4.57:8892/` (`max_chunks=10, chunk_steps=16, stride=4, dt_s=0.9`, live inference `355–378 ms` at 5 steps / `463–472 ms` at 10 steps vs `~3,300 ms` over Mac CPU tunnel): robot moved accurately to the target pose and achieved a verified carry-hold pick (`21ec6384`, `15k` 5-step TRT: `outcome=success, carry hold 2/2, grip=0.45, err=0.106 rad, 9 chunks, 43.9 s`), but sometimes failed to close/grasp reliably even after reaching the object (also seeing occasional `arm_driver` `6.2 s` motion-deadline aborts on 5-waypoint chunks). Scheduled for evening retraining.

## 6. `v2` A100 Suite (`20261216-213356-v2-a100-suite`): Clean Dataset, Full-Expert SmolVLA, ACT-v2 & Full Edge-Optimization Comparison

Visual + numerical audit of the Run 4 (`182`-episode) front-placed dataset uncovered two critical root causes behind Run 4's intermittent missed grasps on the real robot:
1. **69 mislabeled small glue sticks** (`episode-20261215-133924`..`141459`) had been recorded under `"big | pick up the screwdriver"` (making `43%` of screwdriver demos actually glue sticks and `81%` of glue sticks labeled screwdriver), plus `#0` had specimen `big` instead of `small`.
2. **Stalled gripper feedback logged as target `action[6]`:** median minimum `action[6]` was `0.33` (small screwdriver) / `0.45` (glue stick) instead of `0.0`, teaching the live policy to stop closing `38–45%` open.

Applying [`vla/train/patch_v2_small_dataset.py`](patch_v2_small_dataset.py) produced a clean, balanced **182 small-object dataset (`96` small screwdriver + `86` small glue stick; `154` train / `28` strictly held-out val, `seed=42`, manifest [`v2-clean-182-manifest.json`](metrics/v2-clean-182-manifest.json))** with firm-clamp targets (`action[6] < 0.60 → 0.05` on `6,282` frames while leaving `observation.state[6]` untouched).

### 6.1 `v2` A100 Training Summary (`NVIDIA A100-SXM4-40GB`, `bf16`, Wrist-Only)

| Model | Architecture & Trainable Scope | Steps / Epochs | Batch / Aug | Duration | Final Train Loss | Held-Out Joint MAE (°) | Held-Out Gripper MAE | Close Acc (%) | Open Acc (%) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| *Run 4 (`v1b`) ref* | SmolVLA LoRA `r=16` (`3.4 MB`, unpatched labels/targets) | 20,000 / 12.19 | `bs=8`, no aug | `1h 53m` | `0.2180` | `2.426` *(10-st)* / `2.084` *(5-st)* | `0.1481` | **`4.2%`** | `100.0%` |
| **`SmolVLA-v2 Full-Expert`** | `lerobot/smolvla_base` Full Action Expert + State Proj (`~100M` trainable), wrist-only | **10,000 / 12.24** | `bs=16`, color/light aug | **`50m 25s`** (`3.31 st/s`) | **`0.1050`** *(unpadded `0.074`)* | **`1.552`** *(10-st)* / **`1.367`** *(5-st)* / **`1.299`** *(3-st)* | **`0.0375`** / **`0.0311`** | **`100.0%`** | **`100.0%`** |
| **`ACT-v2`** | LeRobot `ACTPolicy` (`51.58M`, end-to-end ResNet-18 + CVAE, class one-hot), wrist-only | **20,000 / 48.95** | `bs=32`, wrist-only | **`45m 04s`** (`7.39 st/s`) | **`0.0790`** *(L1 `0.078`, KLD `0.000`)* | **`2.064`** *(1-pass)* | **`0.0383`** | **`100.0%`** | **`100.0%`** |

### 6.2 Complete Edge-Optimization Evaluation (Same 28 Held-Out Episodes, 64 Stratified Samples)

Full machine-readable metrics and per-class breakdowns are stored in [`20261216-v2-a100-suite-comparison.json`](metrics/20261216-v2-a100-suite-comparison.json) and [`20261216-v2-a100-suite-comparison.md`](metrics/20261216-v2-a100-suite-comparison.md).

- **INT8 Mixed-Precision PTQ (`0` silent FP fallbacks):**
  - `SmolVLA-v2`: `297` INT8 layers / `102` FP16 layers → **`1197.7 → 649.4 MB` (`-45.8%`)**, `Joint MAE 1.552° → 1.570°` (`+0.018°`), **`100.0%` close & open acc**.
  - `ACT-v2`: `33` INT8 layers / `65` FP16 layers → **`206.5 → 110.0 MB` (`-46.7%`)**, `Joint MAE 2.064° → 2.066°` (`+0.002°`), **`100.0%` close & open acc**.
- **Structured FFN Pruning (`10%` / `20%`):**
  - `SmolVLA-v2` `10%` FFN pruning (`425.35M`, `-5.5%` params) retains **`1.925°` Joint MAE** and **`100.0%` close/open acc**; `20%` FFN pruning (`401.07M`, `-10.9%` params) collapses without KD (`12.861°` MAE, `0.0%` close acc).
  - `ACT-v2` `20%` FFN pruning (`48.31M`, `-6.3%` params, `118.6 MB` ONNX) preserves **`2.331°` Joint MAE**, **`100.0%` close acc**, and **`19.3 ms` (`52 Hz`)**.
- **Teacher→Student KD + Flow-Step Distillation:**
  - Rescues `20%`-pruned `SmolVLA-v2` from `12.861°` / `0.0%` close acc down to **`5.142°` Joint MAE / `87.5%` close acc** (5-step) and cuts `val_teacher_mse` `2.2×` (`0.5668 → 0.2602`) and `val_vs_gt_mse` `-57%` (`0.0640 → 0.0277`).
  - Reducing denoising steps on full `SmolVLA-v2` (`10 → 5 → 3`) improves both speed (`779.5 → 463.2 → 348.7 ms` RTX4070) and held-out accuracy (**`1.552° → 1.367° → 1.299°`**, **`100.0%` close acc**).
- **Verified Static Opset-17 Jetson ONNX Exports:** All 4 bundles (`smolvla_v2_expert_onnx`, `smolvla_v2_pruned20_kd_onnx`, `act_v2_baseline_onnx`, `act_v2_pruned20_onnx`) passed PyTorch vs ORT parity (`finite=True`, `max_abs_err ≤ 1.2e-6`) and are deployable in one command via [`tools/friday/deploy_v2_to_jetson.py`](../../tools/friday/deploy_v2_to_jetson.py).

## 7. Reproducibility & Artifacts

- **Training notebooks:**
  - **`v2` A100 Suite (Full-Expert SmolVLA + ACT-v2 + Pruning/INT8/KD/ONNX):** [`vla/train/Numbat_VLA_v2_A100_Suite.ipynb`](Numbat_VLA_v2_A100_Suite.ipynb)
  - Front wrist-only 20k (auto A100/L4/T4): [`vla/train/Numbat_SmolVLA_Front_WristOnly_182.ipynb`](Numbat_SmolVLA_Front_WristOnly_182.ipynb)
  - Wrist-only direct 5k: [`vla/train/Numbat_SmolVLA_WristOnly_5k.ipynb`](Numbat_SmolVLA_WristOnly_5k.ipynb)
  - Full 4-class 10k: [`vla/train/Numbat_SmolVLA_Pick_Full_10k.ipynb`](Numbat_SmolVLA_Pick_Full_10k.ipynb)
- **Metrics & screening manifests:**
  - Front wrist-only 20k: [`vla/train/metrics/20261215-193847-front-wrist-20k-metrics.json`](metrics/20261215-193847-front-wrist-20k-metrics.json), [`vla/train/metrics/20261215-193847-front-wrist-20k-manifest.json`](metrics/20261215-193847-front-wrist-20k-manifest.json)
  - Wrist-only 5k: [`vla/train/metrics/20261215-105208-wrist-5k-metrics.json`](metrics/20261215-105208-wrist-5k-metrics.json), [`vla/train/metrics/20261215-105208-wrist-5k-manifest.json`](metrics/20261215-105208-wrist-5k-manifest.json)
  - Full 4-class 10k: [`vla/train/metrics/20261214-193151-10k-metrics.json`](metrics/20261214-193151-10k-metrics.json), [`vla/train/metrics/20261214-193151-10k-manifest.json`](metrics/20261214-193151-10k-manifest.json)
- **Private Google Drive bundles & checkpoints:**
  - `MyDrive/Numbat/runs/20261215-193847-front-wrist-20k/train/checkpoints/{001000..020000}` and `exports/step001000.zip..step020000.zip`
  - `MyDrive/Numbat/numbat-wrist-direct-92-input.zip` and `MyDrive/Numbat/runs/20261215-105208-wrist-5k/wrist_5k/checkpoints/{001000..005000}`
  - `MyDrive/Numbat/numbat-full-330-input.zip` and `MyDrive/Numbat/runs/20261214-193151-10k/full_10k/checkpoints/{001000..010000}`
- **GitHub Releases (SHA256):**
  - Front wrist-only 20k (`vla-pick-front-wrist-20k-20261215`):
    - LoRA step 20k: `smolvla-front-wrist-182-20261215-193847-front-wrist-20k-step020000.zip` (`ba0db5be1e2bc384b2800f2cfc553a111703407d3c6ddcd4727a9b59d9c903f7`)
    - LoRA step 18k: `smolvla-front-wrist-182-20261215-193847-front-wrist-20k-step018000.zip` (`39b377d140b2620e46769f8d223c8a61a0d545169a78fc1d4f224029f67f9f18`)
    - LoRA step 15k: `smolvla-front-wrist-182-20261215-193847-front-wrist-20k-step015000.zip` (`482797785302facb8fd0b45b6bcfeebb74125f401d64213420b6fb0b95fe2dfe`)
    - Jetson direct opset-17 ONNX assets (step 20k, `onnx_sha256.txt` included):
      - `vlm_prefix.onnx` (`6fffd7c889348e98033069d5dc84436da22e4c34795b89e83bedee5d66eef635`)
      - `denoise_step.onnx` (`36cf189eda0d261b8894f6b4b370b66f73bc5581dc5f9b30977a3b2a8a0de2a6`)
      - `ref_io.npz` (`72d802fee78977889c0266c1e868005618add9ac99326814c9d3692c144a3c30`)
      - plus `prompts.json`, `export_meta.json`, `build_trt_engines.sh`
  - Wrist-only direct 5k: `vla-pick-wrist-5k-20261215` / `smolvla-pick-wrist-92-20261215-105208-wrist-5k-step005000.zip` (`529e738facd946e094c614396b8cbdf42a812c6065ed0e1b7172e5d3ceb35ca8`)
  - Full 4-class 10k: `vla-pick-full-10k-20261214` / `smolvla-pick-full-4class-20261214-193151-step010000.zip` (`a81966e5ae6b42a724c9e73a5165653a4b455fcaf114e851f606c4cfcb5f00a6`)
  - 2-class 1k pilot: `vla-pick-pilot-20261214` / `smolvla-pick-pilot-20261214-105409-step001000.zip` (`eafd5b8d73d003d044975cc07fedbcc961e21c6735421189cc5ba4f07dee7e89`)
- **Robot inference guide:** [`vla/policy/README.md`](../policy/README.md)
