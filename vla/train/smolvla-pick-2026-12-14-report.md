# SmolVLA Pick Training Report (2026-12-14)

Offline LoRA fine-tuning of `lerobot/smolvla_base` (LeRobot 0.7.0) on Numbat `kinesthetic_hybrid` pick demonstrations (`base` + `wrist` RGB cameras, 6 joints + gripper, recorded pick instructions).

> **Note:** Holdout `eval_loss` measures offline action-chunk imitation on held-out episodes (15% whole-episode split), not physical pick success on the robot.

## 1. Run Comparison

| Metric | Run 1 (`20261214-105409` Pilot) | Run 2 (`20261214-193151-10k` Full 4-Class) | Run 3 (`20261215-105208-wrist-5k` Wrist-Only Direct) |
|---|---|---|---|
| **GPU / Precision** | Tesla T4 (15360 MiB), `bf16` | NVIDIA A100, `bf16` | NVIDIA L4 (23034 MiB), `bf16` |
| **Duration** | ~3 h | **1 h 38 m 33 s** | **41 m 28 s** (`2.01 step/s`) |
| **Cameras** | `base` + `wrist` | `base` + `wrist` | **`wrist` only** |
| **Dataset Bundle** | `numbat-pilot-input.zip` | `numbat-full-330-input.zip` | `numbat-wrist-direct-92-input.zip` |
| **Classes** | 2 (`cube`, `glue_stick`) | **4 (`cube`, `glue_stick`, `screwdriver`, `eraser`)** | **4 (`cube`: 35, `glue_stick`: 20, `screwdriver`: 20, `eraser`: 17)** |
| **Episodes (accepted / screened)** | 180 / 188 | **297 / 330** | **92 / 297** (direct-approach, `max \|dJ1\| <= 30.0°`, no spin) |
| **Steps / Epochs** | 1,000 (~0.5 epochs) | **10,000 (4.25 epochs)** | **5,000 (8.20 epochs)** |
| **LoRA / Batch / Seed** | `r=16`, `alpha=16`, `bs=8`, `seed=1000` | `r=16`, `alpha=16`, `bs=8`, `seed=1000` | `r=16`, `alpha=16`, `bs=8`, `seed=1000` |
| **Eval Split / Freq** | `0.15`, every 100 steps | `0.15`, every 500 steps | `0.15`, every 250 steps |
| **Final Train Loss** | Not captured (no tee log) | **`0.4060`** (vs `0.6200` at step 1,000) | **`0.3810`** |
| **Final Holdout `eval_loss`** | Not captured (no tee log) | **`0.4133`** (vs `0.5903` at step 1,000 — **-30%**) | **`0.4151`** (best `0.4086` at step 4,000) |
| **Reload Verified** | Yes (`PeftModel`) | Yes (`PeftModel`) | Yes (`PeftModel`) |
| **GitHub Release** | [`vla-pick-pilot-20261214`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-pilot-20261214) | [`vla-pick-full-10k-20261214`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-full-10k-20261214) | [`vla-pick-wrist-5k-20261215`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-wrist-5k-20261215) |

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

## 5. Reproducibility & Artifacts

- **Training notebooks:**
  - Wrist-only direct 5k: [`vla/train/Numbat_SmolVLA_WristOnly_5k.ipynb`](Numbat_SmolVLA_WristOnly_5k.ipynb)
  - Full 4-class 10k: [`vla/train/Numbat_SmolVLA_Pick_Full_10k.ipynb`](Numbat_SmolVLA_Pick_Full_10k.ipynb)
- **Metrics & screening manifests:**
  - Wrist-only 5k: [`vla/train/metrics/20261215-105208-wrist-5k-metrics.json`](metrics/20261215-105208-wrist-5k-metrics.json), [`vla/train/metrics/20261215-105208-wrist-5k-manifest.json`](metrics/20261215-105208-wrist-5k-manifest.json)
  - Full 4-class 10k: [`vla/train/metrics/20261214-193151-10k-metrics.json`](metrics/20261214-193151-10k-metrics.json), [`vla/train/metrics/20261214-193151-10k-manifest.json`](metrics/20261214-193151-10k-manifest.json)
- **Private Google Drive bundles & checkpoints:**
  - `MyDrive/Numbat/numbat-wrist-direct-92-input.zip` and `MyDrive/Numbat/runs/20261215-105208-wrist-5k/wrist_5k/checkpoints/{001000..005000}`
  - `MyDrive/Numbat/numbat-full-330-input.zip` and `MyDrive/Numbat/runs/20261214-193151-10k/full_10k/checkpoints/{001000..010000}`
- **GitHub Releases (SHA256):**
  - Wrist-only direct 5k: `vla-pick-wrist-5k-20261215` / `smolvla-pick-wrist-92-20261215-105208-wrist-5k-step005000.zip` (`529e738facd946e094c614396b8cbdf42a812c6065ed0e1b7172e5d3ceb35ca8`)
  - Full 4-class 10k: `vla-pick-full-10k-20261214` / `smolvla-pick-full-4class-20261214-193151-step010000.zip` (`a81966e5ae6b42a724c9e73a5165653a4b455fcaf114e851f606c4cfcb5f00a6`)
  - 2-class 1k pilot: `vla-pick-pilot-20261214` / `smolvla-pick-pilot-20261214-105409-step001000.zip` (`eafd5b8d73d003d044975cc07fedbcc961e21c6735421189cc5ba4f07dee7e89`)
- **Robot inference guide:** [`vla/policy/README.md`](../policy/README.md)
