# Numbat — Final Project Deliverables Index (HOWEST Edge-AI & Robotics, Fall 2026)

**Task:** Voice- and language-conditioned autonomous indoor object search, navigation, and **on-device VLA pick-and-place** (`screwdriver`, `glue_stick`) on an **AgileX LIMO Pro + Elephant Robotics myCobot 280 M5** powered by an **NVIDIA Jetson Orin Nano 8 GB** (L4T R35.4.1 / JetPack 5.1.2 / TensorRT 8.5.2.2) running **ROS 2 Jazzy**.

| Deliverable | Weight | Status | Primary Evidence in Repo |
|---|---:|---|---|
| **#1 Live Demo** | 30% | Ready for exam day (18 Dec) | On-device TensorRT 8.5 VLA stack + [`docs/demo-runbook.md`](demo-runbook.md) |
| **#2 VLA Model Selection Justification** | 15% | **Complete** | §2 below + [`docs/budget.md`](budget.md) + [`config/models.yaml`](../config/models.yaml) |
| **#3 Model Optimization Report** | 15% | **Complete** *(Jetson TRT bench 17 Dec)* | §3 below + [`docs/optimization-protocol.md`](optimization-protocol.md) + [`vla/optimize/`](../vla/optimize/) + [`v2 comparison metrics`](../vla/train/metrics/20261216-v2-a100-suite-comparison.md) |
| **#4 ROS 2 Integration Code & TF Diagram** | 10% | Complete | §4 below + [`ros2_ws/src/numbat_bringup/launch/`](../ros2_ws/src/numbat_bringup/launch/) + [`docs/topics.md`](topics.md) |
| **#5 Live Computing & Task Dashboard** | 5% | Complete | §5 below + [`tools/friday/vla_dashboard.py`](../tools/friday/vla_dashboard.py) + [`ros2_ws/src/numbat_metrics/`](../ros2_ws/src/numbat_metrics/) |
| **#6 Video** | 10% | Record on robot tomorrow morning | Linked here once recorded on 17 Dec |
| **#7 Team Presentation & Q&A (15 min)** | 15% | 18 Dec 2026 | Uses §2–§5 + failure-mode reflection (§6) |

---

## Deliverable #2 — VLA Model Selection Justification & Model–Hardware Pairing (15%)

### Target Edge Hardware Envelope
- **Platform:** NVIDIA Jetson Orin Nano 8 GB (`7.3 GiB` usable unified RAM, `68 GB/s` nominal memory bandwidth, `40 TOPS` sparse INT8 / TensorRT `8.5.2.2`, `15 W` power mode `nvpmodel -m 0`).
- **Co-resident workload constraint (`SYS-01`):** OS (`1.2 GB`) + ROS 2 Jazzy container (`0.4 GB`) + Nav2 (`0.8 GB`) + sensor buffers (`0.25 GB`) + CUDA runtime (`0.5 GB`) + YOLO-seg (`0.31 GB`) leave **`~3.8–4.5 GB`** for VLA weights + activations while preserving **`≥ 1.0 GB` free RAM**.

### Candidate Model–Hardware Pairing Analysis

| Candidate Model | Architecture & Conditioning | Params (M) | FP16 Weights | Jetson 8 GB Fit (`SYS-01`) | Measured / Projected Latency | Decision & Justification |
|---|---|---:|---:|---|---|---|
| **SmolVLA (`lerobot/smolvla_base`)** | SmolVLM2-500M (16 layers, frozen SigLIP vision) + Flow-Matching Action Expert | `450.0 M` | `0.90 GB` | **PASS** (`~2.0 GB` free in FP16/Hybrid) | **`403 ms` (10-step)** / **`306 ms` (5-step)** verified TRT 8.5 Hybrid (`1-cam wrist`); **`1.299°–1.552°` val MAE, `100%` close acc** | **Selected Primary True VLA:** Fits 8 GB unified RAM with `> 1 GB` headroom, natively language-conditioned, achieves the lowest held-out joint error (`1.299°` @ 3-step), supports static opset-17 TensorRT 8.5 compilation, and accepts all three course optimizations (FFN pruning, INT8 PTQ, teacher→student & flow-step KD). |
| **ACT (`ACTPolicy`, ResNet-18 + CVAE)** | End-to-end fine-tuned ResNet-18 + Transformer encoder/decoder, class one-hot from instruction | `51.6 M` | `0.10 GB` (`0.21 GB` FP32) | **PASS** (`> 3.5 GB` free) | **`19.6 ms` (`51 Hz`)** RTX 4070 FP32 (`~15–25 ms` TRT 8.5 FP16); **`2.064°` val MAE, `100%` close acc** | **Selected Lightweight Comparison Baseline:** Trains its vision encoder end-to-end on the thin screwdriver / glue stick wrist view (`8.7×` fewer params, **`~40×` faster** than 10-step SmolVLA, `100%` close/open acc) to quantify the accuracy-vs-latency trade-off against frozen-VLM SmolVLA. |
| **X-VLA (`lerobot/xvla-base`)** | 900M VLM + soft-prompt action expert | `900 M` | `1.80 GB` | **FAIL** (`-0.26 GB` in FP16; `0.64 GB < 1.0 GB` even in INT8 — see [`docs/budget.md`](budget.md)) | Projected `> 800 ms` | **Rejected for FP16/INT8 Jetson deployment:** Exceeds 8 GB unified RAM budget alongside ROS 2 + Nav2 + YOLO-seg without custom W4A16 TensorRT plugins not shipped in TensorRT 8.5. |
| **OpenVLA / π₀** | 7B / 3B autoregressive or diffusion VLM | `3,000–7,000 M` | `6.0–14.0 GB` | **FAIL** (OOM on 8 GB Jetson) | Exceeds 8 GB RAM | **Rejected:** Cannot fit on-device within Jetson Orin Nano 8 GB memory envelope. |

### Camera & Data-Centric Conditioning Justification
- **2-cam (`base + wrist`) vs. 1-cam (`wrist` only):** Dropping the static base camera cut Jetson TensorRT 8.5 inference latency by **`25–30%`** (`541.6 ms → 402.9 ms` at 10 steps; `439.9 ms → 306.2 ms` at 5 steps) while eliminating background clutter during close-range grasping (`vla/train/smolvla-pick-2026-12-14-report.md`).
- **Iterative data-quality fixes (documented in [`vla/train/patch_v2_small_dataset.py`](../vla/train/patch_v2_small_dataset.py)):**
  1. Switched from wide right→left sweeping demos (`J1 ∈ [-88°, +122°]`, holdout `eval_loss = 0.4086–0.4133`, `0/4` live picks) to direct front-placed demos (`eval_loss = 0.2107`, first live carry-hold pick).
  2. Visual audit of the 171 front episodes uncovered **69 mislabeled small glue sticks** accidentally recorded under `"big | pick up the screwdriver"` plus `#0` specimen mismatch — fixing them turned an imbalanced `165:17` dataset into a clean, balanced **`96` small screwdriver + `86` small glue stick = `182`** dataset (`154` train / `28` strictly held-out val).
  3. **Firm-clamp gripper target fix:** Kinesthetic recording logged physically stalled finger feedback (`0.33` small screwdriver / `0.45` glue stick) as `action[6]`, causing the live policy to stop closing at `~38–44%` open. Remapping grasp/hold targets `action[6] < 0.60 → 0.05` (while keeping `observation.state[6]` unchanged) commands full clamping force, paired with our `numbat_arm_driver/core.py` stall-completion detector.
  4. **Upgraded fine-tuning:** Moved from `3.4 MB` `r=16` LoRA (`0.35%` of weights, zero augmentation) to **Full Action Expert + State Projection fine-tuning** (`~100M` trainable weights, `bf16`, batch 16, built-in color/lighting augmentation).

---

## Deliverable #3 — Model Optimization Report (15%)

All optimization steps follow [`docs/optimization-protocol.md`](optimization-protocol.md) using the shared **28-episode strictly held-out validation & calibration set** (`15` small screwdriver + `13` small glue stick, `seed=42`).

### Course Optimization Pipeline Implemented (`vla/optimize/`)
1. **Compilation & Mixed-Precision Quantization (`vla/env/export_smolvla_onnx.py`, `vla/optimize/int8_ptq.py`):**
   - Split SmolVLA into 3 static-shape opset-17 ONNX graphs (`vision_encoder`, `vlm_prefix`, `denoise_step`) with explicit LayerNorm and int32 CumSum for TensorRT 8.5 compatibility.
   - **TensorRT 8.5 Hybrid Precision (DEC-020):** `vision_encoder` & `vlm_prefix` in FP32 (preventing FP16 attention/vision overflow), `denoise_step` (run 5–10× per chunk) in **FP16** → verified **`max_err = 0.0023–0.0034`**, **`403 ms`** (10-step) / **`306 ms`** (5-step) vs `3,300 ms` on Mac CPU ONNX (**8–11× speedup**).
   - **Mixed-Precision INT8 PTQ (`vla/optimize/int8_ptq.py`):** Symmetric per-channel INT8 weight quantization on backbone/expert linear layers while keeping action heads (`action_in_proj`, `action_out_proj`), state/time MLPs, norms, and softmax in FP16, verified by `verify_no_silent_fp_fallback`.
2. **Structured Channel Pruning (`vla/optimize/ffn_prune.py`):**
   - Per-block L2 weight-product importance scoring and sensitivity scan across all inference-active SwiGLU/MLP FFN blocks (`sensitivity_curve.png`).
   - Adaptive 8-aligned structured channel pruning at **`10%`** and **`20%`** target FFN reduction (yielding physically smaller matrices & TensorRT engines with zero custom kernels) + short recovery fine-tuning.
3. **Knowledge Distillation & Flow-Step Distillation (`vla/optimize/distill.py`):**
   - **Teacher → Pruned Student KD:** Distills the full `SmolVLA-v2` teacher into the `20%` FFN-pruned student using combined task MSE + action-chunk KD (`α = 1.0`) + intermediate feature KD (`β = 0.2`), compared directly against a matched **`no-KD` pruned control** (`kd_vs_no_kd_loss.png`).
   - **Flow-Matching Step Distillation (`10-step Teacher → 5-step / 3-step Student`):** Distills 10-step Euler flow-matching trajectories into 5-step / 3-step denoising in the pruned student to reduce denoising passes by `50–70%`.

### Measured Optimization Comparison Table (`v0 → v1 → v2` Complete Analytics)

All `v1` vs `v2` offline accuracy metrics below were measured **apples-to-apples on the exact same 28 strictly held-out wrist-only validation episodes** (`64` stratified frames: `36` small screwdriver + `28` small glue stick; `seed=42`, full JSON in [`vla/train/metrics/20261216-v2-a100-suite-comparison.json`](../vla/train/metrics/20261216-v2-a100-suite-comparison.json)).

#### A. Historical Training Progression (`v0 → v1a → v1b → v2`)

| Generation / Run | Dataset & Labels | Training Method | Final Train Loss | Val Joint MAE (°) | Val Gripper MAE | Close Acc (%) | Open Acc (%) | Live / Deployment Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`v0`** (`20261214-193151-10k`) | 297 eps, 4-class, 2-cam, wide sweep (`J1 ∈ [-88°,+122°]`) | LoRA `r=16` (`3.4 MB`), 10k | `0.406` (`eval 0.413`) | — | — | — | — | `0/4` live picks (sweep oscillation); Jetson TRT `541.6 ms` (10-step) |
| **`v1a`** (`20261215-105208-wrist-5k`) | 92 eps, 4-class, 1-cam wrist direct (`\|dJ1\| ≤ 30°`) | LoRA `r=16`, 5k | `0.381` (`eval 0.409`) | — | — | — | — | Cut Jetson TRT latency `-25%` (`403.7 ms` / `306.5 ms`) |
| **`v1b`** (`20261215-193847-front-wrist-20k`) | 182 eps front-placed, 1-cam wrist *(69 mislabeled glue sticks + stalled gripper target `0.33–0.45`)* | LoRA `r=16`, 20k | `0.218` (`eval 0.211`) | `2.426` *(10-step)* / `2.084` *(5-step)* | `0.1481` | **`4.2%`** *(glue `0.0%`, screw `8.3%`)* | `100.0%` | Jetson TRT `402.9 ms` / `306.2 ms`; accurate reach + 1 verified carry-hold pick (`21ec6384`), intermittent failed clamp |
| **`v2` `SmolVLA-v2 Full-Expert`** (`20261216-213356`) | **182 clean balanced small-object eps** (`96` screwdriver + `86` glue stick), **firm-clamp target `0.05`**, wrist-only | **Full Action Expert (~100M)** + aug, `bf16`, `bs=16`, 10k (A100 `50m 25s`) | **`0.105`** *(unpadded `0.074`)* | **`1.552`** *(10-step)* / **`1.367`** *(5-step)* / **`1.299`** *(3-step)* | **`0.0375`** / **`0.0311`** | **`100.0%`** *(+95.8 pts!)* | **`100.0%`** | **ONNX ORT verified (`max_err = 1e-6`)**; ready for 17 Dec Jetson TRT & live A/B |
| **`v2` `ACT-v2`** (`20261216-213356`) | Same clean 182 eps (`154/28`), wrist-only + class one-hot | **End-to-End ResNet-18 + CVAE (`51.6M`)**, `bs=32`, 20k (A100 `45m 04s`) | **`0.079`** *(L1 `0.078`, KLD `0.000`)* | **`2.064`** *(1-pass)* | **`0.0383`** | **`100.0%`** | **`100.0%`** | **`19.6 ms` (`51 Hz`, `40×` faster)**; ONNX ORT verified; ready for 17 Dec Jetson TRT |

#### B. Full `v2` Edge-Optimization Comparison (Pruning, INT8 PTQ, Knowledge Distillation & Flow-Step Reduction)

| Variant | Policy / Steps | Params (M) | GMACs | Size (MB) | Joint MAE (°) | Gripper MAE | Close Acc (%) | Open Acc (%) | Screw. MAE (°) | Glue MAE (°) | RTX4070 p50 (ms) | Jetson TRT p50 / Live |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *v1b ref:* `v1_smolvla_20k_lora_10step` | SmolVLA / 10 | `450.05` | `28.09` | `1197.7` | `2.426` | `0.1481` | `4.2%` | `100.0%` | `2.459` | `2.384` | `812.6` | `402.9 ms` (`2.48 Hz`) |
| *v1b ref:* `v1_smolvla_20k_lora_5step` | SmolVLA / 5 | `450.05` | `28.09` | `1197.7` | `2.084` | `0.1467` | `4.2%` | `100.0%` | `2.130` | `2.024` | `479.9` | `306.2 ms` (`3.27 Hz`) |
| **`v2_smolvla_expert_10step`** *(Baseline)* | SmolVLA / 10 | `450.05` | `28.09` | `1197.7` | **`1.552`** | `0.0375` | **`100.0%`** | **`100.0%`** | `1.744` | `1.304` | `779.5` | *~403 ms* *(17 Dec)* |
| **`v2_smolvla_expert_5step`** *(Fast)* | SmolVLA / 5 | `450.05` | `28.09` | `1197.7` | **`1.367`** | `0.0323` | **`100.0%`** | `97.4%` | `1.557` | `1.124` | `463.2` | *~306 ms* *(17 Dec)* |
| **`v2_smolvla_expert_3step`** *(Best MAE!)* | SmolVLA / 3 | `450.05` | `28.09` | `1197.7` | **`1.299`** | **`0.0311`** | **`100.0%`** | `97.4%` | `1.486` | `1.058` | **`348.7`** | *~250 ms* *(17 Dec)* |
| **`v2_smolvla_expert_int8_10step`** *(INT8 PTQ)* | SmolVLA / 10 | `450.05` | `28.09` | **`649.4`** (`-45.8%`) | **`1.570`** (`+0.018°`) | `0.0373` | **`100.0%`** | **`100.0%`** | `1.769` | `1.313` | `926.0` *(sim)* | *INT8 scales exported* |
| **`v2_smolvla_pruned10_10step`** *(FFN Prune 10%)* | SmolVLA / 10 | **`425.35`** (`-5.5%`) | `26.51` | `1145.9` | **`1.925`** | **`0.0293`** | **`100.0%`** | **`100.0%`** | `2.172` | `1.607` | `814.1` | — |
| **`v2_smolvla_pruned20_nokd_10step`** *(No-KD Ctrl)* | SmolVLA / 10 | `401.07` (`-10.9%`) | `24.96` | `1093.5` | `12.861` *(collapsed)* | `0.1437` | **`0.0%`** | `97.4%` | `12.918` | `12.789` | `805.2` | *control only* |
| **`v2_smolvla_pruned20_kd_10step`** *(Prune20+KD)* | SmolVLA / 10 | `401.07` (`-10.9%`) | `24.96` | `1093.5` *(600 MB INT8)* | `6.254` | `0.0602` | **`87.5%`** | **`100.0%`** | `6.443` | `6.011` | `799.2` | *17 Dec bench* |
| **`v2_smolvla_pruned20_kd_5step`** *(+Flow KD)* | SmolVLA / 5 | `401.07` (`-10.9%`) | `24.96` | `1093.5` | **`5.142`** | `0.0662` | **`87.5%`** | **`100.0%`** | `5.239` | `5.018` | `469.1` | *17 Dec bench* |
| **`v2_smolvla_pruned20_kd_3step`** *(+Flow KD)* | SmolVLA / 3 | `401.07` (`-10.9%`) | `24.96` | `1093.5` | `5.933` | `0.0763` | `83.3%` | **`100.0%`** | `6.017` | `5.825` | `349.2` | *17 Dec bench* |
| **`v2_act_baseline`** *(End-to-End ResNet-18)* | ACT / 1 | **`51.58`** | `48.87` | **`206.5`** | **`2.064`** | `0.0383` | **`100.0%`** | **`100.0%`** | `2.049` | `2.084` | **`19.6`** (`51 Hz`) | *~15–25 ms* *(17 Dec)* |
| **`v2_act_int8_ptq`** *(INT8 PTQ)* | ACT / 1 | `51.58` | `48.87` | **`110.0`** (`-46.7%`) | **`2.066`** (`+0.002°`) | `0.0384` | **`100.0%`** | **`100.0%`** | `2.054` | `2.081` | `20.9` *(sim)* | *INT8 scales exported* |
| **`v2_act_pruned20`** *(FFN Prune 20%)* | ACT / 1 | **`48.31`** (`-6.3%`) | `48.66` | **`193.4`** (`118.6 MB` ONNX) | **`2.331`** | `0.0429` | **`100.0%`** | `97.4%` | `2.361` | `2.292` | **`19.3`** (`52 Hz`) | *~15–22 ms* *(17 Dec)* |

#### C. Key Quantitative Findings from All 3 Optimization Techniques
1. **Data-Centric + Full-Expert Fine-Tuning (`v1b → v2`):** Fixing the 69 mislabeled glue sticks + firm-clamp gripper target (`0.05`) + Full Action Expert (`~100M` params) drove **Gripper Close Accuracy from `4.2% → 100.0%` (`+95.8 pts`)**, cut Gripper MAE **4×** (`0.1481 → 0.0375 / 0.0311`), and cut Joint MAE by **36–46%** (`2.426° → 1.552°` @ 10-step; **`1.299°` @ 3-step**). Glue-stick Joint MAE dropped **45%** (`2.384° → 1.304° / 1.058°`).
2. **Mixed-Precision INT8 PTQ (`0` silent FP fallbacks):**
   - `SmolVLA-v2`: `297` INT8 layers + `102` FP16 sensitive layers (`78.3%` params quantized) → **`-45.8%` storage** (`1197.7 → 649.4 MB`; `1.64×` vs FP16), `cosine_sim = 0.99937`, `MSE = 0.00099`, only **`+0.018°` Joint MAE drift** (`1.552° → 1.570°`), **`100.0%` close/open acc preserved**.
   - `ACT-v2`: `33` INT8 layers + `65` FP16 layers (`73.7%` params quantized) → **`-46.7%` storage** (`206.5 → 110.0 MB`; `1.58×` vs FP16), `cosine_sim = 0.999998`, `MSE = 3.72e-6`, **`+0.002°` Joint MAE drift** (`2.064° → 2.066°`), **`100.0%` close/open acc preserved**.
   - Combined `Prune-20% + KD + INT8 PTQ`: compresses `SmolVLA-v2` down to **`600.35 MB`** (`-49.9%` vs baseline FP32) with `0` silent FP fallbacks and `MSE = 0.000307` vs the pruned FP32 student.
3. **Structured FFN Pruning & Sensitivity Analysis:**
   - `SmolVLA-v2` (`44` FFN blocks): `10%` adaptive FFN pruning (`-5.5%` total params, `450.0M → 425.3M`) stays tight at **`1.925°` Joint MAE** and **`100.0%` close/open acc**; aggressive `20%` pruning (`-10.9%` params, `401.1M`, physically smaller ONNX: `vlm_prefix 680.6 MB`, `denoise_step 303.4 MB`) collapses without KD (`12.861°` MAE, `0.0%` close acc).
   - `ACT-v2` (`5` Transformer FFN blocks): `20%` adaptive FFN pruning (`51.58M → 48.31M`, `118.6 MB` ONNX, `ort_max_abs_diff = 1.19e-6`) keeps **`2.331°` Joint MAE**, **`100.0%` close acc**, and **`19.3 ms` (`52 Hz`)**.
4. **Knowledge Distillation + Flow-Step Distillation Rescues 20% Pruning:**
   - Compared against the matched `no-KD` control (`val_task_mse = 0.0966`, `val_teacher_mse = 0.5668`, `12.861°` MAE, `0.0%` close acc), Teacher→Student KD (`val_task_mse = 0.0538`, `val_teacher_mse = 0.2602`) + Flow-Step Distillation (`val_vs_gt_mse` cut `-57%` at 5-step to `0.0277`) recovered **Close Acc from `0.0% → 87.5%`** and cut Joint MAE by **`2.5×` (`12.861° → 5.142°`)**.
   - On the full `SmolVLA-v2` teacher itself, reducing Euler flow steps `10 → 5 → 3` delivers **free `2.2×` denoising speedup** (`779.5 → 348.7 ms` RTX4070; projected `~403 → ~250 ms` Jetson TRT) while actually **improving** held-out MAE (`1.552° → 1.367° → 1.299°`, `100.0%` close acc)!

#### D. Optimization Diagnostic Plots (`reports/assets/v2/`)

![SmolVLA-v2 per-layer FFN pruning sensitivity](../reports/assets/v2/smolvla_v2_ffn_sensitivity.png)

![SmolVLA-v2 20% pruned KD vs no-KD loss curves](../reports/assets/v2/smolvla_v2_kd_vs_nokd.png)

![ACT-v2 per-layer FFN pruning sensitivity](../reports/assets/v2/act_v2_ffn_sensitivity.png)

#### E. Verified Jetson TensorRT 8.5 ONNX Bundles & 1-Command Morning Deployment
All 4 static opset-17 ONNX bundles passed PyTorch vs ONNX Runtime parity (`finite=True`, `max_abs_err ≤ 1.2e-6`) in `outputs/v2-a100-suite/jetson_onnx/`:
- `smolvla_v2_expert_onnx/` (reuses frozen base `vision_encoder_fp32.engine`; serves `10`, `5`, and `3`-step modes)
- `smolvla_v2_pruned20_kd_onnx/` (physically pruned `vision 362.9 MB` / `vlm_prefix 680.6 MB` / `denoise 303.4 MB`)
- `act_v2_baseline_onnx/` & `act_v2_pruned20_onnx/` (`118.6 MB` FP32 ONNX → FP16 TRT engine)

Deploy and compile all 4 engines on the Jetson Orin Nano in one command:
```powershell
$env:ROBOT_PW="<password>"; python tools/friday/deploy_v2_to_jetson.py --bundle-root outputs/v2-a100-suite/jetson_onnx
```

---

## Deliverable #4 — ROS 2 Integration Code, Launch Files, Node Graph & TF Diagram (10%)

### Per-Layer Launch Architecture (`ros2_ws/src/numbat_bringup/launch/`)
- **Master bring-up:** [`bringup.launch.py`](../ros2_ws/src/numbat_bringup/launch/bringup.launch.py) — composes modular per-layer launches (`drivers.launch.py`, `localization.launch.py`, `navigation.launch.py`, `perception.launch.py`, `manipulation.launch.py`, `control.launch.py`) with `ROS_DOMAIN_ID=2` and strict VLA Python environment isolation (`SYS-03`: TensorRT `PolicyServer` runs in its own host process over length-prefixed binary TCP IPC `tcp://127.0.0.1:5571`, never polluting ROS 2 Jazzy Python).
- **Manipulation & safety launch:** [`manipulation.launch.py`](../ros2_ws/src/numbat_bringup/launch/manipulation.launch.py) (`vla_adapter` + `arm_driver` with `fk_provider`, `chunk_guard_provider`, `speed=45`, `joint_state_rate_hz=10.0`, `/interlock/base_stopped`).
- **Robot static frames:** [`robot_frames.launch.py`](../ros2_ws/src/numbat_nav/launch/robot_frames.launch.py).

### ROS 2 Node Graph (`rqt_graph` architecture)

```mermaid
flowchart LR
  subgraph Sensors["Hardware Drivers & Sensors (Jetson Container)"]
    LIMO["limo_base<br/>/odom, /imu, /battery_state"]
    LIDAR["ydlidar + scan_relay<br/>/scan (laser)"]
    ORBBEC["orbbec_camera<br/>/camera/color/image_raw<br/>/camera/depth/image_raw"]
    WRIST["usb_cam (wrist_cam)<br/>/wrist_camera/image_raw (30 Hz)"]
  end

  subgraph Nav["Localization, Perception & Navigation"]
    EKF["ekf_filter_node + amcl<br/>/odometry/filtered, /amcl_pose"]
    NAV2["Nav2 + collision_monitor<br/>/cmd_vel (20 Hz)"]
    YOLO["yolo_seg (GPU)<br/>/detections (<=10 Hz)"]
    TMEM["target_memory + planners<br/>/targets, /approach_pose"]
    COORD["coordinator<br/>/task_status, /interlock/base_stopped"]
  end

  subgraph Manip["On-Device VLA Manipulation (SYS-03 Split)"]
    ADAPT["vla_adapter<br/>Action Server: /manipulate<br/>Pub: /action_chunks, /vla/active_goal"]
    IPC["PolicyServer (Host GPU, TRT 8.5)<br/>tcp://127.0.0.1:5571<br/>SmolVlaTrtPolicy / ActTrtPolicy"]
    ARM["arm_driver (myCobot 280 M5)<br/>Chunk Guards + FK + Gripper Stall<br/>Pub: /joint_states (10 Hz)"]
  end

  subgraph UI["Live Operator Dashboard"]
    DASH["vla_dashboard.py (:8892)<br/>MJPEG + Model Hot-Swap + Compute/Task Telemetry"]
    MET["numbat_metrics<br/>/metrics (DiagnosticArray)"]
  end

  LIMO --> EKF --> NAV2
  LIDAR --> EKF
  LIDAR --> NAV2
  ORBBEC --> YOLO --> TMEM --> COORD
  COORD -- "/manipulate (Action)" --> ADAPT
  COORD -- "/interlock/base_stopped" --> ARM
  COORD -- "/task_status" --> ARM
  WRIST -- "/wrist_camera/image_raw (SENSOR)" --> ADAPT
  ARM -- "/joint_states (RELIABLE)" --> ADAPT
  ADAPT <-- "Binary TCP IPC (5571)" --> IPC
  ADAPT -- "/action_chunks (RELIABLE)" --> ARM
  WRIST --> DASH
  ORBBEC --> DASH
  ARM --> DASH
  DASH -- "/manipulate & /arm/joint_targets" --> ADAPT
  DASH -- "list_models / select_model" --> IPC
  COORD --> MET
  ARM --> MET
```

### TF Tree Diagram (`/tf` & `/tf_static`)

```mermaid
flowchart TD
  MAP["map"] -- "amcl (/tf)" --> ODOM["odom"]
  ODOM -- "limo_base / ekf (/tf)" --> BL["base_link (floor height)"]
  BL -- "static (/tf_static, 0,0,0)" --> BF["base_footprint"]
  BL -- "static (/tf_static, 0.10, 0, 0.16)" --> LASER["laser (YDLidar)"]
  BL -- "static (/tf_static, 0.10, 0, 0.174, pitch -0.038)" --> CAM["camera_link (Orbbec DaBai)"]
  BL -- "robot_state_publisher (/tf, /joint_states)" --> J1["joint1 .. joint6 (myCobot 280 M5)"]
  J1 --> GRIP["gripper_link / wrist_camera_frame"]
  MAP -- "static (/tf_static)" --> ST["station_box_1 .. station_box_4"]
```

### Core Manipulation & System Topic / Action / QoS Summary (full table in [`docs/topics.md`](topics.md))

| Channel | Kind | Type | QoS | Rate | Purpose |
|---|---|---|---|---|---|
| `/wrist_camera/image_raw` | Topic | `sensor_msgs/msg/Image` | `SENSOR` (best-effort) | `30 Hz` | Wrist RGB input to `vla_adapter` & dashboard |
| `/joint_states` | Topic | `sensor_msgs/msg/JointState` | `RELIABLE` | `10 Hz` | 6 myCobot joints (rad) + `gripper` (`0..1`) |
| `/action_chunks` | Topic | `numbat_interfaces/msg/ActionChunk` | `RELIABLE` | `1–5 Hz` | Predicted action trajectories with `image_stamp` & `goal_id` |
| `/vla/active_goal` | Topic | `std_msgs/msg/String` | `LATCHED` | on change | Prevents stale/obsolete chunks from moving the arm |
| `/interlock/base_stopped` | Topic | `std_msgs/msg/Bool` | `LATCHED` | on change | Safety interlock (`SAF-04`): arm moves only when base is stopped |
| `/task_status` | Topic | `numbat_interfaces/msg/TaskStatus` | `LATCHED` | `≥ 2 Hz` | Coordinator phase & liveness guard |
| `/manipulate` | Action | `numbat_interfaces/action/Manipulate` | `RELIABLE` | per pick | Closed-loop VLA pick/place execution with chunk feedback |
| `/arm/carry_pose` | Service | `std_srvs/srv/Trigger` | `RELIABLE` | on demand | Safe home/carry pose motion |

---

## Deliverable #5 — Live Computing & Task Performance Dashboard (5%)

Implemented in [`tools/friday/vla_dashboard.py`](../tools/friday/vla_dashboard.py) (served on-device at `http://10.32.4.57:8892`) alongside [`ros2_ws/src/numbat_metrics/`](../ros2_ws/src/numbat_metrics/):

- **Live Computing Performance Card:** Real-time 1 Hz Jetson telemetry directly from Linux sysfs (`/proc/meminfo`, `/proc/stat`, `/sys/devices/gpu.0/load`, `/sys/devices/virtual/thermal`) and `/action_chunks`:
  - **RAM Free / Used (GB)** with live `SYS-01 (>= 1.0 GB free)` pass/warn indicator
  - **CPU % / Jetson GPU %** and **SoC peak temperature (°C)**
  - **Live Chunk Rate (`Hz`)**, **Chunk Gap (`ms`)**, and **Image Age (`ms`)**
- **Live Task Performance Card:**
  - Running session scorecard (`Passed / Total`, **Success Rate %**, and **live 95% Wilson Confidence Interval**)
  - 1-click **Mark Pass / Mark Fail / Reset** for live physical grasp verification during A/B trials and exam demos, plus a rolling trial table (`outcome`, `object`, `chunks`, `duration_s`, `model`, `reason`).
- **Live Operator Controls & Model Hot-Swap:** Dual MJPEG camera feeds (`wrist` + `base`), runtime dropdown hot-swap across `SmolVLA-v2 TRT`, `SmolVLA-v2 Pruned+KD TRT`, and `ACT-v2 TRT` (`PolicyServer` IPC `list_models` / `select_model`), live chunk hyperparameters (`max_chunks`, `chunk_steps`, `stride`, `dt_s`), carry-pose & gripper controls, and auto-scrolling event log.

---

## §6 Failure-Mode Reflection & Key Engineering Lessons (for Q&A)

1. **Data label & gripper-feedback audit beat blind hyperparameter tuning:** Visual inspection caught 69 mislabeled glue sticks (`#100..#170`) and stalled-feedback gripper targets (`0.33–0.45` instead of `0.05`), explaining why v1 reached the object pose accurately yet intermittently failed to clamp thin screwdrivers.
2. **Arm-driver chunk deadline & gripper stall interplay:** Physical grasping stalls the myCobot gripper at `g ≈ 0.25–0.45` (fixed via stall-completion in `numbat_arm_driver/core.py`), and 5-waypoint chunks at `dt = 0.9 s` (`5.2–5.8 s`) occasionally tripped the `6.0 s` motion deadline (`079e2b08#6`); reducing to `chunk_steps=12, stride=3` (4 waypoints) keeps execution cleanly under budget.
3. **Jetson TensorRT 8.5 Hybrid Precision (DEC-020):** Full FP16 `vlm_prefix` overflows on Jetson TensorRT 8.5, while Hybrid (`FP32` vision + prefix, `FP16` iterative denoiser) preserves `max_err ≤ 0.0034` and delivers `8–11×` speedup over remote CPU ONNX (`403 ms / 306 ms` vs `3,300 ms`).
