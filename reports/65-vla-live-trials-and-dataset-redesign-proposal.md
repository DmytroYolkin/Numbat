# #65 — Live VLA Rollout Evaluation, Web Dashboard, and Front-Placed Dataset Redesign Proposal

| Field | Value |
|---|---|
| Issue | #65 (affects #61, #63) |
| PR | TBD (interim) |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-15 |
| Status | interim |

## Report

**Goal / acceptance:** `VLA-01`..`VLA-06`, `SYS-01`, `SYS-03`, `G-05`, `G-08`, `DEC-010`, `DEC-019` — execute live closed-loop VLA pick trials on the real `LimoPro - cobot 1` hardware using the 10k-step 4-class SmolVLA checkpoint (`vla-pick-full-10k-20261214`, trained on 330 kinesthetic demos), deploy a live web dashboard for rapid model testing, diagnose pick failure modes, and formulate a redesigned data-collection and retraining proposal.
**Result:** fail (pick capture `0/4` live trials vs `VLA-01` pass mark `≥ 16/20` per class; end-to-end closed-loop ROS 2 + GPU `PolicyServer` + web dashboard infrastructure verified with `0` chunk rejections and `0` timeouts on the final cube run). Live grasping accuracy is fundamentally bottlenecked by (1) high visual-recognition and physical-grasping complexity of the small multi-specimen objects and (2) the previous **turn-right → sweep-left search** demonstration strategy (`J1 ∈ [-88°, +122°]`). A focused **200-episode** (`screwdriver` + `glue_stick`, extendable to **300 episodes** with `small_block`) **front-placed** dataset redesign is proposed below.

### What we did
- **Live robot VLA bring-up (`10.32.4.57`, `ROS_DOMAIN_ID=2`):**
  - Started `numbat-drivers` (LIMO base, YDLidar, Orbbec DaBai base camera `640×480` RGB8 @ `15 Hz`), `numbat-wrist-cam` (icSpring ET-S231 `/dev/video2`, `640×480` RGB8 @ `30 Hz`), and `numbat-vla-stack` (`numbat_arm_driver` + `numbat_vla_adapter`, guarded by `chunk_guard`, `fk_provider`, `workspace_box_m`, and `/interlock/base_stopped`).
  - Served the fine-tuned 4-class SmolVLA checkpoint (`vla-pick-full-10k-20261214`: `lerobot/smolvla_base`, LoRA `r=16`, `alpha=16`, `10,000` steps, `330` episodes, 2 cameras `base→camera1` + `wrist→camera2`, `freeze_vision_encoder=true`, `train_expert_only=true`, `num_steps=10`) on the laptop RTX 4070 over an SSH reverse tunnel (`127.0.0.1:5571`).
- **Built and deployed the live VLA Web Dashboard (`http://10.32.4.57:8892`):**
  - Added live model-switching IPC commands (`list_models`, `select_model`) to [`vla/policy/numbat_vla_policy/server.py`](../vla/policy/numbat_vla_policy/server.py) so GPU checkpoints (`smolvla-full-10k`, `smolvla-pilot-1k`, `dummy`) and chunk parameters (`chunk_steps`, `stride`, `dt_s`, `max_chunks`) can be swapped at runtime without restarting ROS containers.
  - Created [`tools/friday/vla_dashboard.py`](../tools/friday/vla_dashboard.py) providing dual live MJPEG camera feeds (wrist + base with FPS counters), model selection, **Go to Carry Pose** (open or keep gripper), manual gripper open/close, **Start / Cancel VLA Episode** with class presets and custom instructions, real-time 6-DoF joint + gripper telemetry, and live chunk/event logs.
- **Patched live execution issues found during trials:**
  - Tuned `arm_driver` + `vla_adapter` timing (`speed=45`, `joint_state_rate_hz=10 Hz`, `chunk_steps=24`, `stride=8`, `dt_s=0.9 s`, `request_ahead_s=0.0`, `max_chunks=5`) to eliminate serial deadline misses and stale queued chunks.
  - Patched `numbat_arm_driver/core.py` on the robot so gripper completion accepts a physical object stall (`< 0.03` gripper change over `0.35 s` once all 6 joints are within `3.0°`), fixing a `20 s` freeze whenever an object prevented the fingers from closing all the way to `0.0`.
- **Jetson TensorRT 8.5 on-device deployment (`DEC-020`, 2026-12-15 afternoon):**
  - Merged LoRA weights, exported static opset-17 ONNX graphs (verified `0.00000000` vision-encoder diff vs `lerobot/smolvla_base` and ORT `actions_max_err = 0.000002`), and compiled TensorRT 8.5 Hybrid engines (`vision_fp32 + prefix_fp32 + denoise_fp16`) directly on the Jetson Orin Nano for both **`vla-pick-full-10k-20261214`** (2-cam) and the newly released **`vla-pick-wrist-5k-20261215`** (1-cam wrist-only, 92 direct-approach episodes).
  - Updated [`smolvla_trt.py`](../vla/policy/numbat_vla_policy/smolvla_trt.py) (`stride`, `chunk_size`, `max_chunks` properties) and [`server.py`](../vla/policy/numbat_vla_policy/server.py) (`smolvla_trt` hot-swap + in-place `num_steps` switching) to serve all TensorRT models standalone on the Jetson (`tcp://127.0.0.1:5571`, zero laptop dependency).
  - Fixed a live `Auto-carry` race condition in [`vla_dashboard.py`](../tools/friday/vla_dashboard.py) exposed by Jetson TRT's `~465 ms` speed (skipping redundant carry moves when already at carry pose, and waiting `≥ 2.4 s` when moving so `arm_driver` is idle before chunk `#1` arrives).
- **Kinesthetic recorder upgrades & new front-placed dataset collection (`vla-front-dataset-20261215`):**
  - Updated [`vla/recording/kinesthetic_rec.py`](../vla/recording/kinesthetic_rec.py) to release **only arm joints `1–6`** (`release_servo(1..6)`) while actively keeping the gripper powered fully open (`set_gripper_value(100, 60)`, waiting for `gripper ≥ 0.90` before frame 0), and added built-in `/base.mjpg` and `/wrist.mjpg` live preview streams directly on port `8890`.
  - Archived the previous 330 wide-sweep episodes safely on the robot (`/home/agilex/recordings/demos-raw-20261214-330eps-sweep`) and recorded **171 clean front-placed episodes** (`15,151` frames, `0` bad/unexportable), archived and published to GitHub Release `vla-front-dataset-20261215` for training from home.

---

### Trials

#### 1. Live real-robot SmolVLA 10k 4-class rollout trials (2026-12-15)
| # | Trial / Goal ID | Instruction & Setup | Execution & Latency (RTX 4070 + SSH tunnel) | Physical Outcome & Observation |
|---|---|---|---|---|
| 1 | `963195f0` (CLI) | `"pick up the glue stick"`; `speed=25`, `js=15 Hz`, `chunk=50`, `stride=8`, `dt=0.8 s`, `max_chunks=12` | `12` chunks inferred; GPU `809.3–1277.5 ms`, overhead `217.6–337.3 ms`, image age `541–569 ms`; `5` chunks rejected (stale age `9.2–12.0 s` & `15 Hz` serial deadline misses) | **Fail.** Arm lowered (`J2: -15° → -91.2°`) and closed gripper (`0.93 → 0.36`), but `J1` oscillated widely (`+9.4° → -8.7° → +27.8° → +6.7° → -15.6° → +38.9°`) instead of locking onto the glue stick. |
| 2 | `654d15ea` (CLI) | `"pick up the screwdriver"`; tuned `speed=45`, `js=10 Hz`, `chunk=24`, `stride=8`, `dt=0.9 s`, `request_ahead_s=0.0`, `max_chunks=12` | `12` chunks inferred; GPU `861.1–1540.4 ms`, overhead `242.6–480.9 ms`, image age `538–597 ms`; **0 deadline misses** | **Fail.** Reached down (`J2=-91.7°`), closed gripper (`g=0.25`), and lifted back to carry (`J2=-9.8°`, `g=0.24`), but `arm_driver` froze `20 s × 2` waiting for `g → 0.0` (dropping chunks `#4–#7`, `#9–#10`) and `max_chunks=12` re-opened the gripper (`g=0.63`) at the end. |
| 3 | `4b822ee3` (Dashboard `:8892`) | `"pick up the screwdriver"`; patched gripper-stall completion, `max_chunks=5` | `5` chunks in `25.7 s`; GPU `805.2–1603.0 ms`, overhead `249.6–613.7 ms`, image age `539–569 ms` | **Fail.** Grasp still missed / stalled against the floor/handle (2 chunks hit the `20 s` joint-tolerance wait under contact friction). |
| 4 | `8b90112a` (Dashboard `:8892`) | `"pick up the cube"`; patched gripper-stall completion, `max_chunks=5` | `5` chunks in `29.2 s`; GPU `879.9–1558.3 ms`, warm overhead `247.8–822.6 ms`, image age `546–562 ms`; chunks completed in `4.2–7.7 s` (**0 rejections, 0 timeouts**) | **Fail.** Clean, smooth end-to-end execution through the dashboard, but trajectory alignment was not accurate enough to reliably pick up the `30 mm` cube. |

#### 2. Audit of existing 330-episode kinesthetic pick dataset (`/home/agilex/recordings/demos-raw/`)
| Class (recorded) | Episodes | Recorded Instruction | `J1` Range (deg) | `J1` Median (deg) | `J2` Median (deg) | Median Length (frames @ 10 Hz) |
|---|---:|---|---:|---:|---:|---:|
| `cube` (`small_block`) | 97 | `'pick up the cube'` *(mismatch with `config/objects.yaml`)* | `[-88, +122]` (`210°` span) | `+9°` | `-80°` | `65` (`6.5 s`) |
| `eraser` | 70 | `'pick up the eraser'` | `[-87, +106]` (`193°` span) | `+9°` | `-95°` | `84` (`8.4 s`) |
| `glue_stick` | 91 | `'pick up the glue stick'` | `[-66, +105]` (`171°` span) | `+9°` | `-60°` | `54` (`5.4 s`) |
| `screwdriver` | 72 | `'pick up the screwdriver'` | `[-77, +122]` (`199°` span) | `+12°` | `-106°` | `85` (`8.5 s`) |
| **Total** | **330** | **4 classes** | **`[-88, +122]`** | **`+9°..+12°`** | **`-60°..-106°`** | **`54–85` (`5.4–8.5 s`)** |

#### 3. Standalone Jetson Orin Nano TensorRT 8.5 Hybrid Benchmarks (2026-12-15)
| Checkpoint | Cameras | TRT Parity `max_err` (vs PyTorch) | GPU p50 (`num_steps=10`) | GPU p50 (`num_steps=5`) | Live Localhost RTT (incl. IPC) | Jetson Free RAM |
|---|---|---:|---:|---:|---:|---:|
| `vla-pick-full-10k-20261214` | 2 (`base + wrist`) | `0.00567` (finite) | `541.6 ms` (`539.7–544.2`) | `439.9 ms` (`437.5–444.9`) | `608.7 ms` (`5.3 ms` IPC) | `1.3 GiB` |
| `vla-pick-wrist-5k-20261215` | 1 (`wrist` only) | `0.00529` (finite) | **`403.7 ms`** (`401.7–408.8`) | **`306.5 ms`** (`302.1–309.5`) | **`443.0–479.1 ms`** (`3.8–9.6 ms` IPC) | `1.4 GiB` |

#### 4. Newly Recorded Front-Placed Dataset (`vla-front-dataset-20261215`, `session: front-20261215`)
| Class | Episodes | Frames | Median Length | `J1` Median Swing | `J1` Full Range | Start Gripper `g0` | End Gripper `gend` | Specimens (`train`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `screwdriver` | **164** | `14,576` | `87` (`68–123`) | **`12.1°`** *(5.2× tighter vs old `63°`)* | `[-12.8°, +41.3°]` | `0.93–0.98` | `0.17–0.45` | `big`: 72, `small`: 92 |
| `glue_stick` | **7** | `575` | `82` (`77–87`) | **`6.7°`** *(7.6× tighter vs old `51°`)* | `[+2.8°, +27.8°]` | `0.97–0.97` | `0.44–0.45` | `small`: 7 |
| **Total** | **171** | **`15,151`** | — | **Unimodal front-placed** | **`[-12.8°, +41.3°]`** | **`0.93–0.98`** | **`0.17–0.45`** | **0 bad / 0 pending** |

#### 5. Retrained Front-Placed Wrist-Only 20k Model (`20261215-193847-front-wrist-20k`, A100)
- **Merged & screened training set:** Combined the `171` new front-placed episodes with `21` additional direct episodes (`numbat-small-screwdriver-gluestick-direct-21-input.zip`) → **182 clean episodes (`15,482` frames)** accepted (`165 screwdriver`: 70 big + 95 small; `17 glue_stick` small; `10` single-frame encoder/wrap glitches excluded), packaged as `numbat-front-wrist-192-input.zip` (`423.5 MB`) on [`vla-front-dataset-20261215`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-front-dataset-20261215).
- **Training (`NVIDIA A100-SXM4-40GB`, `bf16`, `1h 53m 19s`, `12.19` epochs, 1 camera wrist-only, `empty_cameras=2`, checkpoints saved every `1k` steps):**
  - Final `train_loss = 0.218`, final holdout `eval_loss = 0.2109`, best `eval_loss = 0.2107` at step `17,500` (**~49% lower holdout loss** than the prior `0.4086–0.4133` runs, zero overfitting).
- **Post-processing & ONNX export:** Merged `step020000` LoRA (`vision_encoder` diff vs `smolvla_base` = `0.00000000`), exported static opset-17 ONNX graphs (`vlm_prefix.onnx`, `denoise_step.onnx`, `prompts.json`, `export_meta.json`, `ref_io.npz`, `build_trt_engines.sh`) with ONNX Runtime parity **`actions_max_abs_err = 0.000001`** (`finite=True`), and published both per-1k LoRA zips and the Jetson ONNX tar to GitHub Release [`vla-pick-front-wrist-20k-20261215`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-front-wrist-20k-20261215).

---

### Root-Cause Diagnosis: Why Live Grasping Failed

1. **The target objects are very complicated to recognise visually and very complex to grab physically:**
   - **Visual recognition difficulty:** All four classes are small, low-profile, multi-specimen objects (`DEC-019`) lying on a speckled, glare-prone lab floor under overhead shadows, while SmolVLA's vision backbone is **frozen** during LoRA training (`freeze_vision_encoder: true`, `train_expert_only: true`, `512×512` padded input):
     - **`screwdriver`** (`152–196 mm` long, thin `3–4 mm` silver shaft, narrow `13–30 mm` orange/black handle): occupies very few pixels in overhead views and requires visually distinguishing the handle from the metallic shaft (`grasp_part: handle, not the shaft`).
     - **`glue_stick`** (`107–114 mm` long, `25–29 mm` diameter, white/yellow/blue cylinder): pale barrel blends into specular floor highlights and easily **rolls** upon slight fingertip contact before the jaws close.
     - **`eraser`** (`90 × 25–35 × 15 mm` flat slider casing in green/purple/pink): at only `15 mm` tall with `min_flange_height_m = 0.12 m` vs `tcp_length_m = 0.1176 m`, it offers near-zero vertical grasp margin and frequently causes fingertip/floor jamming.
     - **`small_block`** (`30 × 30 × 30 mm` wooden/green/cyan/purple cubes): inside the `42 mm` max gripper opening (`EC-02`), a `30 mm` cube leaves only `12 mm` total clearance (`±6 mm` lateral margin), and training demos used `'pick up the cube'` instead of canonical `'pick up the small block'`.
   - **Physical grasping difficulty:** With the myCobot 280 M5 adaptive gripper (`42 mm` max opening, `280 mm` reach), an end-effector lateral error of just `8–15 mm` or wrist yaw mismatch of `15–20°` causes fingers to miss, deflect, or roll the object rather than capturing it cleanly.

2. **Recording-strategy mismatch ("turn right → sweep to the left until finding the object"):**
   - In the previous 330-episode dataset, kinesthetic demonstrations were recorded by **turning the arm right and then sweeping across to the left until locating and grabbing the object**, producing a massive `J1` range of **`-88°` to `+122°`** (`171°–210°` total horizontal sweep across classes).
   - This recording pattern severely degrades imitation-learning VLAs (`SmolVLA` flow-matching, `ACT`) for two reasons:
     1. **Severe action multi-modality & left/right oscillation:** From nearly identical starting carry poses (`J1 ≈ +9.9°`), demonstrations branch into wide search sweeps in opposing directions. Imitation learning averages or flips between competing search modes rather than visually servoing straight down onto the object—directly explaining the `J1` zig-zag (`+9.4° → -8.7° → +27.8° → -15.6° → +38.9°`) observed in live Trial 1.
     2. **Extreme spatial sparsity:** Dividing 330 demos across 4 distinct object classes (`70–97` demos/class) *and* a `~200°` sweep arc leaves too few examples per `(class, position, yaw)` bin for a frozen-vision LoRA adapter to achieve the sub-centimeter accuracy required by a `42 mm` gripper.

---

### Proposal: Redesigned Front-Placed VLA Dataset & Retraining Plan

To make the manipulation problem tractable within our hardware limits and project timeline, we propose replacing the wide-sweep 4-class dataset with a **focused, front-placed, unimodal dataset** and retraining our VLA candidates from scratch on it:

#### 1. Focused Object Scope & Episode Budget (`200` core / `300` stretch)
| Phase | Included Classes | Target Episodes | Canonical Instruction (`config/objects.yaml`) | Rationale |
|---|---|---:|---|---|
| **Core Dataset (Required)** | `screwdriver` + `glue_stick` **only** | **~200** (`~100` screwdriver, `~100` glue stick) | `"pick up the screwdriver"`, `"pick up the glue stick"` | Concentrates model capacity and data density on the two highest-priority, distinct core classes (`2` classes instead of `4`), dropping flat `15 mm` `eraser` which is hardest to perceive and scoop safely. |
| **Stretch Extension (If time permits)** | + `small_block` (30 mm cubes) | **~300 total** (`+100` small block) | `"pick up the small block"` | Adds a third geometrically clean class using the canonical prompt (fixing the prior `'cube'` vs `'small block'` mismatch and leveraging the `#63` prompt-probe result). |

- **Strict `DEC-019` / `G-08` specimen split hygiene:** Record training episodes exclusively with `train` specimens (`screwdriver_01`, `screwdriver_04`; `glue_stick_01`, `glue_stick_04`; and if included `small_block_01`, `small_block_02`, `small_block_05`), validation with `val` specimens (`screwdriver_03`, `glue_stick_03`, `small_block_03`), and keep `test` specimens (`screwdriver_02`, `glue_stick_02`, `small_block_04`, `small_block_06`) strictly unseen until final live scoring.

#### 2. New Front-Placed Recording Protocol (Eliminating the Right → Left Sweep)
- **Placement directly in front of the robot:** Place every object **directly in front of the bumper** inside a compact, taped front pick zone where the entire object is **clearly visible in the wrist camera from frame 0 at `carry_pose_deg`** (`[9.9, -15.0, -56.0, -10.0, 4.0, -126.7]°`, gripper open `0.95`).
  - Include **small controlled variations** inside that front zone (approx. `±4–6 cm` lateral/depth offsets and varied object yaws within comfortable reach) so the VLA learns closed-loop visual servoing rather than open-loop blind replay, while keeping `J1` tightly centered (approx. `[-20°, +35°]` instead of `[-88°, +122°]`).
- **Direct unimodal 4-step trajectory (no searching sweep):**
  1. **Start clean:** Arm stationary at `carry_pose_deg`, gripper open (`0.95`), operator hands completely out of both camera frames, object clearly visible directly in front.
  2. **Direct approach:** Move straight down toward the grasp point (screwdriver **handle**, glue stick **barrel**, or block center) with wrist yaw pre-aligned to the object's axis—**no turning right and sweeping left to search**.
  3. **Deliberate grasp:** Close gripper firmly around the object and pause `~0.5 s` so grasp closure is unambiguous in the recorded action chunk.
  4. **Clean lift:** Lift smoothly back up toward `carry_pose_deg` (`≥ 5 cm` above the floor) while keeping the gripper closed.
- **Deployment alignment (`NAV-11`):** In the full autonomous pipeline and in the live web dashboard, the robot approaches until the target is directly in front of the bumper before triggering `Manipulate(PICK)`. Front-placed demonstrations therefore **match real deployment geometry**, removing the search-sweep train/test mismatch.

#### 3. Retraining & Live Verification Plan
1. **QA & Split Export:** Run `vla/recording/qa_demos.py` to enforce zero `DEC-019` test-specimen leakage, verify tight `J1` bounds and clean `10 Hz` framing, and export both 1-cam (`wrist`) and 2-cam (`base + wrist`) LeRobot v3 splits with `vla/recording/export.py --split train_val --trim-idle-rad`.
2. **Train & Compare VLA Architectures (`vla/train/train_models.py`):**
   - **`smolvla_1cam` (wrist-only) & `smolvla_2cam` (base + wrist):** Fine-tune with LoRA (`r=16` and optionally compare higher capacity / unfrozen projection layers if val RMSE remains high). Wrist-only (`smolvla_1cam`) removes base-camera clutter/hand artifacts and halves visual token compute.
   - **Class-conditioned `act` (`act_1cam` / `act_2cam`):** Train the 51.6M ACT baseline alongside SmolVLA—on a compact, front-placed, unimodal 200–300 episode dataset, ACT trains its vision encoder end-to-end (no frozen VLM bottleneck) and runs at `~20–30 ms` per chunk.
3. **Live A/B Evaluation via Web Dashboard (`http://10.32.4.57:8892`):** Register the newly trained checkpoints in `vla_models.json`, hot-swap them directly from the dashboard, and evaluate `≥ 20` interleaved front-placed trials per class with Wilson 95 % CIs (`VLA-01`, `G-05`).

---

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `5/12` chunks rejected in Trial 1 (`image age 9.2–12.0 s > 8 s` & `Motion deadline missed`) | Slow `speed=25` + `50`-step (`6.4 s`) chunks caused queue backlog; `joint_state_rate_hz=15 Hz` contended with commands on `/dev/ttyACM0` | Tuned `speed=45`, `joint_state_rate_hz=10 Hz`, `chunk_steps=24`, `stride=8`, `dt_s=0.9 s`, `request_ahead_s=0.0` → **0 deadline misses, 0 stale rejections** in Trial 4. |
| `arm_driver` froze for `20 s` when holding an object (Trial 2) | `numbat_arm_driver/core.py` required `abs(gripper - target) <= 0.15`; grasping a screwdriver/cube physically stalls the fingers at `g ≈ 0.24–0.30` when commanded to `0.0` | Patched robot `core.py` to mark gripper complete once joints are within `3.0°` and gripper feedback is either within `0.15` or stalled (`< 0.03` delta for `0.35 s`). |
| Gripper re-opened after lifting back to carry pose (Trial 2) | `max_chunks=12` kept querying the policy after the `~10–15 s` grasp-and-lift finished, starting a second cycle | Reduced `--max-chunks` to `5` (and exposed it live in the dashboard). |
| Left/right oscillation and unreliable grasping across all 4 live trials | Small, visually difficult multi-specimen objects + frozen VLM vision encoder + wide right→left sweeping demos (`J1 ∈ [-88°, +122°]`) | Proposed new **200-episode** (`screwdriver` + `glue_stick`, stretch **300** with `small_block`) **front-placed** dataset and retraining plan (above). |
| Training prompt mismatch on cubes | Old demos recorded `'pick up the cube'` instead of canonical `config/objects.yaml` `'pick up the small block'` | Enforce canonical `config/objects.yaml` instructions via `qa_demos.py` / `export.py` in the new recording round. |
| Fast Jetson TRT (`465 ms`) chunks queued & blocked during `Auto-carry` | Dashboard sent a redundant `1.0 s` carry command and waited only `0.4 s`; fast Jetson chunk `#1` arrived before `arm_driver` finished carry and stalled in the chunk queue (`chunk queue full (2)`) | Updated `vla_dashboard.py` to skip carry when already within `4°`/open and wait `≥ 2.4 s` when moving before firing `/manipulate`. |
| Gripper went limp during hand-guided recording (`g0` down to `0.30`) & recorder camera view blank on `:8890` | `kinesthetic_rec.py` called `release_all_servos()` (dropping gripper torque) and pointed `<img>` feeds to unstarted `:8891` | Switched to `release_servo(1..6)` + active `set_gripper_value(100, 60)` + wait for `g ≥ 0.90`, and added built-in `/base.mjpg` & `/wrist.mjpg` streams on `:8890`. |
| 2026-12-16 live `10k`/`15k` TRT trials reached object accurately (`~364 ms` inference, 1 verified carry-hold pick) but intermittently failed to grab | (1) 5-waypoint chunks (`chunk_steps=16, stride=4`) took `5.2–5.8 s` vs the `6.0 s` `arm_driver` deadline (`079e2b08#6`, `6.21 s`); (2) visual audit revealed **69 mislabeled small glue sticks** under `"big \| pick up the screwdriver"`; (3) kinesthetic recording logged physically stalled gripper feedback (`0.33–0.45`) as target `action[6]`, yielding only `4.2%` offline close accuracy | Built [`vla/train/patch_v2_small_dataset.py`](../vla/train/patch_v2_small_dataset.py) (fixed all 69 glue-stick labels + `#0` → `96` screwdriver + `86` glue stick; remapped grasp targets `< 0.60 → 0.05`), trained **`SmolVLA-v2 Full-Expert`** & **`ACT-v2`** on A100 (`4.2% → 100.0%` offline close accuracy, `-36%..-46%` Joint MAE), and set safe 4-waypoint defaults (`chunk_steps=12, stride=3, dt_s=0.8`) in [`deploy_v2_to_jetson.py`](../tools/friday/deploy_v2_to_jetson.py). |

---

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| **Propose redesigned 200-episode front-placed VLA dataset** (`screwdriver` + `glue_stick`, optional `+100 small_block` → `300`), dropping wide right→left search sweeps and flat `eraser` | (1) Continue fine-tuning on existing 330-episode 4-class sweep dataset; (2) Keep all 4 classes including `15 mm` `eraser` in front-placed recording; (3) Record only `1` class | Existing 330-episode 4-class policy achieved `0/4` live picks due to high object complexity and `J1 ∈ [-88°, +122°]` multi-modal sweep trajectories. Placing objects directly in front matches `carry_pose` wrist-cam visibility and `NAV-11` approach geometry while doubling per-class density (`100` eps/class). | `DEC-022` *(proposed — pending team confirmation and recording execution)* |
| **Deploy lightweight web dashboard (`tools/friday/vla_dashboard.py`) with live `PolicyServer` hot-swap (`list_models`/`select_model`)** | CLI-only SSH scripts per trial; restarting Docker/PolicyServer for every model test | Cuts iteration time between checkpoints from minutes to seconds, gives live dual-camera verification before firing arm motion, and enables rapid A/B live testing on the new dataset. | — |

---

### Adjustments
- **VLA dataset scope & collection protocol (proposed):** Shift from 4-class wide-arc sweeping demos (`330` eps) to **2-class (`200` eps: `screwdriver`, `glue_stick`) / stretch 3-class (`300` eps: `+ small_block`) front-placed direct pick demos** → affects `VLA-01`, `VLA-02`, `DEL-06`, `#61`, `#63`, `#65`, `DEC-018`, `context/01 §9.1`, `context/03 §5`.
- **`numbat_arm_driver/core.py` (robot hotfix to upstream):** Add gripper-stall completion detection (`< 0.03` over `0.35 s` once joints are within `3.0°`) → affects `VLA-05`, `VLA-06`, `#17`, `#56`.
- **`vla/policy/numbat_vla_policy/server.py` & `tools/friday/vla_dashboard.py`:** Added runtime model switching and live web control dashboard (`:8892`) → supports `#65`, `#83`.

---

### Evidence
- **Live vs. training camera views (showing object scale, floor clutter/glare, and wrist/base perspectives):**
  - Training demo view (wrist + base):
    ![Training demo wrist view](assets/65/demo_wrist.jpg)
    ![Training demo base view](assets/65/demo_base.jpg)
  - Live robot trial view (wrist + base, screwdriver placed in front of bumper):
    ![Live robot wrist view](assets/65/live_wrist.jpg)
    ![Live robot base view](assets/65/live_base.jpg)
- **Code & tools:**
  - Live VLA Web Dashboard: [`tools/friday/vla_dashboard.py`](../tools/friday/vla_dashboard.py) (running at `http://10.32.4.57:8892`)
  - Hot-swappable GPU PolicyServer: [`vla/policy/numbat_vla_policy/server.py`](../vla/policy/numbat_vla_policy/server.py)
  - Object & specimen specs: [`config/objects.yaml`](../config/objects.yaml), [`config/specimens.yaml`](../config/specimens.yaml), [`config/robot.yaml`](../config/robot.yaml)
- **Robot logs (on `10.32.4.57`):**
  - Trial 1 (`glue_stick`): `/home/agilex/friday-logs/vla-live-2026-12-15_17-38-32/`
  - Trial 2 (`screwdriver`): `/home/agilex/friday-logs/vla-live-2026-12-15_17-45-47/`
  - Dashboard Trials 3 & 4 (`screwdriver`, `cube`): `/home/agilex/friday-logs/vla-dash-2026-12-15_17-52-07/`
  - Raw 330-episode demo audit source: `/home/agilex/recordings/demos-raw/`
- **Measurement setup:**
  - **Robot:** AgileX LIMO Pro + Elephant Robotics myCobot 280 M5 (`10.32.4.57`, `ROS_DOMAIN_ID=2`), Jetson Orin Nano 8 GB (L4T R35.4.1 / JetPack 5.1.2), ROS 2 Jazzy container (`numbat-drivers`, `numbat-wrist-cam`, `numbat-vla-stack`), Orbbec DaBai (`640×480` RGB8 @ `15 Hz`), icSpring ET-S231 wrist camera (`640×480` RGB8 @ `30 Hz`).
  - **Policy Host:** Windows 11 laptop, NVIDIA GeForce RTX 4070 Laptop GPU (`8188 MiB` VRAM), Python `3.12.3`, PyTorch `2.14.1+cu126`, LeRobot `0.7.0`, PEFT `0.22.0`, SmolVLA 4-class LoRA checkpoint (`vla-pick-full-10k-20261214`, 10k steps, `r=16`, `num_steps=10`, connected via SSH reverse TCP tunnel `127.0.0.1:5571`).

### Report-ready summary
We deployed and tested the 10k-step 4-class SmolVLA checkpoint live on the real LIMO Pro + myCobot 280 M5 robot, built an interactive VLA web dashboard (`http://10.32.4.57:8892`) with live dual cameras, runtime GPU model switching, carry-pose controls, and episode execution, and resolved both serial-timing chunk rejections and a `20 s` gripper-hold deadlock in `arm_driver`. Although the closed-loop stack ran smoothly (`0` rejections and `0` timeouts in the final dashboard run, `0.81–1.60 s` RTX 4070 inference), live pick success was `0/4` because the target objects are very complicated to recognise visually and very complex to grab with a `42 mm` gripper, and because the prior 330-episode dataset was recorded using a wide **turn right → sweep left until finding the object** strategy (`J1 ∈ [-88°, +122°]`) that induces multi-modal oscillation. We therefore propose recording a new **~200-episode front-placed dataset** focused strictly on **`screwdriver` and `glue_stick`** (extending to **~300 episodes** with **`small_block`** if time permits), placing objects consistently directly in front of the robot for clean unimodal picks, and retraining SmolVLA (`1-cam`/`2-cam`) and class-conditioned ACT for live A/B evaluation through the dashboard.

### Follow-ups
- **2026-12-16 status:** Published direct `step020000` ONNX graphs (`vlm_prefix.onnx`, `denoise_step.onnx`, `ref_io.npz`, `onnx_sha256.txt`) + `step015000.zip` to [`vla-pick-front-wrist-20k-20261215`](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-front-wrist-20k-20261215); compiled & verified Jetson TensorRT 8.5 Hybrid engines for `step010000` (`407.8 ms` / `308.3 ms`, `max_err=0.003383`) and `step015000` (`402.9 ms` / `306.2 ms`, `max_err=0.002348`) and tested live via `http://10.32.4.57:8892` (accurate reach + verified carry-hold pick `21ec6384`, intermittent missed grasp).
- **2026-12-16 evening `v2` A100 suite complete (`20261216-213356-v2-a100-suite`):** Fixed the 69 mislabeled glue sticks + stalled-gripper targets via [`patch_v2_small_dataset.py`](../vla/train/patch_v2_small_dataset.py) (`96` small screwdriver + `86` small glue stick; `154` train / `28` strictly held-out val), trained **`SmolVLA-v2 Full-Expert`** (`loss=0.105`, `1.299°–1.552°` val MAE, **`100.0%` close acc** vs `4.2%` on v1) and **`ACT-v2`** (`51.6M`, `loss=0.079`, `2.064°` val MAE, **`100.0%` close acc**, **`19.6 ms` / `51 Hz`**), ran the complete course optimization suite (FFN pruning `10%/20%`, mixed-precision INT8 PTQ `-46%` size with `+0.002°..+0.018°` MAE drift, Teacher→Student KD + Flow-Step Distill rescuing 20% pruning from `0.0% → 87.5%` close acc), verified all 4 static opset-17 Jetson ONNX exports (`max_abs_err ≤ 1.2e-6`), and upgraded [`vla_dashboard.py`](../tools/friday/vla_dashboard.py) with live Computing & Task Performance telemetry (Deliverable #5). Full analytics in [`docs/FINAL_DELIVERABLES.md`](../docs/FINAL_DELIVERABLES.md) and [`20261216-v2-a100-suite-comparison.md`](../vla/train/metrics/20261216-v2-a100-suite-comparison.md).
- **2026-12-17 morning on-robot steps:** Run `ROBOT_PW=<pw> python tools/friday/deploy_v2_to_jetson.py --bundle-root outputs/v2-a100-suite/jetson_onnx` to compile all 4 v2 TensorRT 8.5 engines on the Jetson, benchmark p50/p95/p99 latency + RAM, run live A/B trials via `http://10.32.4.57:8892` (`chunk_steps=12, stride=3, dt_s=0.8`), and record Deliverable #6 video.
- Raise the standalone `/task_status` heartbeat publisher rate in `vla-dash` bring-up (`2 Hz → 5 Hz`) so high-CPU TRT bursts never trigger `no fresh task status` rejections in `arm_driver`.
