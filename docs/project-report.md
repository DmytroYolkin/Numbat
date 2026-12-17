# Numbat — Project Engineering Report

**Project:** Voice-controlled **LIMO Cobot** (Jetson Orin Nano 8 GB + myCobot 280 M5 + Laptop control server) that searches a walled **3 × 3 m** arena (`DEC-021`, adjusted from 4 × 4 m) for **cubes, glue sticks, screwdrivers, and erasers**, picks each one with a fine-tuned **VLA** policy, and drops it into its class box.  
**Team:** Dmytro, Nazar, Maksym · Edge-AI & Robotics (Howest, Fall 2026)

![Numbat test specimens and target boxes](../reports/assets/13/specimen_sheet.jpg)

---

## 1. Subsystems: What We Built & Tried

### 1.1 Hardware, Arm & Cameras
- **ROS 2 Jazzy & Mock-First Stack:** Built a Dockerized ROS 2 Jazzy workspace (`ros2_ws/`), full mock robot + bag replay (`numbat_mock`), and a benchmark harness (`numbat_bench` for p50/p99 latency, power, and Wilson CI) with one-command bring-up (`numbat_bringup`, `tools/friday/friday_up.sh`).
- **Arm & Kinematics:** Verified non-root serial polling on the `myCobot 280 M5` (`/dev/ttyACM0`, `pymycobot 4.0.6`, firmware `7.2`) at **20.00 Hz** (`p50 = 50.00 ms`, `send_angle p50 = 5.97 ms`) and implemented custom DH forward kinematics (`numbat_kinematics`).
- **Dual Cameras:** Verified concurrent non-root streaming of the **icSpring wrist camera** (`29.80 fps` MJPG) and **DaBai base RGB-D camera** (`14.84 Hz` color + depth).

![Commanded vs. measured arm replay trajectories](../reports/assets/20/replay-commanded-vs-measured.png)

### 1.2 Navigation & Arena
- Configured **SLAM Toolbox**, **AMCL**, and **Nav2** with a `0.3 m/s` speed cap, costmaps, and Collision Monitor. Benchmarked **NavFn vs. Smac 2D** across 30 shared start–goal pairs (both solved 30/30 with ≥ 22 cm clearance).
- Implemented **coverage search** (`numbat_search_planner`), **target memory** (`numbat_target_memory`), **approach-pose selection** (`numbat_approach_planner`), **AprilTag station docking** (`numbat_station_align`), and a **coordinator state machine** (`numbat_coordinator`) with a pre-pick `look_pose` step.

| NavFn vs. Smac 2D Planner Comparison | Coverage Search Across Arena Maps |
|---|---|
| ![NavFn vs Smac 2D comparison](../reports/assets/34/planner-comparison.png) | ![Coverage planner across 3 maps](../reports/assets/27/coverage_3_maps.png) |

### 1.3 Perception (YOLO-seg)
- Built an RGB-D capture and QA pipeline (`numbat_capture`, `tools/capture_yolo`) with **specimen-level train/val/test splits** to prevent data leakage (`config/specimens.yaml`, `DEC-019`).
- Collected Batch 1 (**739** QA-passed RGB-D pairs with automated draft labels + review) plus a **2,400-frame** floor capture session, deployed a TensorRT `numbat_yolo_seg` node with pause/resume, and projected live object detections onto the RViz/web map.

| Reviewed Floor-Frame Labels | Live Detection Reprojection on Map |
|---|---|
| ![Reviewed labels spotcheck](../reports/assets/44/reviewed-labels-spotcheck.jpg) | ![Reprojected YOLO detections](../reports/assets/204/replay-layoutB-reproject.jpg) |

### 1.4 Voice & Web Control UI
- Built a laptop server (`laptop/`) combining **faster-whisper**, a deterministic **rule parser** (command/task IDs), **rosbridge**, offline **Piper TTS** audio feedback, and a mobile-friendly **control page + dashboard** reachable over Cloudflare quick tunnel + QR code.
- Added a safety **control heartbeat** (`SAF-03`) and benchmarked Whisper model sizes on a 250-clip command test set.

| Whisper Latency Percentiles | Live Web Dashboard (Desktop) |
|---|---|
| ![Whisper latency percentiles](../reports/assets/53/latency_percentiles.png) | ![Numbat web dashboard](../reports/assets/70/dashboard-desktop.png) |

### 1.5 Manipulation & Demonstration Collection (3 Approaches Tried)
1. **Scripted Pick/Place Expert (`DEC-018`):** Built top-down IK, a grasp-feasibility map, and scripted pick/place experts with self-reset for automated data collection.
2. **Web Arm-Jog Teleop (Approach B):** Built a web Cartesian/joint-jog fallback with deadman switch and E-STOP. In live lab use, joystick/jogging proved too slow for collecting hundreds of demonstrations.
3. **Kinesthetic Hybrid Recording (Final Solution):** Switched to a two-button web workflow — relax servos, guide the arm by hand from carry pose to the object, then press one button to **close the gripper and return to carry pose via code**. This enabled fast collection of **330 raw episodes** across all 4 classes (`0` dropped frames).

| Grasp Feasibility Map | Wrist Camera at Look Pose (`120 mm`) |
|---|---|
| ![Grasp feasibility combined map](../reports/assets/139/feasibility_combined.png) | ![Wrist camera look pose](../reports/assets/139/wrist_R5_look120mm.jpg) |

### 1.6 VLA Training, Serving & Edge Optimization
Fine-tuned `lerobot/smolvla_base` (LeRobot 0.7.0, LoRA `r=16`, `alpha=16`, `batch_size=8`, `bf16`, 15% episode-level holdout):

| Run | GPU / Time | Cameras & Data | Steps (Epochs) | Final Train / Holdout `eval_loss` |
|---|---|---|---|---|
| **Run 1 (`20261214-105409` Pilot)** | T4 (~3 h) | `base + wrist`, 180 eps (2 classes) | 1,000 (~0.5) | Pipeline verified |
| **Run 2 (`20261214-193151-10k`)** | A100 (1 h 38 m) | `base + wrist`, 297 screened eps (4 classes) | 10,000 (4.25) | `0.4060` / `0.4133` |
| **Run 3 (`20261215-105208-wrist-5k`)** | L4 (41 m 28 s) | `wrist` only, 92 direct-approach eps (4 classes) | 5,000 (8.20) | `0.3810` / `0.4151` (best `0.4086` @ 4k) |

- **Serving & Safety:** Built `numbat-vla-policy` (ZeroMQ/IPC TCP server + `SmolVlaPolicy` wrapper) for GPU-laptop inference, paired with `numbat_vla_adapter` and `numbat_chunk_guard` (image-age, obsolete-chunk, and joint-limit guards).
- **Edge Optimization (`vla/optimize/`):** Implemented and proxy-tested INT8 mixed-precision PTQ, FFN sensitivity scan + pruning, teacher-student knowledge distillation (KD vs. no-KD), flow-step/chunk/async knob sweeps, and a 3-stage ONNX/TensorRT 8.5 export path (`vision_encoder`, `vlm_prefix`, `denoise_step`).

| FFN Pruning Sensitivity Curve | Flow-Step / Async Knob Sweep |
|---|---|
| ![FFN pruning sensitivity curve](../reports/assets/78/sensitivity_curve.png) | ![VLA knob sweep latency](../reports/assets/190/knob_sweep_latency.png) |

---

## 2. Key Problems Encountered & Solutions

| Problem | Cause | Solution |
|---|---|---|
| **VLA runtime incompatible with Jetson host** (`#157`, `#19`) | Jetson Orin Nano runs JetPack 5.1.2 (R35.4.1, Python 3.8, CUDA 11.4, TensorRT 8.5.2, ~6 GB free RAM); LeRobot 0.7.0 requires newer Python/PyTorch and exceeds Jetson RAM in eager mode. | Split inference into a **GPU-laptop policy server** (`numbat-vla-policy` over TCP) for live testing, and built a **3-stage TensorRT 8.5 engine export** path for on-device Orin deployment. |
| **Recorder dropped 10 Hz slots** (`#216`) | Record timer, 2×30 Hz camera callbacks, and state timer shared one `MultiThreadedExecutor`, starving the timer (only 11–60% slots kept). | Isolated callback/timer scheduling and fixed slot timing → **0 scheduler drops**, **96–100% slots kept** (`exportable: true`). |
| **Arm driver refused 10 Hz target streams** (`#217`) | Driver executed one guarded motion at a time and rejected overlapping targets as `"Arm is busy"` (~4 targets/s max). | Added `stream_targets` mode so single-point targets replace in-flight motion while preserving safety guards → **85–89 targets / 10 s**, **0 busy refusals**. |
| **33 / 330 episodes had corrupted joint angles** | 29 single-frame `J6` wrist `±180°` wrap-around spikes (`346°–359°` in 0.1 s) and 4 `J2`/`J4` serial encoder glitches (`78°–114°`). | Added automated dataset screening rejecting adjacent-frame joint jumps `> 45.0°` (`330 → 297` clean episodes). |
| **Run 2 VLA spun right instead of approaching visible objects** | Training set mixed search/spin-right demonstrations with direct approaches, and the base camera added background/human-arm noise. | Screened for **direct-approach episodes** (`max \|dJ1\| <= 30.0°`, no search reversal → **92 episodes**), retrained **wrist-camera-only** (`Run 3`), and set `--chunk-steps 10` for tighter closed-loop replanning. |
| **Whisper `> 2 s` tail latency spikes** (`#174`) | `vad_filter=False` caused faster-whisper to loop on silence/background noise. | Enabled `vad_filter=True` and `condition_on_previous_text=False` by default, meeting the `p95 ≤ 2.0 s` speech target. |
| **Mock heartbeat masked real laptop disconnect** (`#172`) | `numbat_bringup` mock control layer kept publishing heartbeats even when the real laptop server was connected. | Disabled mock heartbeat when the live laptop control layer is active so `SAF-03` triggers properly. |
| **Jog teleop too slow for 300+ demos** | Manual Cartesian/joint jogging took too long per episode during limited lab hours. | Replaced with **kinesthetic hybrid recording** (hand-guide to object + scripted close-and-return), collecting 330 episodes in one session. |

---

## 3. Current Status & Remaining Work

- **Done & Published:** Full ROS 2 stack, mock/CI suite (`pytest vla/policy/tests`: 28/28 passing), 3 trained SmolVLA LoRA releases on GitHub (`vla-pick-pilot-20261214`, `vla-pick-full-10k-20261214`, `vla-pick-wrist-5k-20261215`), and curated Google Drive datasets (including the 21-episode small-screwdriver + small-glue-stick direct-approach subset).
- **Remaining:** Live physical pick-success evaluation of the wrist-only Run 3 checkpoint on the robot, final YOLO-seg model training on the full labelled floor-frame dataset, and on-Jetson TensorRT VLA latency/memory benchmarking.

---

## 4. Physical Robot Pick Evaluation & Efficiency Benchmarks (2026-12-17)

> **Full Course Rubric Report:** See [`docs/evaluation-and-optimization-report.md`](evaluation-and-optimization-report.md) for the complete model, optimization, simulation, latency (`p50`/`p95`/`p99`), energy, and requirement-by-requirement comparison.

Live on-robot evaluation across **320 physical pick trials** (20 glue stick + 20 screwdriver = 40 trials per variant, plus 40 simulation trials) running TensorRT 8.5 on the **Jetson Orin Nano 8 GB** (`15 W` mode).

### 4.1 Physical Pick Success Rates (`n = 40` per Variant)

| Model Variant | Glue Stick | Screwdriver | Total Success | Wilson 95% CI | Notes |
|---|---:|---:|---:|---:|---|
| **`act-v2-baseline`** | **18 / 20 (90%)** | **15 / 20 (75%)** | **33 / 40 (82.5%)** | `[68.1%, 91.3%]` | Best overall live pick accuracy & reliability |
| **`act-v2-pruned20`** | 15 / 20 (75%) | 11 / 20 (55%) | **26 / 40 (65.0%)** | `[49.5%, 77.9%]` | -17.5 pts vs. baseline; still usable |
| **`smolvla-v2-5-steps`** | 13 / 20 (65%) | 6 / 20 (30%) | **19 / 40 (47.5%)** | `[32.9%, 62.5%]` | Tied best SmolVLA; smoother trajectories |
| **`smolvla-v2-7-steps`** | 12 / 20 (60%) | 7 / 20 (35%) | **19 / 40 (47.5%)** | `[32.9%, 62.5%]` | Best SmolVLA screwdriver score (`7/20`) |
| **`smolvla-v2-3-steps`** | 11 / 20 (55%) | 4 / 20 (20%) | **15 / 40 (37.5%)** | `[24.2%, 53.0%]` | Finished early twice on glue stick before grasping |
| **`smolvla-v2-pruned20-kd-5`** | 2 / 20 (10%) | 1 / 20 (5%) | **3 / 40 (7.5%)** | `[2.6%, 19.9%]` | 20% FFN pruning degraded trajectory accuracy |
| **`smolvla-v2-pruned20-kd-3`** | 1 / 20 (5%) | 0 / 20 (0%) | **1 / 40 (2.5%)** | `[0.4%, 12.9%]` | Severe accuracy collapse |
| **All Simulations** | 0 / 20 (0%) | 0 / 20 (0%) | **0 / 40 (0.0%)** | `[0.0%, 8.8%]` | Sim-to-real visual & contact physics gap |

### 4.2 On-Device Compute, Latency, Power & Energy Efficiency (Jetson 8 GB, 15 W Mode)

| Model Variant | Params / Size | Jetson `p50` / `p99` Latency | Jetson Free RAM | Avg Power *(est.)* | Energy / Attempt *(est.)* | Energy / Successful Pick *(est.)* | Efficiency *(picks / Wh)* |
|---|---|---|---|---:|---:|---:|---:|
| **`act-v2-baseline`** | `51.6 M` / `206.5 MB` | **`~61 ms` / `~83 ms`** *(e2e)* | **`1.35 GB`** *(with Nav+YOLO)* | `~10.5 W` | `~441 J` | **`~535 J`** | **`6.73 picks/Wh`** |
| **`act-v2-pruned20`** | `48.3 M` / `193.4 MB` | `~58 ms` / `~80 ms` *(e2e)* | **`1.08–1.35 GB`** *(with Nav+YOLO)* | `~10.2 W` | `~428 J` | `~659 J` | `5.46 picks/Wh` |
| **`smolvla-v2-5-steps`** | `450.1 M` / `1,197.7 MB` | `~306 ms` / `~440 ms` | `~0.4–0.6 GB` *(Nav paused)* | `~13.0 W` | `~585 J` | `~1,232 J` | `2.92 picks/Wh` |
| **`smolvla-v2-7-steps`** | `450.1 M` / `1,197.7 MB` | `~350 ms` / `~470 ms` | `~0.4–0.6 GB` *(Nav paused)* | `~13.5 W` | `~634 J` | `~1,336 J` | `2.70 picks/Wh` |
| **`smolvla-v2-3-steps`** | `450.1 M` / `1,197.7 MB` | `~324 ms` / `~413 ms` *(e2e)* | `~0.48 GB` *(Nav paused)* | `~12.5 W` | `~538 J` | `~1,433 J` | `2.51 picks/Wh` |
| **`smolvla-v2-pruned20-kd-5`** | `401.1 M` / `1,093.5 MB` | `~310 ms` / `~445 ms` | `~0.5–0.6 GB` | `~12.8 W` | `~576 J` | `~7,680 J` | `0.47 picks/Wh` |
| **`smolvla-v2-pruned20-kd-3`** | `401.1 M` / `1,093.5 MB` | `~295 ms` / `~410 ms` | `~0.63 GB` | `~12.3 W` | `~529 J` | `~21,156 J` | `0.17 picks/Wh` |

> **Measurement note:** Success counts, Jetson free RAM, model sizes, and `act-v2-baseline` / `smolvla-v2-3-steps` end-to-end latencies (`60–83 ms` and `316–413 ms`) were measured directly on the robot (`vla_adapter.log`). Because `tegrastats` `VDD_IN` power was not active during these runs, Jetson module power (`10.2–13.5 W` under 15 W `nvpmodel -m 0`), attempt durations (`42–47 s`), and energy-per-pick values are estimated averages across attempts.

### 4.3 Key Takeaways
1. **`act-v2-baseline` is the clear production winner (`82.5%`, `6.73 picks/Wh`):** It runs `~5×` faster than SmolVLA, leaves **`1.35 GB` free RAM** so SLAM + Nav2 + TensorRT YOLO can run alongside it on the 8 GB Jetson, and uses **~2.3× less energy per successful pick** (`~535 J` vs. `~1,232 J`).
2. **Pruning works on ACT (`65.0%`), but breaks SmolVLA (`2.5–7.5%`):** Cutting 20% of FFN channels only slightly reduced ACT's pick rate, whereas SmolVLA's flow-matching action expert lost spatial precision even after knowledge distillation.
3. **5–7 flow steps beat 3 steps on real picks (`47.5%` vs. `37.5%`):** Although `smolvla-v2-3-steps` had the lowest offline validation MAE (`1.30°`), it under-converged on real objects and exited early twice on glue sticks.
4. **Simulation (`0/40`) did not transfer:** All simulated runs failed to pick, confirming that real wrist-camera demonstrations and on-robot testing were essential.

---

## 5. Mission Control, Release Skill & Full-Pipeline Integration

- **Mission Control web dashboard polish:** Compacted the layout (`tools/demo/static/` & `laptop/numbat_laptop/demo/`), unified live logs, exposed voice/button commands, added live chunk progress and configurable `max_chunks`, fixed the model selector, and improved carry-pose and secure-grip reliability.
- **Release skill fix (`tools/demo/robot_agent.py`):** Diagnosed that sending a `1.5 s` target delay combined with `arm_driver`'s `3.0°` / `8.0 s` completion check collided with myCobot servo sag under gravity (`3.2–4.9°` steady-state error on the forward-down pose). Added `wait_settled(...)` (`6.0°` tolerance or `< 0.5°` motion over `0.6 s` after `1.2 s`), immediate dispatch (`duration_s=0.0`), `2.2 s` gripper-open wait, and a 3-attempt `carry()` retry; verified **3/3 live releases** on the first carry attempt.
- **Full-pipeline bring-up on Jetson 8 GB:** Ran `numbat-nav-live` (`:8888`, wired directly to GPU TensorRT FP16 YOLO `:8895` at `~23 ms/frame`) alongside `act-v2-baseline` (`:8892`/`:5571`), `robot_agent.py` (`:8893`), `numbat-wrist-cam`, and `numbat-drivers` with **`1.4 GiB` available RAM**, and raised `free_m2` in `tools/live_nav/arena_geometry.py` from `11.0` to `16.0 m²` so complete 24/24-sector arena scans lock cleanly before driving.
