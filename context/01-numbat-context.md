# 01 — Numbat Project Context

**Version:** `v1.4` · **Status:** active · **Authors:** Dmytro, Nazar, Maksym

## §1 Overview

Numbat is a voice-controlled AgileX LIMO Cobot (`LimoPro - cobot 1`, LIMO Pro differential base + myCobot 280 M5 6-DOF arm + Jetson Orin Nano 8 GB) that searches a walled 4 × 4 m arena for scattered tools and stationery, picks each object with an on-device Vision-Language-Action (VLA) policy, and drops it into its class box. Everything except speech-to-text (Whisper on the laptop) runs on the robot's Jetson Orin Nano without cloud dependencies.

## §2 Objects

Objects are sorted by shape/class into four open boxes (`box_1`–`box_4`). Colour varies within every class and is never a sorting key. All canonical class names, YOLO indices, size bounds, weights, instructions, and parser synonyms live exclusively in [`config/objects.yaml`](../config/objects.yaml) (`DEC-010`).

| ID | Class | Specimens (shape & dimensions) | Handling / grasp rule | Box | Max weight |
|---:|---|---|---|---|---:|
| 0 | `screwdriver` | Short manual screwdriver, 70–120 mm long; matte handle 25–35 mm wide, ≥ 30 mm accessible | Handle depth gives map position; VLA grasps handle, not shaft | 1 | 70 g |
| 1 | `eraser` | Large block eraser, ≈ 45–70 × 25–35 × 18–25 mm | Stable broad face; ≥ 18 mm height clears floor | 2 | 70 g |
| 2 | `glue_stick` | Capped glue stick, 80–120 mm long, 25–35 mm diameter | Grasp barrel, not loose cap; may roll | 3 | 70 g |
| 3 | `small_block` (optional) | Wooden cubes or Duplo bricks, longest side < 40 mm | Extra YOLO class; size from mask + depth < 40 mm | 4 | 70 g |

Each class uses ≥ 6 specimens of different brands and colours (specimens 1–3 train, 4 val, 5–6 test in `config/specimens.yaml`).

## §3 Control Page & Commands

### §3.1 Control page & transport
- Served by the laptop (`laptop/`) and opened in any browser on laptop or phone.
- **Voice:** browser push-to-talk records up to 6 s at 16 kHz mono and posts to Whisper on the laptop (`SPE-02`); phones run no ML model.
- **HTTPS (`CTL-05`):** Cloudflare quick tunnel gives a valid HTTPS URL (shown as QR code with access code); offline fallback 1 = self-signed cert on laptop, fallback 2 = phone keyboard dictation into text box (`R-11`).
- **Buttons (`DEL-04`):** every command available without speech.
- **Status (`CTL-04`, `TSK-02`):** displays phase, objects per box, battery, and last error; `"Pausing"` transitions to `"Paused"` only after robot confirmation.

### §3.2 Command grammar & IDs (`CTL-02`, `CTL-03`)
Every command carries a unique UUID `command_id` and names the `task_id` it applies to (`TaskCommand.msg`) so late or duplicate deliveries are never applied twice.

| Command | Accepted when | Effect |
|---|---|---|
| `Collect all <class>` | Robot idle or paused | Starts task for one class; if paused, first delivers any held object, then replaces task |
| `Sort everything` | Robot idle or paused | Starts task for all classes, each object to its own box |
| `Pause` | Task running | Base stops (≤ 1 s, `CTL-01`), arm holds pose and any object; progress kept |
| `Continue` (`resume`) | Task paused | Resumes same phase after fresh localisation and camera checks |
| `Stop` (`cancel`) | Task running or paused | Ends task; arm folds into carry pose keeping any held object; robot returns home (phase 6) |

Questions (e.g. `"stop?"`), negations (`"don't stop"`), unknown objects, and unrelated talk are rejected with an explicit message (`CTL-03`).

## §4 Scope & Environment

### §4.1 Scope
- **In scope:** indoor, level, matte single-colour floor in a walled arena; the 4 classes above lying separately (overlap ≤ 25 %); up to ≈ 12 objects per run; English commands.
- **Out of scope:** piles, stacked/moving objects, objects under furniture, other object classes, people inside the arena during runs, automatic charging.

### §4.2 Arena & stations
- **Arena:** 4.0 × 4.0 m bounded by ≈ 30 cm cardboard walls (above LiDAR scan plane), 1–2 inner walls, corridors ≥ 0.80 m wide (`config/arena.yaml`).
- **Stations:** 4 open boxes (≈ 10 cm high, confirmed in `EC-05`) along one wall + 1 home station near the entrance, each with an AprilTag at base-camera height and ≥ 1.0 m free floor in front.
- **Floor marks:** 10 taped floor marks for AMCL accuracy (`NAV-03`) and repeatable VLA demo placement (`DEC-009`).
- **Demo / exam room:** arena is rebuilt on site and re-mapped (`R-10`).

## §5 Hardware

### §5.1 Base, compute & sensors
- **Platform:** AgileX LIMO Pro + myCobot 280 M5 (`322 × 220 × 550 mm`, `5.6 kg`; base payload `4.0 kg`, `12 V 10 Ah` battery ≈ `2.5 h`).
- **Compute:** NVIDIA Jetson Orin Nano 8 GB (6-core Cortex-A78AE CPU, 1,024-core Ampere GPU, 8 GB LPDDR5 shared CPU/GPU, 68 GB/s nominal memory bandwidth, 7–15 W).
- **2D LiDAR:** YDLIDAR T-mini Pro (`0.02–12 m`, `6–12 Hz`, `0.54°`).
- **RGB-D camera:** Orbbec DaBai forward-facing (`depth 0.3–3.0 m`, `640 × 400 @ 30 fps`, FoV `67.9° × 45.3°`).
- **Drive:** differential mode, top speed `1.0 m/s`, capped at `0.3 m/s` (`SAF-01`).
- **Wrist camera (`EC-09`):** Seeed ET-S231 USB 2.0 UVC camera (`120°`, `640 × 480 @ 30 fps`), manual focus locked for `5–30 cm`.

### §5.2 Arm: myCobot 280 M5 (2023)
- 6-DOF + electric Adaptive Gripper (`250 g` payload incl. gripper, `280 mm` working radius, `±0.5 mm` accuracy, `J1–J5 ±165°`, `J6 ±179°`, USB-C serial `115,200 baud`, `pymycobot`).

### §5.3 Design-shaping hardware constraints
1. Orbbec depth is blind below `0.3 m` → close look comes from the wrist camera (`NAV-06`).
2. `250 g` payload includes gripper → objects capped at `70 g`.
3. CPU and GPU share `8 GB` LPDDR5 → YOLO pauses during VLA execution (`DEC-003`), Whisper runs on laptop (`DEC-002`).
4. `280 mm` arm reach from base → floor reach tested in `EC-01` (`R-01`).

## §6 Operational Flow (Phases 0–6)

1. **Phase 0 — Command:** Laptop/phone speech → Whisper → rule parser → `/task_command` (`TaskCommand`).
2. **Phase 1 — Where am I:** EKF + AMCL localisation runs continuously; each loop starts only with confident pose (`NAV-01`, `NAV-03`).
3. **Phase 2 — Search:** `search_planner` drives to nearest unseen lookout spots (`NAV-05`); `yolo_seg` + depth add objects to `target_memory` (`NAV-06`); ends when requested object is confirmed or all floor is checked (→ Phase 6).
4. **Phase 3 — Approach:** `approach_planner` picks parking pose placing object inside the pick zone (`NAV-11`); Nav2 drives there while `target_memory` tracks inside the `0.3 m` depth blind zone.
5. **Phase 4 — Pick:** Base stopped (`/interlock/base_stopped == true`, `SAF-04`), YOLO paused (`DEC-003`), wrist camera confirms target, VLA executes `"pick up the <class>"` (`VLA-01`). Failed pick re-parks from another side (max 2 attempts); uncertain pick pauses for check.
6. **Phase 5 — Deliver & place:** Arm folds to carry pose, Nav2 drives to box waiting pose, `station_align` aligns on box AprilTag (`≤ 2 cm, 3°`, `NAV-12`), VLA executes `"put the <class> in box <n>"` (`VLA-02`).
7. **Phase 6 — Return:** Nav2 drives home, `station_align` docks on home tag, coordinator publishes `/task_report`.

## §7 Navigation Algorithms & Fit Tests

| Component | Phase | Requirement | Fit test | Alternative |
|---|---|---|---|---|
| EKF (`robot_localization`) | 1 | `NAV-01` | 10 m closed loop with LiDAR off | Vendor `/odom` |
| SLAM Toolbox | Setup | `NAV-02` | Map vs measured arena (incl. rebuild) | Online SLAM |
| AMCL | 1 | `NAV-03` | 10 taped floor marks | SLAM Toolbox loc. |
| Frontier exploration (`m-explore-ros2`) | Setup | `NAV-04` | Autonomous map completeness ≤ 5 min | Manual gamepad |
| `search_planner` | 2 | `NAV-05` | 10 layouts coverage & time | Lawnmower |
| `target_memory` | 2–4 | `NAV-06` | 10 blind-zone approaches/class | Floor projection |
| NavFn global planner (A*) | 2,3,5,6 | `NAV-07` | 30 random start/goal pairs | Smac Planner 2D |
| Regulated Pure Pursuit | 2,3,5,6 | `NAV-08` | 30 corridor runs | DWB / MPPI (`G-09`) |
| Costmaps (LiDAR + depth) | 2–6 | `NAV-09` | Marking distance & clearing time | Voxel layer |
| Collision Monitor | Driving | `NAV-10` | 20 obstacle-push trials | Custom stop node |
| `approach_planner` | 3 | `NAV-11` | 50 approaches vs pick-zone polygon | Re-park (max 2) |
| `station_align` (AprilTag) | 5, 6 | `NAV-12` | 30 dockings per station vs marks | Nav2 docking plugin |

## §8 Learned Models

### §8.1 Perception (`yolo_seg`)
- Active in Phases 2–3; paused in Phases 4–5 (`DEC-003`).
- Input: `640 × 640` base RGB + aligned depth under instance mask.
- Candidates: `YOLO11n-seg` (baseline), `YOLO26n-seg`, fallback `YOLO11s-seg`/`YOLO26s-seg`, optional `RT-DETRv2-S` (`config/models.yaml`).

### §8.2 Speech (`Whisper` on laptop)
- Runs on laptop CPU via `faster-whisper` (`int8`), never on Jetson (`DEC-002`, `G-12`).
- Candidates: `tiny.en`, `base.en` (default), `small.en`.

### §8.3 Manipulation (`VLA`)
- One policy handles pick and place in Phases 4–5 (base stopped) from wrist image (+ base image if used), `/joint_states`, and text instruction (`"pick up the <class>"` / `"put the <class> in box <n>"`).
- Candidates: `SmolVLA` (~450 M, baseline) and `X-VLA` (~900 M, fallback).
- Isolated pinned environment (`SYS-03`, `DEC-005`), LoRA fine-tuning on external GPU (`EC-08`), 5-step edge optimization (`VLA-07`), strict image-age & workspace/joint-limit guards (`VLA-04`–`VLA-06`).

## §9 Datasets & Trials

### §9.1 Own datasets
- **Floor images (`yolo_seg`):** ≈ 2,400 frames (`1,500` train / `300` val / `600` test), ≥ 1 s apart, split by specimen (`1–3` train, `4` val, `5–6` test) and session; 3 lighting levels, 2+ floor variants, rotations, shadows, ≤ 25 % overlap, look-alikes, demo-room share (`PER-01`).
- **Arm demonstrations (`VLA`):** 50 pick + 5 validation episodes per class and 50 place + 5 validation episodes per box (440 episodes total), recorded on floor marks (`DEC-009`, `G-13`) in LeRobot format with gamepad jogging.
- **Command recordings (`Whisper` test):** 150 valid commands (10 speakers, laptop + 2 phones, 0.5 m & 1 m, quiet + robot noise) + 100 negative clips (`SPE-01`).

### §9.2 Test trials & pass marks
All acceptance pass marks are consolidated in `§13`.

### §9.3 External public datasets
- **Perception:** Open Images V7, LVIS, YCB (2 screwdrivers), Roboflow Universe (extra robustness/dry-run testing only).
- **VLA dry-run:** `isYes/mycobot280-pick-place` (15 LeRobot episodes on Hugging Face) used for `EC-08` pipeline dry-run only.

## §10 ROS 2 Integration

### §10.1 Containers & environments (`DEC-001`, `SYS-03`)
- Robot runs the lab ROS 2 Jazzy container (`DEC-001`). Laptops use `docker/Dockerfile` (`numbat-dev:jazzy`, pinned snapshot) for CI parity.
- Code lives in `/group/ws/src`, built with `colcon build --symlink-install`, **no `sudo`**.
- ML libraries (`PyTorch`, `LeRobot`, `TensorRT`) run in a separate pinned VLA environment (`vla/env/`) and bridge to ROS via `vla_adapter` (`DEC-005`).

### §10.2 Actions & services
- `navigate_to_pose` (`nav2_msgs/action/NavigateToPose`), `manipulate` (`numbat_interfaces/action/Manipulate`), `align_station` (`numbat_interfaces/action/AlignStation`).
- Services: `next_lookout`, `approach_pose`, `target_memory/update`, `target_memory/reset`, `yolo_seg/set_paused`, `arm/carry_pose` (see [`docs/topics.md`](../docs/topics.md)).

### §10.3 Nodes
`rosbridge`, `coordinator`, `localization` (`ekf_filter_node` + `amcl`), `nav2`, `search_planner`, `approach_planner`, `yolo_seg`, `target_memory`, `station_align` (`+ apriltag_ros`), `vla_policy` + `vla_adapter`, `arm_driver`, `metrics` (contract in [`docs/topics.md`](../docs/topics.md)).

### §10.4 TF tree & ownership (`DEC-004`)
- `map → odom → base_footprint → base_link → {laser, camera_link, arm_base → … → gripper → wrist_camera}`; `station_home`, `station_box_1..4` under `map`.
- **Single owner rule (`DEC-004`):** exactly one publisher per TF transform (EKF vs base driver decided in `#32`) and one `/cmd_vel` owner (`collision_monitor`).

## §11 Dashboard & Safety

### §11.1 Live dashboard (`DEL-03`, `G-11`)
- Computing (CPU, GPU, RAM, free RAM, temp, Jetson power from `tegrastats`), Models (variant, p50/p99, rate, image age, deadline misses), Task (phase, map + targets + checked floor, objects/box, retries, failures by cause).

### §11.2 Safety (`SAF-01`–`SAF-04`)
- Base speed ≤ `0.3 m/s` (`SAF-01`); Collision Monitor stops before contact (`NAV-10`).
- Physical robot power switch = hardware E-stop (`SAF-02`).
- Control-page silence > `3.0 s` pauses robot while `running` (does not pause during return home after `Stop`; operator `Pause` still works while stopping, `SAF-03`, `DEC-013`).
- Base locked while arm moves; arm in carry pose while driving (`SAF-04`).
- VLA joint-limit, workspace-box, and `≤ 500 ms` image-age guards (`VLA-04`–`VLA-06`).

## §12 Early Checks & Risk Register

### §12.1 Early checks (`EC-01`–`EC-10`)
| ID | Check | Pass / output | Issue(s) |
|---|---|---|---|
| **EC-01** | Arm reaches floor in front of base | Measured reach & workspace box (fallback: 5–10 cm platform) | #12, #21, #24 |
| **EC-02** | Gripper opens wide enough for 25–35 mm objects | Measured `gripper_max_opening_mm` with margin | #12, #21, #24 |
| **EC-03** | Base camera sees object from parking spot | Verified FoV/distance & `pick_zone_polygon_m` | #21, #24 |
| **EC-04** | Arm reports joint angles ≥ 10 Hz and replays motion | Measured Hz & record/replay equivalence | #17, #20, #24, #60 |
| **EC-05** | Box height arm can drop into from carry pose | Confirmed `box_height_m` (planned ≈ 0.10 m) | #12, #21, #24 |
| **EC-06** | Lab Jazzy container packages, GPU access, JetPack/CUDA/TRT/PyTorch, venv | Present/absent table & gaps closed | #9, #19, #24 |
| **EC-07** | SmolVLA and X-VLA load, compile, run on Jetson | Peak RAM, p50/p95 latency, nav co-existence | #23, #24, #59 |
| **EC-08** | Training GPU secured & LoRA dry-run on public set | Dry-run loss + export check on `isYes/mycobot280-pick-place` | #16, #24 |
| **EC-09** | Wrist camera chosen, focus-locked, mounted, calibrated | Spec table, mount, TF `gripper → wrist_camera`, 30 fps | #14, #22, #24 |
| **EC-10** | Whisper speed on laptop & phone mic via HTTPS tunnel | `base.en` 3 s clip < 1 s; 2 phones record via tunnel | #18, #24, #49 |

### §12.2 Risk register (`R-01`–`R-11`)
| ID | Risk | Mitigation / fallback |
|---|---|---|
| **R-01** | Arm cannot reach the floor | Place objects on a 5–10 cm platform; adjust pick zone |
| **R-02** | VLA grasp success is too low | Audit action mapping & demos; narrow pick zone; more demos; compare `X-VLA` |
| **R-03** | ML libraries clash with ROS environment | Separate pinned VLA environment + ROS adapter (`SYS-03`, `DEC-005`) |
| **R-04** | INT8 is unsupported, slower, or loses > 5 pts | Keep FP16 compiled baseline and report measured result |
| **R-05** | 8 GB shared RAM is too tight | Pause YOLO during picking (`DEC-003`); lower YOLO rate; optimize VLA |
| **R-06** | Lab container misses ROS packages or GPU access | Build missing ROS pkgs in `/group/ws/src` or request maintainers (`#19`) |
| **R-07** | No local training GPU available | Rent cloud GPU for LoRA runs (`#16`) |
| **R-08** | Whisper is too slow on laptop CPU | Switch to `tiny.en` `int8` or GPU-accelerated laptop |
| **R-09** | Small blocks (< 40 mm) are hard to detect | Closer lookout spots; keep `small_block` optional (`#24`) |
| **R-10** | Exam/demo room floor or lighting differs | Record part of dataset on site; re-map arena (`#87`) |
| **R-11** | No internet in exam/demo room for tunnel | Self-signed HTTPS cert on laptop; phone keyboard dictation fallback |

## §13 Master Requirements Register

| ID | Category | Requirement & pass mark |
|---|---|---|
| **NAV-01** | Navigation | EKF fused pose ≥ 30 Hz; drift ≤ 0.3 m over 10 m closed loop with LiDAR off |
| **NAV-02** | Navigation | Complete saved SLAM Toolbox map matching physical arena (incl. rebuild) |
| **NAV-03** | Navigation | AMCL localisation error ≤ 5 cm and ≤ 3° across 10 taped floor marks |
| **NAV-04** | Navigation | Frontier exploration (`m-explore-ros2`) maps arena autonomously in ≤ 5 min |
| **NAV-05** | Navigation | Coverage search visits every reachable floor cell within tested detector range; 27/30 objects found across 10 layouts |
| **NAV-06** | Navigation | `target_memory` preserves map pose, class & attempts; wrist camera re-finds 9/10 objects/class inside 0.3 m blind zone |
| **NAV-07** | Navigation | Global planner plans 4 × 4 m paths in ≤ 100 ms with ≥ 10 cm wall clearance (30 pairs) |
| **NAV-08** | Navigation | Local controller runs at 20 Hz on CPU with ≤ 5 cm tracking error through inner-wall corridor (30 runs) |
| **NAV-09** | Navigation | Depth obstacle layer marks objects ≥ 18 mm high at 0.3–3.0 m and clears picked objects |
| **NAV-10** | Navigation | Collision Monitor stops base before contact at 0.3 m/s (20/20 trials) |
| **NAV-11** | Navigation | Approach-pose selection puts target inside pick zone in ≥ 90 % of approaches (50 runs) |
| **NAV-12** | Navigation | AprilTag alignment docks at all 5 stations within ≤ 2 cm and ≤ 3° (30 dockings/station) |
| **PER-01** | Perception | Held-out (600 frames) recall ≥ 90 % and precision ≥ 95 % per class; leakage-free specimen/session split |
| **PER-02** | Perception | Capture-to-detection p95 latency ≤ 200 ms with navigation running |
| **PER-03** | Perception | Confirmation speed: 13/15 appearances per class confirmed within 2 s |
| **PER-04** | Perception | False targets: ≤ 1 false confirmed target across 30 empty scenes (10 s each) |
| **PER-05** | Perception | Object map position accuracy: 27/30 placements per class within 30 mm |
| **PER-06** | Perception | Small-block classification measures longest side from mask + depth < 40 mm |
| **PER-07** | Perception | YOLO INT8 kept only if recall drops ≤ 2 percentage points vs FP16 |
| **PER-08** | Perception | Fastest YOLO-seg candidate passing `PER-01` & `PER-02` is selected |
| **SPE-01** | Speech | Command accuracy ≥ 95 % (≥ 143/150 valid clips) and 0/100 false actions on negative clips |
| **SPE-02** | Speech | End-of-speech to structured command p95 ≤ 2 s; to robot ack p95 ≤ 3 s (laptop & phone) |
| **SPE-03** | Speech | Smallest Whisper model (`tiny.en`/`base.en`/`small.en`) passing `SPE-01` & `SPE-02` is selected |
| **CTL-01** | Control | Base stops within ≤ 1.0 s of `Pause`; Pause/Continue/Stop 10/10 scenarios pass |
| **CTL-02** | Control | Every `TaskCommand` carries unique `command_id` and target `task_id`; duplicate/late commands ignored |
| **CTL-03** | Control | Strict rule parser rejects questions, negations, unknown classes, and unrelated speech |
| **CTL-04** | Control | Control page shows `"Pausing"` → `"Paused"` only after robot confirmation |
| **CTL-05** | Control | Phone mic works via HTTPS quick tunnel; offline self-signed cert & dictation fallbacks work |
| **CTL-06** | Control | Every command executable via UI buttons without speech |
| **VLA-01** | Manipulation | Pick success ≥ 16/20 held-out attempts (lifted ≥ 5 cm, held 3 s) |
| **VLA-02** | Manipulation | Place success ≥ 16/20 held-out attempts into correct box from valid carry state |
| **VLA-03** | Manipulation | Live A/B selection chooses best deployed VLA variant on real success (not offline loss) |
| **VLA-04** | Manipulation | Image age p95 < 200 ms at inference start; chunks from images > 500 ms rejected (20/20) |
| **VLA-05** | Manipulation | Obsolete chunks (old `goal_id`, Pause, Stop, phase change) discarded (20/20) |
| **VLA-06** | Manipulation | Every arm command passes joint-limit and `workspace_box_m` checks before execution |
| **VLA-07** | Manipulation | 5-step edge optimization pipeline (FP16 baseline → INT8 PTQ → 10/20% FFN pruning → KD → combined); ≤ 5 pt success drop |
| **SYS-01** | System | 20 Hz navigation control loop meets deadlines and ≥ 1.0 GB system RAM stays free with full stack |
| **SYS-02** | System | Laptop service bridges Whisper + parser + rosbridge cleanly without blocking UI |
| **SYS-03** | System | VLA runs in isolated pinned environment separate from ROS 2 workspace |
| **SAF-01** | Safety | Base linear speed capped at 0.3 m/s (inside 0.4 m/s lab safety layer) |
| **SAF-02** | Safety | Dedicated E-stop person at physical power switch for every powered run |
| **SAF-03** | Safety | Loss of `/control_heartbeat` for > 3.0 s pauses robot automatically while `running` (does not pause during return home after `Stop`; operator `Pause` still works while stopping; `DEC-013`) |
| **SAF-04** | Safety | Base locked (`/interlock/base_stopped`) while arm moves; arm in carry pose while driving |
| **TSK-01** | Whole Task | Whole-task success ≥ 7/10 full runs (3/class + optional 2 small blocks, all sorted + home) |
| **TSK-02** | Whole Task | Control page displays `/task_report` (objects per box, failures, duration) after every run |

## Changelog

- **v1.4** — Refined `SAF-03` (contact-loss pause applies while `running` only, not during return home after `Stop`; `DEC-013`) and aligned context notes with `DEC-011`–`DEC-017`.
- **v1.3** — Added master requirements register (`§13`), early checks (`§12.1`), risk register (`§12.2`), and aligned config/interface cross-references (`#2`).
- **v1.2** — Added 4th optional `small_block` class (`box_4`), lab safety layer values (`0.4 m/s`), and `EC-01..10` table.
- **v1.1** — Switched robot ROS 2 target to Jazzy container (`DEC-001`) and isolated VLA environment (`SYS-03`).
- **v1.0** — Initial project context from proposal.
