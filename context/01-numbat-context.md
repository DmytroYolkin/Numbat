# Numbat — Project Context

| Field | Value |
|---|---|
| Context version | **1.9** |
| Source | "Numbat — Project Proposal", version of 20 Oct 2026 (proposal due 21 Oct 2026) |
| Converted | 30 Nov 2026 |
| Course | Edge-AI & Robotics · Howest · Fall 2026 |
| Team | Dmytro, Nazar, Maksym (equal contribution) |
| Status | Proposal design + decisions DEC-001…021. Repo copy: `context/01-numbat-context.md` (identical; PR #110). Course criteria → `context/02-course-criteria.md`; course concepts → `context/03-subject-knowledge.md`; decisions and per-issue reporting → `context/04-decisions-and-reporting.md`. GitHub backlog (milestones M0–M7) in `DmytroYolkin/Numbat`. Remaining open gaps: see doc 02 §5. |

**How to read this doc**
- Sections 1–12: the proposal, restructured. Numbers and thresholds are unchanged.
- Section 13: requirement register. IDs (NAV-03, VLA-01 …) are **added for tracking**; use them in issues, tests and discussions.
- Section 14: open items that the next version should fill.
- Anything marked *(derived)* is not in the original proposal.
- Changes after the proposal carry their decision ID (DEC-xxx, see doc 04).

**Changelog**

| Version | Date | Change |
|---|---|---|
| 1.0 | 30 Nov 2026 | Initial conversion of the proposal (20 Oct 2026). Added requirement IDs and open-items list. |
| 1.1 | 30 Nov 2026 | Linked course criteria (02) and subject knowledge (03). Added course-mandated deliverables DEL-08 (video) and DEL-09 (presentation & Q&A). Design unchanged; design gaps are listed as G-xx in doc 02. |
| 1.2 | 30 Nov 2026 | DEC-001: ROS 2 baseline = lab Jazzy container (§5.1, §7, §10.1, EC-06, R-06, SYS-03). DEC-004: TF chain with `base_footprint` (§10.4). DEC-002/003: video = demo backup, presentation owned personally (DEL-08/09). DEC-006: per-issue reports (DEL-10). |
| 1.3 | 2 Dec 2026 | DEC-007: reports as files in `/reports` (DEL-10). DEC-008: adopted specs — p50/p95/p99 and Wilson CI reporting (§9.2), MPPI in NAV-08 (§7), lab safety layer (§11.2), achieved Hz on dashboard (§11.1), QoS in topic list (§10.3, DEL-02), demo hygiene (§9.1). DEC-009: demos recorded on floor marks (§9.1). DEC-010: object data only in `config/*.yaml`, spec v1 freeze gates specimen data (§2, §9.1). §14: repository and tracks. |
| 1.4 | 3 Dec 2026 | Wrist camera = team's own Seeed ET-S231 USB camera → no purchase (§5.1, EC-09). Open: variant (90°/120°), weight, focus lock, YUY2 vs MJPG; wide-angle calibration (issues #14, #22). |
| 1.5 | 3 Dec 2026 | DEC-011: PR review optional (§14 item 4). |
| 1.6 | 7 Dec 2026 | DEC-018: VLA demonstrations from a scripted expert with self-reset, gamepad teleop dropped (§9.1, §8.3); look-pose step before the pick (§6 phase 4, §10.2); wrist-camera holder (§5.1); automatic evaluation + DAgger in R-02. DEC-009 amended (no pick-zone template). Detail: repo `docs/vla-scripted-collection.md` (#137). |
| 1.7 | 7 Dec 2026 | Decision logs reconciled (doc 04 v1.4): DEC-012…017 from the repo log adopted. DEC-012: spec v1 frozen (§2). DEC-013: contact-loss pause only while a task runs, not on the way home after Stop (§11.2, SAF-03). DEC-014…017: implementation contracts, recorded in doc 04 and the repo docs. This doc is mirrored in the repo (`context/`, PR #110). |
| 1.8 | 7 Dec 2026 | DEC-019: object spec v2 = the purchased specimens, used as they are (#13, PR #159): measured sizes (§2), 4 specimens per core class + 6 small blocks, split 2 train / 1 val / 1 test per core class (§2, §9.1), boxes 195 × 142 × 80 mm (§4.2), NAV-09 obstacle height 18 → 15 mm (§7, §13). Exact weights and colour balance are not tracked (all items ≤ 70 g). |
| 1.9 | 10 Dec 2026 | DEC-021: arena 3 × 3 m (± 5 cm per wall) instead of 4 × 4 m, cardboard walls (§4.2, NAV-07 wording); the inner floor rectangle in `map` comes from the saved SLAM map (`floor_polygon_m`, #203). |

---

## 0. Summary

Numbat is a **voice-controlled LIMO Cobot** that searches a walled 3 × 3 m arena for **screwdrivers, erasers and glue sticks** (plus optional small blocks), **picks each one with an on-device VLA policy**, and **drops it into its class box**. One spoken command turns a messy floor into a sorted one.

- **Runs on the robot:** everything except speech recognition — on one Jetson Orin Nano 8 GB.
- **Runs on the laptop:** Whisper speech-to-text, rule parser, control page server, dashboard.
- **Three learned models:** YOLO-seg (perception, Jetson), Whisper (speech, laptop), one fine-tuned VLA (pick + place, Jetson).
- **Navigation:** classic, measurable algorithms (EKF, SLAM Toolbox, AMCL, Nav2, AprilTag docking).
- **End state of a run:** every requested object in its box, robot parked at home, task report on the control page, live dashboard of compute and task performance.

---

## 1. Problem, solution, output

| | |
|---|---|
| **Problem** | Small tools and stationery end up scattered on workshop/classroom floors; tidying is repetitive. A robot needs three skills at once — navigate a room, recognise small objects, grasp different shapes — on a small on-board computer, without cloud. |
| **Solution** | AgileX LIMO Cobot (mobile base + 6-DOF arm), controlled by voice or buttons from a web page on laptop or phone. Classic navigation finds and reaches objects; YOLO segmentation recognises them; one fine-tuned VLA drives the arm to pick and place. |
| **Output** | All requested objects in their class boxes; robot at home station. Control page shows a task report (objects per box, failures, duration). Live dashboard shows computing and task performance. |

---

## 2. Objects

Sorting key = **class (shape)**. Box 4 adds sorting by **measured size**. Colour varies within every class and is **never** the sorting key.

| ID | Class | Specimens | Recognition and handling | Box |
|---|---|---|---|---|
| 0 | `screwdriver` | Manual screwdriver, 152–196 mm long (2 small: 77 mm handle, 13–21 mm wide; 2 big: 97 mm handle, 18–30 mm wide) (DEC-019) | Handle depth gives the map position; VLA grasps the **handle, not the shaft** | 1 |
| 1 | `eraser` | Slider eraser, 90 × 25–35 × 15 mm (green ×2, purple, pink) (DEC-019) | Stable broad face; only 15 mm tall → little finger contact height | 2 |
| 2 | `glue_stick` | Capped glue stick: 2 big 114 × 29 mm, 2 small 107 × 25 mm (DEC-019) | Grasp the **barrel, not the loose cap**; may roll | 3 |
| 3 | `small_block` (extra) | 30 mm wooden cubes (wood ×3, green, cyan, purple), longest side < 40 mm (DEC-019) | Extra YOLO class; size from mask + depth must be < 40 mm | 4 |

- Each specimen ≤ **70 g** (arm payload 250 g includes the gripper).
- **4 specimens per core class** (split 2 train / 1 val / 1 test) and **6 small blocks** (DEC-019; the proposal planned ≥ 6 per class). Exact weights and colour balance are not tracked. With few specimens, generalisation to new specimens is only weakly tested; reports say so.
- **Single source of object data (DEC-010):** classes, sizes, weights, box mapping, instructions and parser synonyms live only in `config/objects.yaml`; measured specimens and their split in `config/specimens.yaml`. Code never hard-codes them. The approved spec (v1 frozen by #12, DEC-012; **v2 = purchased specimens, DEC-019**) gates specimen-dependent data collection and final training; later changes need a new DEC.

---

## 3. Control page and commands

### 3.1 Control page
Web page served by the **laptop**, opened in any browser (laptop or phone).

| Element | Design |
|---|---|
| **Voice** | Push-to-talk on every device. Browser only records; clip goes to the laptop → Whisper → parser → command to robot. Phones run no model. |
| **HTTPS for phones** | Browsers allow the mic only on HTTPS or localhost. **Cloudflare quick tunnel** gives the laptop page a valid HTTPS URL (one command, no account); laptop shows it as a **QR code**; page asks for an **access code**. This is also the planned **public deployment**. |
| **Offline backup** | Self-signed certificate on the laptop, accepted once per phone. Last resort: phone keyboard dictation into the page's text box. |
| **Buttons** | Every command available without speech, on any device. |
| **Parser** | Fixed rules on the laptop → command such as `{"action":"collect","class":"screwdriver","scope":"all"}`. Questions, negations and unknown objects are **rejected with a message**. "resume" = Continue, "cancel" = Stop. |
| **Status** | Current phase, objects found and sorted per box, battery, last error. "Pausing" → "Paused" only after the robot confirms. |

### 3.2 Commands

| Command | Accepted when | Effect |
|---|---|---|
| Collect all `<class>` | Robot idle or paused | Starts a task for one class; while paused, replaces the paused task |
| Sort everything | Robot idle or paused | Task for all classes, each object to its own box |
| Pause | Task running | Base stops; arm holds pose and any object; all progress kept |
| Continue | Task paused | Resumes the same phase after fresh localisation and camera checks |
| Stop | Task running or paused | Ends task; arm folds into carry pose (keeps held object); robot returns home (phase 6) |

**Command rules**
- Each command has a **unique ID** and names the **task it applies to** → a repeated or late request is never applied twice.
- Collect while a task runs → **"busy"**.
- New task replacing a paused one: an object already in the gripper first goes into **its own** box.

---

## 4. Scope and environment

### 4.1 Scope

| In scope | Out of scope |
|---|---|
| Indoor, level floor in a walled arena | Piles, stacked or moving objects |
| The four classes above, lying separately (overlap ≤ 25 %) | Objects under furniture; other object types |
| Up to ≈ 12 objects per run | People walking inside the arena during a run |
| English commands | Automatic charging (robot parks at home; charging is manual) |

### 4.2 Environment

| Item | Specification |
|---|---|
| **Arena** | 3 × 3 m (± 5 cm per wall: cardboard, uneven corners; DEC-021), cardboard walls ≈ 30 cm high (above LiDAR scan plane → mapped as real walls). 1–2 inner walls make search/routing non-trivial; corridors ≥ 80 cm wide. |
| **Boxes** | 4 open boxes **195 × 142 × 80 mm** (DEC-019; drop-in checked in EC-05) along one wall, each with an **AprilTag** facing the robot at camera height. |
| **Home station** | Near the entrance, with its own AprilTag. ≥ 1 m free floor in front of each station. |
| **Floor and light** | Matte, single-coloured floor contrasting with objects; normal indoor light, no direct sunlight. |
| **Furniture** | None inside the arena. |
| **Network** | Robot and laptop on one Wi-Fi; laptop also needs internet for the tunnel; phones can join over any connection. |
| **Exam room** | Arena rebuilt on site; robot re-maps it before the demo. |

---

## 5. Robot hardware

Course robot **"LimoPro - cobot 1"**: AgileX LIMO Pro base + Elephant Robotics myCobot 280 M5 arm (sold together as LIMO Cobot). All on-robot models share one Jetson Orin Nano.

### 5.1 Base, computer, sensors

| Part | Specification |
|---|---|
| Platform | LIMO Pro + myCobot 280 M5; 322 × 220 × 550 mm; 5.6 kg total |
| Computer | Jetson Orin Nano 8 GB: 6-core Arm Cortex-A78AE; 1,024-core Ampere GPU, 32 Tensor Cores; **8 GB LPDDR5 shared CPU/GPU** (68 GB/s); 40 TOPS (sparse INT8) at 7–15 W |
| 2D LiDAR | EAI (YDLIDAR) T-mini Pro, ToF: 0.02–12 m, 6–12 Hz, 4,000 samples/s, 0.54° |
| RGB-D camera | Orbbec DaBai stereo, forward-facing: depth **0.3–3 m**, 640 × 400 @ 30 fps, FoV 67.9° × 45.3° |
| IMU and encoders | IMU in base; encoders on all four wheel motors |
| Drive | 4 steering modes; **differential used**. Top speed 1 m/s, **capped at 0.3 m/s** |
| Payload and battery | 4 kg on base; 12 V 10 Ah, ≈ 2.5 h operation |
| Software | ROS 2 stack in the **lab Docker container: ROS 2 Jazzy** with LIMO drivers, SLAM Toolbox and Nav2 preinstalled (DEC-001). Host OS/JetPack version recorded in EC-06. VLA in its **own pinned environment** (§10) |
| Added by team | **Wrist camera** on the gripper: team's own **Seeed ET-S231 USB camera** (120° variant per product link; to confirm) — 1/2.7" CMOS, max 1920 × 1080; 640 × 480 @ 30 fps (MJPG and YUY2); 120° diagonal FoV; manual focus; UVC driver-free; USB 2.0, 5 V < 180 mA; 32 × 32 mm module; 1.5 m cable. Weight not stated by the maker → measured in EC-09. **Mount (DEC-018):** 3D-printed holder 39 × 39 × 16 mm, attached to the gripper with LEGO pins, **looking at the fingers**; focus set for 5–20 cm and marked; never touched after the first VLA episode |

### 5.2 Arm: myCobot 280 M5 (2023)

| Property | Value |
|---|---|
| DOF | 6 + gripper |
| Payload | **250 g including gripper** |
| Working radius | **280 mm** |
| Positioning accuracy | ±0.5 mm |
| Weight | 800 g |
| Joint range | J1–J5 ±165°, J6 ±179° |
| Encoders / gears | 12-bit magnetic encoders, steel gears |
| Controllers | Two ESP32 boards (M5Stack Basic and ATOM) |
| Power | 12 V DC, 5 A |
| Link to Jetson | USB-C serial @ 115,200 baud; `pymycobot` and ROS 2 `mycobot_280` package |
| Motion modes | Joint and Cartesian motion; free movement (drag & teach); trajectory recording |
| Gripper | Electric; opening width measured in early checks vs 25–35 mm objects |
| Rated life | 500 h |

### 5.3 Hardware facts that shape the design

1. **Depth blind below 0.3 m** → final close look before grasping comes from the **wrist camera**.
2. **250 g payload includes the gripper** → objects ≤ 70 g.
3. **CPU and GPU share 8 GB** → YOLO pauses while the VLA runs; Whisper runs on the laptop.
4. **Arm reach 280 mm** → whether it covers the floor in front of the robot is tested in early checks.

---

## 6. Task flow (phases 0–6)

One command runs through seven phases. Phases 1–5 repeat per object until none of the requested class is left; then phase 6 brings the robot home.

```mermaid
flowchart LR
  P0["0 · Command<br/>phone/laptop, Whisper"] --> P1["1 · Where am I<br/>EKF + AMCL"]
  P1 --> P2["2 · Search<br/>lookout spots, YOLO"]
  P2 --> P3["3 · Approach<br/>Nav2 to pick zone"]
  P3 --> P4["4 · Pick<br/>look pose, VLA, base stopped"]
  P4 -- "failed pick: re-park, max 2" --> P3
  P4 --> P5["5 · Place in box<br/>AprilTag dock, VLA"]
  P5 -- "next object" --> P1
  P2 -- "nothing left" --> P6["6 · Return home<br/>dock on home tag"]
  STOP(["Stop, from any phase"]) --> P6
```
*Phases 4 and 5 = VLA drives the arm. Phase 1 runs throughout the task.*

| Phase | Name | What happens | Exit |
|---|---|---|---|
| 0 | Command | User speaks or taps (laptop/phone). Recording → Whisper on laptop → rule parser → structured command. Robot coordinator accepts, or answers "busy"/"rejected". | Accepted command |
| 1 | Where am I | Localise on the arena map built once by SLAM Toolbox. EKF fuses wheel odometry + IMU; AMCL corrects drift by matching LiDAR to the map. Runs throughout; each loop starts only when the pose estimate is confident. | Confident pose |
| 2 | Search | Drive to lookout spots revealing unseen floor, nearest first. YOLO-seg in base camera; depth adds each object to **target memory** with map position. Checked floor remembered between deliveries. | Requested object confirmed in several frames → 3; all reachable floor checked → 6 |
| 3 | Approach | Coordinator picks a parking spot so the object lies in the **pick zone** (fixed area in front of the gripper where all VLA demos were recorded). Nav2 drives there. Last 30 cm: object in depth blind zone → remembered position tracked through localisation. | Parked |
| 4 | Pick | Base stopped, YOLO paused. **Look pose (DEC-018):** J1 aimed at the target's bearing from target memory, gripper pointing down at the look height, gripper open — the same start state as the demonstrations. Wrist camera confirms the object. VLA gets camera images, joint angles and "pick up the `<class>`". | Success → 5. Failed → re-park from another side (max 2), then object marked **unresolved**. Uncertain → pause for checking. |
| 5 | Deliver and place | Arm to carry pose; Nav2 to the box's waiting spot; align on box AprilTag to ≤ 2 cm. VLA gets "put the `<class>` in box `<n>`" and releases. Object marked done once release is verified. | → 1 (next object) |
| 6 | Return | After task end or Stop: drive home, align on home AprilTag, send task report to control page. | Idle |

- **Sort everything:** every class counts as requested; each object to its own box.
- **Pause:** base stops, arm holds, progress kept → Continue resumes same phase, or a new collect replaces the task.
- **Stop:** ends the task at any moment; robot goes home.

---

## 7. Navigation algorithms

Each algorithm is accepted only after passing its **fit test on the robot**. Where two candidates exist, both are tested with the same perception, speed limit and tolerances; the one meeting the requirement at **lower cost** is kept.

| ID | Algorithm | Phase | Requirement | Fit test | Alternative compared |
|---|---|---|---|---|---|
| NAV-01 | EKF (`robot_localization`): wheel odometry + IMU | 1 | Smooth pose ≥ 30 Hz; drift ≤ 0.3 m over a 10 m loop between LiDAR corrections | 10 m closed loop with LiDAR corrections off; end-point error | Vendor's fused odometry, if already as good |
| NAV-02 | SLAM Toolbox: build arena map once | Setup | Complete map matching the arena plan | Compare map with measured arena; repeat after rebuilding arena | Online mapping during the task |
| NAV-03 | AMCL: localise on saved map | 1 | Pose error ≤ 5 cm and 3° | Stop at 10 taped floor marks; estimated vs measured pose | SLAM Toolbox localisation |
| NAV-04 | Frontier exploration (`m-explore-ros2`) | Setup | Maps whole arena without a driver in ≤ 5 min | Map completeness vs arena plan; time | Manual mapping with gamepad |
| NAV-05 | Coverage search (own node) | 2 | Every reachable floor cell seen from within the detector's tested distance; memory kept across deliveries | 10 layouts: floor share covered, objects found, search time | Back-and-forth (lawnmower) coverage |
| NAV-06 | Target memory (own node) | 2–4 | Keeps each object's map position, class and attempts, also inside the 0.3 m depth blind zone | 10 blind-zone approaches per class: wrist camera re-finds the object | Floor projection of the object's contact point |
| NAV-07 | NavFn global planner (A*) | 2, 3, 5, 6 | Path in ≤ 100 ms on the arena map; ≥ 10 cm from walls | 30 random start/goal pairs: planning time, length, clearance, failures | Smac Planner 2D |
| NAV-08 | Regulated Pure Pursuit controller | 2, 3, 5, 6 | 20 Hz on CPU; tracking error ≤ 5 cm; slows near obstacles | 30 runs through the inner-wall corridor: collisions, interventions, error, CPU load | DWB; MPPI (lab default, DEC-008) |
| NAV-09 | Costmaps: LiDAR + depth obstacle layers with inflation | 2–6 | Objects below the LiDAR plane (from 15 mm high, DEC-019) marked from depth at 0.3–3 m, cleared after pickup | Distance at which each class is marked; time to clear a picked object | Voxel layer, if clearing is unreliable |
| NAV-10 | Collision Monitor | All driving | Stops the base before contact at 0.3 m/s | 20 trials, obstacle pushed into the path | Own stop node, if Collision Monitor is unavailable in the container |
| NAV-11 | Approach-pose selection (own node) | 3 | Object inside pick zone after parking in ≥ 90 % of approaches | 50 approaches: object position vs pick-zone outline | Re-park from another side, max twice |
| NAV-12 | AprilTag alignment (`apriltag_ros` + own controller) | 5, 6 | Final error ≤ 2 cm and 3° at every box and at home | 30 dockings per station, measured against floor marks | Nav2 docking server, if present in the lab container |

**Integration budget (SYS-01):** all navigation runs on the CPU. Measure navigation alone first, then add perception, VLA, control page. A component stays only if the **20 Hz control loop keeps its deadline** and **≥ 1 GB system RAM stays available**.

---

## 8. Learned models

### 8.1 Perception — YOLO segmentation (Jetson)

| Parameter | Value |
|---|---|
| Goal | Find and classify floor objects. Pixel mask → depth measured on the object itself, not the floor around a thin tool. |
| Phases | 2 (search), 3 (approach); **paused during 4 and 5** to free the GPU |
| Input | Base-camera colour frame 640 × 640 + aligned depth under each mask. Wrist camera goes straight to the VLA (no YOLO). |
| Output | Per object: class, score, box, mask, capture time → map position and size (for box 4) |
| Candidates | **YOLO11n-seg** (2.9 M params, 9.8 GFLOPs) baseline; **YOLO26n-seg** (2.7 M, 9.3 GFLOPs). YOLO11s-seg (10.1 M, 33.1 GFLOPs) or YOLO26s-seg (10.4 M, 34.5 GFLOPs) only if both nano models miss targets. RT-DETRv2-S (≈ 20 M, 60 GFLOPs) optional detection-only comparison. |
| Metrics | Per-class recall and precision @ box IoU ≥ 0.5; mask IoU; size error for small blocks; false confirmed targets on empty floor; capture-to-detection latency |
| Selection | Recall ≥ 90 % and precision ≥ 95 % **for every class**; p95 latency ≤ 200 ms with navigation running. Among passing models, the **fastest** is kept. |
| Hardware fit | Ultralytics: YOLO26n detection 4.6 ms/img TensorRT FP16 (3.8 ms INT8) on Orin Nano Super — not assumed for our robot. Budget **30 ms/frame** for segmentation at our clocks → at 10 Hz, < 1/3 of GPU time. Weights ≈ 6 MB FP16. |
| Training data | ≈ 2,400 own frames with instance masks, split by specimen (§9); public images only as extra test |
| Quantization (optional) | TensorRT FP16 baseline; INT8 calibrated on validation frames, kept if recall drops ≤ 2 points. Extra work — the course optimization report covers the VLA (§8.3). |
| Note | A 40 mm block ≈ 19 px at 1 m and 10 px at 2 m (68° FoV, 640 px) → lookout spots for small blocks are closer. |

### 8.2 Speech — Whisper (laptop)

| Parameter | Value |
|---|---|
| Goal | Spoken command (laptop or phone) → text |
| Phase | 0 |
| Input | Push-to-talk clip from the browser, 16 kHz mono, ≤ 6 s |
| Output | Transcript → rule parser → structured command with unique ID → robot |
| Candidates | Whisper **tiny.en** (39 M), **base.en** (74 M, starting point), **small.en** (244 M, only if base.en confuses class names); all via **faster-whisper** |
| Metrics | Command accuracy (action, class, scope all correct); false actions from negative clips; end-of-speech → robot acknowledgement time; WER secondary |
| Selection | ≥ 95 % commands correct and **zero false actions**; p95 ≤ 2 s end-of-speech → command and ≤ 3 s → robot ack, from laptop **and** phone. **Smallest** passing model kept. |
| Hardware fit | Local service on the laptop, faster-whisper int8; nothing on phones or Jetson. Reference: small model transcribes 13 min audio in 1 min 42 s on desktop CPU (int8), ≈ 7.6× real time → 3 s command with base.en should take well under 1 s (measured in early checks). |
| Training data | None — pretrained. Own recordings = test set (§9). |
| Quantization | int8 by default; tiny.en if the laptop is too slow |
| Note | Phone sends a few tens of KB per command; tunnel delay measured as part of the command path. |

### 8.3 Manipulation — VLA (Jetson)

| Parameter | Value |
|---|---|
| Goal | Pick an object from the floor and place it into the aligned box, from camera images + text instruction; **one policy does both** |
| Phases | 4 (pick), 5 (place); **always with base stopped** |
| Input | Wrist-camera image (required); base-camera image if the policy uses it; measured joint angles and gripper state; instruction e.g. "pick up the eraser", "put the eraser in box 2" |
| Output | Timestamped chunk of normalised joint-position targets + gripper command, applied only for the current goal and phase |
| Candidates | **SmolVLA** (≈ 450 M params): first choice, public fine-tuning workflow, compile option. **X-VLA** (≈ 900 M): adapts via small learned prompts on a frozen backbone; compared **only if** SmolVLA task success stays too low after data and action mapping are checked. |
| Metrics | Pick success (lifted ≥ 5 cm, held 3 s); correct-box placement; wrong-object picks with a distractor in view; inference latency p50/p95; action rate; peak memory; power |
| Selection | Pick and place each ≥ **16/20** held-out attempts (80 %); ≤ 5 points lost after optimization; ≥ 1 GB system RAM free with everything running. If memory/speed falls short, **optimize SmolVLA first**; X-VLA is **not** a memory fallback. |
| Hardware fit | FP16 weights ≈ 0.9 GB (SmolVLA), 1.8 GB (X-VLA), before activations/buffers. Before fine-tuning, both run on the Jetson to record load/compile, peak RAM, warmed-up p50/p95, extra load beside navigation. |
| Training | 50 pick demos per class + 50 place demos per box (§9), produced by a **scripted expert with self-reset** (DEC-018). **LoRA fine-tuning on an external GPU**; inference on the Jetson. |
| Deployment | Own pinned environment, separate from ROS; `torch.compile` first, TensorRT where compatible |
| Optimization plan (course report) | 1) FP16 + compiled baseline. 2) INT8 PTQ, action-output layers kept at higher precision. 3) Structured pruning of 10 % and 20 % of feed-forward channels + recovery fine-tuning. 4) Distillation full → pruned. 5) Combine passing steps. Each step compared with baseline on success, latency, action rate, peak memory, power. FP16 stays if INT8 is unsupported, slower or less successful. |
| Timing and safety | p95 image age < 200 ms at inference start; **no action from an image > 500 ms old**. Every command passes joint-limit and workspace checks. Pause, Stop or phase change **discards queued chunks**. |

### 8.4 Whole-task metric
- **Task success rate** = share of runs where every requested object ends in its correct box **and** the robot returns home.
- Reported over **10 full runs**, each with 3 objects per class + 2 small blocks, together with objects sorted per minute, interventions, and failures by cause (navigation, perception, grasp).

---

## 9. Datasets and tests

Principle: **all training data comes from our own robot in our own arena.** Public datasets add variety and extra tests, never replace own frames.

### 9.1 Own data

| Dataset | Used by | Size | Collection | Labels and split |
|---|---|---|---|---|
| Floor images | YOLO-seg | ≈ 2,400 frames: 1,500 train / 300 val / 600 test | Robot drives the arena, records base RGB-D as rosbags; frames ≥ 1 s apart. Vary floor colour, 3 lighting levels, rotations, shadows, overlap ≤ 25 %; colours balanced across classes; empty floor and look-alikes (markers, caps, bottles). Part recorded in the **exam room**. | Instance masks of visible pixels (SAM-assisted, CVAT or Roboflow). Split **by specimen** as listed in `config/specimens.yaml` (DEC-019: 2 train / 1 val / 1 test per core class) and by session. |
| Arm demonstrations | VLA | 50 pick episodes/class + 50 place episodes/box + 5 validation each = **440 episodes, ≈ 5.5 h** | **Scripted expert with self-reset (DEC-018; amends DEC-009):** robot on its floor marks; the arm puts the object down at a sampled pose (r, θ, yaw) inside the measured grasp-feasibility zone (continuous stratified sampling, all yaws, extra at the edges), goes to a **look pose** with injected aiming error, and the recorded episode is the expert's pick (descend, align, close, lift ≥ 5 cm, hold 3 s). Labels = the expert's **clean joint targets**; DART noise in ≈ 25 % and recovery starts in 10–15 % of episodes change only the executed motion. Places scripted from the docked pose (box docking marks, base offsets ±2 cm / ±3° by code, printed cradle as source). No gamepad teleop. Each episode stores wrist + base images, joint angles, gripper state, expert targets, instruction at a fixed rate, in **LeRobot format**. Distractors in 25–30 %, operator out of view, random schedule (G-13, DEC-008). Gates G0–G4 (hardware, calibration, expert reliability, recording, pilot) before bulk recording. Detail: repo `docs/vla-scripted-collection.md`. | One instruction per episode; split by whole episode and by specimen as in `config/specimens.yaml` (DEC-019; test specimens never trained); final scores from separate live trials. |
| Command recordings | Whisper (test only) | 150 commands from 10 speakers (all 5 commands) + 100 negative clips | Recorded through the control page on the laptop and two phones, at 0.5 and 1 m, quiet room and next to the running robot. Negatives: questions with class names, negations ("don't stop"), unknown objects, unrelated talk. | Reference transcript + expected command or rejection |
| Arena map | Navigation | One map per arena layout | Frontier exploration during setup | None |

Small-block episodes (extra class) are recorded **once the three main classes work**. Specimen-dependent recordings (floor images, demonstrations) start only after the object **spec v1 freeze** (DEC-010).

### 9.2 Test trials
Scaled to what three people can run **before December**.

**Reporting (DEC-008):** every success rate with its **95 % Wilson interval**; every latency as **p50 / p95 / p99** (pass marks stay as written); model comparisons with ≥ 20 trials per condition, same start positions, interleaved A/B, blind scorer.

| Test | Trials | Pass mark |
|---|---|---|
| Detection on held-out frames | 600 frames | Recall ≥ 90 %, precision ≥ 95 % per class |
| Confirmation speed | 15 appearances per class | 13/15 confirmed within 2 s |
| False targets | 30 empty scenes × 10 s | ≤ 1 false confirmed target |
| Object position | 30 placements per class | 27/30 within 30 mm |
| Blind-zone re-finding | 10 approaches per class | 9/10 re-found by wrist camera |
| Search in the arena | 10 layouts × 3 objects per class | 27/30 found per class |
| Commands | 150 valid + 100 negative clips | 143/150 correct, 0 false actions |
| Pause, Continue, Stop | 10 scenarios (driving, picking, carrying) | 10/10 correct; base stopped within 1 s of Pause |
| Outdated arm commands | 20 delayed + 20 obsolete action chunks | 20/20 rejected in each group |
| Pick (VLA) | 20 held-out attempts across classes | ≥ 16/20 |
| Place (VLA) | 20 held-out attempts from a valid carrying state | ≥ 16/20 |
| Whole task | 10 full runs | ≥ 7/10 runs fully sorted |

### 9.3 External data

| Dataset | Content | Use |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) | Screwdriver and eraser photos with boxes and masks | Extra test on unseen photos; optional extra training images |
| [LVIS (category list)](https://mmdetection.readthedocs.io/en/v2.6.0/_modules/mmdet/datasets/lvis.html) | Screwdriver and eraser classes with masks | Same as Open Images |
| [YCB objects](https://ycb-benchmarks.s3.amazonaws.com/index.html) | Two screwdrivers with RGB-D images | Test of depth-based size and position |
| [Roboflow Universe](https://universe.roboflow.com/yolo11-chwt2/screwdriver-ycgll) | Small screwdriver datasets | Extra screwdriver variety |
| [myCobot 280 datasets on Hugging Face](https://huggingface.co/datasets?search=mycobot) | Small table-top pick-and-place sets, same arm, LeRobot format, e.g. [isYes/mycobot280-pick-place](https://huggingface.co/datasets/isYes/mycobot280-pick-place) (15 episodes) | Dry run of VLA fine-tuning and export pipeline before own demos exist; **not used for the final model** |

- No public detection set contains glue sticks → that class comes only from own labels.
- Public photos are taken at eye height, not 20 cm above the floor → they test robustness, not replace own data.

---

## 10. Software architecture (ROS 2)

### 10.1 Stack decisions
- **Baseline (DEC-001):** the **lab Docker container on the LIMO with ROS 2 Jazzy**, which already contains the LIMO drivers, SLAM Toolbox and Nav2. Laptop tools (RViz, rqt, teleop) run Jazzy in WSL and connect over Wi-Fi with the robot's own `ROS_DOMAIN_ID`.
  - *Proposal history:* the original plan was a self-built Humble container because the vendor image ships Foxy (no Regulated Pure Pursuit, Smac Planner or keepout zones). The lab container makes this unnecessary.
- **Lab rules:** no `sudo` on the robot; work only in the group folder; code in `/group/ws/src`, built with `colcon build --symlink-install`.
- **Not confirmed in the lab container — check in EC-06:** myCobot arm driver (`pymycobot` / `mycobot_280` ROS package), `robot_localization` (EKF), `apriltag_ros`, `m-explore-ros2`, `rosbridge_suite`, Nav2 Collision Monitor and docking server, GPU access (CUDA, TensorRT, PyTorch) for YOLO and the VLA.
  - Missing ROS packages → build from source in `/group/ws/src`; if that is impossible (system dependencies, no `sudo`) → ask the lecturer to add them to the image.
- **VLA** runs as a separate process in its own pinned environment and reaches ROS through a small **adapter** → ML libraries never clash with ROS. Where this environment lives (venv in the group folder or a second container) is part of EC-06.
- **Fallback:** an own container (NVIDIA **jetson-containers**) only if the lab container cannot provide GPU access or a required package.

### 10.2 Actions
- Driving: Nav2 **`NavigateToPose`**.
- Manipulation: own **`Manipulate`** action — inputs: primitive, instruction, target or box, timeout; result: success / failure / uncertain + reason. Primitives include **`look_pose`** (DEC-018: J1 aimed at the target bearing, gripper down at the look height, open), run before the VLA pick.

### 10.3 Nodes

| Node | Input | Output |
|---|---|---|
| `rosbridge` (control page link) | Commands from laptop control server (speech, parser, buttons) | `/task_command`; task status back to server |
| `coordinator` (state machine) | `/task_command`, target memory, action results | `NavigateToPose` and `Manipulate` goals; `/task_status` |
| `localization` (EKF + AMCL) | `/odom`, `/imu`, `/scan`, saved map | `/odometry/filtered`; map → odom transform |
| `nav2` (planner, controller, costmaps, Collision Monitor) | `NavigateToPose` goal, `/scan`, depth points | `/cmd_vel` |
| `search_planner` | `/map`, robot pose, coverage memory | Next lookout pose |
| `yolo_seg` | Base-camera colour image | `/detections` (class, score, box, mask, capture time) |
| `target_memory` | `/detections`, depth image, transforms | Remembered targets: map position, class, attempts |
| `station_align` (AprilTag) | Base-camera image | Tag poses; `/cmd_vel` during alignment |
| `vla_policy` (separate process) | Wrist + base images, `/joint_states`, `Manipulate` goal | Timestamped action chunks |
| `arm_driver` (pymycobot) | Action chunks | `/joint_states`, gripper state, `Manipulate` result |
| `metrics` | tegrastats, node timings, task events | `/metrics` for the dashboard |

- **Topic list with QoS (DEC-008, G-14):** every topic, action and service with type, publisher, subscribers, rate and QoS (sensor streams best effort; commands, task status and action goals reliable) is kept in the repo (`docs/topics.md`).

### 10.4 TF tree and control ownership
- `map → odom → base_footprint → base_link → {laser, camera_link, imu, arm_base → … → gripper → wrist_camera}` (DEC-004); wrist camera transform follows the arm joint angles.
- `map → odom`: published by AMCL. `odom → base_footprint`: published by **one** node only — the LIMO base driver or the EKF (NAV-01). The owner is decided in a GitHub issue; the other node must have TF publishing disabled.
- `base_footprint` = point on the floor under the robot (2D pose x, y, yaw); `base_link` = robot body; sensor and arm-base frames are static transforms under `base_link`.
- Boxes 1–4 and home = fixed frames under `map`, refined by their AprilTags.
- **Only one node commands the wheels at a time**; the coordinator switches between Nav2 and the alignment controller.

### 10.5 Architecture deliverables
- One **launch file per layer**: drivers, localisation, navigation, perception, manipulation, control page.
- **rqt_graph, topic list and TF diagram** exported from the running system.

---

## 11. Dashboard and safety

### 11.1 Dashboard
Live web page on the laptop, also viewable on a phone.

| Panel | Content |
|---|---|
| Computing | CPU, GPU, RAM use, available RAM, temperature, Jetson power (tegrastats; Jetson only, not whole robot) |
| Models | Active model variant; latency p50/p95/p99 and achieved rate (Hz) of YOLO-seg and VLA; action rate; image age; control-loop deadline misses (DEC-008) |
| Task | Current phase; map with robot, targets and checked floor; objects sorted per box; retries; successes and failures by cause |

### 11.2 Safety
- Speed capped at **0.3 m/s**; Collision Monitor stops the base before contact.
- **Lab safety layer (DEC-008, G-10):** the lab stack caps speed at 0.4 m/s and 1.5 rad/s and stops the base after 0.5 s without a command → Nav2 and the alignment controller publish `/cmd_vel` faster than this timeout; Numbat's own 0.3 m/s cap stays the binding limit.
- Robot **power switch = emergency stop**, independent of the control page; a team member stays next to it.
- Control page loses contact for **3 s → robot pauses** while a task is running (DEC-013): open pages send `/control_heartbeat`; no automatic resume; no contact-loss pause on the way home after Stop (the operator's Pause still works there).
- **Base locked while the arm moves**; arm in **carry pose while driving**.
- VLA commands pass joint-limit and workspace checks; chunks from images > 500 ms old or for an old goal are discarded.

---

## 12. Early checks and risks

### 12.1 Early checks (verify before main work)

| ID | Assumption to verify | Fallback / note |
|---|---|---|
| EC-01 | Arm reaches the floor in front of the base | Objects on a 5–10 cm platform |
| EC-02 | Gripper opens wide enough for 25–35 mm objects | — |
| EC-03 | Base camera still sees the object from the parking spot | — |
| EC-04 | Arm reports joint angles at ≥ 10 Hz and replays a recorded motion through the robot adapter | — |
| EC-05 | Box height the arm can drop into from its carry pose | Sets final box height (≈ 10 cm planned) |
| EC-06 | **Lab Jazzy container** (DEC-001): list which required packages are present (arm driver, `robot_localization`, `apriltag_ros`, `m-explore-ros2`, `rosbridge_suite`, Collision Monitor, docking server); confirm GPU access (CUDA, TensorRT, PyTorch) and where the VLA environment can live under lab rules; record host OS, JetPack, CUDA, TensorRT, PyTorch versions and power mode | Risk R-06 |
| EC-07 | SmolVLA and X-VLA load, compile and run on the Jetson (peak RAM, latency) | — |
| EC-08 | A training GPU for LoRA fine-tuning is available | Risk R-07 |
| EC-09 | Wrist camera (ET-S231) specified, focus locked, mounted and calibrated | No purchase needed; 120° lens → wide-angle calibration model |
| EC-10 | Whisper speed on the laptop; phone microphones working through the tunnel's HTTPS address | Risks R-08, R-11 |

### 12.2 Risks

| ID | Risk | Fallback |
|---|---|---|
| R-01 | Arm cannot reach the floor | Objects on a low platform; pick zone moved accordingly |
| R-02 | VLA success too low | Check data and action mapping; more demos and narrower pick zone; automatic per-region evaluation and DAgger correction rounds with the scripted expert (DEC-018); then compare X-VLA |
| R-03 | ML libraries do not run on the robot's software | Separate pinned environment or container for the VLA |
| R-04 | INT8 unsupported, slower or less successful | Keep FP16 and report the result |
| R-05 | 8 GB shared memory too tight | YOLO paused during picking; lower YOLO rate; further SmolVLA optimization |
| R-06 | Lab Jazzy container lacks a required package or GPU access | Build missing ROS packages from source in `/group/ws/src`; ask the lecturer to add system dependencies; last resort: own container (jetson-containers) |
| R-07 | No training GPU available | Rent a cloud GPU for LoRA runs |
| R-08 | Whisper too slow on the laptop | tiny.en, or a laptop with a GPU |
| R-09 | Small blocks hard to see | Closer lookout spots; extra class stays optional |
| R-10 | Exam room differs (floor, light) | Part of dataset recorded there; re-mapping on site |
| R-11 | No internet in the exam room for the tunnel | Self-signed certificate on the laptop; phone keyboard dictation as last resort |

---

## 13. Requirement register *(IDs derived for tracking)*

Use these IDs as acceptance criteria in GitHub issues. "§" = section of this doc.

### System / integration
| ID | Requirement / pass mark | Verified by | § |
|---|---|---|---|
| SYS-01 | 20 Hz control loop keeps its deadline; ≥ 1 GB system RAM free with all components running | Incremental integration: nav → + perception → + VLA → + control page | 7 |
| SYS-02 | Everything except speech runs on the Jetson; Whisper on the laptop only | Architecture review | 0, 8.2 |
| SYS-03 | ROS 2 stack in the lab Jazzy container (DEC-001); extra packages in the group workspace; VLA in separate pinned environment via adapter | EC-06; running system | 10.1 |

### Navigation (NAV-01 … NAV-12)
See §7 table for full requirement, fit test and alternative. Summary of pass marks:
| ID | Pass mark |
|---|---|
| NAV-01 | EKF pose ≥ 30 Hz; drift ≤ 0.3 m / 10 m loop |
| NAV-02 | Map matches arena plan |
| NAV-03 | AMCL ≤ 5 cm and 3° at 10 floor marks |
| NAV-04 | Autonomous mapping ≤ 5 min |
| NAV-05 | Full reachable coverage; 27/30 objects found per class over 10 layouts |
| NAV-06 | Target kept in blind zone; 9/10 re-found by wrist camera per class |
| NAV-07 | Plan ≤ 100 ms; ≥ 10 cm wall clearance (30 pairs) |
| NAV-08 | 20 Hz on CPU; tracking ≤ 5 cm (30 corridor runs) |
| NAV-09 | Objects ≥ 15 mm high marked from depth 0.3–3 m; cleared after pickup (DEC-019) |
| NAV-10 | Stops before contact at 0.3 m/s (20 trials) |
| NAV-11 | Object in pick zone in ≥ 90 % of 50 approaches |
| NAV-12 | Docking ≤ 2 cm and 3° (30 per station) |

### Perception
| ID | Requirement / pass mark | Verified by | § |
|---|---|---|---|
| PER-01 | Recall ≥ 90 %, precision ≥ 95 % per class (box IoU ≥ 0.5) | 600 held-out frames | 8.1, 9.2 |
| PER-02 | p95 capture-to-detection ≤ 200 ms with navigation running; budget 30 ms/frame at 10 Hz | Latency log on robot | 8.1 |
| PER-03 | 13/15 appearances confirmed within 2 s per class | Confirmation test | 9.2 |
| PER-04 | ≤ 1 false confirmed target in 30 empty scenes × 10 s | False-target test | 9.2 |
| PER-05 | 27/30 object positions within 30 mm per class | Position test | 9.2 |
| PER-06 | Small blocks: size from mask + depth classified < 40 mm (size error reported) | Size test (YCB / own) | 2, 8.1 |
| PER-07 | *(optional)* INT8 kept only if recall drops ≤ 2 points | FP16 vs INT8 comparison | 8.1 |
| PER-08 | Fastest model among those passing PER-01/02 is selected | Model comparison table | 8.1 |

### Speech and control
| ID | Requirement / pass mark | Verified by | § |
|---|---|---|---|
| SPE-01 | ≥ 95 % commands correct (143/150); 0 false actions on 100 negatives | Command recordings | 8.2, 9.2 |
| SPE-02 | p95 ≤ 2 s end-of-speech → command; ≤ 3 s → robot ack; from laptop and phone | Timed command path incl. tunnel | 8.2 |
| SPE-03 | Smallest Whisper model that passes is kept | Model comparison | 8.2 |
| CTL-01 | Pause/Continue/Stop correct in 10/10 scenarios; base stopped ≤ 1 s after Pause | 10 scenarios | 3.2, 9.2 |
| CTL-02 | Unique command ID + task ID; repeated/late command never applied twice; collect during task → "busy" | Replay/duplicate tests | 3.2 |
| CTL-03 | Parser rejects questions, negations, unknown objects with a message; "resume" = Continue, "cancel" = Stop | Negative clips | 3.1 |
| CTL-04 | "Pausing" → "Paused" only after robot confirmation | UI test | 3.1 |
| CTL-05 | Phones get mic over HTTPS via Cloudflare quick tunnel (QR code + access code); offline fallback works | EC-10 | 3.1 |
| CTL-06 | Every command available as a button | UI review | 3.1 |

### Manipulation (VLA)
| ID | Requirement / pass mark | Verified by | § |
|---|---|---|---|
| VLA-01 | Pick ≥ 16/20 held-out (lifted ≥ 5 cm, held 3 s) | Live trials | 8.3, 9.2 |
| VLA-02 | Place ≥ 16/20 from valid carrying state, correct box | Live trials | 8.3, 9.2 |
| VLA-03 | ≤ 5 points success lost after optimization | Optimization report | 8.3 |
| VLA-04 | p95 image age < 200 ms at inference start; no action from image > 500 ms | Timing log | 8.3 |
| VLA-05 | 20/20 delayed and 20/20 obsolete action chunks rejected | Outdated-command test | 9.2 |
| VLA-06 | Joint-limit and workspace check on every command; Pause/Stop/phase change discards queued chunks | Safety test | 8.3, 11.2 |
| VLA-07 | Optimization steps 1–5 each compared with baseline (success, latency, action rate, peak memory, power) | Course optimization report | 8.3 |

### Whole task and safety
| ID | Requirement / pass mark | Verified by | § |
|---|---|---|---|
| TSK-01 | ≥ 7/10 full runs fully sorted and robot home (3 objects/class + 2 small blocks); report objects/min, interventions, failures by cause | 10 full runs | 8.4, 9.2 |
| TSK-02 | Task report on control page: objects per box, failures, duration | Demo | 1 |
| SAF-01 | Speed ≤ 0.3 m/s; Collision Monitor active | Config + NAV-10 | 11.2 |
| SAF-02 | Power switch e-stop; team member next to it | Procedure | 11.2 |
| SAF-03 | Control-page contact lost 3 s → pause while a task runs; not during return home after Stop (DEC-013) | Disconnect test | 11.2 |
| SAF-04 | Base locked while arm moves; arm in carry pose while driving | Coordinator test | 11.2 |

### Deliverables
| ID | Deliverable | § |
|---|---|---|
| DEL-01 | One launch file per layer (drivers, localisation, navigation, perception, manipulation, control page) | 10.5 |
| DEL-02 | rqt_graph, topic list (types and QoS), TF diagram exported from the running system | 10.5 |
| DEL-03 | Live dashboard (computing, models, task panels) | 11.1 |
| DEL-04 | Control page with voice, buttons, status, task report; public deployment via tunnel | 3 |
| DEL-05 | VLA optimization report | 8.3 |
| DEL-06 | Datasets: ≈ 2,400 labelled frames; 440 demo episodes (LeRobot); 250 command clips | 9.1 |
| DEL-07 | Test results for every trial in §9.2 and the whole-task metric | 9.2, 8.4 |
| DEL-08 | Video of a full successful run = **backup for the live demo** (DEC-002); recorded during the whole-task runs, also delivered as the course video | 8.4 |
| DEL-09 | Presentation & Q&A — **owned and planned personally by the project owner** (DEC-003); not tracked in issues | — |
| DEL-10 | **Per-issue report** for every GitHub issue as file `reports/<issue#>-<slug>.md` (template `reports/TEMPLATE.md`): work done, trials with numbers, errors and fixes, decisions, adjustments, evidence, report-ready summary; CI-checked (DEC-006, DEC-007; template in doc 04) | 04 |

---

## 14. Open items for the next version

To be added or decided (not in the proposal):
1. ~~Course criteria / grading rubric and subject information~~ → done in docs 02 and 03 (v1.1).
1a. ~~Open gap items in doc 02 §5~~ → G-04, G-05, G-07, G-09 … G-15 decided (DEC-008); G-01/02/03/06/08/16 decided earlier (DEC-001…007).
1b. **Owner of `odom → base_footprint`** (base driver vs EKF) → GitHub issue (DEC-004).
1c. ~~Reconcile the two decision logs~~ → done in doc 04 v1.4 (project wording of DEC-001…011 kept; DEC-012…017 adopted from the repo log).
2. **Deadlines:** exam/demo date, intermediate milestones, report deadlines.
3. **Ownership:** work split into three parallel tracks (A = VLA & arm, B = robot platform & navigation, C = perception, operator interface & tooling); people not yet assigned to tracks. VLA data-collection issues (#134–#145) owned by Dmytro.
4. ~~Repository~~ → `github.com/DmytroYolkin/Numbat`; backlog of 2 Dec 2026: 8 milestones (M0–M7), 25 labels, 87 issues; rules: one PR per issue, report file per issue (DEC-007), review optional (DEC-011).
5. **Results of early checks EC-01 … EC-10** (wrist camera model, gripper width, box height, versions, training GPU).
6. **Selected models** after tests (YOLO variant, Whisper size, VLA + optimization result).
7. **Progress status** since the proposal (20 Oct 2026).
8. **DEC-018 values still open:** feasible zone (EC-01), gripper holding threshold (EC-02), carry pose, look height, fps (EC-04), noise sizes and shares, calibration and expert-reliability thresholds (G1/G2), NAV-11 parking spread (#37), cradle design.

---

## 15. Sources (from the proposal)

- **Hardware:** [LIMO Cobot tech specs](https://cdn.robotshop.com/rbm/815d1a40-62cd-43a6-8dad-e05323e8953a/9/9cb834b9-fa1d-4ca9-88d0-5c8cd79a37ad/9f916860_limo-cobot-tech-specs.pdf) · [LIMO specifications (Trossen)](https://docs.trossenrobotics.com/agilex_limo_docs/specifications/limo.html) · [LIMO Pro manual (DaBai depth range)](https://github.com/agilexrobotics/limo_pro_doc/blob/master/Limo%20Pro%20user%20manual%28EN%29.md) · [LIMO PRO ROS 2 Foxy manual](https://github.com/elephantrobotics/LIMO-Cobot-docs/tree/main/limo_pro) · [YDLIDAR T-mini Pro](https://www.elektor.com/ydlidar-tmini-pro-360-degree-laser-range-scanner-12-m) · [Jetson Orin Nano module](https://cnx-software.com/?p=104216) · [myCobot 280 M5 (2023)](https://www.elephantrobotics.com/en/mycobot-280-m5-2023-en) and [specifications](https://www.elephantrobotics.com/en/mycobot-280-m5-2023-specificatons-en/) · [Arm control on LIMO in ROS 1/2](https://discourse.openrobotics.org/t/how-to-control-cobot-arm-on-limo-in-both-ros1-and-ros2/38395) · [pymycobot API](https://github.com/elephantrobotics/pymycobot/blob/main/docs/MyCobot_280_en.md)
- **Software and models:** [Nav2 migration Foxy → Galactic](https://docs.nav2.org/migration/Foxy.html) · [jetson-containers ROS images](https://hub.docker.com/r/dustynv/ros) · [Ultralytics on Jetson](https://docs.ultralytics.com/guides/nvidia-jetson/) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [Cloudflare quick tunnels](https://flaviocopes.com/cloudflare-quick-tunnels/) · [tegrastats](https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)
- **Navigation, VLA, optimization:** [Nav2 docs](https://docs.nav2.org) · [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox) · [robot_localization](https://github.com/cra-ros-pkg/robot_localization) · [m-explore-ros2](https://github.com/robo-friends/m-explore-ros2) · [AprilTag](https://github.com/AprilRobotics/apriltag) · [Smac Planner](https://api.nav2.org/nav2-humble/html/md_nav2_smac_planner_README.html) · [Nav2 docking](https://api.nav2.org/nav2-rolling/html/md_nav2_docking_README.html) · [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) · [X-VLA](https://huggingface.co/docs/lerobot/xvla) · [SmolVLA implementation](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/modeling_smolvla.py) · [LeRobot hardware integration](https://huggingface.co/docs/lerobot/integrate_hardware) · [LeRobot LoRA fine-tuning](https://huggingface.co/docs/lerobot/peft_training) · [TensorRT quantized types](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html) · [torchao sparsity](https://docs.pytorch.org/ao/stable/contributing/sparsity.html) · [Jetson power optimization](https://developer.nvidia.com/blog/power-optimization-with-nvidia-jetson/)
- **Perception and speech:** [YOLO11](https://raw.githubusercontent.com/ultralytics/ultralytics/main/docs/en/models/yolo11.md) · [YOLO26 segmentation](https://docs.ultralytics.com/tasks/segment) · [RT-DETR](https://github.com/lyuwenyu/RT-DETR) · [OpenAI Whisper](https://github.com/openai/whisper#available-models-and-languages)
- **Datasets:** [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) · [LVIS categories](https://mmdetection.readthedocs.io/en/v2.6.0/_modules/mmdet/datasets/lvis.html) · [YCB objects](https://ycb-benchmarks.s3.amazonaws.com/index.html) · [Roboflow screwdriver dataset](https://universe.roboflow.com/yolo11-chwt2/screwdriver-ycgll) · [myCobot datasets on HF](https://huggingface.co/datasets?search=mycobot) · [isYes/mycobot280-pick-place](https://huggingface.co/datasets/isYes/mycobot280-pick-place)
