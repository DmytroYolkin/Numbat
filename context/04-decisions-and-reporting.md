# Numbat — Decisions and Per-Issue Reporting

| Field | Value |
|---|---|
| Doc version | **1.7** — DEC-021: arena 3 × 3 m (± 5 cm) |
| Created | 30 Nov 2026 |
| Purpose | (1) How every GitHub issue is reported: work done, trials, errors, decisions, adjustments. (2) The decision log that keeps the project docs in sync with what the team decided. |
| Related | `context/01-numbat-context.md` (design, IDs) · `context/02-course-criteria.md` (grading, gaps G-xx) · `context/03-subject-knowledge.md` |

**Changelog**

| Version | Date | Change |
|---|---|---|
| 1.0 | 30 Nov 2026 | Initial version: report rules, template, DEC-001…006. |
| 1.1 | 2 Dec 2026 | DEC-007: report = file `reports/<issue#>-<slug>.md`, CI-checked (§1.1 rules 1 and 9). DEC-008…010 added to the log. GitHub backlog planned (milestones M0–M7, 87 issues). |
| 1.2 | 3 Dec 2026 | DEC-011: peer review of PRs is optional; merge once CI incl. `report-check` is green. |
| 1.3 | 7 Dec 2026 | DEC-018: VLA demonstrations from a scripted expert with self-reset (#137); DEC-009 amended. Numbering note: DEC-012…017 are recorded in the repo's decision log (PR #110, `context/04` in the repo) but not yet in this doc; the two logs also word DEC-001…010 differently → to reconcile. |
| 1.4 | 7 Dec 2026 | **One decision log.** DEC-012…017 adopted from the repo log (PR #110, decided in PRs #104, #116–#127). The project wording of DEC-001…011 stays. The repo log's other wording of DEC-002 (Whisper on the laptop), DEC-003 (YOLO paused during the VLA) and DEC-005 (VLA isolated behind the adapter) are design facts in context/01 (§8.2, §5.3, §10.1), not separate decisions. This doc is mirrored in the repo (`context/04-decisions-and-reporting.md`). |
| 1.5 | 7 Dec 2026 | DEC-019: object spec v2 from the purchased specimens (#13, PR #159); DEC-012 superseded for sizes and counts. |
| 1.6 | 9 Dec 2026 | DEC-020: Jetson VLA runtime on JetPack 5.1.2 = static ONNX → TensorRT 8.5.2.2 host engines, Hybrid default (vision/prefix FP32, denoise FP16), no LeRobot on robot (#157, PR #195); DEC-015 amended. |
| 1.7 | 10 Dec 2026 | DEC-021: arena 3 × 3 m (± 5 cm per wall) instead of 4 × 4 m (#203). |

---

## 0. Big picture

- **Every GitHub issue has a report file in `/reports`** (DEC-007). It records what was done, every trial with its numbers, what failed and why, what was decided, and what was adjusted. **No report in `/reports` = not done.**
- **Why:** the graded reports (model selection, optimization report) and the reflection criterion ("what worked, what didn't, failure modes") are built from this evidence. Writing it per issue costs minutes; reconstructing it at the end costs days and loses the failed attempts.
- **Decisions that change the design** get one line in the decision log (§2) and an update of the context doc (version bump + changelog). Details stay in the issue report.

```mermaid
flowchart LR
  I["GitHub issue<br/>(REQ IDs, acceptance)"] --> W["Work + trials"]
  W --> R["Report file in /reports<br/>trials · errors · decisions · adjustments"]
  R -->|design changed| L["Decision log (this doc)<br/>DEC-xxx"]
  L --> C["Context doc update<br/>version + changelog"]
  R -->|report-ready summary| F["Final reports<br/>selection · optimization · reflection"]
```

---

## 1. Per-issue reporting

### 1.1 Rules
1. Each issue gets a report file **`reports/<issue#>-<slug>.md`**, made from `reports/TEMPLATE.md` (= the template in §1.2), added or updated in the PR that closes the issue. Images and plots go to `reports/assets/<issue#>/`. The issue body links to the file. CI (`report-check`) fails a PR whose closed issue has no report file (DEC-007).
2. **Report every attempt, including failed and abandoned ones.** A failed trial with a known cause is evidence for the reflection criterion.
3. **Numbers with units**, measured with the protocol of the requirement (same trials, same pass mark). For any performance number, state hardware, power mode, precision, software/JetPack version. Latency as p50/p95/p99; success rates with a 95 % Wilson interval (DEC-008).
4. **Decisions** list the alternatives considered and the evidence. If the decision changes the design, add a `DEC-xxx` line in §2 and link it.
5. **Adjustments** (changed parameter, threshold, plan or requirement) name the affected IDs (e.g. NAV-08, VLA-03) and the context-doc section, and update the matching `config/` file or spec.
6. **Evidence** is linked, not described: logs, plots, rosbags, screenshots, video clips, commits/PRs.
7. End with a **report-ready summary** (2–5 sentences) that can go straight into the final report.
8. Long-running issues (e.g. VLA optimization) add a short **interim report** after each trial batch, not only at the end.
9. **One PR = one issue.** A bug found while working on an issue becomes a new `type/bug` issue, linked from the report; it is never bundled into the unrelated PR (DEC-007).

### 1.2 Template

```markdown
## Report

**Goal / acceptance:** <REQ IDs + pass marks>
**Result:** pass | partial | fail — <key numbers vs pass mark>

### What we did
- <steps, commits/PRs, config files changed>

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | | | |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| | | |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| | | | |

### Adjustments
- <parameter / threshold / plan / requirement changed> → affects <IDs>, context §<n>

### Evidence
- <links: logs, plots, rosbags, screenshots, clips, PRs>
- Measurement setup: <hardware, power mode, precision, runtime, versions>

### Report-ready summary
<2–5 sentences for the final report>

### Follow-ups
- #<new issue> <title>
```

### 1.3 Where the reports feed in

| Final output | Built from issue reports of |
|---|---|
| Model selection justification (course D2) | EC-06, EC-07, model–hardware pairing issues (G-06) |
| Optimization report (course D3) | VLA optimization steps (VLA-03, VLA-07), PER-07 |
| ROS 2 integration & TF (course D4) | EC-06, TF/ownership issue (G-08), launch-file issues |
| Robustness and reflection (rubric) | All test issues (§9.2 trials), failures by cause, abandoned approaches |
| Live demo preparation and video backup | Whole-task runs (TSK-01) |

---

## 2. Decision log

One line per decision. Details and evidence live in the linked issue. Status: **decided** (applied to docs) · **to verify** (applied, needs a check on the robot) · **open**.

| ID | Date | Decision | Reason | Source | Applied to | Status |
|---|---|---|---|---|---|---|
| DEC-001 | 30 Nov 2026 | **ROS 2 baseline = the lab Docker container with ROS 2 Jazzy** (drivers, SLAM Toolbox, Nav2 preinstalled). Extra packages are added in the group workspace. An own container is only a fallback. | Course standard distro; stack already installed and maintained in the lab; same distro as laptop tools (RViz, rqt); avoids cross-distro DDS issues. | G-03 | 01 v1.2: §5.1, §7 (NAV-10/12 alternatives), §10.1, EC-06, R-06, SYS-03 | to verify (EC-06 issue) |
| DEC-002 | 30 Nov 2026 | **Video = backup of the live demo.** Recorded during the whole-task test runs; still delivered as the graded video. | Protects the demo grade if the live run fails. | G-01 | 01 v1.2: DEL-08 | decided |
| DEC-003 | 30 Nov 2026 | **Presentation & Q&A are planned and delivered personally by the project owner;** not tracked in issues or project docs. | Owner's choice. | G-02 | 01 v1.2: DEL-09 | decided |
| DEC-004 | 30 Nov 2026 | **TF chain includes `base_footprint`:** `map → odom → base_footprint → base_link → sensors/arm`. Who publishes `odom → base_footprint` (base driver or EKF) is decided in a GitHub issue. | The LIMO reports odometry for `base_footprint`; only one publisher per transform. | G-08 | 01 v1.2: §10.4 | decided (ownership open → issue) |
| DEC-005 | 30 Nov 2026 | **Model–hardware pairing analysis is tracked as GitHub issues.** | Needs measurements on the robot; belongs with the early checks. | G-06 | 02 v1.1: §5 | decided |
| DEC-006 | 30 Nov 2026 | **Every GitHub issue ends with a report** (§1); no report = not done. | Evidence base for the graded reports and the reflection criterion. | Owner request (G-16) | 01 v1.2: DEL-10; project instructions §5 | decided (location refined by DEC-007) |
| DEC-007 | 2 Dec 2026 | **Reports live in the repo:** `reports/<issue#>-<slug>.md` from `reports/TEMPLATE.md`, images in `reports/assets/<issue#>/`; issue body links the file; CI `report-check` blocks PRs without it. One PR = one issue; bugs found → separate `type/bug` issue. | Reports versioned with the code, reviewable in PRs, enforceable by CI. | Owner request | 04 v1.1: §0, §1.1; 01 v1.3: DEL-10 | decided |
| DEC-008 | 2 Dec 2026 | **Open spec items adopted:** G-04 report p50/p95/p99 everywhere (p95 pass marks unchanged) · G-05 95 % Wilson interval on every success rate; ≥ 20 trials per condition for model comparisons, same start positions, interleaved A/B, blind scorer · G-07 optimization metric set (success + partial stages, p50/p99, action rate, peak memory, size, energy per inference/episode, params/MACs; sensitivity scan before pruning; KD vs no-KD baseline; arena calibration set; on-device accuracy check; VLA knobs) · G-09 MPPI added to the NAV-08 comparison · G-10 lab safety layer (0.4 m/s, 1.5 rad/s, 0.5 s timeout) documented, `/cmd_vel` published faster than its timeout · G-11 achieved Hz and deadline misses on the dashboard · G-12 Whisper on the laptop justified with memory numbers in the pairing analysis · G-13 demonstration hygiene in the demo protocol · G-14 QoS column in the topic list · G-15 `ROS_DOMAIN_ID` in launch files and README. | Makes measurements comparable and closes the open gap items before implementation starts. | G-04, G-05, G-07, G-09…G-15 | 02 v1.2: §5; 01 v1.3: §7, §9, §11, DEL-02 | decided |
| DEC-009 | 2 Dec 2026 | **VLA demonstrations are recorded with the robot placed on floor marks** — pick-zone template for picks, box docking marks for places, small offsets within NAV-11/NAV-12 tolerance — instead of being parked by the approach code. NAV-11 is still tested separately. | Takes navigation off the VLA critical path. Risk: parking-pose distribution shift; mitigated by spreading objects over the whole pick zone. | Planning (critical path) | 01 v1.3: §9.1 | decided — **amended by DEC-018** (floor marks stay; the pick-zone template is replaced by poses generated in the arm frame) |
| DEC-010 | 2 Dec 2026 | **Object, box, arena and limit data live only in `config/*.yaml`** (`objects`, `specimens`, `arena`, `robot`, `models`); code never hard-codes them. **Spec v1 freeze** (approved `config/objects.yaml`) gates specimen-dependent data collection and final training. | Specimens not bought yet; specs may change without code changes. | Owner request | 01 v1.3: §2, §9.1 | decided |
| DEC-011 | 3 Dec 2026 | **PR review is optional:** no teammate approval is required; a PR is merged once CI, incl. `report-check`, is green. The report rule (DEC-006/007) is unchanged. | Faster flow for a 3-person team; evidence stays in the report files. | Owner request | Repo `CONTRIBUTING.md`, `README.md` (PR #94); `main` branch protection → 0 approvals (repo settings) | decided (settings change pending) |
| DEC-012 | 4 Dec 2026 | **Object and box spec v1 frozen** (superseded for sizes and counts by DEC-019): `config/objects.yaml` `spec_version: 1`; 3 core classes + optional `small_block` with 22–38 mm grasp faces; max 70 g; boxes 1–4 at ≈ 10 cm planned height. | Removes the last TBD (`small_block.grasp_part`) with ≥ 2 mm gripper margin; unblocks specimen purchase (#13) and labelling (#39). | #12, PR #104 | `config/objects.yaml`; 01 v1.7: §2 | decided |
| DEC-013 | 5 Dec 2026 | **SAF-03 refined:** contact-loss pause (> 3 s without `/control_heartbeat`) applies only while a task is running, **not** during the return home after Stop; open control pages drive the heartbeat (Web Worker timer, relayed by the laptop server); no automatic resume. | After Stop the operator wants the robot home; a lost tab or phone on the way must not strand it mid-arena. Manual Pause still works while stopping. | #67, #126, PRs #116, #127 | 01 v1.7: §11.2, SAF-03; repo `docs/topics.md`, runbook | decided |
| DEC-014 | 5 Dec 2026 | **VLA IPC and chunk-guard contract:** `vla_adapter` talks to the isolated policy over length-prefixed JSON + raw-blob stream socket (Unix default, TCP option) and publishes latched `/vla/active_goal`; `arm_driver` keeps a depth-2 FIFO chunk queue, checks image age on arrival and at execution start, checks goal / phase / interlock / fresh `TaskStatus` (≤ 3 s) before every point, and refuses VLA execution when `chunk_guard_provider` is unset. | Stdlib + NumPy IPC avoids extra ROS dependencies (3.8 ms p50); per-point checks stop within 50 ms without breaking chunks > 0.5 s. | #55, #56, PRs #117, #118 | VLA-04/05/06, SAF-04; repo `docs/topics.md` | decided |
| DEC-015 | 5 Dec 2026 | **VLA environment pins:** LeRobot 0.7.0 on both targets (training PyTorch 2.14.1 cu126; Jetson Python 3.12 + PyTorch 2.8.0 `jp6/cu129`, pending EC-06 #19); pilot LoRA (r = 16) on the laptop RTX 4070 with cloud fallback; `load_vlm_weights=False`; per-component ONNX export. | Same code for training and robot avoids checkpoint drift; saves 1 GB RAM on load; fits the free local GPU. | #15, #16 | SYS-03, EC-08, VLA-07, R-03, R-07; repo `vla/env/` | decided — **amended by DEC-020** (Jetson runtime switched to TensorRT 8.5.2.2 host engines) |
| DEC-016 | 5 Dec 2026 | **Operational and test-boundary rules:** rosbags default to MCAP (`zstd_fast`) under `$NUMBAT_BAG_DIR` or `/group/bags` with a `ROS_DOMAIN_ID` guard (G-15); ≤ 1 Hz dataset capture through `numbat_capture` (`/capture/*` raw pass-through); EC-04 ≥ 10 Hz arm rate is measured on the robot (#20) while CI only checks liveness (≥ 5 Hz). | Keeps colour + depth pairs aligned without CPU decoding; removes CI CPU-contention flakes. | #10, #111, #121, PRs #106, #122, #123 | EC-04, G-15, PER-01; repo runbook | decided |
| DEC-017 | 5 Dec 2026 | **Navigation, memory and control-page implementation boundaries:** per-class detection range in `config/models.yaml` (`perception.detection_range_m`, keeping `objects.yaml` frozen); nav nodes in separate ROS packages; control page = one static file served by the laptop server (stdlib rosbridge client, SSE status, `127.0.0.1` + access code, all buttons always enabled because the robot is the state authority). | Avoids merge conflicts across nav issues and frontend toolchains (CTL-05); a stale page never hides Stop. | #27, #28, #29, #49, #50 | NAV-05/06/11, CTL-02/04/05/06, SYS-02 | decided |
| DEC-018 | 7 Dec 2026 | **VLA demonstrations come from a scripted expert with self-reset.** The arm puts the object down at a sampled pose (r, θ, yaw) inside the measured grasp-feasibility zone; the recorded pick starts from a **look pose** with injected aiming error; actions are the expert's **clean joint targets** (DART noise only changes what the arm executes; 10–15 % recovery starts). Place demos are scripted from the docked pose with base offsets done by code and a printed cradle as the object source. The wrist camera (ET-S231) sits in the 39 × 39 × 16 mm printed holder, looking at the fingers. The deployed pick gets a matching `look_pose` step. **Gamepad teleop dropped** (no gamepad available). Gates G0–G4 before bulk recording. | Known object pose for every episode, even coverage of the zone and all yaws, ≈ 25 s per episode; the same loop gives automatic evaluation (VLA-01) and DAgger rounds (R-02). Alternatives: gamepad teleop (no gamepad, uneven coverage), drag-and-teach (hands in view, no clean labels), scripted expert without noise (compounding-error risk). | #137 (repo `docs/vla-scripted-collection.md`, PR #146) | 01 v1.6: §5.1, §6 phase 4, §8.3, §9.1, §10.2, R-02; DEC-009 amended; issues #134, #138–#145, #60–#62; #58 / PR #129 closed | decided |
| DEC-019 | 7 Dec 2026 | **Object spec v2 = the purchased specimens, used as they are** (`objects.yaml` `spec_version: 2`, `specimens.yaml`): screwdriver 152–196 mm (handle 13–30 mm), slider eraser 90 × 25–35 × 15 mm, glue stick 107–114 × 25–29 mm, small block 30 mm cube; **4 specimens per core class** (2 train / 1 val / 1 test) + 6 small blocks; boxes 195 × 142 × 80 mm (`box_height_m: 0.08`); NAV-09 obstacle height 18 → **15 mm** (eraser height); exact weights (all ≤ 70 g) and colour balance not tracked. | Use the items the team bought instead of buying to spec v1; 4 per class keeps a train / val / test split by specimen. Risks: generalisation to new specimens only weakly tested (1 test specimen per class); 196 mm screwdriver fits the box only diagonally (EC-05); 13 mm handle and 15 mm eraser height are tight for the gripper (EC-02). Alternative rejected: buy ≥ 6 per class to spec v1. | #13, PR #159 (approved by Dmytro for the team) | `config/objects.yaml`, `specimens.yaml`, `arena.yaml`, `robot.yaml`; 01 v1.8: §2, §4.2, §7, §9.1, §13 (NAV-09) | decided |
| DEC-020 | 9 Dec 2026 | **Jetson VLA runtime on JetPack 5.1.2 = ONNX → TensorRT 8.5.2.2 host engines (no LeRobot on robot):** training and opset-17 static ONNX export stay on laptop RTX 4070 (`vla/env/train`, Python 3.12 + PyTorch 2.14.1 + LeRobot 0.7.0, `vla/env/export_smolvla_onnx.py`); Jetson compiles and runs TensorRT 8.5.2.2 engines on host Python 3.8.10 + NVIDIA PyTorch 2.1.0a0+41361538.nv23.06 (CUDA 11.4.19, L4T R35.4.1). Default profile: **Hybrid** (`vision_fp32 + prefix_fp32 + denoise_fp16`: 647.6 ms p50, 1.54 Hz, 0.0061 max action diff, 5,630 / 7,471 MB RAM); **All-FP32** (706.4 ms, 0.0011 diff) as strict-parity fallback; All-FP16 rejected (0.7409 overflow). Every export is parity-checked against `ref_io.npz`. | Lab rules forbid sudo / JetPack 6 upgrade; LeRobot 0.7.0 needs Python 3.12+ and PyTorch 2.7+, incompatible with R35.4.1 CUDA 11.4; CPU FP32 is 14.48 s/chunk. TensorRT 8.5.2.2 delivers ~22x speedup with ~1.84 GB RAM headroom and preserves ROS/VLA isolation (SYS-03, DEC-014). | #157, PR #195 | DEC-015 amended; `vla/env/jetson/runtime.yaml`, `vla/env/README.md`, `vla/env/tests/test_env_locks.py`, `.github/workflows/vla.yml`; SYS-03, EC-07, VLA-07, R-03 | decided |
| DEC-021 | 10 Dec 2026 | **Arena 3 × 3 m** (inner floor), cardboard walls ≈ 30 cm, **± 5 cm per wall** (`config/arena.yaml` `size_m`, `size_tolerance_m`); boxes 1–3 + the blue box 4 (small blocks) as in `objects.yaml`. The inner floor rectangle in `map` is fitted from the saved SLAM map (`floor_polygon_m`, `arena_from_map`), so wall unevenness is measured, not assumed. | The team builds a 3 × 3 m arena from the cardboard it has for the Friday 2026-12-11 session; a smaller arena shortens mapping and search. Risk: less free floor in front of stations (≥ 1 m kept) and inner walls may not fit 80 cm corridors (count still 1–2, to re-check after the build). Alternative rejected: keep 4 × 4 m (not enough cardboard / floor space in the room). | #203 (team decision, 2026-12-10) | `config/arena.yaml`; 01 v1.9: §4.2, NAV-07 | decided |
