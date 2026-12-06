# 04 — Decisions & Reporting Rules

**Version:** `v1.2` · **Status:** active · **Authors:** Dmytro, Nazar, Maksym

## §1 Reporting Rules & Template

### §1.1 Mandatory reporting rules (`DEC-006`, `DEC-007`)
1. **No report in `reports/` = not done.** Every issue PR (`Closes #N`) must add `reports/<N>-<slug>.md` (enforced by CI `tools/report_check.py`).
2. **Report every attempt**, including failed and abandoned trials.
3. **Numbers with units**, measured with the protocol of the requirement (`context/03 §6`). Every performance number states hardware, power mode, precision, and software/JetPack versions.
4. **Decisions** list alternatives considered and evidence; any approved design change adds a `DEC-xxx` line to `§2` below.
5. **Adjustments** name every affected ID (e.g. `NAV-08`, `VLA-03`) and context section.
6. **Evidence is linked, not described** (plots/images in `reports/assets/<N>/`, logs, bags, clips, PRs).
7. **Long issues** add a dated `## Interim` section after each trial batch.

### §1.2 Canonical report template
Maintained in [`reports/TEMPLATE.md`](../reports/TEMPLATE.md) with header metadata (`Issue`, `PR`, `Author(s)`, `Date`, `Status: final | interim`) and sections: `What we did`, `Trials`, `Errors and fixes`, `Decisions`, `Adjustments`, `Evidence`, `Report-ready summary`, `Follow-ups`.

## §2 Decision Log (`DEC-001`–`DEC-017`)

| ID | Date | Status | Decision | Rationale / Alternatives | Affected IDs |
|---|---|---|---|---|---|
| **DEC-001** | 2026-12-03 | accepted | Run robot ROS 2 stack on **ROS 2 Jazzy** in the lab container (and `docker/Dockerfile` `numbat-dev:jazzy` for CI/dev) | Vendor image ships Foxy (lacks RPP, Smac 2D, keepout zones); Humble container was earlier option; Jazzy matches lab container | `SYS-03`, `EC-06`, `#3`, `#9`, `#15`, `#19` |
| **DEC-002** | 2026-12-03 | accepted | Run **Whisper (`faster-whisper` `int8`)** and the control page/parser on the **laptop** over HTTPS quick tunnel (with self-signed & dictation fallbacks) | Running Whisper on Jetson consumes shared 8 GB RAM (`G-12`); phones run no ML model | `SPE-02`, `CTL-05`, `R-08`, `R-11`, `G-12`, `#18` |
| **DEC-003** | 2026-12-03 | accepted | **Pause `yolo_seg`** during Phases 4–5 manipulation | Frees Jetson GPU compute and reduces memory pressure while VLA runs (`R-05`) | `PER-02`, `SYS-01`, `R-05`, `#41` |
| **DEC-004** | 2026-12-03 | accepted | Enforce **single publisher per TF transform** (`odom → base_footprint`, `gripper → wrist_camera`) and **single `/cmd_vel` owner** (`collision_monitor`) | Prevents TF jumping and conflicting wheel commands between Nav2 and `station_align` | `NAV-01`, `NAV-10`, `NAV-12`, `EC-09`, `#22`, `#30`, `#32` |
| **DEC-005** | 2026-12-03 | accepted | Isolate **VLA (`PyTorch`/`LeRobot`)** in its own pinned environment (`vla/env/`) behind `vla_adapter` + timestamp/workspace chunk guards | Prevents ML/ROS dependency conflicts (`R-03`) and enforces image-age (`≤ 500 ms`) and safety checks | `SYS-03`, `VLA-04`, `VLA-05`, `VLA-06`, `R-03`, `#15`, `#55`, `#56` |
| **DEC-006** | 2026-12-03 | accepted | **One issue per PR (`Closes #N`)**, bugs filed as separate `type/bug` issues, and **no report = not done** | Keeps PRs focused, reviewable, and ensures every experiment/task leaves reproducible evidence | `DEL-10`, `#1` |
| **DEC-007** | 2026-12-03 | accepted | Store all issue reports in **`reports/<N>-<slug>.md`** (images in `reports/assets/<N>/`) enforced by CI `report-check` | Single predictable location inside git, machine-checked on every PR via `tools/report_check.py` | `DEL-10`, `DEC-006`, `#1`, `#2` |
| **DEC-008** | 2026-12-03 | accepted | Formally adopt engineering specs **`G-04`, `G-05`, `G-07`, and `G-09`–`G-15`** (`context/02 §3`) | Standardizes benchmarking, Wilson CI / paired A/B testing, VLA optimization protocol, controller selection, lab safety layer, observability, speech placement, floor-mark demos, interface contract, and `ROS_DOMAIN_ID` | `G-04`, `G-05`, `G-07`, `G-09`–`G-15`, `#2` |
| **DEC-009** | 2026-12-03 | accepted | Record all **VLA demonstrations from repeatable taped floor marks** (`G-13`) with even pick-zone coverage and no nuisance cues | Prevents policy shortcuts on fixed backgrounds/orders and keeps pick/place starts within `NAV-11`/`NAV-12` tolerances | `G-13`, `VLA-01`, `VLA-02`, `R-02`, `#2`, `#58` |
| **DEC-010** | 2026-12-03 | accepted | Keep all object, box, arena, robot-limit, and model data in **validated `config/*.yaml` files** (`numbat_config`) + **spec gate** (no unapproved specimen data) | A spec change never requires a code change; `"TBD"` prevents guessing unmeasured values | `DEL-05`, `#2`, `#5`, `#12`, `#13` |
| **DEC-011** | 2026-12-04 | accepted | Make PR teammate review optional in `CONTRIBUTING.md`; merge once CI is green | Mandatory approval stalled parallel work; teammates can still request review anytime (`PR #94`) | `DEL-10`, `DEC-006`, `#94` |
| **DEC-012** | 2026-12-04 | accepted | Freeze object and box spec v1 (`config/objects.yaml` `spec_version: 1`; 3 core classes + optional `small_block` with 22–38 mm grasp faces; max 70 g; boxes 1–4 @ ~10 cm planned height) | Removes `TBD` from `small_block.grasp_part` with ≥ 2 mm gripper margin; unblocks specimen purchase (`#13`) and labeling (`#39`) (`PR #104`) | `EC-01`, `EC-02`, `EC-05`, `DEC-010`, `#12`, `#13` |
| **DEC-013** | 2026-12-05 | accepted | Refine `SAF-03`: contact-loss pause (> 3 s without `/control_heartbeat`) triggers only while `running`, **not** during return home after `Stop`; open control pages drive the heartbeat (Web Worker timer, ≥ 0.25 s apart, relayed by laptop server, no auto-resume) | After `Stop` the operator wants the robot home; a lost tab/phone on the way must not strand it mid-arena. Manual `Pause` still works while stopping (`#67`, `#126`, PRs `#116`, `#127`) | `SAF-03`, `CTL-01`, `CTL-04`, `#67`, `#126` |
| **DEC-014** | 2026-12-05 | accepted | VLA IPC & chunk-guard contract: `vla_adapter` talks to isolated policy via length-prefixed JSON + raw-blob stream socket (Unix default, TCP option) and publishes latched `/vla/active_goal`; `arm_driver` uses a depth-2 FIFO chunk queue, checks image age at arrival + execution start, checks goal/phase/interlock/fresh `TaskStatus` (≤ 3 s) before every point, and refuses VLA execution when `chunk_guard_provider` is unset | Stdlib+NumPy IPC avoids extra ROS deps (`3.8 ms` p50); per-point auth stops within `50 ms` without breaking > `0.5 s` chunks (`#55`, `#56`, PRs `#117`, `#118`) | `SYS-03`, `VLA-04`, `VLA-05`, `VLA-06`, `SAF-04`, `DEC-005`, `#17`, `#55`, `#56` |
| **DEC-015** | 2026-12-05 | accepted | Pin VLA `uv` locks to LeRobot `0.7.0` (training `PyTorch 2.14.1 cu126`; Jetson `Python 3.12` + `PyTorch 2.8.0 jp6/cu129` pending `#19`); run pilot LoRA (`r = 16`) on laptop RTX 4070 with cloud fallback for `#63`, `load_vlm_weights=False`, and per-component ONNX export | Avoids checkpoint drift across train/robot, saves 1 GB RAM on load, and fits free local GPU (`#15`, `#16`) | `SYS-03`, `EC-08`, `VLA-07`, `R-03`, `R-07`, `DEC-005`, `#15`, `#16` |
| **DEC-016** | 2026-12-05 | accepted | Operational & test-boundary rules: default rosbag storage is `mcap` (`zstd_fast`) under `$NUMBAT_BAG_DIR` or `/group/bags` with `ROS_DOMAIN_ID` guard (`G-15`); synchronized ≤ 1 Hz dataset capture uses `numbat_capture` (`/capture/*` raw serialized pass-through); `EC-04` ≥ 10 Hz arm rate is measured on robot (`#20`) while CI checks liveness (≥ 5 Hz) under `--parallel-workers 1` | Keeps colour+depth frame pairs aligned without CPU decode overhead and removes CI CPU contention flakes (`#10`, `#111`, `#121`, PRs `#106`, `#122`, `#123`) | `EC-04`, `G-15`, `PER-01`, `#10`, `#111`, `#121` |
| **DEC-017** | 2026-12-05 | accepted | Navigation, memory, and control-page implementation boundaries: per-class detection range lives in `config/models.yaml` (`perception.detection_range_m`, keeping `objects.yaml` frozen); nav nodes live in separate ROS packages; control page is a single static file served by the laptop server (stdlib rosbridge client, SSE status, `127.0.0.1` + access code, all buttons always enabled as robot is state authority) | Prevents merge conflicts across nav issues, avoids frontend toolchains for offline fallback (`CTL-05`), and ensures a stale page never hides `Stop` (`#27`, `#28`, `#29`, `#49`, `#50`) | `NAV-05`, `NAV-06`, `NAV-11`, `CTL-02`, `CTL-04`, `CTL-05`, `CTL-06`, `SYS-02`, `#27`, `#28`, `#29`, `#49`, `#50` |

## §3 Adding New Decisions (`DEC-018+`)
1. Update the relevant `config/*.yaml` or `context/*.md` (bump version + add changelog line).
2. Append a row to `§2` above (`DEC-011`, …) with date, status, alternatives, and affected IDs.

## Changelog

- **v1.2** — Recorded `DEC-011` through `DEC-017` from merged PRs `#94`, `#104`, `#106`, `#113`–`#127` (incl. `SAF-03` return-home exception `DEC-013` and object spec v1 freeze `DEC-012`).
- **v1.1** — Recorded `DEC-007` through `DEC-010` with status and affected IDs (`#2`).
- **v1.0** — Initial reporting rules (`§1`) and `DEC-001`–`DEC-006`.
