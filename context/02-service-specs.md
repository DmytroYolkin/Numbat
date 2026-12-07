# 02 — Service Specifications, Deliverables & Engineering Specs

**Version:** `v1.1` · **Status:** active · **Authors:** Dmytro, Nazar, Maksym

## §1 Service & Process Boundaries

1. **Laptop Control & Speech Service (`laptop/`):** Serves control page & dashboard, runs `faster-whisper` (`int8`) + `CommandParser`, exposes HTTPS via Cloudflare quick tunnel (with offline self-signed & dictation fallbacks), and communicates with the robot over `rosbridge` (`/task_command`, `/task_status`, `/task_report`, `/control_heartbeat`, `/metrics`).
2. **Robot ROS 2 Jazzy Stack (`ros2_ws/src/`):** Runs navigation, perception, coordination, `station_align`, `arm_driver`, and `vla_adapter` in the lab Jazzy container (`/group/ws/src`, no `sudo`).
3. **Isolated VLA Process (`vla/`):** Runs `SmolVLA` / `X-VLA` inference in its own pinned Python environment (`SYS-03`, `DEC-001`, `DEC-014`) and exchanges observations and timestamped `ActionChunk` messages with `vla_adapter`.
4. **Configuration Single Source of Truth (`config/`):** `objects.yaml`, `arena.yaml`, `robot.yaml`, `models.yaml` (validated by `numbat_config`, `DEC-010`).

## §2 Deliverables Register (`DEL-01`–`DEL-10`)

| ID | Deliverable | Acceptance / location |
|---|---|---|
| **DEL-01** | Per-layer ROS 2 launch files & top-level bring-up | One launch per layer (`drivers`, `localisation`, `navigation`, `perception`, `manipulation`, `control`) + top-level launch (`#68`) |
| **DEL-02** | Exported running system architecture | `rqt_graph`, topic/QoS list matching `docs/topics.md`, and `view_frames` TF diagram in `docs/architecture/` (`#74`) |
| **DEL-03** | Live metrics node & web dashboard | `/metrics` (`DiagnosticArray`) + responsive dashboard with Computing, Models, and Task panels (`#69`, `#70`) |
| **DEL-04** | Laptop & phone control page with HTTPS tunnel | Voice push-to-talk, buttons for all commands, status, task report, QR + access code + offline fallbacks (`#50`, `#51`) |
| **DEL-05** | Validated configuration & spec freeze | `config/*.yaml` validated by `numbat_config` (`#5`, `#12`, `#13`) |
| **DEL-06** | Datasets & collection protocols | 2,400-frame YOLO-seg dataset (`#39`, `#43`, `#44`), 440 VLA demo episodes (`#57`, `#61`, `#62`), 150+100 speech clips (`#52`) |
| **DEL-07** | Whole-task evaluation & task reports | 10 full runs scored with Wilson CI, objects/min, interventions, failures by cause (`#75`) |
| **DEL-08** | Demo runbook, checklist & backup video | Team-reviewed demo runbook (`#86`) + best full successful run backup video (`#75`) |
| **DEL-09** | Model-selection & edge optimization reports | Assembled write-ups comparing baselines and optimized VLA/YOLO variants (`#84`) |
| **DEL-10** | Repository bootstrap, templates & CI report-check | Fixed layout, `COLCON_IGNORE`, issue/PR templates, `report-check` workflow (`#1`) |

## §3 Adopted Engineering Specs (`G-01`–`G-15`)

Specs `G-04`, `G-05`, `G-07`, and `G-09`–`G-15` are formally adopted into Numbat under `DEC-008`.

| ID | Spec | Engineering requirement |
|---|---|---|
| **G-01** | Spec traceability | Every requirement, check, risk, deliverable, and decision ID resolves to `context/` |
| **G-02** | Mock-first development | Robot-free code is tested against `numbat_mock` and synthetic/public fixtures before lab time |
| **G-03** | No guessed measurements | Unknown physical/model values stay `"TBD"` in `config/` until measured in a report |
| **G-04** | Standard benchmark harness | All latency, rate, RAM, and Jetson power/energy numbers use `numbat_bench` (`10` warmup, `≥ 100` timed runs, batch `1`, setup metadata) |
| **G-05** | Statistical rigor (Wilson CI & paired A/B) | All success rates report Wilson 95 % CI; live model comparisons use ≥ 20 interleaved paired trials from identical start marks with blind scoring |
| **G-06** | Roofline & Jetson fit gating | Predict memory/bandwidth fit (`#8`) before hardware runs; verify `EC-04`/`EC-07` on Jetson (`#20`, `#23`) before selecting VLA (`#59`) |
| **G-07** | Fair VLA optimization protocol | Compare FP16 baseline, INT8 PTQ, FFN pruning (10/20%), KD, and knob sweeps (`#80`) on identical calibration set & live A/B protocol (`#76`–`#84`) |
| **G-08** | Specimen-isolated dataset splits | No physical specimen, capture session, or identical frame may appear in more than one split |
| **G-09** | Cheapest passing controller | Compare Nav2 controllers (`RPP`, `DWB`, `MPPI`) under identical tolerances and keep the lowest-CPU option passing `NAV-08` (`#35`) |
| **G-10** | Lab safety layer | Independent lab container safety layer (`§5` below): `0.4 m/s` max linear, `1.5 rad/s` max angular, `0.5 s` `cmd_vel` timeout (`config/robot.yaml`) |
| **G-11** | Live observability | Publish `tegrastats` + node latency/rate/deadline-miss metrics on `/metrics` and render on live dashboard (`#69`, `#70`) |
| **G-12** | Speech compute placement | Whisper runs on the laptop (`SYS-02`, justified under `DEC-008`); Jetson memory/compute increment is accounted for in budget (`#8`) only as a rejected alternative |
| **G-13** | Repeatable demo placement | Robot on taped floor marks (`DEC-009`); demonstrations from the scripted expert with self-reset over the measured grasp-feasibility zone, no nuisance cues (`DEC-018`, `#137`) |
| **G-14** | Frozen interface contract | Topics, QoS profiles, actions, and services match [`docs/topics.md`](../docs/topics.md) (`#4`, `#68`, `#74`) |
| **G-15** | Lab isolation & domain ID | Each robot uses its assigned `ROS_DOMAIN_ID` (never shared `0`), `ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET`, no `sudo`, `/group/ws/src` (`#10`, `#19`, `#68`) |

## §4 Service Interfaces
See [`docs/topics.md`](../docs/topics.md) for the exact topic, QoS, action, and service contract.

## §5 Lab Container Safety Layer (`G-10`)
The lab robot container enforces an independent velocity-limiter / watchdog layer below Numbat's `0.3 m/s` cap (`SAF-01`):
- `lab_safety_layer.max_linear_speed_mps`: **0.4 m/s**
- `lab_safety_layer.max_angular_speed_radps`: **1.5 rad/s**
- `lab_safety_layer.cmd_vel_timeout_s`: **0.5 s** (base stops if `/cmd_vel` stops arriving; Numbat's `20 Hz` loop satisfies this with 10× margin)

## Changelog

- **v1.1** — 7 Dec 2026: DEC references aligned with the reconciled decision log (`context/04` v1.4): DEC-001/014 instead of the old DEC-005 wording; G-12 under SYS-02/DEC-008; G-13 → scripted expert (DEC-018).
- **v1.0** — Initial service specs, `DEL-01`–`DEL-10` deliverables, and `G-01`–`G-15` engineering specs (`DEC-008`, `#2`).
