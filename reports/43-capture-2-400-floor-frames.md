# #43 — Capture ≈ 2,400 floor frames

| Field | Value |
|---|---|
| Issue | #43 |
| PR | TBD (interim, `Part of #43`) |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-08 |
| Status | interim |

## Report

**Goal / acceptance:** DEL-06, PER-01, R-10, §9.1. The bags must give `≥ 2,400` frames at least `≥ 1 s` apart, and every condition in `docs/capture-protocol.md` must be ticked off. Bags are stored with checksums, and the storage location is documented.
**Result:** partial (interim 1 of n). Batch 1 recorded `17` bags with `890` RGB-D pairs. After QA, `739` pairs are kept: train `393`, val `194`, test `152`. That is `31 %` of the 2,400 target. Spacing was `min 1.000 s` and `p50 1.004 s`, the largest skew was `20.0 ms`, and the driving speed peaked at `0.273 m/s` (`≤ 0.3 m/s`). Only **1 of 6** lighting × floor conditions is covered (bright light, light floor). There are still no `bg` (empty floor or look-alike) sessions and no demo-room sessions. Every bag has a `SHA256SUMS` file.

### Interim 1 — 2026-12-08 (bright light, light floor; all three splits)

#### What we did
- **Setup:** AgileX LIMO Cobot with a Jetson Orin Nano (L4T R35.4.1, `nvpmodel` mode 0, 15 W) and a DaBai DC1 camera. The container image is `ros2-jazzy-limo-arm:20261126`, run as `--user 1000:1000 --group-add 20 --group-add 44 --group-add 46` with `ROS_DOMAIN_ID=2`.
  - Drivers: `limo_base` (`/dev/ttyTHS0`) and `orbbec_camera dabai.launch.py depth_registration:=true color_fps:=15 depth_fps:=15` (`ALIGN_D2C_HW_MODE`), with a deadman web teleop on `:8888`. Driver logs are kept with each bag.
  - Recorder: `tools/record_frames.sh` (perception preset, `--max-rate 1`), writing MCAP with `zstd_fast`.
- **Lab helpers:** committed in [`tools/capture43/`](../tools/capture43/README.md).
  - `rec_block.sh` writes `session.yaml` with split, specimens, lighting, floor, layout, rotation and notes. It also writes `SHA256SUMS`, `bag-info.txt` and the camera parameters.
  - `qa_bag.py` writes a contact sheet plus spacing, skew, depth validity, luminance, blur and odometry stats.
  - `qa_select.py` writes an exclusion manifest. Raw bags are never edited.
- **Arm (myCobot 280):** stowed by hand and then locked in place with `arm_lock_here.py` at `[-10.1, 121.4, -135.1, 12.7, 9.5, -136.1]°` (error_info `0`, J5 `≤ 160°`), so it stays out of the camera's view. See Adjustments.
- **Specimens per split** (`config/specimens.yaml`, DEC-019). No split was mixed within a session.
  - train: `screwdriver_01`, `screwdriver_04`, `eraser_01`, `eraser_04`, `glue_stick_01`, `glue_stick_04`, `small_block_01`, `small_block_02`, `small_block_05`
  - val: `screwdriver_03`, `eraser_02`, `glue_stick_03`, `small_block_03`
  - test: `screwdriver_02`, `eraser_03`, `glue_stick_02`, `small_block_04`, `small_block_06`
- **Layouts:**
  - A, B, C and D are the protocol rotations (`0`, `90`, `180` and `270°`), with each object moving to a different spot.
  - R is a random placement (train only).
  - Routes:
    - Layout A used an edge loop.
    - From layout B on, a **star route**: radial approaches from `1.5 m` to `0.5 m` and back out with a turn, so the camera always faces the patch.
    - Two R sessions were driven by scripts (`auto_drive.py`, `auto_perimeter.py`) with operator approval.
- **Storage:**
  - On the robot: `/home/agilex/recordings/yolo-bulk-43/` (`525 MiB`).
  - Laptop copy, checked against every `SHA256SUMS` (`17/17` OK): `robot-captures/yolo-bulk-43/` in the working copy, git-ignored.

#### Trials (bag index)
| # | Session (`2026-12-08_…`) | Split / layout | Drive | Duration (s) | Pairs | Kept | Max vx (m/s) | Dist. (m) | Lum. min–max | Observation |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | `21-17-38-train-…-layoutA` | train A | manual, edge loop | 74.2 | 53 | 45 | 0.222 | 5.56 | 162–194 | The edge route wastes frames, and the operator is visible in some of them |
| 2 | `21-26-44-train-…-layoutB` | train B | manual, star v1 | 74.1 | 56 | 50 | 0.231 | 7.12 | 163–197 | |
| 3 | `21-38-06-train-…-layoutC` | train C | manual, star v2 | 74.2 | 54 | 47 | 0.273 | 7.11 | 174–196 | |
| 4 | `21-43-51-train-…-layoutD` | train D | manual, star v2 | 74.2 | 54 | 51 | 0.217 | 8.26 | 167–203 | Best coverage of the batch: [contact sheet](assets/43/contact-train-layoutD.jpg) |
| 5 | `21-49-06-train-…-layoutR` | train R | manual | 74.2 | 54 | 34 | 0.218 | 5.87 | 166–199 | Room light was reduced, but the scene stayed bright, so it was relabelled bright. 17 duplicates |
| 6 | `21-57-40-train-…-layoutR` | train R | scripted fan (`auto_drive.py`) | 79.2 | 57 | 45 | 0.134 | 2.37 | 164–194 | Blocked by furniture. 12 duplicates |
| 7 | `22-06-05-train-…-layoutR` | train R | scripted geofenced ring (`auto_perimeter.py`) | 107.2 | 80 | 71 | 0.169 | 4.62 | 155–200 | Stopped at the `100 s` time limit after waypoint 6 of 8 |
| 8 | `22-12-35-train-…-layoutR` | train R | scripted geofenced ring, `LOOK_S 2.5 s` | 131.1 | 95 | 50 | 0.161 | 3.70 | 151–194 | Lights off, but window daylight kept the scene bright, so it was relabelled bright. Blocked by a radiator; the 30 pairs after `86 s` are excluded: [excluded sheet](assets/43/excluded-train-R-perimeter2.jpg) |
| 9 | `22-28-57-val-…-layoutA` | val A | manual, star | 59.2 | 44 | 39 | 0.242 | 6.33 | 164–195 | |
| 10 | `22-32-28-val-…-layoutA` | val A, retake | manual, star, closer | 59.2 | 43 | 41 | 0.222 | 8.88 | 165–201 | Both A takes are kept (distinct frames) |
| 11 | `22-35-57-val-…-layoutB` | val B | manual, star | 59.2 | 41 | 37 | 0.227 | 8.58 | 166–196 | |
| 12 | `22-43-33-val-…-layoutC` | val C | manual, star | 59.2 | 45 | 40 | 0.218 | 6.38 | 166–198 | |
| 13 | `22-48-54-val-…-layoutD` | val D | manual, star | 59.2 | 43 | 37 | 0.225 | 8.00 | 170–200 | |
| 14 | `22-55-21-test-…-layoutA` | test A | manual, star | 59.1 | 42 | 34 | 0.217 | 7.34 | 168–198 | Battery `11.6 V` |
| 15 | `22-58-58-test-…-layoutB` | test B | manual, star | 59.2 | 44 | 38 | 0.217 | 7.75 | 171–198 | [contact sheet](assets/43/contact-test-layoutB.jpg) |
| 16 | `23-06-50-test-…-layoutC` | test C | manual, star | 59.2 | 43 | 39 | 0.225 | 8.23 | 167–199 | Battery `11.5 V` at rest |
| 17 | `23-09-55-test-…-layoutD` | test D | manual, star | 59.2 | 42 | 41 | 0.227 | 7.31 | 166–199 | Battery `11.4 V` at rest |
| **Σ** | | train 8 / val 5 / test 4 | | **1,220.6** | **890** | **739** | **0.273** | | | Rate: `25.8 MiB/min` and `36` kept pairs per minute |

**Same in every bag:** spacing `min 1.000 s` and `p50 1.004 s`; largest colour–depth skew `≤ 20.0 ms`; median valid-depth fraction `0.56–0.67`; median blur (Laplacian variance) `≥ 338`; `rgb8` colour and `16UC1` depth at `640×480`.

**Totals against the protocol targets:**
| Split | Target (core + bg + demo) | Kept | Specimen-free frames kept as background |
|---|---:|---:|---:|
| train | 1,500 | 393 | 17 |
| val | 300 | 194 | 8 |
| test | 600 | 152 | 7 |

#### QA / frame selection
`tools/capture43/qa_select.py` (v2) writes `<session>/qa/exclude.json`. A copy of every manifest is in [`assets/43/exclude/`](assets/43/exclude/). Reasons for exclusion:
- `no_specimen`: no saturated colour blob of at least `12 px` (HSV `s > 55`, `v > 50`) in the bottom 60 % of the image.
- `duplicate`: the robot is still (`|v| < 0.01 m/s`, `|w| < 0.02 rad/s`) and the mean absolute grey difference to the last kept frame is below `4.0`.
- `t_after`: a manual cut after a stall.

By operator decision, only **half** of the pure `no_specimen` frames are dropped. The other half stay as background negatives (`kept_as_background: true`). Duplicates and `t_after` frames are always dropped. Excluded in total: `151` pairs (`41` no-specimen, `80` duplicate and `30` t_after; some frames have more than one reason).

#### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `/odom` peaked at `0.312 m/s` (`> 0.3`) in the teleop check before trial 1, with no bag recording | The teleop cap was `0.25 m/s` with no ramp, so the `limo_base` speed controller overshot | Lowered `VX_MAX` to `0.20 m/s` and added a ramp (`0.02 m/s` per 50 ms; slowing down is immediate; reversing stops first). The highest speed in any recorded bag is `0.273 m/s` |
| Arm angles were far from `carry_pose_deg` at the start | Leftover pose from earlier work | No blind large move: the operator stowed the arm by hand and `arm_lock_here.py` locked it with servo hold |
| Edge-loop route (trial 1) gave frames with no specimens, and the operator was in the frame | The camera faced away from the patch at the corners | Switched to the star route (trials 2–17) |
| Two "dim" sessions (5, 8) were as bright as the bright sessions | Camera auto-exposure; daylight from the window | Relabelled `bright` in `session.yaml` (the comment keeps the original label). Dim light needs blinds closed or an evening session |
| Scripted fan drive (trial 6) stopped at furniture and gave duplicate frames | Depth-band obstacle stop (`< 0.5 m`) near tables and chairs | Replaced by the geofenced ring (`auto_perimeter.py`: 2×2 m fence, forward legs only, E-STOP) |
| Ring drive stopped at the time limit (trial 7) and at the radiator (trial 8) | `T_LIMIT 100 s`; the 2×2 m area overlapped a wall | Pairs after the stall are cut with `t_after 86 s`. Next time, leave `≥ 0.6 m` of clear floor around the area |
| `qa_select.py` v1 excluded frames that did show specimens | Thresholds were too strict for small, far or pale specimens (`60 px`, `s > 90`) | v2: `12 px`, `s > 55`, `v > 50`, rows 40–100 % |

#### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Keep raw bags and drop frames through an exclusion manifest | Re-record, or trim bags | Raw data stays reproducible, and the manifests are reviewable ([assets/43/exclude/](assets/43/exclude/)) | — |
| Keep half of the specimen-free frames as background negatives | Drop all of them | Operator decision. Some negatives help, but the protocol's real `bg` sessions are still needed | — |
| Star route as the standard manual route | Edge loop | Trials 2–4 kept `47–51/54–56` pairs, against `45/53` for the edge loop, and the operator stays out of the frame | — |
| Use batch 1 for a **mock YOLO training** run (train, then validate on val, then test) | Wait until all 2,400 frames exist | Tests the extraction → labelling → training pipeline end to end. Results apply to bright light on a light floor only; nothing is tuned on test | — |

#### Adjustments
- **Arm hold pose during capture:** `[-10.1, 121.4, -135.1, 12.7, 9.5, -136.1]°`, which is not `carry_pose_deg [10.0, 30.9, -62.1, -91.4, -15.9, -90.0]` in `config/robot.yaml`. Capture only; affects #21 (carry pose not yet confirmed). Config is unchanged.
- **Teleop limit for capture:** `0.20 m/s` with a ramp, instead of `0.25 m/s`. Affects R-10 (`≤ 0.3 m/s`) and the #135 setup notes.
- **Spec discrepancy, not yet applied:** `config/specimens.yaml` lists `glue_stick_02` and `glue_stick_04` as unbranded, but both small glue sticks are BISON. This needs a DEC before `config/` changes (affects DEC-019 and `config/specimens.yaml`).

#### Remaining for #43
| Condition (`docs/capture-protocol.md`) | Status |
|---|---|
| bright light, light floor | ✅ this batch |
| dim light, light floor | ❌ (blinds closed or evening) |
| directional light, light floor | ❌ (lamp) |
| bright, dim and directional light on a dark or textured floor | ❌ (record a deviation if no such floor is available) |
| `bg`: empty floor plus look-alike objects (270 / 54 / 108) | ❌ |
| demo room (150 / 30 / 60) | ❌ (if available) |
| `numbat-dataset extract` (`--color-topic /capture/color/image_raw --depth-topic /capture/depth/image_raw --max-pair-skew-ms 20 --depth-is-aligned`) with `exclude.json` applied | ❌ (laptop, no robot needed) |

#### Evidence
- Bags: `/home/agilex/recordings/yolo-bulk-43/<session>/bag/` on the robot. The laptop copy (`robot-captures/yolo-bulk-43/`) was checked against each `SHA256SUMS`.
- Per session: `session.yaml`, `bag-info.txt`, `camera-params.yaml`, `nodes.txt`, `topics.txt`, `qa/qa.json`, `qa/contact-sheet.jpg`, `qa/exclude.json` and `qa/excluded-sheet.jpg`. Driver logs are in `drivers-2026-12-08_*/`.
- Sheets: [train D contact sheet](assets/43/contact-train-layoutD.jpg), [test B contact sheet](assets/43/contact-test-layoutB.jpg), [train R ring, excluded frames](assets/43/excluded-train-R-perimeter2.jpg).
- Exclusion manifests: [assets/43/exclude/](assets/43/exclude/).
- **Measurement setup:**
  - Hardware: Jetson Orin Nano, L4T R35.4.1, `nvpmodel` mode 0 (15 W); DaBai DC1 at 640×480, 15 fps, `ALIGN_D2C_HW_MODE`.
  - Software: `ros2-jazzy-limo-arm:20261126`; myCobot 280 with `pymycobot 4.0.6`.
  - Battery: `11.9 V` at the start, `11.4 V` at the end.

#### Report-ready summary
The first bulk capture session for the YOLO dataset recorded 17 RGB-D bags (20.3 min, 525 MiB) in bright light on a light floor. After automatic QA, 739 of 890 pairs are kept, with all three specimen splits recorded in separate sessions (train 393, val 194, test 152). Spacing (≥ 1.000 s), colour–depth skew (≤ 20 ms) and driving speed (≤ 0.273 m/s) all met the protocol. The batch is 31 % of the 2,400-frame target and covers one of the six lighting × floor conditions, so it serves as input for a mock training run while the dim, directional, dark-floor, background and demo-room sessions are still to be recorded.

### Follow-ups
- #43 interim 2: dim and directional light, the dark floor, `bg` and look-alike sessions, and the demo room.
- Mock YOLO training on batch 1 (extract → label → train → val → test), feeding #44.
- DEC needed for the glue-stick brand in `config/specimens.yaml`.
