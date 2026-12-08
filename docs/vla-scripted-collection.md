# VLA dataset collection: scripted expert with self-reset

| Field | Value |
|---|---|
| Status | **Decided** — DEC-018, 7 Dec 2026 (#137). Numbered 018 because DEC-012…017 are already used in the repo decision log (PR #110) |
| Replaces | Gamepad teleop (#57, #58). No gamepad is available; #58 and PR #129 are closed |
| Context | §9.1, §8.3, DEC-009, G-13, R-02, EC-09, VLA-01, VLA-02, NAV-11, NAV-12 |
| Issues | #137 (decision) · #134 FK · #138 IK · #139 feasibility map · #140 pick expert · #141 place expert · #142 session runner · #143 recorder · #144 coordinator look pose · #145 protocol · #60 pilot · #61/#62 bulk |

Values marked *(proposal)* are not decided yet. "Not defined yet" items are listed in §15.

## 0. Summary

- **Method:** a scripted expert with self-reset. The arm puts the object down at a pose (r, θ, yaw) that the program chose, so the coordinates are always known. Recording starts in a look pose, and the robot picks the object back up. No gamepad, and nobody types coordinates.
- **Camera:** the ET-S231 sits in the new 3D-printed holder and looks at the fingers. It sees the object while the gripper approaches and grasps, so the VLA can correct its motion along the way.
- **Robustness:**
  - poses are sampled over the whole measured reachable zone, every yaw included, with extra samples at the edges;
  - the look pose is deliberately aimed a little off, to match map error;
  - 25 % of episodes get small pushes that the expert corrects;
  - all train specimens are used.
- **Labels:** each frame stores the expert's clean joint target (6 joints + gripper). Noise only affects what the arm actually executes.
- **Same loop, more uses:** because the robot always knows where the object is, the loop also runs automatic evaluation and later correction rounds (DAgger, R-02).

## 1. Current state (repo, 7 Dec 2026)

| Item | Status |
|---|---|
| `numbat_recording` + `vla/recording/export.py` (#57, PR #105) | Merged. Gamepad only; episode metadata fixed for the whole session; staging = raw PPM images (≈ 18.4 MB/s); action = command sent to the arm; 10 Hz default |
| #136 Recorder camera topics ≠ `docs/topics.md` | Open (bug) |
| #134 FK for the arm driver's hardware gate | Open. Blocks any real arm motion through our driver |
| #21 EC-01/02/03/05 (reach, gripper, view, drop height) | Open. Only a qualitative gripper note; `config/robot.yaml`: `pick_zone_polygon_m`, `carry_pose_deg`, `gripper_max_opening_mm`, `workspace_box_m` = TBD |
| #20 EC-04 (joint-state rate, replay) · #22 / #14 EC-09 (wrist camera) | Open |
| #58 Demonstration protocol (PR #129) | Closed (gamepad-based). Reusable parts: no shortcuts in view, disjoint specimen splits, counts 165 + 165, 25–30 % distractors, 10–15 % recoveries |
| VLA adapter (#55, PR #117) | Merged. Inputs: `wrist_camera/image_raw`, optional `camera/color/image_raw` (`use_base_image: false` by default), `joint_states`, instruction. Outputs timestamped `action_chunks`. Success / failure / uncertain comes from the policy server |
| Chunk guards (#56, PR #118), coordinator (#67, PR #116) | Merged. The coordinator calls `manipulate(pick)` straight after parking, from carry pose. There is no look-pose step yet |
| #60 pilot, #61/#62 bulk, #63 training | Open. Blocked by #134, #21, #20, #22 |

## 2. Hardware setup

| Part | Setup |
|---|---|
| Wrist camera | ET-S231 in the printed holder: 39 × 39 × 16 mm; board 32 × 32 mm with 28 × 28 mm screw pattern; 3 pin holes Ø 4.90 mm at 11.314 mm pitch (the diagonal of the LEGO 8 mm grid); cable exit on the side. Attached to the gripper with LEGO pins, looking at the fingers. Must stay rigid; focus set for 5–20 cm and marked; never touched again after the first VLA episode (G-13, EC-09) |
| Base camera | Recorded every time. The VLA uses it only if training shows it helps (`use_base_image`) |
| Floor | The real arena floor (speckled terrazzo in the lab). Data and demo on the same floor |
| Pick area | Robot on its floor marks. No position template needed: poses are generated in the arm's coordinates |
| Place area | Box placed at the "docked" position relative to the robot (marks on the floor) + a small printed cradle on the side of the robot, within reach, as a source with a known pose (§7) |
| Safety | One person at the power switch (SAF-02); base moves only with the arm in carry pose (SAF-04) |

## 3. Geometry: where the arm can grasp

**Arm frame:** origin on the J1 axis at floor level. r = distance, θ = angle left/right, yaw = object rotation. Floor height comes from calibration. The arm frame is a fixed offset of `base_footprint` (measured in #21, implemented in #134).

**Grasp-feasibility map** (new, built once, #139):
1. Sweep (r, θ, gripper yaw) through IK for a top-down grasp: joint limits, no collision with the robot body or the camera holder, wrist not at a singularity.
2. Check it on the robot with scripted grasps (gate G2).
3. Result: the feasible zone for each class. It goes into `config/robot.yaml` → `pick_zone_polygon_m` (EC-01) and is used by both the data sampler and the parking logic (NAV-11).

**Coupling with navigation:** NAV-11 parks so the object lands in the central part of the feasible zone. Data covers the whole zone plus the edges, so the training data is always wider than what parking produces.

## 4. Pick session: the loop

**Start (human, once):** put the object in the open gripper → press "close" → the program takes over.

**Each cycle:**
1. The program picks the next pose (r, θ, yaw) from the schedule. The arm puts the object down there and releases it (not recorded).
2. The arm goes to the look pose: gripper pointing down at a set height above the estimated point. J1 is aimed at θ with a deliberate error; the gripper is open.
3. **[recording starts]** The expert descends, aligns its yaw, closes, lifts ≥ 5 cm and holds 3 s (VLA-01 criterion). **[recording stops]** A success flag is written.
4. Back to step 1 with a new pose; the object is still in the gripper.

**The human only steps in:**
- on a failure (the program pauses and asks);
- to swap the specimen when the schedule says so;
- to place or remove distractors in the zone the program shows.

**Rough pace (estimate):** ~25 s per cycle, so 165 pick episodes ≈ 70 min of robot time plus swaps.

## 5. The scripted expert (how the code grasps)

**Grasp target from the put-down pose:** the robot grasps where it released the object, with gripper yaw = J6 at release. Example: the screwdriver is always grasped at the handle, because that's where it was held.

**Per-class grasp parameters** in `config/objects.yaml` / `config/specimens.yaml` (DEC-010):

| Parameter | Value |
|---|---|
| Grasp height | Above the floor, ≥ 3 mm clearance for the fingers |
| Opening before descent | Object width + ~10 mm, within the gripper range |
| Close value | From #21 |
| "Holding" threshold | Gripper value from #21 |
| Yaw symmetry | Eraser and glue stick: 180°. Screwdriver: 360° (handle side) |
| Handle offset | Screwdriver, per specimen |

**One consistent gripper yaw:** the parallel gripper is symmetric, so the gripper yaw is always put into [−90°, +90°]. This avoids two equally valid answers in the data, which the model would average into a bad one. The IK (#138) applies this rule *relative to the target's bearing* (gripper yaw − θ in [−90°, +90°)), so J6 never wraps through ±180° anywhere in the zone.

**Motion = a controller, not a recorded path:**
- waypoints: pre-grasp above the object (~60–80 mm) → slow descent → close → lift → hold;
- 10 Hz: read joints → FK → small step toward the waypoint (≤ 10 mm per step *(proposal)*) → IK → joint target → `arm/joint_targets`, so the `arm_driver` guards still apply.

**Noise (DART)** in 25 % of episodes *(proposal)*: 1–2 pushes of 10–20 mm sideways or 5–10° in yaw, lasting 0.5–1 s, applied to the executed command. The label stays the clean target. The expert corrects itself, and that correction is in the data.

**Recovery starts** in 10–15 % of episodes: the look pose is shifted by 30–60 mm, or the first approach is deliberately off-centre and then corrected.

**Success check:** after closing, the gripper is not fully closed (object inside) and the lift height by FK is ≥ 5 cm, held 3 s. Otherwise the episode is a failure and is not used for training. If the expert retries inside the same episode and succeeds, it counts as a recovery episode.

## 6. Robustness over the whole range

| Factor | How we cover it |
|---|---|
| Position | Even, stratified sampling over the whole feasible zone + ~20 % extra at the edges *(proposal)*. Positions are continuous, not grid points |
| Object yaw | Eraser and glue stick: full 0–180°. Screwdriver: full 0–360°. Even spread |
| Aiming error (map / parking) | J1 in the look pose off by ± atan(60 mm / r), about ±12–17° over the zone; look height ±20 mm *(proposal)*. Must be at least the measured error of NAV-11 (#37) |
| Specimens and colours | Schedule train and validation separately using the IDs and splits in [`config/specimens.yaml`](../config/specimens.yaml). Reserve test specimens for live evaluation. |
| Distractors | 25–30 % of episodes: the program shows a free zone ≥ 8 cm from the target, the human puts 1–2 objects there |
| Light | Several sessions at different times / room lights; part in the exam room if possible (R-10) |
| Order | Random schedule (class, pose, specimen); no long runs of the same thing |
| Base camera view | If `use_base_image` gets turned on: random base offsets of ±2 cm / ±3° between blocks, done by code with the arm in carry pose |

## 7. Place session

- The robot stands at the box marks. The box geometry relative to the arm is known.
- The robot's own small base moves: ±2 cm / ±3° (NAV-12 tolerance) between episodes, done by code. The box position in the arm frame = nominal − measured move.

**Loop:**
1. The arm takes the object from the cradle with a random offset along the object axis (±10–15 mm) and small yaw variation (not recorded) → carry pose.
2. **[recording]** over the box → lower → open → retreat **[stop]**.
3. A human moves the object from the box back to the cradle (~5 s).

**Success:** gripper open, and the object is no longer between the fingers in the wrist camera image.

**Rough pace (estimate):** ~25–30 s per episode; 165 place episodes ≈ 80 min.

## 8. What gets recorded

| Per frame (10 Hz *(proposal)*, set by EC-04) | Source |
|---|---|
| `observation.images.wrist` | `wrist_camera/image_raw` |
| `observation.images.base` | `camera/color/image_raw` |
| `observation.state` (6 joint angles rad + gripper 0..1) | `joint_states`, one read per tick |
| `action` (6 joint targets rad + gripper) | Expert's clean label (`action_source=label`) |
| `task` | `pick_instruction` / `place_instruction` from `config/objects.yaml` |

**Per episode:** class, specimen, r/θ/yaw, gripper yaw, look-pose error, noise or recovery flags, distractor + zone, success + reason, session, light, code commit, calibration version, camera focus mark.

**Episode boundaries:**
- pick = from the moment the look pose is reached → until the 3 s hold ends;
- place = from carry pose at the box → until the retreat ends.

**Sync:** image and joint state ≤ 50 ms apart *(proposal)*; otherwise the frame is dropped.

**Storage:** raw PPM ≈ 0.37 GB per 20 s episode, ≈ 120 GB for 330 episodes. Staging must use compressed images (JPEG/PNG) before bulk recording (#143).

## 9. Matching the deployed system

- **Coordinator change (#144):** before `manipulate(pick)`, add a `look_pose` step. It aims J1 at the target's bearing from `target_memory`, points the gripper down at the look height, and opens the gripper. Without it, the VLA in the real run starts from carry pose, which the data doesn't contain.
- Same topics, same `arm_driver` guards, same units (rad + gripper 0..1); the adapter's handling of normalised outputs stays as it is.
- **Place:** after `align_station` (≤ 2 cm / 3°) the arm is in carry pose, exactly like the start of a place episode.

## 10. Software: what exists and what is missing

| Component | Status | Issue |
|---|---|---|
| Kinematics: FK (driver gate) + IK for a top-down grasp, pure Python | FK done (G1 on the robot open); IK done (`numbat_kinematics.ik`, closed form, FK-checked) | #134, #138 |
| Calibration: floor height, tool-tip length, arm offset on the robot, FK vs `get_coords` | Missing | #21, #134 |
| Grasp-feasibility map → `pick_zone_polygon_m` | Missing | #139 |
| Expert: put-down, pick, noise, success check, per-class parameters | Missing | #140 |
| Place expert + cradle (print) | Missing | #141 |
| Session runner + schedule generator + operator prompts + base offsets | Missing | #142 |
| Recorder: start/stop via services, metadata per episode, `action_source=label`, one serial read, compressed staging, topics | Partly (gamepad version merged) | #143, #136 |
| Export to LeRobot | Done (`export.py`); keep fps / units checks | #57 |
| Coordinator `look_pose` step | Done: `manipulate(look_pose)` before every pick, joints from `numbat_kinematics.look` (shared with the expert) | #144 |
| Protocol for scripted sessions (replaces the closed gamepad version, PR #129) | Missing | #145 |

## 11. Gates before bulk recording

| Gate | Check | Pass *(proposal unless cited)* | Issue |
|---|---|---|---|
| G0 Hardware | #21 values in config, #20 rate ≥ 10 Hz + replay, #22 holder fixed, focus marked, view video OK | All done, report filed | #20, #21, #22 |
| G1 Calibration | FK vs `get_coords` at ≥ 10 poses; tool tip vs floor grid at ≥ 5 points | Error ≤ 3 mm | #134 |
| G2 Expert reliability | Scripted grasps over the zone: ~9 regions × 4 yaws × 3 tries per class | ≥ 95 % overall, ≥ 90 % in every region | #140 |
| G3 Recording | Exported episodes load in training; skew ≤ 50 ms; drop rate; object visible in the first frame (5 % spot check) | Load passes; ≥ 95 % of episodes exportable | #143 |
| G4 Pilot | 20 episodes of one class → short LoRA → 10 rollouts at off-grid poses + edges + yaws | Go / no-go written in the report | #60 |

## 12. Volumes (unchanged from §9.1 / PR #129)

- Pick: 3 classes × (50 train + 5 val) = 165
- Place: 3 boxes × (50 + 5) = 165
- Pilot: 20
- Small blocks later (#66): 110

## 13. Evaluation and correction rounds (bonus of self-reset)

- **Automatic evaluation (VLA-01):** the robot puts the object at a pose it knows (stratified: centre / edge, all yaws, test specimens, with and without distractors). The VLA picks; the success check scores it; the robot puts the object back. Report success per region (a heat map) with Wilson intervals.
- **DAgger (R-02):** when the VLA goes wrong, the expert takes over from the current state (it knows the true pose) and labels the correction → retrain.

## 14. Decision (recorded)

**DEC-018** (DEC-012 = spec v1; DEC-013…017 are taken in the repo log): VLA demonstrations come from a scripted expert with self-reset. The arm places the object at a sampled pose inside the measured grasp-feasibility zone. The recorded pick starts from a look pose with injected aiming error. Actions are the expert's clean joint targets; noise only affects execution. Place demos are scripted from the docked pose, with base offsets done by code. The wrist camera sits in the 39 × 39 × 16 mm holder and looks at the fingers. Gamepad teleop is dropped (no gamepad available).

Affects: §9.1, DEC-009 (pick template no longer needed), G-13, R-02, EC-09, #57/#58/#60–#62, #134, coordinator. Doc 01 → v1.6 with changelog entry; doc 04 → v1.3.

## 15. Not defined yet

Feasible zone (EC-01) · gripper values and "holding" threshold (EC-02) · carry pose · look height and FOV coverage · fps (EC-04) · noise sizes and shares · calibration and expert-reliability thresholds · NAV-11 parking spread (#37) · cradle design · how the policy server decides "success".

## 16. Risks

| Risk | Mitigation |
|---|---|
| Uniform scripted demos → brittle policy | Noise, recoveries, look-pose error, continuous sampling, edge extra; evaluate off-grid and at edges |
| IK / calibration not accurate enough at the floor | G1 / G2 gates; per-region success map |
| Glue stick rolls after put-down | Put down at slow speed, short settle time; check in G2 |
| Holder shifts or focus drifts | Focus mark + view video before each session |
| Storage and dropped frames | Compressed staging; allowed drop rate decided in G3 |
