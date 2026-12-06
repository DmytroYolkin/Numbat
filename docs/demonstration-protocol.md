# Numbat VLA Demonstration Protocol (#58)

Printable operator protocol, pick-zone position grid, and lab recording schedule for
`numbat_recording` (`#57` / `vla/recording/README.md`). Designed to teach shape-based
grasping and placing without visual or temporal shortcuts (`G-13`, `DEC-009`, `§9.1`, `R-02`).

> **Pre-recording prerequisites:** Do not run bulk collection until `#14` (wrist camera
> mount & focus locked), `#22` (wrist camera bring-up), `#60` (20-episode pilot validated),
> and `#13` (real specimen registry) are ready. Always verify `interlock/base_stopped`
> and hardware joint/gripper limits before enabling the hardware arm backend.

---

## 1. Anti-Shortcut Rules (No Nuisance Cues)

Every demonstration session must enforce these rules so the VLA policy cannot memorize
background or ordering artifacts:

1. **Operator and tools out of view:** Operator, laptop, gamepad, and spare objects/boxes
   must stay outside both the base camera and wrist camera fields of view during every
   recorded frame.
2. **Fixed camera mounts:** Wrist (`ET-S231`) and base (`Orbbec`) camera mounts and
   manual focus locks must not be touched or adjusted mid-session.
3. **No fixed object or box order:** Interleave classes, specimens, cells, and target boxes
   within each session (never record 20 identical `A1` screwdriver episodes back-to-back).
4. **Even position & orientation spread:** Cover all 12 pick-zone cells (`A1`–`C4`) and
   all 4 orientation quadrants (`0°`, `90°`, `180°`, `270°`, plus `45°`/`135°`/`225°`/`315°`
   for elongated objects like `screwdriver` and `glue_stick`).
5. **Small base pose jitter:** Place the LIMO on the taped floor mark / station mark,
   then apply small random offsets within docking tolerance (`≤ 0.02 m` position,
   `±3°` yaw per `NAV-11` / `NAV-12`) across episodes so the policy generalizes across
   normal docking error.
6. **Distractors (`≈ 25–30 %` of episodes):** Place 1–2 non-target objects (other target
   classes or confusers such as markers, caps, or bottles) in nearby cells with
   `overlap ≤ 25 %` (`config/objects.yaml`). Set `"distractor": true` in episode metadata.
7. **Recoveries (`≈ 10–15 %` of episodes):** Include clean recovery trajectories where
   the first approach is slightly off-center, the gripper opens/repositions, and the
   arm completes the grasp or placement cleanly. If a motion fails or is rejected by
   `arm_driver`, **discard** the episode—never commit failed motions.
8. **Strict specimen & session isolation:** Reserve specimens per split (`#13`):
   - **Train:** specimens `1–3` per class (recorded in training sessions).
   - **Validation (held-out):** specimen `4` per class (recorded in separate validation
     sessions; never mixed into training sessions).
   - **Test:** specimens `5–6` per class (kept completely out of VLA training/tuning).

---

## 2. Printable Pick-Zone Position Grid

Tape or print a 12-cell (`3 rows × 4 columns`) template inside the reachable pick zone
in front of the robot's pick floor mark (exact metric bounds confirmed during `#60` pilot
within the measured arm workspace). Mark the **robot front-wheel floor mark** on the
bottom edge so the template aligns identically across sessions.

```text
+---------------+---------------+---------------+---------------+
|  A1 (far-L)   |  A2 (far-CL)  |  A3 (far-CR)  |  A4 (far-R)   |
|  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |
+---------------+---------------+---------------+---------------+
|  B1 (mid-L)   |  B2 (mid-CL)  |  B3 (mid-CR)  |  B4 (mid-R)   |
|  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |
+---------------+---------------+---------------+---------------+
|  C1 (near-L)  |  C2 (near-CL) |  C3 (near-CR) |  C4 (near-R)  |
|  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |  [ ] [ ] [ ]  |
+---------------+---------------+---------------+---------------+
                 ▲  ROBOT FLOOR MARK (±0.02 m, ±3°)  ▲
```

- **Target coverage per 50-episode training block:** ~4 episodes per cell (`4 × 12 = 48`,
  plus 2 extra in corner/edge cells `A1`/`A4`/`C1`/`C4`).
- **Orientation rotation:** Cycle `0° → 90° → 180° → 270°` (and `45°` offsets) across
  successive placements in each cell.
- **Box stations (`place` episodes):** Place the robot on the `station_box_1`..`station_box_4`
  docking marks (`config/arena.yaml`) with `±0.02 m` / `±3°` jitter and varied pre-grasp
  carry/start poses.

---

## 3. Episode Counts and Split Targets

Targets match `#60`, `#61`, `#62`, `#66`, and `config/objects.yaml`:

| Phase / Issue | Scope | Train episodes | Held-out val episodes | Total |
|---|---|---:|---:|---:|
| **Pilot (`#60`)** | 1 class/box end-to-end validation | 20 | — | **20** |
| **Pick (`#61`)** | 3 required classes (`screwdriver`, `eraser`, `glue_stick`) | 50 / class (**150**) | 5 / class (**15**) | **165** |
| **Place (`#62`)** | 3 required boxes (`box_1`, `box_2`, `box_3`) | 50 / box (**150**) | 5 / box (**15**) | **165** |
| **Optional (`#66`)** | `small_block` + `box_4` (after main classes work) | 50 pick + 50 place (**100**) | 5 + 5 (**10**) | **110** |
| **Total (required)** | `#61` + `#62` | **300** | **30** | **330** |

Instructions must match `config/objects.yaml` (`pick_instruction` / `place_instruction`):
- `screwdriver` (`box 1`): `"pick up the screwdriver"` / `"put the screwdriver in box 1"`
- `eraser` (`box 2`): `"pick up the eraser"` / `"put the eraser in box 2"`
- `glue_stick` (`box 3`): `"pick up the glue stick"` / `"put the glue stick in box 3"`
- `small_block` (`box 4`, optional): `"pick up the small block"` / `"put the small block in box 4"`

---

## 4. Per-Episode Recording Checklist (`numbat_recording`)

1. **Prepare metadata (`episode.json` outside git):** Set `instruction`, `class_id`,
   `box_id`, `specimen_id`, `position_cell` (`A1`..`C4` or `station_box_N`), `session_id`,
   and `distractor` (`true`/`false`).
2. **Start recorder (`recording_arm`):** Verify both camera streams (640×480 @ 10 Hz),
   `interlock/base_stopped == true`, and neutral gamepad axes. Perform one small verified
   jog before pressing **start** (`record_start_button`).
3. **Record episode:** Hold deadman (`deadman_button`) to jog; grasp/place cleanly; keep
   operator/tools out of both camera views.
4. **Commit or discard:** Release deadman, wait for the last jog to finish, then press
   **stop** (`record_stop_button`). Press **discard** (`record_discard_button`) on any
   collision, dropped object, nuisance cue, or arm guard rejection.
5. **Storage & export check:** Raw PPM staging at 10 Hz for two 640×480 RGB cameras uses
   **~18.4 MB/s (~1.1 GB/min)**. Export and verify after each session block with:
   ```bash
   uv run --frozen --no-sync --project vla/env/train python vla/recording/export.py \
     --source /path/to/demos-raw --output /path/to/lerobot-dataset
   ```
   The exporter rejects any episode with dropped frames, gaps, or motion failures.

---

## 5. Lab Recording Schedule

Assuming ~15–20 s per trajectory + ~15–20 s reset/metadata check (~1.5–2 episodes/min)
plus setup, battery/storage offload, and export verification:

| Session | Issue(s) | Target episodes | Est. raw size (15 s/ep) | Planned lab block |
|---|---|---:|---:|---|
| **Session 1 (Pilot)** | `#60` | 20 pilot | ~5.5 GB | **45 min** (setup, 20 demos, export + smoke check) |
| **Session 2 (Pick A)** | `#61` | 85 pick (train specimens 1–2) | ~23 GB | **90 min** (2 × 40-ep blocks + mid-session offload) |
| **Session 3 (Pick B + Val)** | `#61` | 65 pick train + 15 pick val (specimen 4) | ~22 GB | **90 min** (separate session IDs for train vs val) |
| **Session 4 (Place A)** | `#62` | 85 place (`box_1`–`box_3`, train) | ~23 GB | **90 min** (2 × 40-ep blocks + mid-session offload) |
| **Session 5 (Place B + Val)** | `#62` | 65 place train + 15 place val | ~22 GB | **90 min** (separate session IDs for train vs val) |
| **Session 6 (Optional)** | `#66` | 55 pick + 55 place (`small_block` / `box_4`) | ~30 GB | **90–120 min** (only after `#65` main classes pass) |

---

## 6. Printable Session Tally Sheet

```text
Session ID: __________________   Date: ____________   Operator: ____________
Split: [ ] TRAIN (specimens 1-3)   [ ] VAL (specimen 4)   Type: [ ] PICK  [ ] PLACE

Class / Box: ___________________   Target: _____ episodes
Cells ticked (4/cell for 50 eps):
  A1 [][][][]   A2 [][][][]   A3 [][][][]   A4 [][][][]
  B1 [][][][]   B2 [][][][]   B3 [][][][]   B4 [][][][]
  C1 [][][][]   C2 [][][][]   C3 [][][][]   C4 [][][][]

Checklist:
  [ ] Base pose jittered within +/-0.02 m, +/-3 deg around floor mark
  [ ] All 4 orientations (0/90/180/270) + intermediate angles covered
  [ ] ~25-30% episodes with distractors (overlap <= 25%)
  [ ] ~10-15% episodes with clean recoveries; all failures discarded
  [ ] Operator/tools out of both camera views; mounts untouched
  [ ] Exported offline via vla/recording/export.py with 0 rejected episodes
```
