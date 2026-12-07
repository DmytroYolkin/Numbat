# Demonstration Collection Protocol (Scripted Expert + Self-Reset)

Printable operator protocol and session checklist for VLA pick and place demonstration recording (`DEC-018`, replaces the closed gamepad protocol `#58`). Specification: [`vla-scripted-collection.md`](vla-scripted-collection.md).

---

## 1. Specimen Split & Target Counts

Use the physical specimen IDs and split assignments in [`config/specimens.yaml`](../config/specimens.yaml)
(DEC-019). Mark each ID on a non-visible underside or tag.

| Split | Specimens | Role | Scheduled in collection? |
|---|---|---|---|
| **Train** | `split: train` | Training demonstrations (`50` pick + `50` place per core class) | Yes |
| **Val** | `split: val` | Held-out validation (`5` pick + `5` place per core class) | Yes (end/designated val block) |
| **Test** | `split: test` | Final live benchmark (`#76` / `G-13`) — **locked away during all collection** | **Never** |

### Core & Optional Episode Counts

| Class | `box_id` | Pick (Train + Val) | Place (Train + Val) | Notes |
|---|---|---|---|---|
| `screwdriver` | `box 1` | 50 + 5 = **55** | 50 + 5 = **55** | 0–360° orientation range |
| `eraser` | `box 2` | 50 + 5 = **55** | 50 + 5 = **55** | 0–180° symmetric orientation range |
| `glue_stick` | `box 3` | 50 + 5 = **55** | 50 + 5 = **55** | 0–180° symmetric orientation range |
| **Core total** | — | **165** | **165** | **330 core episodes** |
| Pilot (pre-bulk) | — | 10 | 10 | Gate G2 dry run before full collection |
| `small_block` *(opt.)* | `box 4` | 50 + 5 = 55 | 50 + 5 = 55 | Recorded only if core 330 completes with schedule margin |

---

## 2. Scene Rules, Distractors & Recoveries

- **Clean frame:** **Nothing of the operator, hands, tools, spare specimens, or cables** may appear in either `camera/color/image_raw` (base) or `wrist_camera/image_raw` (wrist) during recording.
- **Distractors (`25–30 %` of episodes):** Place one non-target object (other class specimen or lab prop) when prompted by the session runner, respecting a **minimum `8 cm` clear radius** around the target grasp point. Never leave an unscheduled distractor on the floor.
- **Recoveries (`10–15 %` of episodes):** Enabled automatically by the session runner via look-pose J1 aim error (`±atan(60 mm / r)`), approach height perturbation (`±20 mm`), and lateral/yaw offsets during the recorded approach/alignment so SmolVLA learns closed-loop correction.
- **Light condition:** Record light level (`overhead`, `window_daylight`, `mixed`, `dim`) **once per session** in session metadata; keep lighting stable within a session and vary lighting across sessions.

---

## 3. Pre-Session Checklist (Print & Tick Before Every Session)

- [ ] **Safety & E-stop:** Hardware E-stop within reach; workspace clear of obstacles; base interlock (`interlock/base_stopped = true`) active.
- [ ] **Test specimens locked away:** Store all specimens assigned `split: test` out of sight in the test box.
- [ ] **Focus mark & lens check:** Confirm wrist camera focus ring is aligned to its calibrated **focus mark** (record mark ID in session config) and wipe both lenses.
- [ ] **View-video check:** Open live streams (`camera/color/image_raw` and `wrist_camera/image_raw`). Verify:
  - Target pick zone and sorting boxes (during place) are framed clearly.
  - Zero operator hands/feet/chairs/tools in either frame.
  - Lighting produces no severe glare or blown-out highlights; note `light` tag.
- [ ] **Record dry-run / disk check:** Verify staging disk has `>= 10 GB` free (`~53.4 MB` per 20 s JPEG episode; `~17.6 GB` for all 330 episodes).
- [ ] **Calibration & commit:** Note `calibration_version` (from `EC-01..EC-06`) and current `git rev-parse --short HEAD` (`code_commit`).

---

## 4. Running a Session (Session Runner + Operator Prompts)

Instead of manual gamepad jogging, the **session runner** (`#142`) executes a seeded schedule and prompts the operator only when physical intervention is needed:

1. **Launch recorder & runner:** Start `numbat_recording` (`action_source=label`, `image_format=jpeg`, `fps=10`, `max_skew_s=0.05`) and the session runner with the session seed, task type (`pick` or `place`), and session metadata (`session_id`, `light`, `focus_mark`, `calibration_version`, `code_commit`).
2. **Specimen / Distractor prompts:** When prompted:
   - Match the requested **specimen ID** to its tag and place it in the robot's gripper cradle (for `pick` self-reset) or onto the **carry/start cradle** (for `place`).
   - If the schedule marks `distractor: true`, place the prompted distractor class in the prompted zone (`>= 8 cm` from target).
   - Step **completely out of both camera views** and confirm `[Enter]` to close gripper / start episode.
3. **Automated episode execution (do not touch robot during recording):**
   - **Pick loop:** Robot places specimen at `(r, θ, yaw)` (not recorded) → moves to perturbed look pose → **recording starts** → descends, aligns, closes gripper, lifts `>= 5 cm`, holds `3 s` → **recording stops**.
   - **Place loop:** Robot picks specimen from cradle → moves to carry pose over box → **recording starts** → lowers, opens gripper, retreats → **recording stops**.
4. **Failure handling:**
   - If a motion guard, skew drop, or grasp slip occurs, the runner calls `recording/discard`, logs `success=false` with `failure_reason`, and prompts the operator to confirm reset before retrying or advancing.
   - **Never hand-edit or keep a partial/dropped episode.** Only `exportable: true` episodes (zero drops, zero motion failures) proceed to `vla/recording/export.py`.

---

## 5. Schedule & Estimated Pace

| Session Block | Episodes | Estimated Cycle / Episode | Robot Time | Operator Breaks / Notes |
|---|---|---|---|---|
| **Pilot (Gate G2)** | 10 pick + 10 place | ~25–30 s | ~10 min | Export check + first-frame visibility spot check |
| **Pick Block A–C (3 × 55)** | 165 pick (50 train + 5 val / class) | ~25 s / cycle | **~70 min** | Split across 3 × ~25 min sessions; swap specimens & light between sessions |
| **Place Block A–C (3 × 55)** | 165 place (50 train + 5 val / class) | ~25–30 s / ep | **~80 min** | Split across 3 × ~27 min sessions; vary base offset between blocks if `use_base_image` |
| **Optional `small_block`** | 55 pick + 55 place | ~25–30 s | ~50 min | Only after core 330 episodes pass Gate G3 |

---

## 6. Post-Session Checklist

- [ ] Run `vla/recording/export.py` on the session staging directory to verify **>= 95 % exportable** and zero schema/skew errors.
- [ ] Perform **5 % first-frame spot check**: inspect first frame of at least 1 in 20 episodes to confirm target object is visible and operator/tools are absent.
- [ ] Return specimens `1`–`4` to labelled storage; confirm specimens `5`–`6` remained sealed.
- [ ] Log session summary (episodes recorded, discarded, exportable %, disk MB) in the session log.
