# #140 — Implement scripted pick expert with self-reset (gate G2)

| Field | Value |
|---|---|
| Issue | #140 |
| PR | see PR (`Part of #140`) |
| Author(s) | Nazar; interim 2 (review fixes): Dmytro, with Claude |
| Date | 2026-12-09 |
| Status | interim 2 (review fixes: zone from config, staging + collision check on every command, grasp values in `robot.yaml`; physical G2 pending `#200` merge and `#21` grasp values) |

## Report

**Goal / acceptance:** DEC-018, VLA-01 (`lift ≥ 5 cm`, `hold 3 s`), VLA-06, SAF-04 — implement the 10 Hz closed-loop scripted pick expert with self-reset, DART noise, recovery starts, clean `recording/action_label` publishing, and G2 evaluation (`9` regions × `4` yaws × `3` tries per class = `108` per class).
**Result:** **partial (interim)** — Controller (`vla/recording/pick_expert.py`), `MockArmTransport`, lazy-ROS `RosArmTransport`, and unit/mock tests (`vla/recording/tests/test_pick_expert.py`) are implemented and pass (`50 passed` across `test_pick_expert.py`, `test_session_runner.py`, and `numbat_kinematics/test`). After integrating `#197` (`LookPlanner`, `0.12 m` look height), `#139`'s safe `pick_zone_polygon_m`, and `config/objects.yaml`-derived grasp heights, the `324`-trial mock sweep (`108` trials per class across `9` safe-polygon regions × `4` yaws × `3` tries) achieved `324/324` (`100%`, 95% Wilson CI `[98.8%, 100.0%]`, `108/108` per class, simulated `p50` cycle `5.2 s`, `mock_criteria_met: true`) and a `6/6` `SessionRunner` smoke (`316` published clean labels). Physical G2 robot trials, glue-stick roll measurement, and finalizing `#21`/`#139` config parameters remain open.

## Interim 1 — first controller version (Nazar)

_Where interim 2 below differs (polygon fallback, grasp-value fallbacks, no collision check), interim 2 replaces it._

### What we did
- Created [`vla/recording/pick_expert.py`](../vla/recording/pick_expert.py):
  - `ScriptedPickExpert` (`SessionRunner` `ArmBackend`): 10 Hz closed-loop controller (`read_joints` → `ArmKinematics` FK → `≤ 10 mm` Cartesian step clamp → `TopDownIK.solve(..., seed_rad=cur_joints)` → clean 7-DOF label to `recording/action_label` → optional `DartNoiseSchedule` perturbation on executed command only → `arm/joint_targets`).
  - Uses `LookPlanner.from_robot_config` (`#197`, `arm.look_pose.tcp_height_m = 0.12 m`) for `reset_for_episode` so recorded episodes start from the same look pose height and orientation as the live coordinator.
  - Samples `9` interior regions from `arm.pick_zone_polygon_m` (falling back to `#139`'s `DEFAULT_SAFE_POLYGON_BF` while `pick_zone_polygon_m` is `TBD` in `robot.yaml`) and validates targets against the polygon.
  - Derives per-class `grasp_height_m` (`screwdriver: 0.0065 m`, `eraser: 0.0075 m`, `glue_stick: 0.0125 m`, `small_block: 0.0150 m`), `open_value`, and `yaw_symmetry_deg` directly from `config/objects.yaml` and `config/robot.yaml` (`arm.gripper_max_opening_mm`), using `objects.yaml+tbd_close_fallback` until `#21` close/hold thresholds are added.
  - `MockArmTransport` + lazy-imported `RosArmTransport` + `evaluate_g2_results(..., is_mock=True)` reporting `mock_criteria_met` (separate from real `g2_criteria_met`), per-class and per-region Wilson 95% CIs, and `p50` cycle time.
- Created [`vla/recording/tests/test_pick_expert.py`](../vla/recording/tests/test_pick_expert.py).
- Ran `PYTHONPATH=config;ros2_ws/src/numbat_kinematics pytest vla/recording/tests/test_pick_expert.py vla/recording/tests/test_session_runner.py ros2_ws/src/numbat_kinematics/test -q` (`50 passed`) and `python vla/recording/pick_expert.py --mock-g2 --out reports/assets/140`.

### Trials
| # | Setup | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `324`-trial mock sweep (`9` safe-polygon regions × `4` yaws × `3` tries × `3` classes, DART + recovery) | `324/324` (`100%`, Wilson 95% CI `[98.83%, 100.00%]`), `108/108` per class (`[96.57%, 100.00%]`), `36/36` per region (`[90.36%, 100.00%]`), simulated `p50` cycle `5.2 s`, `mock_criteria_met: true` | `LookPlanner` (`0.12 m`), `objects.yaml` grasp heights, and `#139` polygon regions solved every step cleanly. |
| 2 | `SessionRunner` integration smoke (`6` episodes across `3` classes) | `6/6` saved episodes, `316` published clean `recording/action_label` messages | `reset_for_episode` stayed unrecorded; `execute_expert` published clean labels on every recorded tick. |
| 3 | Failure-injection tests (`simulate_empty_grasp`, `simulate_low_lift`) | Both detected and returned `(False, reason)` | Triggers operator pause/retry/skip via `SessionRunner.on_failure`. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Initial PR used polar `r 140–240 mm, ±45°`, hardcoded `0.16 m` look height, `_PROPOSAL_GRASP`, and `108` combined mock trials | Written before `#197` (`LookPlanner`) merged and before aligning with `#139` (`pick_zone_polygon_m`, `objects.yaml` heights) | Merged `main`, switched `reset_for_episode` to `LookPlanner` (`0.12 m`), added safe polygon sampling (`9` interior regions), derived heights from `objects.yaml`, scaled mock sweep to `108/class` (`324` total), and renamed mock flag to `mock_criteria_met` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Derive `grasp_height_m` and `open_value` from `config/objects.yaml` + `config/robot.yaml`, with `objects.yaml+tbd_close_fallback` for close/hold | Keep hardcoded `_PROPOSAL_GRASP` dict in Python | Eliminates drift vs `#139` (`feasibility.py`) and honours DEC-010 (`config/` as single source of truth) | — |

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed.

### Evidence
- Mock sweep summary JSON: [mock_g2_summary.json](assets/140/mock_g2_summary.json)
- Tests: `PYTHONPATH=config;ros2_ws/src/numbat_kinematics pytest vla/recording/tests/test_pick_expert.py vla/recording/tests/test_session_runner.py ros2_ws/src/numbat_kinematics/test -q` → `50 passed`.
- Measurement setup: Laptop CPU (`13th Gen Intel Core i7-13700H`), Windows 11, Python `3.12.4`, `MockArmTransport` with real `ArmKinematics`/`TopDownIK`/`LookPlanner` from `config/robot.yaml` + `config/objects.yaml`.

### Report-ready summary
Implemented the 10 Hz closed-loop scripted pick expert (`vla/recording/pick_expert.py`, `#140`) integrated with `LookPlanner` (`0.12 m`, `#197`), `config/objects.yaml`-derived grasp heights, `#139` safe-polygon sampling, DART command-only noise, recovery look-pose shifts, VLA-01 lift/hold verification, and `SessionRunner`. All `50` unit and integration tests passed, and a `324`-trial mock sweep (`9` safe-polygon regions × `4` yaws × `3` tries = `108` per class across `3` core classes) passed `324/324` (`mock_criteria_met: true`, simulated `p50` cycle `5.2 s`). Physical robot G2 validation, glue-stick roll measurement, and finalizing `#21`/`#139` config values remain open.

### Follow-ups
- Run physical G2 trials (`9` regions × `4` yaws × `3` classes per class) on the robot once `#139` (`pick_zone_polygon_m`) and `#21` per-class grasp values are finalized, and measure glue-stick roll after put-down.

## Interim 2 — review fixes (2026-12-09)

**Why:** the review of PR #201 found four problems. (1) The expert sampled object poses outside the safe zone and carried a hard-coded copy of the first `#139` polygon. That polygon was later rejected on the robot because the elbow hit the Orbbec camera. (2) The look pose did not match the coordinator's: fixed in interim 1. (3) Grasp values were hard-coded fallbacks: `objects.yaml` has no grasp keys, so the code always used them. (4) The mock G2 count: fixed in interim 1. On top of this, the expert sent arm commands with no collision check, and a session started with a direct move from carry pose, which `#139` found sweeps the wrist camera over the bumper.

**Result:** partial (interim). All four review points are fixed, and every arm command now passes the `#139` collision check. The 324-trial mock sweep passes `324/324` from carry pose through staging. It also shows that the small `#139` zone limits DEC-018 noise: 54 % of DART push ticks and 41 % of look-pose errors or recovery shifts had to be reduced (see trials). Physical G2 still needs `#200` merged and the `#21` gripper values.

### What we did
- **Stacked on `#200`** (`139-grasp-feasibility-map` merged into this branch): the expert needs its `pick_zone_polygon_m` and `check_trajectory_collision_free`. Merge `#200` first.
- **Pick zone (fix 1):** removed `DEFAULT_SAFE_POLYGON_BF`. The expert reads `arm.pick_zone_polygon_m` and refuses to start while it is `TBD` (`ConfigError`, fail closed). `schedule_zone_from_polygon()` turns the polygon into polar bounds plus a `contains()` test. `generate_schedule(..., contains=...)` (new optional argument) re-draws any pose outside the zone. Without `contains` the schedule is unchanged (tested).
- **Grasp values (fix 3):** new `arm.grasp_by_class` in `robot.yaml` (schema updated). It holds pre-grasp offset, open value, close value, holding threshold, yaw symmetry and handle offset. Close value and holding threshold are `TBD` (EC-02, `#21`); the screwdriver handle offset is `TBD`. A robot run with a `TBD` value raises `ConfigError` instead of guessing. The mock passes `MOCK_GRASP_OVERRIDES` explicitly and labels them in the summary. The grasp height now comes from `numbat_kinematics.feasibility.class_grasp_heights_m`, the function `#139` built the zone with (small block: 15.0 mm, was 11.25 mm).
- **Collision safety (new):** every command (`step_toward_waypoint`, joint-space moves) passes `check_trajectory_collision_free` (`#139`, 5° steps) before it is sent; a failure raises `CollisionRisk` and sends nothing. New `arm.staging_tcp_m` = (0.220, 0.110, 0.200) m, the staging pose `#139` verified on the robot. `reset_for_episode` goes there in joint space whenever the TCP is outside the zone (session start from carry pose); `park()` returns zone → staging → carry pose.
- **Look pose near the zone edge (new):** `_safe_look_pose()` tries the scheduled aim error / recovery shift, then mirrored, then halved, then none, and takes the first collision-free one. The values actually used go into the episode metadata (`episode_metadata_updates()`, merged by `SessionRunner`), so the logged `look_pose_error_deg` is the executed one.
- **DART near the zone edge (new):** a push that would leave the zone or enter a keep-out is halved, then dropped (clean step). Labels never change. Counted in `dart_stats`.
- Tests rewritten: `test_pick_expert.py`, 12 tests, one or more per fix.

### Trials
| # | Setup | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | First mock run after adding the collision check (old look-pose logic) | Stopped at episode 7: `CollisionRisk` (LIMO body / wrist camera) | Look pose aimed +12° from r = 241.9 mm, θ = 23.1° → TCP at x = 0.198 m in `base_footprint`, inside the 0.216 m bumper + wrist-camera limit. Interim 1 would have sent this move. |
| 2 | Same, after the safe look pose | Stopped at episode 40: `CollisionRisk` (Orbbec) | A 10–20 mm DART push moved the grasp to y = 0.043 m, outside the zone (y ≥ 0.060 m); at 6.5 mm height the elbow enters the Orbbec keep-out. |
| 3 | Final mock sweep: 9 regions × 4 yaws × 3 tries × 3 classes, start in carry pose, staging, collision check on every command | `324/324` (Wilson 95 % CI [98.8 %, 100 %]), `108/108` per class, `36/36` per region, simulated p50 cycle 5.2 s, `mock_criteria_met: true`, parked back in carry pose | A mock pass shows the logic works; it is not G2. |
| 4 | Same sweep: look-pose adjustments | 34 of 82 episodes with a scheduled aim error or recovery shift (41 %) used a reduced or mirrored one | The small zone (front-left, ≈ 2 × 6 cm) leaves little room for DEC-018 look errors. |
| 5 | Same sweep: DART pushes | 764 pushed ticks: 149 full (20 %), 206 halved (27 %), 409 dropped (54 %) | Most noise is lost at the zone edges: the noise share planned in DEC-018 is not reached. |
| 6 | `SessionRunner` smoke with the polygon schedule | 6/6 episodes, 6/6 poses inside the polygon, 310 clean labels | Schedule zone (arm frame): r 227.4–249.6 mm, θ 18.1–31.2°. |
| 7 | Tests | `224 passed, 5 skipped` (`config/tests`, `tools/tests`, `numbat_kinematics/test`, `vla/recording/tests/test_pick_expert.py`, `test_session_runner.py`) | `test_export.py` not run locally (needs `lerobot`; runs in CI). |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Grasp values first added to `objects.yaml` failed `test_objects_spec_v2_frozen` | The object spec is frozen (DEC-019): no `TBD` allowed there | Moved to `robot.yaml` `arm.grasp_by_class` (same choice as DEC-017 for detection ranges) |
| Look pose with aim error / recovery shift over the bumper | Zone edge at x = 0.225 m, keep-out to 0.216 m | `_safe_look_pose()`; used values recorded in the metadata |
| DART push into the Orbbec keep-out | Zone only ≈ 2 cm deep in x, pushes 10–20 mm | Push halved or dropped when it leaves the zone or fails the collision check |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Grasp values in `robot.yaml` `arm.grasp_by_class` | `objects.yaml` (issue text) — breaks the frozen spec; hard-coded in code — breaks DEC-010 | They are gripper settings of this arm; `TBD` allowed in `robot.yaml` | proposal — needs a DEC line if the team agrees |
| Fail closed: no zone, staging pose or grasp value → no motion | Fallback values in code | A fallback silently records demos in an unverified zone or grasp | — |
| Reduce look error / DART near the zone edge rather than raising | Raise and skip the episode; keep full noise and accept collisions | Keeps episodes; metadata stays true; collisions impossible by construction | affects DEC-018 noise shares → team decision (see follow-ups) |
| Stack PR #201 on #200 | Copy polygon / collision code into #201 | One source of truth; #200 must merge first anyway | — |

### Adjustments
- `config/robot.yaml`: new `arm.staging_tcp_m` (from the `#139` robot check) and `arm.grasp_by_class` (proposals + `TBD`); `robot.schema.json` updated. Affects VLA-01, VLA-06, SAF-04, DEC-018.
- `vla/recording/session_runner.py`: optional `contains` in `generate_schedule`; `SessionRunner` merges `episode_metadata_updates()` from the arm backend.

### Evidence
- Mock sweep summary: [mock_g2_summary.json](assets/140/mock_g2_summary.json) (includes `look_pose_adjusted_episodes`, `dart_push_ticks`, `parked_in_carry_pose`).
- Measurement setup: cloud Linux container, Intel Xeon @ 2.10 GHz (2 vCPU), Python 3.13.18, NumPy 2.5.3, `MockArmTransport` with the real `ArmKinematics` / `TopDownIK` / `LookPlanner` and `#139` keep-outs from `config/robot.yaml`. Mock sweep wall time ≈ 56 s.

### Report-ready summary
The scripted pick expert (#140) now reads its pick zone, staging pose and grasp values only from `config/robot.yaml`, and refuses to move while any of them is `TBD`. Every arm command passes the #139 collision check before it is sent, and sessions enter and leave the zone through the staging pose verified on the robot. In a 324-trial mock sweep the controller succeeded 324/324 (95 % Wilson CI 98.8–100 %). The sweep also showed that the small #139 zone (≈ 2 × 6 cm) cuts the planned exploration noise: 54 % of DART push ticks were dropped, 27 % halved, and 41 % of look-pose errors or recovery shifts were reduced. Physical G2 trials wait for the #200 merge and the #21 gripper measurements.

### Follow-ups
- Merge `#200`, then this PR.
- `#21` / EC-02: measure `close_value`, `holding_threshold` per class and the screwdriver `handle_offset_m`; fill `arm.grasp_by_class`.
- Team decision (DEC): the small zone cuts DEC-018 noise and recovery starts (trials 4–5). Options: widen the zone (move the wrist-camera holder, refine the `#139` keep-outs), accept less noise, or move noise to the base offsets.
- `#200` hard-codes the keep-out boxes (Orbbec, body, wrist camera) in `feasibility.py`; move them to `robot.yaml` (DEC-010) — separate issue.
- Physical G2 (≈ 9 regions × 4 yaws × 3 tries per class), glue-stick roll after put-down.
