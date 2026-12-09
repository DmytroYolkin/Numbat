# #140 — Implement scripted pick expert with self-reset (gate G2)

| Field | Value |
|---|---|
| Issue | #140 |
| PR | see PR (`Part of #140`) |
| Author(s) | Nazar |
| Date | 2026-12-09 |
| Status | interim (controller + 324-trial mock sweep verified; physical G2 robot trials and glue-stick roll check pending `#139` / `#21` on robot) |

## Report

**Goal / acceptance:** DEC-018, VLA-01 (`lift ≥ 5 cm`, `hold 3 s`), VLA-06, SAF-04 — implement the 10 Hz closed-loop scripted pick expert with self-reset, DART noise, recovery starts, clean `recording/action_label` publishing, and G2 evaluation (`9` regions × `4` yaws × `3` tries per class = `108` per class).
**Result:** **partial (interim)** — Controller (`vla/recording/pick_expert.py`), `MockArmTransport`, lazy-ROS `RosArmTransport`, and unit/mock tests (`vla/recording/tests/test_pick_expert.py`) are implemented and pass (`50 passed` across `test_pick_expert.py`, `test_session_runner.py`, and `numbat_kinematics/test`). After integrating `#197` (`LookPlanner`, `0.12 m` look height), `#139`'s safe `pick_zone_polygon_m`, and `config/objects.yaml`-derived grasp heights, the `324`-trial mock sweep (`108` trials per class across `9` safe-polygon regions × `4` yaws × `3` tries) achieved `324/324` (`100%`, 95% Wilson CI `[98.8%, 100.0%]`, `108/108` per class, simulated `p50` cycle `5.2 s`, `mock_criteria_met: true`) and a `6/6` `SessionRunner` smoke (`316` published clean labels). Physical G2 robot trials, glue-stick roll measurement, and finalizing `#21`/`#139` config parameters remain open.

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
