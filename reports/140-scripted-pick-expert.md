# #140 — Implement scripted pick expert with self-reset (gate G2)

| Field | Value |
|---|---|
| Issue | #140 |
| PR | see PR (`Part of #140`) |
| Author(s) | Nazar |
| Date | 2026-12-09 |
| Status | interim (controller + mock G2 verified; physical G2 robot trials and glue-stick roll check pending `#139` / `#21` on robot) |

## Report

**Goal / acceptance:** DEC-018, VLA-01 (`lift ≥ 5 cm`, `hold 3 s`), VLA-06, SAF-04 — implement the 10 Hz closed-loop scripted pick expert with self-reset, DART noise, recovery starts, clean `recording/action_label` publishing, and G2 evaluation (`9` regions × `4` yaws × `3` classes).
**Result:** **partial (interim)** — Controller (`vla/recording/pick_expert.py`), `MockArmTransport`, lazy-ROS `RosArmTransport`, and unit/mock tests (`vla/recording/tests/test_pick_expert.py`) are implemented and pass (`40 passed` across `test_pick_expert.py`, `test_session_runner.py`, and `numbat_kinematics/test`). On the 108-episode mock G2 sweep (`9` regions × `4` yaws × `3` core classes, including DART noise and recovery starts), the controller achieved `108/108` (`100%`, 95% Wilson CI `[96.6%, 100.0%]`, simulated `p50` cycle time `5.6 s`) and completed a `6/6` `SessionRunner` end-to-end smoke run (`352` published clean labels). Physical G2 trials on the robot, glue-stick roll measurement, and finalizing `#21`/`#139` config parameters remain open.

### What we did
- Created [`vla/recording/pick_expert.py`](../vla/recording/pick_expert.py):
  - `ScriptedPickExpert` (`SessionRunner` `ArmBackend`): 10 Hz closed-loop controller (`read_joints` → `ArmKinematics` FK → `≤ 10 mm` Cartesian step clamp → `TopDownIK.solve(..., seed_rad=cur_joints)` → clean 7-DOF label to `recording/action_label` → optional `DartNoiseSchedule` perturbation on executed command only → `arm/joint_targets`).
  - `reset_for_episode`: unrecorded put-down at `(r, θ, yaw)` + retreat to look pose with `look_pose_error_deg` and `30–60 mm` recovery shifts (`ep.recovery=True`).
  - `execute_expert`: recorded `pre_grasp → descend → close → lift ≥ 5 cm → hold 3 s` cycle verifying `gripper > holding_threshold` and `FK.z - grasp_height_m ≥ 0.05` on every hold tick.
  - `MockArmTransport` (including empty-grasp and low-lift failure injection) + lazy-imported `RosArmTransport` + `evaluate_g2_results` (Wilson 95% CI, per-region rates, `p50` cycle time).
- Created [`vla/recording/tests/test_pick_expert.py`](../vla/recording/tests/test_pick_expert.py).
- Ran `PYTHONPATH=config;ros2_ws/src/numbat_kinematics pytest vla/recording/tests/test_pick_expert.py vla/recording/tests/test_session_runner.py ros2_ws/src/numbat_kinematics/test -q` (`40 passed`) and `python vla/recording/pick_expert.py --mock-g2 --out reports/assets/140`.

### Trials
| # | Setup | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `108`-episode mock G2 sweep (`9` regions × `4` yaws × `3` classes, DART + recovery) | `108/108` (`100%`, Wilson 95% CI `[96.57%, 100.00%]`), min region `12/12` (`100%`), simulated `p50` cycle time `5.6 s` | Real `ArmKinematics` FK + `TopDownIK` (`#138`) + `config/robot.yaml` mount/TCP/workspace limits solved every step cleanly. |
| 2 | `SessionRunner` integration smoke (`6` episodes across `3` classes) | `6/6` saved episodes, `352` published clean `recording/action_label` messages | `reset_for_episode` stayed unrecorded; `execute_expert` published clean labels on every recorded tick. |
| 3 | Failure-injection tests (`simulate_empty_grasp`, `simulate_low_lift`) | Both detected and returned `(False, reason)` | Triggers operator pause/retry/skip via `SessionRunner.on_failure`. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `ArmKinematics.from_robot_config(cfg.robot["arm"])` raised `KeyError: 'arm'` | `from_robot_config` expects the top-level `cfg.robot` dict | Passed `cfg.robot` directly in `pick_expert.py` and `test_pick_expert.py` |
| `SessionRunner` / `generate_schedule` signature mismatch in test | Used `per_class=` and 4-arg constructor instead of `episodes_per_class=` and `SessionRunner(cfg, expert, prompter).run(sched)` | Updated call sites to match `vla/recording/session_runner.py` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Keep per-class grasp values as proposal defaults in `_PROPOSAL_GRASP` while `#21` / `#139` are open | Hardcode or edit `config/objects.yaml` before physical measurement | Avoids committing unmeasured values to `config/`; `default_grasp_params` automatically reads `obj_cfg["grasp"]` once populated | — |

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed.

### Evidence
- Mock G2 summary JSON: [mock_g2_summary.json](assets/140/mock_g2_summary.json)
- Tests: `PYTHONPATH=config;ros2_ws/src/numbat_kinematics pytest vla/recording/tests/test_pick_expert.py vla/recording/tests/test_session_runner.py ros2_ws/src/numbat_kinematics/test -q` → `40 passed`.
- Measurement setup: Laptop CPU (`13th Gen Intel Core i7-13700H`), Windows 11, Python `3.12.4`, `MockArmTransport` with real `ArmKinematics`/`TopDownIK` from `config/robot.yaml`, git base `9a38ade`.

### Report-ready summary
Implemented the 10 Hz closed-loop scripted pick expert (`vla/recording/pick_expert.py`, `#140`) with self-reset, DART command-only noise, recovery look-pose shifts, VLA-01 lift/hold verification, clean `recording/action_label` publishing, and `SessionRunner` integration. All `40` unit and integration tests passed using real `ArmKinematics`/`TopDownIK` from `config/robot.yaml`, and a 108-episode mock G2 sweep (`9` regions × `4` yaws × `3` classes) passed `108/108` (`95%` Wilson CI `[96.6%, 100.0%]`, simulated `p50` cycle `5.6 s`). Physical robot G2 validation, glue-stick roll measurement, and finalizing `#21`/`#139` config values remain open.

### Follow-ups
- Run physical G2 trials (`9` regions × `4` yaws × `3` classes) on the robot once `#139` (`pick_zone_polygon_m`) and `#21` per-class grasp values are finalized, and measure glue-stick roll after put-down.
