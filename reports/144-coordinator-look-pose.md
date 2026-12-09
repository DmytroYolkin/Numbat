# #144 — [coordinator] Add look_pose step before manipulate(pick)

| Field | Value |
|---|---|
| Issue | #144 |
| PR | see the PR that closes #144 (stacked on the #138 IK branch) |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-08 |
| Status | final |

## Report

**Goal / acceptance:** the deployed pick starts from the same look pose as the demonstrations (DEC-018, `docs/vla-scripted-collection.md` §9; §6 phase 4, §10.2 `Manipulate`, NAV-06, SAF-04). Acceptance: (1) a mock test shows the phase sequence park → look_pose → pick, with look-pose joints that match the expert's for the same target; (2) `docs/coordinator.md` and `docs/topics.md` are updated.
**Result:** pass.
- **Mock tests:** on the simulated world and on the ROS mock stack, every pick runs park → `look_pose` → `pick`. On the mock stack, the look-pose goal carries exactly the joints of `numbat_kinematics.look.LookPlanner` for the remembered target and the robot pose at that moment (equal within 10⁻⁹ rad).
- **Shared with the expert:** the scripted expert (#140) is required to call the same `LookPlanner`, so its look-pose joints are the same by construction.
- **Docs:** both are updated.
- **Tests:** 19 new tests pass. Package suites pass in the Jazzy dev container: coordinator 62, bringup 17, plus 184 across interfaces, kinematics, mock, vla_adapter and arm_driver.

### What we did
- **Shared look pose** (`ros2_ws/src/numbat_kinematics/numbat_kinematics/look.py`):
  - `LookPoseConfig` reads `arm.look_pose`.
  - `map_to_arm_frame()` takes a map point to the arm frame through the robot pose and the #134 mount.
  - `LookPlanner.for_arm_point()` / `for_map_point()` place the TCP at `tcp_height_m` above the target, gripper down, turned `gripper_yaw_deg` relative to the bearing and aimed with J1. They use the #138 IK. `aim_error_rad` is there for the expert's deliberate aiming error.
- **Config:** `config/robot.yaml` got `arm.look_pose: {tcp_height_m: 0.12, gripper_yaw_deg: 0}` (proposal). The schema allows `TBD` and bounds the yaw to ±90°.
- **Interface:** `Manipulate.action` got `PRIMITIVE_LOOK_POSE="look_pose"` and `float64[] joint_positions`, which is empty for the other primitives, so existing clients are unaffected.
- **Coordinator core:**
  - In phase 4, `_look_pose()` sends `manipulate(look_pose)` for the target's **latest** remembered position before every pick, including the pick after Continue.
  - A failed look pose counts as a failed attempt: cause `look_pose`, `attempted +1`, then re-park. An `uncertain` one pauses with an error.
  - The `look_pose_timeout_s` setting defaults to 15 s.
- **Coordinator node:** for `look_pose` it computes the joints from TF (`map → base_footprint`) with `LookPlanner` and fills `joint_positions`. If there's no TF, the calibration is TBD, or the target is unreachable, the operation fails with the reason, and that becomes a re-park. Added the `numbat_kinematics` dependency.
- **vla_adapter:** accepts `look_pose`.
  - It checks for 6 finite joints within the limits and that the base is stopped, and clears `vla/active_goal` so no VLA chunk can move the arm.
  - It publishes one `arm/joint_targets` trajectory with the gripper open (1.0) over 2 s, so the arm driver's joint, workspace and interlock guards apply.
  - It succeeds when `/joint_states` is within 0.03 rad of the targets, and fails on timeout, cancel or interlock loss.
- **numbat_mock arm:** follows `arm/joint_targets` (needed for the adapter on the mock stack), accepts `look_pose` on its own `manipulate`, and records the goals for tests.
- **Docs:**
  - `docs/coordinator.md` got the phase diagram change and a new "Look pose before the pick" section.
  - `docs/topics.md` got the `manipulate` row and a new `/arm/joint_targets` row.
  - The coordinator, kinematics, vla_adapter and mock READMEs are updated, and the §10 status row in `docs/vla-scripted-collection.md` is marked done.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Core change, existing 51 scenario tests | 51 of 51 pass | The "pause in phase 4" case now pauses during the look pose and resumes correctly. |
| 2 | 7 new scenario tests: sequence, latest position, failure → re-park, 3 failures → unresolved, uncertain → pause, Continue in phase 4, no look pose before place | 58 of 58 pass (0.33 s) | Sequence for two erasers: park, look_pose, pick, place, park, look_pose, pick, place. |
| 3 | Node test on the mock stack: first version expected the robot to park exactly at the fake approach pose | **Failed**: joints differed by up to 0.62 rad (J1 −0.295 vs +0.323 rad) | The mock base doesn't end exactly at the goal pose. The test assumed the park pose instead of reading it. |
| 4 | Node test records the robot pose the node used and compares with `LookPlanner.for_map_point` | Pass: equal within 10⁻⁹ rad. Arm-frame distance to the target 0.1–0.3 m | Coordinator: 62 of 62 tests in the container. |
| 5 | Fake approach planner parked 0.35 m behind the object | Not run: 0.35 m is beyond the 288 mm reach at 0.12 m look height, so every look pose would fail | Changed to 0.20 m. The real approach planner parks the object inside `pick_zone_polygon_m` (#139). |
| 6 | Adapter on the mock stack: `look_pose` to [0.35, −1.5, −1.8, 1.75, 0, −1.2] rad | Success. Joints reached within 0.03 rad, gripper 1.0, no action chunk published | Bad targets fail with a clear reason: two joints → "6 finite"; J6 4 rad → "joint limits". |
| 7 | Look-pose joints at 0.12 m, straight ahead | r 0.15 m: [25.0, −27.9, −146.6, 84.5, 0.0, −65.0]°. r 0.20 m: [18.5, −38.6, −112.9, 61.5, 0.0, −71.5]°. r 0.25 m: [14.7, −56.0, −72.4, 38.4, 0.0, −75.3]° | At θ = 30° only J1 changes (+30°). J5 = 0 (gripper down). |
| 8 | Full mock bringup launch tests (`numbat_bringup`) | 17 of 17 pass | The mock stack still completes tasks with the extra step. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Node test joint mismatch (trial 3) | The test assumed the robot parks exactly at the fake approach pose | The test records the pose the node used (wrapping `look_pose_joints`) |
| Look pose unreachable in the node test (trial 5) | The fake approach parked 0.35 m from the object | 0.20 m, documented in the fake |
| Scenario test "latest position" first version | The memory was updated after the second look-pose op had already been issued | The memory is now updated while the first look pose is pending |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| `Manipulate` primitive `look_pose` with the joints in a new `joint_positions` field, computed by the coordinator node | (a) The adapter computes the joints from `target_id` (would need target memory and TF in the adapter). (b) The coordinator publishes `arm/joint_targets` itself (no result, no cancel on Pause). (c) A new arm-driver action. | `manipulate` is already the one cancellable arm goal the coordinator drives (Pause/Stop cancel it). The coordinator already has the target position and TF. The adapter already forwards scripted primitives. | none (interface extension, backwards compatible) |
| Execute through `arm/joint_targets` | Extend the arm driver's `arm/manipulate` action | The expert (#140) also sends joint targets there (§5), so both pass the same driver guards. The mock arm follows the same topic. | none |
| One look-pose function in `numbat_kinematics.look`, used by both the coordinator and the expert | Duplicate the formula in the expert | "Joints match the expert's" then holds by construction; the expert only adds `aim_error_rad` | none |
| A failed look pose = a failed pick attempt (re-park, `attempted +1`) | Pause with an error; retry from the same park | The usual cause is the target out of reach from this park, and re-parking from another side is the existing fix (§6 phase 4). `uncertain` still pauses. | none |
| Look height 0.12 m, gripper yaw 0 | 0.15 m (r up to 285 mm), 0.20 m (r up to 271 mm) | 0.12 m keeps the widest reach (r 67–288 mm, #138) and the fingertips ~12 cm above the object, inside the 5–20 cm focus range of §2. To be checked with the camera view in #22 / #140. | Proposal in this PR; no DEC line until approved |

### Adjustments
- `Manipulate.action`: new primitive `look_pose` and field `joint_positions`. This affects §10.2 (`Manipulate`), `docs/topics.md` and every `manipulate` server (vla_adapter, mock_arm).
- `config/robot.yaml`: new `arm.look_pose` block (proposal). This affects DEC-018 §4 step 2 and §15 ("look height … not defined yet"), and #140 must use the same block.
- Phase 4 gets one extra arm motion (~2 s look-pose trajectory plus settling). This affects the whole-task time in #75.
- With `arm.kinematics` or `arm.look_pose` set to TBD, every pick attempt now fails with the reason (it doesn't silently skip the look pose). This affects robot runs before #21 / #134 calibration.

### Evidence
- Tests:
  - `ros2_ws/src/numbat_coordinator/test/test_scenarios.py`: 7 new tests at the end.
  - `test/test_node.py::test_look_pose_before_pick_with_shared_joints`.
  - `ros2_ws/src/numbat_kinematics/test/test_look.py`: 8 tests.
  - `ros2_ws/src/numbat_vla_adapter/test/test_mock_stack.py`: 3 new tests (`look_pose` via `joint_targets`, plus 2 bad targets).
- Container run:
  - `colcon test` for interfaces, kinematics, mock, coordinator, vla_adapter, arm_driver: 184 tests with only the trial-3 failure, which was fixed afterwards.
  - Coordinator after the fix: 62 passed. Bringup: 17 passed.
- Measurement setup:
  - Windows 11 laptop (Ryzen 9 7940HX), Python 3.12.3, for the pure-Python tests;
  - `numbat-dev:jazzy` Docker image (ROS 2 Jazzy, the CI image), for the colcon tests;
  - config at this commit: mount z 0.150 m, TCP 0.1176 m, look height 0.12 m.

### Report-ready summary
Before every pick, the coordinator now sends the arm to the same look pose the scripted demonstrations start from: gripper pointing down, 0.12 m above the target's remembered floor point, J1 aimed at the target, gripper open. The joints come from one shared function (`numbat_kinematics.look`) that the scripted expert also uses. They travel in the `Manipulate` goal and are executed through the arm driver's guarded `arm/joint_targets` path. If no look pose is possible from the parking spot, the attempt counts as failed and the robot re-parks from another side; place is unchanged. Mock and ROS-stack tests confirm the sequence park → look pose → pick and identical joints for the same target.

### Follow-ups
- #140: the scripted expert must use `LookPlanner.for_arm_point(..., aim_error_rad=…)` and `arm.look_pose`, and check the 0.12 m look height against the wrist-camera view (with #22).
- #139: the feasibility map and `pick_zone_polygon_m` must keep every parked target within look-pose reach: r ≤ 288 mm at 0.12 m, and inside `arm.workspace_box_m` (x ≤ 0.28 m, |y| ≤ 0.25 m, measured in #21, enforced by the IK since the rebase on 2026-12-09). Otherwise look poses fail and cause re-parks.
- #75: include the extra look-pose motion in the whole-task timing.
- On the robot: `workspace_box_m` is now measured (#21, PR #179). The IK refuses look poses outside it with that reason, before the arm driver would.
