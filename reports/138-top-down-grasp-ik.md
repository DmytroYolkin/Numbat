# #138 — [vla] Implement top-down grasp IK in the arm frame (pure Python)

| Field | Value |
|---|---|
| Issue | #138 |
| PR | see the PR that closes #138 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-08 |
| Status | final |

## Report

**Goal / acceptance:** joint targets for a top-down grasp at (r, θ, z, gripper yaw) in the arm frame, for the scripted expert (DEC-018, `docs/vla-scripted-collection.md` §3, §5; VLA-06). Acceptance: (1) FK(IK(p)) round trip on ≥ 1,000 random reachable targets, with the maximum position error (mm) and yaw error (°) reported; (2) an unreachable target returns a clear failure, never a clipped pose; (3) unit tests in CI.
**Result:** pass. On 1,000 joint-sampled reachable targets all 1,000 were solved, with a maximum position error of 3.7 × 10⁻¹³ mm, a maximum yaw error of 5.1 × 10⁻¹⁴ ° and a maximum tool tilt of 1.0 × 10⁻¹³ °. Of 1,000 uniform workspace targets, 333 were solved, with the same error bounds. The other 667 raised `Unreachable` with their reasons (428 of them only because the TCP is outside the measured `arm.workspace_box_m` of #21), and none was clipped. Twenty tests in `numbat_kinematics/test/test_ik.py` run in the colcon CI job.

### What we did
- Added `ros2_ws/src/numbat_kinematics/numbat_kinematics/ik.py` (`TopDownIK`, `IKLimits`, `IKSolution`, `Unreachable`). It is the same package as the #134 FK, in pure Python plus NumPy (SYS-03).
  - The IK is closed form for the UR-type chain of the myCobot 280:
    - J5 origin = TCP + (tcp_length + d6) upward;
    - J1 from `R sin(θ1 − ψ) = d4`, giving two answers (reach forward or backward);
    - J2/J3 from a planar two-link problem, giving two answers (elbow up or down);
    - θ2 + θ3 + θ4 = ±90° and θ5 = ±90° keep the tool vertical;
    - θ6 is solved from the frame-5 axes for the requested yaw.
  - Every answer is checked with the FK of `core.py`. A mismatch above 1 µm or 1 µrad raises `RuntimeError`, so a DH table that doesn't fit the closed form can't return a wrong pose. Any other DH structure is refused when the solver is built.
  - Rejections each give a reason:
    - joints outside `arm.joint_limits_deg`;
    - flange below `min_flange_height_m`;
    - J5 origin closer than `shoulder_margin_m` to the J1 plane (shoulder singularity);
    - elbow within `elbow_margin_deg` of straight or fully folded (elbow singularity);
    - TCP outside `arm.workspace_box_m` in `base_footprint` (VLA-06), checked first, because the arm driver rejects such a target anyway. This was added after rebasing on `main`, where #21 (PR #179) measured the box. While the box is TBD there is no check.
  - `seed_rad` picks the branch closest to the current joints. Without a seed the preference is forward, then elbow up, then the smallest joint angles.
- Added `numbat_kinematics/ik_check.py`, with the `numbat_ik_check` console script. It runs the round trip on two target sets and draws the reach map.
- Config:
  - `config/robot.yaml` got `arm.kinematics.ik` with `min_flange_height_m 0.12`, `shoulder_margin_m 0.02` and `elbow_margin_deg 5` (proposals).
  - The schema in `config/numbat_config/schemas/robot.schema.json` now allows that optional block.
  - Without the block, the same defaults apply.
- Docs:
  - `numbat_kinematics/README.md` has a new IK section.
  - In `docs/vla-scripted-collection.md`, the §10 status row is updated and §5 states the gripper-yaw rule.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | First version on 6 hand-picked targets | 3 solved, with errors ≤ 1.3 × 10⁻¹³ mm. Failures were correct: r 0.35 m was out of reach, r 0.05 m was inside the 63.4 mm J4 offset, and TCP at z 0 put the flange at 117.6 mm, below the 120 mm minimum | Both elbow answers got the same label, because the label came from the elbow height compared with the shoulder. Fixed: the two answers are now sorted by elbow height. |
| 2 | Round trip, `joint` set: 1,000 random joint angles inside the limits, turned top-down (J4 from J2 + J3, J5 = 0), seed 138 | 1,000 of 1,000 solved. Max position error 3.7 × 10⁻¹³ mm, max yaw error 5.1 × 10⁻¹⁴ °, max tilt 1.0 × 10⁻¹³ °. Solve time p50 0.49 ms, p99 0.92 ms. With the workspace box (trial 10): p50 0.46 ms, p99 1.04 ms | Branches: front/elbow-up 913, front/elbow-down 38, back/elbow-up 49 (with the box: 910 / 44 / 46). |
| 3 | Round trip, `uniform` set: r 0–0.35 m, θ ±180°, z 0–0.25 m, any yaw | 573 solved with the same error bounds. 427 unreachable: 206 out of reach, 176 inside the J4 offset, 37 joint limit, 6 flange too low, 2 shoulder singularity | Every failure came with reasons, and no target was clipped (tests `test_unreachable_targets_raise_never_clip` and `test_no_clipping_just_outside_reach`). |
| 4 | Tool tilt measured with `acos` | 1.2 × 10⁻⁶ ° | That value is a rounding artefact of `acos` near 1. Switched to `atan2`, which gives 1.0 × 10⁻¹³ °. |
| 5 | Reach map at z = 20 mm, 12 gripper yaws, 5 mm grid, before the workspace box | Valid for every yaw over 0.191 m². r from 67 to 264 mm, with a 30° gap behind the arm on the left caused by the J1 ±165° limit | Yaw never limits reach, because J6 stays inside ±179° everywhere. Superseded by trial 10. |
| 6 | Radial range straight ahead (θ = 0, yaw 0) vs grasp height | z 3 mm: r 67–254 mm. z 20 mm: 67–264. z 50 mm: 67–277. z 80 mm: 67–284 | The lower bound is the shoulder margin; the upper bound is the link reach. Collisions with the body or the camera holder aren't checked here (#139). |
| 7 | URDF limit J3 ±140° instead of the configured ±165° | Same area at z = 20 mm: 0.192 m² on a 10 mm grid | When one elbow answer is outside J3 ±140°, the other is chosen. |
| 8 | J6 over the zone, at r 0.10–0.25 m, θ ±150° and yaw −85…+85° (forward branch) | J6 between −165° and +39°. At a fixed (r, θ), J6 follows the gripper yaw 1:1 with no jump | Matches J6 = asin(d4/R) − 90° − gripper_yaw. |
| 9 | Test sweep starting exactly at gripper yaw −90° | Failed once: the first sample normalised to +89.999…° | This is the expected boundary of a symmetric gripper (−90° and +90° are the same grasp). The test now samples off the boundary, at −85…+85°. |
| 10 | Rebased on `main` (2026-12-09), where #21 set `workspace_box_m` to x −0.05…0.28, y ±0.25, z −0.01…0.50 m. The IK now refuses a TCP outside it | `joint` set: still 1,000 of 1,000 with the same errors. `uniform` set: 333 solved, 667 unreachable (428 workspace box, 184 inside the J4 offset, 43 out of reach, 5 shoulder singularity, 4 joint limit, 3 flange). Reach map at z = 20 mm: 0.122 m², the half-disc in front (x ≥ −0.05 m), r 67–264 mm ([map](assets/138/reach-map-z20mm.png)) | Targets straight ahead beyond x = 0.28 m (reachable up to 288 mm at z 0.12 m) are now refused with the box as the reason, instead of being rejected later by the driver's guard. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Both elbow answers were labelled "elbow-down" | The label compared the elbow height with the shoulder height, not with the other answer | The two answers are sorted by J3-axis height; the higher one is "elbow-up" |
| Tilt error of 10⁻⁶ ° in the round trip | `acos` loses precision near 1 | Tilt is now computed as `atan2(horizontal, vertical)` |
| `ImportError: validate` in the new test | The loader's function is `validate_data` | Import fixed |
| J6 continuity test failed at yaw exactly −90° | Float rounding at the symmetric-yaw boundary | Sweep moved to −85…+85°; the boundary behaviour is documented |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Closed-form IK, with every answer checked by FK | Numerical damped least squares (iterative, can converge to a nearby wrong pose, and needs a tolerance); a vendor or URDF IK solver (not pure Python, not checked against our FK) | Exact (10⁻¹³ mm), 0.5 ms, deterministic, and all branches are visible. The FK check catches a config that doesn't fit | none (implementation) |
| Normalise gripper yaw **relative to the target bearing** into [−90°, +90°) | Normalise the absolute arm-frame yaw into [−90°, +90°) | The absolute rule makes J6 wrap through ±180° inside the zone, because J6 = θ1 − 90° − yaw with θ1 ±110°, so labels would jump for almost the same grasp. The relative rule keeps J6 in (−180° + α, α], with α = asin(d4/R) = 14–72° (trial 8). Both give one answer per grasp. | Proposed for approval in this PR (it changes the meaning of "gripper yaw" in the episode metadata, §8). No DEC line until the team approves |
| Only the wrist+ branch (J5 = 0) can be used | Keep the wrist− branch (J5 = 180°) | The wrist− branch is always outside the J5 ±165° limit; it stays in the solver and is rejected with a reason | none |
| IK limits in `config/robot.yaml` (`arm.kinematics.ik`), optional, with code defaults | Hard-coded constants | DEC-010: no parameters hard-coded. The values are proposals until G2 (#140) | none yet (proposal) |

### Adjustments
- New config block `arm.kinematics.ik` (`min_flange_height_m 0.12`, `shoulder_margin_m 0.02`, `elbow_margin_deg 5`), all proposals. Affects VLA-06 and the #139 feasibility map. The values are confirmed or changed in G2 (#140).
- The gripper-yaw definition is now explicit: yaw of the flange x axis minus the bearing θ, in [−90°, +90°). This affects §5 and §8 of `docs/vla-scripted-collection.md` (episode metadata "gripper yaw") and #140 / #143.
- With the TCP length at 117.6 mm, a `min_flange_height_m` of 0.12 m means the lowest TCP is 2.4 mm above the floor. That is below the ≥ 3 mm finger clearance of §5, which is a per-class grasp parameter applied by the expert, not by the IK.

### Evidence
- Round-trip results (both sets, branches, failure reasons, timing): [assets/138/ik-roundtrip.json](assets/138/ik-roundtrip.json)
- Reach map at z = 20 mm: ![reach map](assets/138/reach-map-z20mm.png)
- Tests: `ros2_ws/src/numbat_kinematics/test/test_ik.py` (20 tests). Run locally with `pytest ros2_ws/src/numbat_kinematics/test config/tests`: 81 passed.
- Measurement setup:
  - laptop with an AMD Ryzen 9 7940HX;
  - Windows 11, Python 3.12.3, NumPy 2.5.4, float64, single thread;
  - `config/robot.yaml` at this commit: mount z 0.150 m, TCP 0.1176 m, DH as in #134.
  - The Jetson CPU is slower. Even 5× slower, 0.9 ms p99 stays under 5 ms per call, well inside the expert's 100 ms (10 Hz) step.
- Reproduce: `PYTHONPATH=config:ros2_ws/src/numbat_kinematics python3 -m numbat_kinematics.ik_check --n 1000 --seed 138 --json out.json --map out.png`.

### Report-ready summary
The top-down grasp IK for the myCobot 280 M5 is solved in closed form in the arm frame: four branches, each checked against the FK of #134. On 1,000 random reachable targets the FK(IK(p)) round trip agreed within 10⁻¹³ mm and 10⁻¹³ ° at 0.5 ms per solve on a laptop CPU. Targets that are out of reach, inside the J4 offset, too low, near a singularity or outside the joint limits raise a clear error and are never clipped. With the current calibration, a top-down grasp 20 mm above the floor is possible for every gripper yaw between 67 and 264 mm from the J1 axis, before collision checks (#139). The gripper yaw is normalised relative to the target bearing, so J6 never wraps inside the zone.

### Follow-ups
- #139: feasibility map (collisions with the body and the camera holder, plus checks on the robot) on top of `ik_check.reach_map`.
- #140: check which flange axis the fingers close along. If it's y rather than x, add a constant yaw offset in config before recording. Confirm the IK margins in G2.
- #134 / #21: the IK inherits the mount (x, y, yaw nominal; ~20 mm lateral offset unexplained) and the TCP length (117.6 mm, provisional). Re-run `numbat_ik_check` after G1 updates them.
- #144: the look pose can use `TopDownIK.solve_polar` at the look height.
