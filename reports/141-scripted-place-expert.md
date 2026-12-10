# #141 — [vla] Implement scripted place expert and print the cradle

| Field | Value |
|---|---|
| Issue | #141 |
| PR | see PR "Part of #141" |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-10 |
| Status | interim — code + mock done; box pose measurement and robot trials next week |

## Report

**Goal / acceptance:** scripted place demonstrations into boxes 1–3 from the docked pose; 30 scripted places per box with Wilson CI and cycle time p50.
**Result:** partial — the place expert, the `run_session.py --task place --box N` session and the operator check run end to end on the mock (6/6 places, 5.0–6.1 s per episode, 0 refused targets). Robot trials need the box pose measured after docking (`robot.yaml arm.place`, TBD on purpose).

### What we did
- `vla/recording/place_expert.py`: `ScriptedPlaceExpert` (subclass of the #140 pick expert: same 10 Hz loop, clean labels, #139 collision checks).
  - **Not recorded:** carry pose with the gripper open → a person puts the object between the fingers → gripper closes → 2 s for the hand to leave the view.
  - **Recorded:** carry pose → above a release point (joint path, one label per command) → lower → open, hold 0.5 s → retreat 4 cm up.
  - **Release point:** seeded per episode, uniform inside the box opening minus 35 mm from the walls, gripper yaw = bearing ± 30°. A point is used only if it is reachable and every move to it passes the #139 keep-outs and keeps the held object above the rim over the box.
  - **Failure checks:** nothing in the gripper, object lost before the release, release point missed, gripper did not open.
- `run_session.py --task place --box N`: one docked box per session (box → class from `objects.yaml`), no distractors / recovery / noise, place instructions from `objects.yaml`. Operator prompts: empty the box, handover, then "Object in box N? [Y/n]"; a "no" moves the saved episode to `<raw-root>/rejected/` (export ignores it).
- Config: `robot.yaml arm.place` (box centre and yaw in `base_footprint` after docking = TBD, release / transit heights, margins), `arena.yaml box_size_m` 195 × 142 mm; box height stays the measured 80 mm (#13). Schemas updated.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Reachability map (IK + #139 keep-outs, object bottom 3 cm above the rim) | 80 mm box: release points reachable at x 0.22–0.28 m in front of the bumper (\|y\| ≤ 0.16 m) or at \|y\| 0.18–0.24 m beside the robot | box in front, 195 mm side across, near edge ≈ 2 cm from the bumper works |
| 2 | Unit tests (`test_place_expert.py`) | 7 passed | release inside the opening, labels = commands, collision free, object above the rim, seeded points, empty gripper, unreachable box refused, operator reject |
| 3 | ROS mock (`--mock --task place --box 1/2 --per-class 3`), mock box at (0.255, 0) m, yaw 90° | 6/6 placed; 5.0–6.1 s per episode; 0 busy, 0 late burst; 48–55 frames per episode | 1/6 exportable: the remaining 1–6 dropped slots per episode are the loaded-laptop recorder drops of #216, not place logic |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| No cradle printed in time for next week | design + print + measure is a separate job | handover into the open gripper before the recording (hands out of view) |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Handover into the open gripper instead of the printed cradle | cradle (issue scope), moving the arm by hand | no print needed; the hand is never in the recorded frames; moving the arm by hand puts the hand in both camera views | proposed DEC-022 (to add in the project docs) |
| No base offsets between episodes | ±2 cm / ±3° by code (issue scope) | the release point varies instead (uniform in the opening, yaw ± 30°); base moves can be added later | — |
| Release 2 cm above the rim, not inside the box | lower into the box | the fingers never touch the walls; an 80 mm deep box keeps the object | — |

### Adjustments
- `robot.yaml arm.place` (new, box pose TBD) and `arena.yaml box_size_m` → VLA-02, #62.

### Evidence
- Code: `vla/recording/place_expert.py`, `run_session.py`, `session_runner.py`; tests `vla/recording/tests/test_place_expert.py`.
- Measurement setup: Windows 11 laptop, Docker `numbat-dev:jazzy`, mock serial arm, synthetic cameras 30 Hz.

### Report-ready summary
The place expert reuses the pick expert's 10 Hz controller: after a person puts the object into the open gripper, the recorded episode moves from the carry pose over a randomly chosen point inside the box, lowers, opens and retreats, with every move collision checked. In the mock it placed 6 of 6 objects in 5–6 s per episode. The box pose relative to the docked robot is measured on the robot before the first place session.

### Follow-ups
- Measure `arm.place.box_center_m` / `box_yaw_deg` after docking at box 1 (tape, robot), then 30 places per box for the Wilson CI and cycle time p50; then #62 (165 place demos).
