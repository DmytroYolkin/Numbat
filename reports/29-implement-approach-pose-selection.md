# #29 — Implement approach-pose selection

| Field | Value |
|---|---|
| Issue | [#29](https://github.com/DmytroYolkin/Numbat/issues/29) |
| PR | See the linked pull request on issue #29 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** NAV-11 (§6 phase 3): a reachable, collision-free parking pose that puts the target
in the pick zone; another side for re-parking (max 2); rejects poses too close to walls or other objects.
Acceptance: unit tests for an object in free space, near a wall, in a corner, re-park gives a different
side; no hardcoded geometry.

**Result:** pass — 17 tests pass in the Jazzy dev container (13 core + 4 node). Planning takes
38 ms p50 / 40 ms p95 on a 4 × 4 m map at 5 cm (laptop CPU). The on-robot pass mark (object in the pick
zone in ≥ 90 % of 50 approaches) is measured in #37.

### What we did
- New ament_python package `numbat_approach_planner`: pure-numpy `core.py` (no ROS) and `node.py`
  (`approach_pose` service, `/map` or costmap, `/targets`, TF).
- Candidate poses = 36 headings around the target with the pick-zone centroid on the target; checks:
  footprint + 10 cm margin free (unknown = blocked), other targets not under the footprint, reachable
  from the robot (flood fill with the inscribed radius). Ranking: clearance (capped at 0.30 m), then travel.
- Re-park: attempt k only uses headings ≥ 90° from every earlier attempt for the same target; attempt >
  `max_repark_attempts` (robot.yaml: 2) fails with a reason.
- Pick zone, footprint and max re-parks from `config/robot.yaml`. The pick zone is still TBD (#21): the
  node then fails at start-up with `ConfigError` naming `arm.pick_zone_polygon_m`. A
  `pick_zone_override` parameter exists for mock runs; tests use an explicit fixture zone.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Unit tests, first run | 15/16 pass | Re-park 20 cm from a wall failed: no heading ≥ 90° from the wall-facing one fits (robot would overlap the wall margin) |
| 2 | Split that case: 20 cm from wall → must fail cleanly; 40 cm → side along the wall | 17/17 pass | The planner was right; the test assumed a second side exists everywhere. Coordinator then marks the target unresolved (#67) |
| 3 | 50 calls, 4 × 4 m arena with one inner wall, 5 cm grid | p50 38.4 ms, p95 40.2 ms, max 40.3 ms | AMD Ryzen 9 7940HX in `numbat-dev:jazzy`; Jetson CPU expected several × slower, still far below one approach's drive time |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Target's own cells would block every pose with the depth costmap | NAV-09 depth layer marks objects ≥ 18 mm, including the target | Cells within `target_clear_radius_m` (0.06 m) of the target are cleared before checking |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Sample 36 headings around the target, anchor = pick-zone centroid | Optimise position inside the zone too | Centroid keeps the object farthest from the zone edges (most tolerance for the ≥ 90 % mark); 10° steps are fine for a 15 × 16 cm zone | No spec change |
| "Another side" = ≥ 90° heading change | Fixed 180°; any different pose | 90° gives a really different view/approach and still exists near walls (trial 2) | No spec change |
| Rank by clearance (capped) then travel | Travel only | More clearance = fewer Collision Monitor stops while parking; cap avoids long detours | No spec change |
| Separate package per node | One `numbat_nav` package | Nav nodes (#27, #28, #29, #30) are separate issues/PRs; separate packages avoid merge conflicts | No spec change |

### Adjustments
- None. New debug topic `approach_planner/pose` (latched PoseStamped, RViz only) is documented in the package README; not part of the contract table.

### Evidence
- Tests: `ros2_ws/src/numbat_approach_planner/test/` (`colcon test` in CI).
- Measurement setup: `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12), AMD Ryzen 9 7940HX, CPU only.

### Report-ready summary
Approach-pose selection samples headings around the target so the object lands at the pick-zone centroid,
then keeps only poses whose footprint plus a 10 cm margin is free of walls and other targets and that are
reachable from the robot, preferring clearance and short travel. Re-parking uses a side at least 90° away,
at most twice, after which the coordinator marks the target unresolved. All geometry comes from
`config/robot.yaml`; planning takes about 40 ms on a 4 × 4 m map.

### Follow-ups
- #21 measures `arm.pick_zone_polygon_m`; until then the node runs only with `pick_zone_override`.
- #37 tunes `margin_m`, `clearance_cap_m` and the footprint offset on the robot (50 approaches).
