# #27 — Implement search_planner coverage node

| Field | Value |
|---|---|
| Issue | [#27](https://github.com/DmytroYolkin/Numbat/issues/27) |
| PR | See the linked pull request on issue #27 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** NAV-05 (§6 phase 2): choose the next lookout pose so every reachable floor cell is
seen from within the detector's tested distance, nearest unseen first, with coverage memory across
deliveries and reset on a new task; lookout distance per class from config (small blocks closer).
Acceptance: unit tests on 3 test maps reach 100 % of reachable cells; mock run in the dev container with a
coverage marker in RViz.

**Result:** pass for the unit tests and the mock run; RViz screenshot replaced by a rendered coverage plot
(no display in the container). 17 tests pass in the Jazzy dev container. All 3 maps reach 100 % of reachable
floor at 2.5 m and 1.0 m lookout range, with 0 unviewable cells; the node mock run (TF teleport to each
lookout, one processed frame per pose) ends with `has_lookout: false` at coverage 1.0.

### What we did
- New ament_python package `numbat_search_planner`: pure-numpy `core.py` (visibility with FoV, range and
  line of sight; reachable floor; lookout selection) and `node.py` (`next_lookout` service, `/map`,
  `/detections`, TF; latched coverage grid and lookout pose for RViz).
- Coverage is marked from each processed YOLO frame at the capture-time pose, so paused perception never
  counts as "searched".
- Lookout rule: nearest unseen floor cell by path distance → candidates that see it → max new floor among the
  15 nearest. Lookouts keep robot radius + 10 cm from obstacles.
- Config: added `perception.detection_range_m` per class to `config/models.yaml` (all **TBD**, set by #46),
  schema entry and a cross-check that the keys are class names (+2 config tests). The node refuses to
  start while a range is TBD unless `fallback_range_m` is given (mock runs).

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Simulation, 3 maps × range 2.5 m, start (0.5, 0.5) | 12 / 16 / 17 lookouts, 100 % coverage, 0 unviewable | Plan time 165–189 ms p50 per call |
| 2 | Same × range 1.0 m (small-block range) | 64 / 63 / 66 lookouts, 100 % coverage | Plan time 52–60 ms p50 |
| 3 | First version: full visibility test per candidate | ≈ 0.3–0.4 s per call | Replaced by a single-ray line-of-sight check to the target cell; same lookouts, ≈ 2× faster |
| 4 | Node mock run, one_wall map, fallback range 2.5 m | Coverage monotonic, ends at 1.0 with `has_lookout: false`; coverage grid has no unseen cell | `colcon test` |
| 5 | `colcon test` total | 17 passed in 50.6 s | The 1 m-range simulations dominate the time |

Plan times: AMD Ryzen 9 7940HX, `numbat-dev:jazzy`, one call; the Jetson CPU will be slower (Python Dijkstra dominates).

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| No config key for the "tested detector distance" the issue asks for | Not in config v1 | Added `perception.detection_range_m` (TBD) with schema + cross-check; no value chosen |
| No display for an RViz screenshot in the container | Headless CI image | Rendered the same coverage data with matplotlib (`assets/27/coverage_3_maps.png`); RViz shows `search_planner/coverage` on the robot/laptop |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Nearest unseen cell → best-gain lookout among 15 nearest that see it | Pure max gain / distance; lawnmower (NAV-05 alternative) | Follows "nearest first" (§6) and guarantees progress: each lookout sees at least the target cell; lawnmower is the comparison in #73 | No spec change |
| Mark coverage from processed YOLO frames | Mark on arrival at a lookout | Counts only floor that YOLO actually looked at, incl. while driving; paused YOLO marks nothing | No spec change |
| Range per class in `models.yaml` | `objects.yaml` (frozen spec v1, DEC-012); node parameter | Range depends on the detector model and is measured with it; keeps the object spec frozen | Config schema addition only (TBD values); no design change |

### Adjustments
- `config/models.yaml`: new `perception.detection_range_m` (all TBD) → affects NAV-05, PER-03; context/01 §8.1 note. No value decided; #46 measures.

### Evidence
- ![coverage](assets/27/coverage_3_maps.png)
- Run statistics: [`assets/27/coverage_runs.json`](assets/27/coverage_runs.json)
- Tests: `ros2_ws/src/numbat_search_planner/test/` (`colcon test` in CI), `config/tests/test_config.py`.
- Measurement setup: `numbat-dev:jazzy` (ROS 2 Jazzy, Python 3.12), AMD Ryzen 9 7940HX, CPU only.

### Report-ready summary
The search planner picks lookout poses so that the base camera sees every reachable floor cell: it takes the
nearest unseen cell and, among the closest robot positions that can see it, chooses the one revealing the most
new floor. Floor counts as searched only when YOLO actually processed a frame from that pose, and the memory
is kept between deliveries and reset per task. On three test arenas it covered 100 % of reachable floor in
12–17 lookouts at 2.5 m range and 63–66 at the 1 m range planned for small blocks.

### Follow-ups
- #46 measures `perception.detection_range_m` per class.
- #73 compares against lawnmower coverage on the robot; if Jetson planning time matters, replace the Python
  Dijkstra with a vectorised distance transform.
