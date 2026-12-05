# #26 — Build fit-test tools (pose, drift, tracking, docking error)

| Field | Value |
|---|---|
| Issue | [#26](https://github.com/DmytroYolkin/Numbat/issues/26) |
| PR | See the linked pull request on issue #26 |
| Author(s) | Dmytro Yolkin (with Claude Code) |
| Date | 2026-12-05 |
| Status | final |

## Report

**Goal / acceptance:** NAV-01, NAV-03, NAV-08, NAV-12: scripts that turn the navigation fit-test
rosbags into numbers.
- Pose error at floor marks (cm, °), loop drift (m per 10 m), path-tracking error (cm) and achieved
  Hz, docking error (cm, °).
- Floor-mark and station positions from `config/arena.yaml`.
- CSV + plots; success counts with a Wilson CI (#7).

Acceptance: each script is tested on a synthetic or mock bag with a known error, and each test is
one command.

**Result:** pass. `tools/fit_test.py amcl | drift | tracking | docking` is one command per test.
17 tests pass in the Jazzy dev container: 12 pure-Python tests and 5 command-line runs on
synthetic MCAP bags. The tool output matches the injected errors:

| Test | Injected | Measured by the tool |
|---|---|---|
| amcl | 3 cm / 1° at 8 marks, 7 cm at mark 9, 4° at mark 10 | within ±0.1 cm / ±0.1°, through a rotated map→odom TF; 8/10 pass |
| drift | 0.20 / 0.25 / 0.40 m end error on a 10 m loop | 0.200 / 0.250 / 0.3998 m per 10 m |
| tracking | 3 cm sine; 6 cm offset | 3.0 cm max; 6.0 cm mean; 20.0 Hz controller |
| docking | 1 / 1.5 / 3 / 1 / 0.5 cm and 1 / 2 / 1 / 3.5 / 0.5° | exact; box_2 (3 cm) and box_3 (3.5°) fail |

The pass marks are not checked against the real arena: its floor-mark and docking poses in
`config/arena.yaml` are still TBD (#11). The tools refuse to run on them.

### What we did
- [`tools/fit_test.py`](../tools/fit_test.py): one entry point with four subcommands.
- Modules in [`tools/fit_tests/`](../tools/fit_tests/README.md):
  - `geometry.py`, `stops.py`, `metrics.py`: pure Python, so they also run in the CI python job;
  - `bagio.py`: rosbag2_py reading and a 2D TF chain;
  - `arena.py`: reads `numbat_config`; TBD → error;
  - `output.py`: CSV, `summary.md` / `summary.json`, Wilson table from `numbat_bench.stats` (#7), and
    plots;
  - `synth.py`: synthetic scenarios and MCAP bags with known errors.
- Pass marks taken from context/01 §7: `NAV01`, `NAV03`, `NAV08`, `NAV12` in `metrics.py`.
- [`tools/tests/test_fit_tests.py`](../tools/tests/test_fit_tests.py):
  - pure tests: geometry, stop detection, each metric with known errors, plan replanning, Wilson CI
    16/20, TBD arena refused;
  - command-line tests on synthetic bags: amcl through TF, drift (3 loops), tracking (2 runs),
    docking from a bag and from tape measurements, TBD arena refused.
- Demo run with plots: [`reports/assets/26/make_demo_bags.py`](assets/26/make_demo_bags.py) and the
  [outputs](assets/26/demo/).
- [`tools/README.md`](../tools/README.md) entry.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Pure tests on the Windows host | 11 / 12 pass. amcl yaw 1.179° vs 1.0° injected | The stop's end time was the first *moving* sample, so it was included in the average. Fixed: a stop ends at its last still sample |
| 2 | Bag tests in `numbat-dev:jazzy` | 15 / 17. First 4 marks (amcl) and 2 stations (docking) missing | Bug in the **synthetic bag writer**: a stamp like 103.9999999 s became 103 s + 0 ns (nanoseconds rounded up to 10⁹). Fixed with `divmod` of the rounded total |
| 3 | Same, after both fixes | 17 / 17 pass | — |
| 4 | Demo, 4 commands on synthetic bags ([console](assets/26/demo/console.txt)) | amcl 8/10, Wilson [49 %, 94 %]; drift 2/3; tracking 2/3 per statistic, controller 3/3; docking 3/5 | Matches the injected errors |
| 5 | `tools/ci/pytest_packages.sh` (config, bench, laptop, tools) | all pass, exit 0 | — |
| 6 | Plot review | Mark 10 (2 cm, 4°) was drawn blue | Bars were coloured only by the cm limit. Now red = row failed |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Stop pose biased by 0.18° | First moving sample inside the stop window | Stop ends at the last still sample |
| Missing early stops in bags | Synthetic stamp rounding overflow (tool was fine) | `divmod(round(t·1e9), 1e9)` |
| Marks sorted 1, 10, 2 … | String sort of target ids | Numeric sort for numeric ids |
| Synthetic loop showed a 90° end heading | Loop ended facing the last side | End pose turned back to the start heading |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Estimated pose from TF `map>base_footprint` | `/amcl_pose` | AMCL publishes only after its update distance (≈ 0.2 m by default), so `/amcl_pose` at a floor mark can be the pose from before the robot stopped. Topic sources stay available via `--pose` | — |
| NAV-08: report mean, p95 and max, each with its own pass column | Pick one statistic | context/01 §7 does not say which. **The experiment owner chooses** in the session plan | — |
| NAV-12: tape-measurement CSV mode beside the bag mode | Bag only | "Measured against floor marks" is ground truth. The bag holds only the robot's own estimate | — |
| Stop detection: < 1 cm/s and < 1 °/s over 0.5 s, ≥ 2 s; settle 0.5 s; nearest target ≤ 0.5 m (docking 0.3 m), or `--order` | Operator marker topic | Works on existing bags without extra operator steps. All thresholds are CLI options, to be checked on the first real bag | — |
| Code in `tools/` with one entry script | New top-level package | The repo README lists fit-test tools under `tools/`. Its tests already run in both CI jobs | — |

### Adjustments
- None. The pass marks are the context/01 §7 values; the arena poses are not touched (TBD, #11).

### Evidence
- Tests: [`tools/tests/test_fit_tests.py`](../tools/tests/test_fit_tests.py), 17 passed in
  `numbat-dev:jazzy`. Without ROS: 12 passed, 5 skipped.
- Demo outputs: [`assets/26/demo/`](assets/26/demo/), per test `rows.csv`, `summary.md` and a plot:
  - ![amcl](assets/26/demo/amcl/err_cm.png)
  - ![drift](assets/26/demo/drift/drift_m_per_10m.png)
- Setup: dev container `numbat-dev:jazzy` (ROS 2 Jazzy, rosbag2 0.26.11, Python 3.12.3, MCAP);
  synthetic data only.

### Report-ready summary
`tools/fit_test.py` turns the rosbags of the four navigation fit tests into numbers with one command
each: NAV-03 floor-mark pose error, NAV-01 loop drift, NAV-08 tracking error and controller rate,
NAV-12 docking error. Results go to a CSV, a plot and a success table with a Wilson 95 % CI.
On synthetic bags with injected errors the tools recovered every error within 0.1 cm and 0.1°. They
refuse to run while the arena's floor marks are not measured.

### Follow-ups
- #11: fill `floor_marks` and `docking_pose` in `config/arena.yaml`. The tools then run on the real
  arena unchanged.
- First real bag (#32 / #34 sessions): check the stop thresholds, and choose the NAV-08 statistic in
  the session plan.
