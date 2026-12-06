# Navigation fit-test tools (#26)

These scripts turn the rosbags of the navigation fit tests (context/01 §7) into numbers. There is
one command per test:

| Command | Requirement | Pass mark (context/01 §7) | Output per row |
|---|---|---|---|
| `fit_test.py amcl BAG` | NAV-03 AMCL on the saved map | ≤ 5 cm and 3° at each of 10 floor marks | stop → floor mark, error cm / ° |
| `fit_test.py drift BAG...` | NAV-01 EKF, LiDAR corrections off | ≤ 0.3 m per 10 m loop; pose ≥ 30 Hz | loop: length, end-point error, m per 10 m, pose Hz |
| `fit_test.py tracking BAG...` | NAV-08 Regulated Pure Pursuit | tracking ≤ 5 cm; 20 Hz on CPU | run (one bag each): mean / p95 / max cm, controller Hz |
| `fit_test.py docking BAG` | NAV-12 AprilTag alignment | ≤ 2 cm and 3° at every station | stop → station, error cm / ° |
| `fit_test.py docking --measured runs.csv` | NAV-12 (tape measurements) | same | measured run |

```bash
# dev or lab container (needs rosbag2_py); bags from tools/record_nav.sh
python3 tools/fit_test.py amcl /group/bags/session3_marks --out /group/bags/session3_marks_fit
python3 tools/fit_test.py tracking /group/bags/corridor_run_*  --out results/nav08
python3 tools/fit_test.py docking --measured docking_tape.csv --out results/nav12
python3 tools/fit_test.py amcl -h    # every option
```

Each run writes the following to `--out`:
- `rows.csv`: one row per stop, loop or run;
- `summary.md` and `summary.json`: successes per target and in total, with a Wilson 95 % CI from
  `numbat_bench.stats` (#7). Rows that are not counted (stops at no target) are left out;
- one error plot (if matplotlib is installed). Red bars are failed rows.

## Inputs and how they are interpreted

- **Floor-mark and docking poses** come from `config/arena.yaml` (`floor_marks`, `stations[].docking_pose`).
  They are TBD until #11 measures them. The tools then stop with an error and never guess. Use
  `--config-dir` to point to a directory with a measured `arena.yaml`.
- **Estimated pose** (`--pose`, default `tf:map>base_footprint`) is the TF chain map→odom∘odom→base
  composed in 2D. Do not use `/amcl_pose` here: AMCL publishes it only after the robot has moved its
  update distance, so it lags the robot's real estimate. Any `Odometry`, `PoseWithCovarianceStamped`
  or `PoseStamped` topic also works.
- **Stops** (amcl, docking) are found on a dense pose stream (`--motion`, default `/odometry/filtered`).
  The robot counts as stopped when it moves < 1 cm/s and turns < 1 °/s over a 0.5 s window, for at
  least 2 s (`--stop-speed`, `--stop-dwell-s`). Its estimated pose is averaged over the stop after
  the first 0.5 s (`--settle-s`).
  - Each stop is matched to the nearest target within 0.5 m (docking: 0.3 m), or by `--order 1,2,3,…`.
  - Stops at no target (pauses on the way) are listed with `pass` empty and are not counted.
- **Drift** assumes a closed loop that starts and ends on the same floor mark. The metric is
  end-point error × 10 m / travelled length. `--start-s` / `--end-s` cut the loop out of a longer bag.
  The pose rate is the rate of the pose topic over the loop.
- **Tracking error** is the distance from the robot to the latest global plan (`--plan`, default
  `/plan`), measured only while the robot moves faster than 2 cm/s. The controller rate is the
  message rate of `--cmd` (default `/cmd_vel_nav`, the controller output before smoother and
  collision monitor).
  - context/01 does not say whether the 5 cm applies to the mean, p95 or max. Each gets its own pass
    column. **The experiment owner picks one in the session plan.**
- **Docking ground truth.** "Measured against floor marks" in NAV-12 is a tape measurement.
  - From a bag the tool can only compare the robot's own final estimate with the docking pose. That
    is useful to check the controller, but it is not the fit-test result.
  - For the fit test, log the measured offsets in a CSV with columns
    `station,dx_cm,dy_cm,dyaw_deg[,run]` and use `--measured`.

## Code

| File | Contents |
|---|---|
| `geometry.py` | `Pose2D`, compose / interpolate / point-to-polyline (pure Python) |
| `stops.py` | stop detection |
| `metrics.py` | the four metrics and the pass marks (`NAV01`, `NAV03`, `NAV08`, `NAV12`) |
| `bagio.py` | rosbag2 reading, 2D TF chain |
| `arena.py` | poses from `config/arena.yaml` via `numbat_config` |
| `output.py` | CSV, summary, Wilson table, plots |
| `synth.py` | synthetic scenarios and bags with known errors (tests, demo) |

Tests: `pytest tools/tests/test_fit_tests.py`. The pure tests run everywhere. The command-line
tests on synthetic MCAP bags need rosbag2_py and are skipped elsewhere. Demo:
`reports/assets/26/make_demo_bags.py`.
