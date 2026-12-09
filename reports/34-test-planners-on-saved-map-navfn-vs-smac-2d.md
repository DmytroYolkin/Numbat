# #34 — Compare NavFn and Smac 2D on the test arena

| Field | Value |
|---|---|
| Issue | #34 |
| PR | Part of #34 |
| Author(s) | Maksym |
| Date | 2026-12-09 |
| Status | interim |

## Report

**Goal / acceptance:** NAV-07 requires 30 shared start–goal pairs on the saved arena map, per-planner p50/p99, path length, minimum clearance, and failures. The pass marks are ≤ 100 ms on the Jetson CPU and ≥ 10 cm clearance.

**Result:** Partial. Both production Jazzy planner plugins returned paths for all 30 pairs on the synthetic test map. The minimum sampled path-centre clearance was 23.75 cm for NavFn and 22.50 cm for Smac 2D. The real map and Jetson timing remain pending.

### What we did

- Started the Jazzy map and planner servers and a static frame transform in a Docker container with its network disabled. Only the static and inflation layers were enabled. The harness reads the project inflation, footprint, and NavFn parameters and uses the same tolerance and unknown-space setting for Smac 2D.
- Drew a warmup pair and 30 measured pairs without replacement with NumPy seed 34. Eligible endpoints had room for the circumscribed padded footprint. Both plugins received identical explicit starts and goals, alternating which ran first.
- Recorded the planner server's own duration and separately timed the action request and result. Calculated length over the returned polyline and sampled distances from the centreline to the nearest occupied or unknown cell square at intervals of at most 1.25 cm. This metric uses the planned centreline and doesn't measure swept-footprint clearance.

### Trials

| Trial | Planner | Successful pairs | Plan p50 / p99 / max (ms) | Action p50 / p99 (ms) | Median / max length (m) | Minimum sampled clearance (cm) |
|---|---|---:|---:|---:|---:|---:|
| Initial harness | NavFn A* | 30/30 | 0.077 / 0.233 / 0.244 | 2.281 / 6.376 | 2.346 / 4.035 | 23.75 |
| Initial harness | Smac Planner 2D | 30/30 | 0.621 / 1.518 / 1.518 | 1.805 / 3.070 | 2.431 / 3.991 | 22.50 |
| Final | NavFn A* | 30/30 | 0.070 / 0.217 / 0.217 | 2.195 / 6.037 | 2.346 / 4.035 | 23.75 |
| Final | Smac Planner 2D | 30/30 | 0.573 / 1.497 / 1.521 | 1.710 / 3.090 | 2.431 / 3.991 | 22.50 |

Final endpoint error was 0 cm for NavFn and at most 1.77 cm for Smac 2D. Both completed the warmup and the recorded trials.

### Errors and fixes

No failed planning requests occurred. After the first run, the harness was adjusted to launch each executable directly so it can reliably shut down the three child processes, and to limit ROS discovery to localhost. The final run used the same map, seed, and planner settings.

### Decisions

| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Run an interim comparison using the repository test map | Wait for the SLAM map | Validates the shared inputs, planner setup and metrics before #31 supplies the saved map | — |

### Adjustments

- Offline benchmark only. No planner deployment parameters changed.

### Evidence

- [Planner benchmark harness](../tools/benchmark_planners.py) and [all 60 measured requests](assets/34/trials.csv).
- ![Planner time, length and wall clearance for NavFn and Smac 2D](assets/34/planner-comparison.png)
- Measurement setup: Apple M4 with 10 CPU cores, 24 GB RAM and AC power (Low Power Mode off), macOS 27.2.1, Docker arm64 Ubuntu 24.04.5, ROS 2 Jazzy, Nav2 1.3.14, Python 3.12.3, map resolution 0.025 m. CPU only.
- Reproduce from the repository root with the Jazzy dev image containing `nav2_navfn_planner` and `nav2_smac_planner`.

```sh
out=$(mktemp -d)
docker run --rm --network none \
  -v "$PWD":/repo:ro -v "$out":/output numbat-dev:jazzy \
  bash -lc 'source /opt/ros/jazzy/setup.bash && python3 /repo/tools/benchmark_planners.py --out /output'
```

### Report-ready summary

Both Jazzy planners produced paths for all 30 shared pairs on the 4 × 4 m test map. NavFn and Smac 2D measured 0.217 ms and 1.497 ms laptop planning p99, with minimum sampled centreline clearances of 23.75 cm and 22.50 cm respectively. Repeat against the measured arena map on the Jetson before signing off NAV-07.

### Follow-ups

- #31 supplies the SLAM map. Repeat the paired experiment on it and collect the 100 ms timing evidence on the stationary Jetson.
