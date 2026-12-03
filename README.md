# Numbat

Voice-controlled **LIMO Cobot** that searches a walled 4 × 4 m arena for screwdrivers, erasers and glue sticks (plus optional small blocks), picks each one with an on-device **VLA** policy and drops it into its class box. One spoken command turns a messy floor into a sorted one.

Edge-AI & Robotics · Howest · Fall 2026 · Team: Dmytro, Nazar, Maksym.

- **Robot (Jetson Orin Nano 8 GB):** ROS 2 Jazzy navigation (EKF, SLAM Toolbox, AMCL, Nav2, AprilTag docking), YOLO-seg perception, fine-tuned VLA for pick and place.
- **Laptop:** Whisper speech-to-text, rule parser, control page server, dashboard.

The design, requirement IDs (NAV-xx, VLA-xx, …), early checks (EC-xx), risks (R-xx) and decisions (DEC-xxx) live in [`context/`](context/).

## Repository layout

| Folder | Content | colcon |
|---|---|---|
| [`context/`](context/) | Project specs and decision log — the reference for every ID in issues | ignored |
| [`reports/`](reports/) | One report per issue: `reports/<N>-<slug>.md` from [`TEMPLATE.md`](reports/TEMPLATE.md); images in `reports/assets/<N>/` | ignored |
| [`config/`](config/) | Validated object, box, arena, robot-limit and model data | ignored |
| [`ros2_ws/src/`](ros2_ws/src/) | ROS 2 Jazzy packages | **built** |
| [`vla/`](vla/) | VLA environments, recording, training, optimization, adapter | ignored |
| [`laptop/`](laptop/) | Control page server, Whisper, parser, dashboard | ignored |
| [`perception/`](perception/) | YOLO-seg training, labeling, export, evaluation | ignored |
| [`bench/`](bench/) | Benchmark harness (latency percentiles, energy, Wilson CI) | ignored |
| [`tools/`](tools/) | Repo tooling (report check, environment checks, fit-test tools) | ignored |
| [`docs/`](docs/) | Topic/QoS table, setup guides, architecture exports | ignored |

Every folder except `ros2_ws/` has a `COLCON_IGNORE`, so the whole repo can be cloned into `/group/ws/src` on the robot and built there with `colcon build --symlink-install`.

## Development setup

The Jazzy dev container and CI are added in #3; the steps will be listed here.

## How we work

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: one issue → one branch `<N>-<slug>` → one PR with `Closes #N` and a report in `reports/` → one review by another teammate → squash merge. **No report = not done.**
