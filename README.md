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

Same ROS 2 Jazzy stack as the robot, in Docker, on Linux or Windows (WSL2). Details, RViz and Wi-Fi: [docs/dev-setup.md](docs/dev-setup.md).

1. Install **git** and **Docker** (Linux: Docker Engine + compose plugin; Windows: Docker Desktop with the WSL2 backend).
2. Clone: `git clone https://github.com/DmytroYolkin/Numbat.git && cd Numbat` (Windows: clone inside WSL, e.g. `~/Numbat`, for fast builds).
3. `cp .env.example .env` (set `ROS_DOMAIN_ID` to the robot's ID before connecting to it).
4. Build the image (first time ≈ 5 min, 4 GB): `docker compose build dev`
5. Build the ROS workspace: `docker compose run --rm dev colcon build`
6. Run the ROS tests: `docker compose run --rm dev bash -c "colcon test && colcon test-result --verbose"`
7. Run the Python tests: `docker compose run --rm pytest`
8. Open a shell with ROS and the workspace sourced: `docker compose run --rm dev`. Mock robot instead of the real one: `docker compose run --rm mock` ([numbat_mock](ros2_ws/src/numbat_mock/README.md))
9. RViz / rqt connected to the robot: [docs/dev-setup.md → Connecting to the robot](docs/dev-setup.md#connecting-to-the-robot).

CI (`.github/workflows/ci.yml`) runs steps 5–7 in the same image on every PR.

The VLA (LeRobot, PyTorch) is **not** in this image: it has its own pinned environment, installed with `uv sync --frozen --extra cpu --project vla/env/train` (`--extra cu126` on a GPU machine). See [vla/env/README.md](vla/env/README.md).

## How we work

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: one issue → one branch `<N>-<slug>` → one PR with `Closes #N` and a report in `reports/` → CI green → squash merge (review optional). **No report = not done.**
