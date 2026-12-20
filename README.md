<div align="center">

# Numbat

### Say *"collect all screwdrivers"*, and a mobile cobot finds, picks and sorts them using an on-device vision-language-action policy.

[![ci](https://github.com/DmytroYolkin/Numbat/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DmytroYolkin/Numbat/actions/workflows/ci.yml)
[![python](https://github.com/DmytroYolkin/Numbat/actions/workflows/python.yml/badge.svg?branch=main)](https://github.com/DmytroYolkin/Numbat/actions/workflows/python.yml)
[![vla](https://github.com/DmytroYolkin/Numbat/actions/workflows/vla.yml/badge.svg?branch=main)](https://github.com/DmytroYolkin/Numbat/actions/workflows/vla.yml)
[![bench](https://github.com/DmytroYolkin/Numbat/actions/workflows/bench.yml/badge.svg?branch=main)](https://github.com/DmytroYolkin/Numbat/actions/workflows/bench.yml)

![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)
![Jetson Orin Nano](https://img.shields.io/badge/Jetson-Orin%20Nano%208%20GB-76B900?logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-8.5-76B900?logo=nvidia&logoColor=white)
![SmolVLA](https://img.shields.io/badge/VLA-SmolVLA%20%7C%20ACT-FFD21E?logo=huggingface&logoColor=black)
![YOLO](https://img.shields.io/badge/Perception-YOLO--seg-111F68)
![Whisper](https://img.shields.io/badge/Speech-faster--whisper-412991)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)

**Edge AI & Robotics · Howest · Fall 2026**

[How it works](#how-it-works) · [Results](#results) · [Hardware](#hardware) · [Getting started](#getting-started) · [Repository](#repository-layout) · [Reports](#documentation-and-reports) · [Team](#team)

<br>

<table>
  <tr>
    <td><img src="docs/assets/readme/mission-control-navigate.png" alt="Mission Control: arena map with boxes, detected objects and the planned route"></td>
    <td><img src="docs/assets/readme/mission-control-dashboard.png" alt="Mission Control dashboard: Jetson power, energy per phase and model latencies"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Mission Control: Navigate tab</b>, arena map, stations, detected objects and the route</sub></td>
    <td align="center"><sub><b>Mission Control: Dashboard tab</b>, Jetson power, energy per phase and model latencies</sub></td>
  </tr>
</table>
<sub>Screenshots taken in rehearsal mode (<code>--fake</code>), which replays a simulated robot behind the same interface.</sub>

</div>

---

## What it does

A **LIMO cobot** works in a walled arena. It holds four sorting boxes and a floor scattered with **screwdrivers, erasers, glue sticks and small blocks**. One spoken command starts the whole job:

```text
"collect all screwdrivers"  →  scan map  →  drive to object  →  VLA pick  →  secure grip  →  drive to box  →  release  →  … →  return home
```

| | |
|---|---|
| 🎙️ **Listen** | Push-to-talk on the laptop or a phone. **faster-whisper** turns speech into text, and a rule parser turns the text into a task with an ID. |
| 🗺️ **Map and move** | **SLAM Toolbox**, **AMCL** and **Nav2** run on the Jetson, with a collision monitor and a 0.3 m/s cap. **AprilTag** docking brings the robot to within 2 cm and 3° of each box. |
| 👁️ **See** | **YOLO-seg** on TensorRT finds and segments objects in the base camera. A target memory keeps every confirmed object on the map. |
| 🦾 **Pick** | A fine-tuned **SmolVLA** (or **ACT**) policy drives the 6-DoF arm from the wrist camera. It runs in **TensorRT on the Jetson**, with no cloud. |
| 🛡️ **Stay safe** | Chunk guards reject actions from stale images (> 500 ms) and actions from an old goal or task phase. The arm only moves while the base is confirmed stopped. **E-STOP** halts everything. |
| 📊 **Show** | The **Mission Control** website shows each run step by step. Its live dashboard shows Jetson power, the energy of every phase and model latencies. |

## How it works

```mermaid
flowchart LR
    subgraph LAPTOP["💻 Laptop"]
        MIC([🎙️ Voice]) --> ASR["faster-whisper<br/>speech to text"]
        ASR --> PARSER["Rule parser<br/>command → task"]
        PARSER --> MC["Mission Control<br/>plan · steps · E-STOP"]
    end

    subgraph JETSON["🟩 Jetson Orin Nano 8 GB · ROS 2 Jazzy"]
        CAMS[["Base RGB-D camera<br/>Wrist camera"]]
        YOLO["YOLO-seg<br/>TensorRT FP16"]
        NAV["Navigation<br/>SLAM · AMCL · Nav2<br/>AprilTag docking"]
        ADAPT["VLA adapter<br/>timestamped action chunks"]
        POLICY["Policy server<br/>SmolVLA / ACT · TensorRT"]
        GUARD{{"Chunk guard<br/>image age · goal · phase"}}
        DRIVER["Arm driver<br/>base-stopped interlock"]
    end

    BASE[("🛞 LIMO base")]
    ARM[("🦾 myCobot 280")]

    MC -- HTTP --> NAV
    MC -- HTTP --> ADAPT
    CAMS --> YOLO --> NAV
    CAMS --> ADAPT
    ADAPT <-- TCP --> POLICY
    ADAPT --> GUARD --> DRIVER --> ARM
    NAV --> BASE
```

<details>
<summary><b>A run, step by step</b></summary>

| # | Step | What happens | Main component |
|---|---|---|---|
| 1 | **Scan map** | 360° scan; objects and box tags are added to the map | Nav2, YOLO-seg, target memory |
| 2 | **Drive to object** | Picks the nearest object of the requested class and stops in front of it | Nav2, approach-pose selection |
| 3 | **VLA pick** | The policy streams action chunks from the wrist camera until it grasps the object | Policy server, VLA adapter, chunk guard |
| 4 | **Secure grip** | Closes the gripper and moves to the carry pose | Arm driver |
| 5 | **Drive to box** | Drives to the class's box and docks on its AprilTag | Nav2, station align |
| 6 | **Release** | Reaches forward, opens the gripper and drops the object | Robot agent |
| 7 | **Return home** | Docks at the home station after the last object | Nav2, station align |

In Mission Control, any step can be stopped, retried, done by hand or skipped.

</details>

## Results

### On-device inference: Jetson Orin Nano 8 GB

TensorRT 8.5.2 on JetPack 5.1.2. Median GPU compute time from `trtexec`, measured on the robot on 2026-12-17.

| Policy | TensorRT engines | Latency |
|---|---|---|
| **ACT v2** | FP16 · 67 MB | **17.3 ms** per chunk |
| **ACT v2, 20 % pruned** | FP16 · 61 MB | **16.8 ms** per chunk |
| **SmolVLA v2** | prefix FP32 765 MB · denoiser FP16 194 MB | 66.2 ms prefix + **19.4 ms** per denoising step |
| **SmolVLA v2, 20 % pruned + distilled** | vision 363 MB · prefix 681 MB · denoiser 153 MB | 129.3 ms vision + 63.5 ms prefix + **18.6 ms** per step |

> **Takeaway:** on the robot, the ACT policy answers in about **63 ms** (median round trip). The pick loop is limited by how fast the arm moves, about one chunk every 4 s, not by the model.

### Navigation, perception and the stack

| Area | Result | Report |
|---|---|---|
| AprilTag docking | Converges to **≤ 2 cm / ≤ 3°** at ≤ 0.3 m/s; 16/16 tests | [#30](reports/30-implement-station-align-apriltag-docking.md) |
| Path planning | NavFn and Smac 2D both plan **30/30** routes on the test map, with ≥ 22 cm clearance | [#34](reports/34-test-planners-on-saved-map-navfn-vs-smac-2d.md) |
| Segmentation (pilot) | YOLO11n-seg on our own 739 frames: **mask mAP50 0.771** on the test split | [#44](reports/44-label-and-split-own-frames-parent-batch-sub-issues.md) |
| Segmentation (final) | YOLO26n-seg trained on **3,139** labelled frames | [release](https://github.com/DmytroYolkin/Numbat/releases/tag/yolo26n-seg-v1) |
| Speech | faster-whisper `tiny.en` tuned: **205 ms** median on the laptop CPU | [#53](reports/53-benchmark-whisper-sizes-and-alternatives.md) |
| Safety | 20 delayed + 20 obsolete action chunks: **none** reach the arm | [#56](reports/56-implement-chunk-guards-image-age-obsolete-chunks-joint-limit.md) |
| Software | **400+ ROS 2 tests** and 150+ laptop tests on every pull request | [CI](https://github.com/DmytroYolkin/Numbat/actions) |

<p align="center">
  <img src="reports/assets/44/reviewed-labels-spotcheck.jpg" width="49%" alt="YOLO-seg masks on our own floor frames">
  <img src="reports/assets/13/specimen_sheet.jpg" width="40%" alt="The object specimens and the sorting boxes">
</p>
<p align="center"><sub>Left: segmentation masks on our own floor frames (people blurred). Right: the specimens, with their train/val/test split, and the boxes.</sub></p>

> The complete VLA write-up (model choice, pruning, distillation, INT8 study and live trials) is in [`docs/FINAL_DELIVERABLES.md`](https://github.com/DmytroYolkin/Numbat/blob/smolvla-policy-server/docs/FINAL_DELIVERABLES.md) on the `smolvla-policy-server` branch. Trained models and datasets are attached to the [releases](https://github.com/DmytroYolkin/Numbat/releases).

## Hardware

| Part | Model |
|---|---|
| Mobile base | AgileX **LIMO Pro** (LiDAR, IMU, RGB-D camera) |
| Arm | Elephant Robotics **myCobot 280 M5**, 6-DoF with gripper |
| Compute | NVIDIA **Jetson Orin Nano 8 GB** (JetPack 5.1.2, L4T R35.4.1, TensorRT 8.5.2) |
| Wrist camera | USB camera on the gripper, 640 × 480 at 30 fps |
| Laptop | Whisper speech-to-text and the Mission Control website |
| Training | Google Colab A100 and a laptop RTX 4070 |
| Arena | Walled floor with four class boxes and AprilTag stations ([docs/arena.md](docs/arena.md)) |

## Getting started

<details open>
<summary><b>1 · Try Mission Control without a robot</b> (rehearsal mode)</summary>

```bash
git clone https://github.com/DmytroYolkin/Numbat.git && cd Numbat
PYTHONPATH="laptop:config" python -m numbat_laptop.demo --fake --no-whisper
# open http://127.0.0.1:8765 and type "collect all screwdrivers"
```

On Windows PowerShell: `$env:PYTHONPATH="laptop;config"; python -m numbat_laptop.demo --fake --no-whisper`.
With the real robot: `python -m numbat_laptop.demo --robot <robot-ip>`.

</details>

<details>
<summary><b>2 · ROS 2 development container</b> (same stack as the robot)</summary>

You need **git** and **Docker** (on Windows: Docker Desktop with WSL2). Details, RViz and Wi-Fi are in [docs/dev-setup.md](docs/dev-setup.md).

```bash
cp .env.example .env                       # set ROS_DOMAIN_ID before connecting to the robot
docker compose build dev                   # first time ≈ 5 min, 4 GB
docker compose run --rm dev colcon build
docker compose run --rm dev bash -c "colcon test && colcon test-result --verbose"
docker compose run --rm pytest             # Python packages
docker compose run --rm mock               # the whole stack on a mock robot
```

</details>

<details>
<summary><b>3 · VLA training environment</b></summary>

LeRobot and PyTorch have their own pinned environment, kept outside the ROS image:

```bash
uv sync --frozen --extra cpu --project vla/env/train     # --extra cu126 on a GPU machine
```

See [vla/env/README.md](vla/env/README.md).

</details>

## Repository layout

| Folder | Content |
|---|---|
| [`ros2_ws/src/`](ros2_ws/src/) | **ROS 2 Jazzy packages**: drivers, navigation, perception, VLA adapter, chunk guard, arm driver, coordinator, metrics, bringup |
| [`laptop/`](laptop/) | Mission Control website, Whisper speech-to-text, rule parser, dashboard |
| [`vla/`](vla/) | VLA environments, recording, training and optimization |
| [`perception/`](perception/) | YOLO-seg labelling, training, export and evaluation |
| [`tools/`](tools/) | Live navigation page, robot agent, fit tests, CI and report tooling |
| [`bench/`](bench/) | Benchmark harness: latency percentiles, energy, Wilson confidence intervals |
| [`config/`](config/) | Validated objects, boxes, arena, robot limits and model settings |
| [`docs/`](docs/) | Topics and QoS, budget, optimization protocol, runbooks |
| [`reports/`](reports/) | One report per issue, with every attempt and number |
| [`context/`](context/) | Specs, requirement IDs (NAV-xx, VLA-xx, …) and the decision log (DEC-xxx) |

Every folder except `ros2_ws/` has a `COLCON_IGNORE`, so the whole repository can be cloned into the robot's workspace and built with `colcon build --symlink-install`.

## Documentation and reports

- **Design:** [topics and QoS](docs/topics.md) · [memory and compute budget](docs/budget.md) · [coordinator](docs/coordinator.md) · [arena](docs/arena.md)
- **Edge optimization:** [optimization protocol](docs/optimization-protocol.md) · INT8 [#77](reports/77-build-int8-ptq-pipeline-mixed-precision.md) · pruning [#78](reports/78-build-sensitivity-scan-ffn-pruning-recovery.md) · distillation [#79](reports/79-build-distillation-full-pruned-no-kd-baseline.md) · knob sweep [#80](reports/80-sweep-vla-knobs-tokens-flow-steps-chunk-length-async.md)
- **Running the demo:** [demo runbook](docs/demo-runbook.md) · [demonstration protocol](docs/demonstration-protocol.md) · [lab runbook](docs/lab-runbook.md)
- **All reports:** [`reports/`](reports/). Each one states the goal, the result, every trial and the evidence.

## Team

| | Member | Focus |
|---|---|---|
| 🧭 | **Dmytro Yolkin** · [@DmytroYolkin](https://github.com/DmytroYolkin) | Project management, VLA training, optimization and Jetson deployment |
| 📦 | **Nazar Mikhin** · [@nazarmikh](https://github.com/nazarmikh) | Dataset collection, Mission Control and speech |
| 🗺️ | **Maksym Chekhun** · [@MaksymChekhun](https://github.com/MaksymChekhun) | Navigation, mapping and docking |

All three of us worked on the ROS 2 stack, the website, the architecture and, above all, the VLA. That came to about **120 hours each**.

## Acknowledgements

Built on [LeRobot](https://github.com/huggingface/lerobot) and SmolVLA, [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [Nav2](https://nav2.org/), [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox) and NVIDIA TensorRT, on hardware from AgileX Robotics and Elephant Robotics.

<div align="center"><sub>Made for the Edge AI & Robotics course at Howest, 2026.</sub></div>
