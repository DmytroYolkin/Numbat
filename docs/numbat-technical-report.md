# Numbat technical report

**Voice-guided object search and sorting on the AgileX LIMO Cobot**

Howest Edge-AI & Robotics, Fall 2026

Project team: Dmytro, Nazar, and Maksym

Evidence through 17 December 2026

## 1. Executive summary and project scope

Numbat was built to take a spoken sorting command, find matching objects on an indoor floor, approach them, pick them up with a robot arm, and drop them into class-specific boxes. The system combines speech recognition on a laptop with ROS 2 navigation, vision, and edge inference on an AgileX LIMO Pro carrying a myCobot 280 M5. The team built a Mission Control interface to run the sequence, expose its state, and let an operator recover an interrupted step. [Project overview](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/README.md) [Mission Control report](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/229-mission-control-demo-site.md)

**Verified on the physical robot.** The team mapped the cardboard arena, ran supervised 50 cm and 80 cm waypoint checks, profiled the arm during motion, and ran SmolVLA inference on the onboard Jetson. In the 17 December fixed-zone evaluation, the ACT v2 baseline had the highest reported physical pick rate at **33/40 (82.5%)**, followed by pruned ACT at **26/40 (65.0%)** and the best SmolVLA variants at **19/40 (47.5%)** each. ACT reached **18/20** on glue sticks and **15/20** on screwdrivers. The integrated voice-to-sort sequence ran with the fake robot, and a completed physical voice-to-sort series, close box docking, and the Mission Control release maneuver remain unverified in the audited evidence. [Live navigation checks](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/live_nav/README.md) [17 December model evaluation](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md) [Whole-task trial plan](https://github.com/DmytroYolkin/Numbat/issues/75)

The original scope covered screwdrivers, erasers, glue sticks, and optional small blocks. The detector was evaluated on all four classes. The final manipulation workflow uses policy-driven picks for screwdriver and glue stick, with an explicit hand-pick step for the other classes. The original 4 × 4 m design became a nominal 3 × 3 m cardboard build. The December 16 session described a roughly 3.2 × 3.2 m physical setup. Each map and measurement below refers to its own session. [Arena decision](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/203-3x3-m-cardboard-arena-config-slam-launch-map-save-station-marking.md) [December 16 session](https://github.com/DmytroYolkin/Numbat/pull/228) [Demo class handling](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/demo/README.md)

## 2. Hardware and system architecture

| Component | Role |
|---|---|
| AgileX LIMO Pro, wheel odometry, IMU, YDLidar | Mobile platform, dead reckoning, and planar obstacle and wall measurements |
| Orbbec DaBai RGB-D camera and 50 mm AprilTags | Forward floor-object observations and geometry for boxes and home |
| myCobot 280 M5, gripper, ET-S231 wrist camera | Manipulation, close-range RGB observations, and joint and gripper feedback |
| Jetson Orin Nano 8 GB | ROS 2 Jazzy containers, navigation, YOLO and VLA inference, arm interfaces, and telemetry |
| Operator laptop and browser | Whisper transcription, rule-based command parsing, control, mission status, and recovery |

The robot runs ROS 2 Jazzy in containers. The Jetson host supplies JetPack 5.1.2 and TensorRT 8.5.2.2 for inference. The VLA policy server is a separate process, reached over local TCP by the ROS adapter. This keeps inference runtime dependencies outside the ROS process. In the demo path, laptop Mission Control calls robot-side HTTP services for navigation, VLA control, and release. In the general ROS stack, the laptop control page sends parsed task commands over rosbridge to the coordinator. [Robot environment audit](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/19-ec-06-run-check-on-robot-and-close-gaps.md) [VLA runtime](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/157-vla-runtime-jetpack5.md) [Demo services](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/demo/README.md)

```mermaid
flowchart TB
    M["Laptop: Whisper, parser and Mission Control"]
    N["Jetson navigation: mapping, localization and approach"]
    P["Jetson manipulation: ROS adapter and TensorRT policy"]
    G["Jetson agent: release and telemetry"]
    M --> N
    M --> P
    M --> G
    N <-->|"Wheel, IMU, LiDAR and RGB-D"| B["LIMO base"]
    P <-->|"Wrist image, joint feedback and targets"| A["Guarded myCobot arm"]
    G --> A
```

*Mission Control service flow. The robot-side processes also exchange state through ROS 2. See the interface contract for message and transform names.* [Demo service interfaces](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/demo/README.md)

**ROS interfaces and frames.** The modular bring-up includes drivers, localization, navigation, perception, manipulation, and control. In the live demo, the IMU and wheel relay supplies motion and sensor transforms to SLAM Toolbox or the frozen-map AMCL layer. The mobile TF chain links the map to odometry and the chassis, then to the LiDAR and base camera. The arm reads joint feedback and uses the wrist camera for close-range policy input. The ROS adapter ties each action chunk to its source image timestamp and goal. The arm driver checks those fields along with motion guards before execution. Images and scans use best-effort delivery, action chunks use reliable delivery, and task and interlock state use transient-local delivery so late subscribers receive current state. [Launch files](https://github.com/DmytroYolkin/Numbat/tree/befdf65e0dfefbfe7777a5aafc68d716cfac4296/ros2_ws/src/numbat_bringup/launch) [Topic and QoS contract](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/docs/topics.md) [ROS node and TF diagrams](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/docs/FINAL_DELIVERABLES.md#deliverable-4--ros-2-integration-code-launch-files-node-graph--tf-diagram-10)

![Wrist-camera calibration check image](https://raw.githubusercontent.com/DmytroYolkin/Numbat/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/assets/22/undistort-check.png)

*Figure 1. Physical wrist-camera undistortion check. The calibration file and test report accompany the image.* [Wrist camera calibration](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/22-ec-09-mount-and-calibrate-wrist-camera.md)

## 3. Implementation and design evolution

### Speech and operator control

The laptop transcribes speech with Whisper, then maps command text to known actions and object classes using the configured parser. A browser page exposes voice recording, manual controls, live status, and task reports. A heartbeat lets the coordinator pause after loss of contact. The team evaluated the control page with desktop and mobile browsers, including disconnect and reconnect behavior. On the recorded speech corpus, tuned `small.en` recognized 125 of 150 commands and triggered actions on 8 of 100 negatives. Tuned `medium.en` also recognized 125 commands, with 10 false actions and a 4.42 s p95 in the laptop clip group. Both missed the 143/150 command and 0/100 false-action requirements. The demonstration interface also accepts typed commands. [Command parser](https://github.com/DmytroYolkin/Numbat/pull/99) [Speech evaluation](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/53-benchmark-whisper-sizes-and-alternatives.md) [Heartbeat checks](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/126-control-heartbeat.md)

### Navigation and docking

The ROS stack includes Nav2 configuration, coverage and approach planners, target memory, and AprilTag station alignment. The later live dashboard uses SLAM Toolbox to build a map and AMCL to localize after locking it. Its Jetson launcher uses the dashboard's own A* path follower for clicked goals and docking approaches. The team corrected the LiDAR orientation, combined IMU yaw with wheel forward velocity, and blocked travel through unknown cells and around confirmed floor items. A stationary scan/depth wall fit after a fresh start with the −9.3° correction gave 2.13° from LiDAR and 2.47° from the camera. The map still showed heading distortion. The controller checks position and heading and can stop on map/odometry disagreement. Close box approach uses tag observations and odometry when a low tag leaves the camera view. [Nav2 configuration](https://github.com/DmytroYolkin/Numbat/pull/133) [Live navigation implementation and checks](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/live_nav/README.md)

![Occupancy grid of the cardboard arena saved on 11 December 2026](assets/numbat-technical-report/arena-2026-12-11.png)

*Figure 2. Saved physical arena map from the 11 December session at 2.5 cm per cell. The 16 December navigation results use a later scan.* [Source occupancy grid](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/ros2_ws/src/numbat_nav/maps/arena_2026-12-11.pgm) | [Map metadata](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/ros2_ws/src/numbat_nav/maps/arena_2026-12-11.yaml)

### Perception and floor dataset

The team captured and reviewed RGB-D floor scenes with layout, illumination, and specimen changes. Batch 1 supported a pilot model and an initial review of false positives. A later cleaning pass removed duplicate and background masks and recovered missed labels. The resulting 3,139 frames were split into 2,217 training, 482 validation, and 440 test frames. The provisional `yolo26n-seg-opt` achieved 0.8603 mask mAP@50 and 0.5152 mask mAP@50-95 on the held-out test split. Eraser and small-block results fell short of the target of 90% recall and 95% precision per class. The live path combines detections with registered depth and rejects implausible objects by floor height and size. Near the camera's blind zone it can estimate distance from the floor projection, which depends on a visible contact point and the camera calibration. [YOLO candidate report](https://github.com/DmytroYolkin/Numbat/blob/0e1b7377dab0e557ed507ccb90513a06fc0f1264/reports/45-train-candidates-on-own-data-and-select-model.md) [Live 3D filtering](https://github.com/DmytroYolkin/Numbat/pull/228)

![Held-out floor images with predicted YOLO segmentation masks over small objects](https://raw.githubusercontent.com/DmytroYolkin/Numbat/0e1b7377dab0e557ed507ccb90513a06fc0f1264/reports/assets/45/test_predictions_showcase.jpg)

*Figure 3. Held-out prediction examples from the provisional YOLO26n-seg model. These masks illustrate offline evaluation.* [Candidate report and visual evidence](https://github.com/DmytroYolkin/Numbat/blob/0e1b7377dab0e557ed507ccb90513a06fc0f1264/reports/45-train-candidates-on-own-data-and-select-model.md)

### Manipulation and mission orchestration

The manipulation stack combines calibrated forward kinematics, a scripted top-down grasp path, recorder tools and a learned policy. ROS guards check active goals, image age, joint and workspace limits, and the base-stopped interlock. Recording originally lost 10 Hz slots under callback and writing load. Moving recorder work into separate execution paths eliminated scheduler drops in the reported runs. The expert dry run exported 1 of 3 episodes because synchronization losses remained. Later live work addressed gripper stalls under object contact, excess chunks that reopened the gripper, and a carry-pose timing race. Those fixes improved execution and produced a usable investigation path for grasp failures. [Arm guards](https://github.com/DmytroYolkin/Numbat/pull/118) [Recorder trials](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/216-recorder-10-hz-slot-drops.md) [Live manipulation diagnosis](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/reports/65-vla-live-trials-and-dataset-redesign-proposal.md)

Mission Control sequences approach, pick, secure grip, box approach, release, and return home. Its secure-grip action closes the gripper and moves to carry pose. Confirming that the object stayed in the gripper requires an operator observation. When interrupted or when a step fails, the mission switches to manual at the affected step. The operator can execute, mark done, skip, or resume automatic operation. [Mission Control behavior](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/demo/README.md)

## 4. VLA data, model selection, and edge optimization

The initial model study used the language-conditioned, approximately 450M-parameter SmolVLA as the primary VLA and the approximately 52M-parameter ACT as the lightweight comparison. Later physical results favored ACT as the pick policy for the two supported demo classes. In the draft resource budget the OS, ROS 2, navigation, buffers, and concurrent detection reduce the memory available to manipulation. The planning target retains at least 1 GB of free RAM. X-VLA exceeded that headroom in the modeled deployment budget, while larger candidates had prohibitively heavy weights for this setup. ACT uses a class-conditioned input and offers much shorter offline inference, with higher held-out joint error than the full v2 SmolVLA. [Memory and runtime budget](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/docs/budget.md) [Model-selection analysis](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/docs/FINAL_DELIVERABLES.md)

Wide sweeps mixed incompatible motion directions from similar starting poses. The replacement dataset placed targets in front of the bumper where they would be visible from carry pose. Wrist-only inputs also reduced model cost. The processed v2 set contains 96 small-screwdriver and 86 small-glue-stick episodes, with 154 training and 28 validation episodes. The audit corrected 69 mislabeled glue-stick episodes and one screwdriver specimen label. It preserved observed gripper feedback while replacing stalled-close action targets below 0.60 with 0.05. Full action-expert and state-projection fine-tuning replaced the earlier LoRA-only recipe. The v2 comparison measures the combined effect of changes in data and training. [Dataset manifest](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/vla/train/metrics/v2-clean-182-manifest.json) [Training and design decisions](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/docs/FINAL_DELIVERABLES.md)

![Wrist-camera frame showing a screwdriver during a live manipulation trial](https://raw.githubusercontent.com/DmytroYolkin/Numbat/9e084603336e2147685fece9a1376d5990b5f220/reports/assets/65/live_wrist.jpg)

*Figure 4. Physical wrist-camera input during a live trial. The trial log records whether the gripper successfully lifted and held an object.* [Live images and outcomes](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/reports/65-vla-live-trials-and-dataset-redesign-proposal.md)

### TensorRT deployment

The ONNX export uses static vision-encoder, VLM-prefix, and denoising graphs. On the Jetson, full FP16 was fast but produced a maximum action discrepancy of 0.7409 against the CPU reference and failed parity. Hybrid FP32 vision/prefix and FP16 denoising reduced that discrepancy to 0.00608. In the original 100-run synthetic-input experiment at 15 W, hybrid median latency was 647.59 ms. A later standalone comparison reported 541.6 ms and 439.9 ms p50 for the two-camera checkpoint at ten and five denoising steps. The wrist-only 5k checkpoint measured 403.7 ms and 306.5 ms respectively, with different models as well as different camera inputs. Those are inference measurements. Mission timings also include camera delivery, arm execution, base motion, and coordination. [100-run validation](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/157-vla-runtime-jetpack5.md) [Later checkpoint benchmarks](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/reports/65-vla-live-trials-and-dataset-redesign-proposal.md)

### v2 accuracy and optimization trade-offs

| Variant | Joint MAE | Close accuracy | What the comparison measures |
|---|---:|---:|---|
| v1b SmolVLA, 10 steps | 2.426° | 4.2% | Reference evaluated on the shared v2 held-out set |
| v2 SmolVLA, 10 steps | 1.552° | 100.0% | Full action-expert baseline |
| v2 SmolVLA, 3 steps | 1.299° | 100.0% | Same baseline with fewer denoising steps |
| v2 SmolVLA, INT8 PTQ, 10 steps | 1.570° | 100.0% | Mixed-precision quantization reduced reported model storage from 1,197.7 to 649.4 MB |
| v2 SmolVLA, 20% FFN pruning without distillation, 10 steps | 12.861° | 0.0% | Control for the more aggressive pruning setting |
| v2 SmolVLA, 20% FFN pruning with distillation, 5 steps | 5.142° | 87.5% | Recovery from teacher and flow-step distillation |
| v2 ACT, one pass | 2.064° | 100.0% | Comparison baseline measured at 19.6 ms p50 on the laptop RTX 4070 |

These are offline action metrics from 64 stratified frames sampled from 28 held-out episodes. Gripper close accuracy measures agreement with the recorded action targets. Physical grasp success is measured in live trials. The initial draft recorded v2 ONNX parity and projected Jetson latency. The later evaluation added fixed-zone physical picks and on-device timings for selected variants. Storage is the reported model artifact size, a different quantity from deployed process RAM. [Comparison table and protocol](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/docs/FINAL_DELIVERABLES.md) [Raw v2 metrics](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/vla/train/metrics/20261216-v2-a100-suite-comparison.json)

![Validation loss curves comparing the 20-percent-pruned SmolVLA with and without knowledge distillation](https://raw.githubusercontent.com/DmytroYolkin/Numbat/9e084603336e2147685fece9a1376d5990b5f220/reports/assets/v2/smolvla_v2_kd_vs_nokd.png)

*Figure 5. Offline comparison of knowledge distillation with a no-distillation pruning control.* [v2 comparison and diagnostic plots](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/vla/train/metrics/20261216-v2-a100-suite-comparison.md)

### Physical model comparison, 17 December

The team evaluated two ACT and five SmolVLA configurations on the physical LIMO, with **20 glue-stick and 20 screwdriver attempts per configuration**. Objects were placed individually in a controlled front pick zone against a clean background. The seven named rows account for 280 attempts. The source also reports 40 physical transfer attempts with simulation-trained policies and 38 purely simulated closed-loop runs. The graph uses the seven named configurations from the aggregate result table. [Physical evaluation and protocol](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#21-live-pick-success-rates-across-all-tested-variants) [Trial totals](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/project-report.md#4-physical-robot-pick-evaluation--efficiency-benchmarks-2026-12-17)

![Two-panel chart showing per-class physical pick results and pooled success rates with 95% Wilson intervals for seven ACT and SmolVLA configurations](assets/numbat-technical-report/physical-pick-model-comparison.png)

*Figure 6. Reported physical pick results in a fixed front zone. Per-class rates use 20 attempts per object. Pooled rates use 40 attempts per model, with Wilson intervals recomputed from the class counts.* [Source results](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#21-live-pick-success-rates-across-all-tested-variants)

ACT v2 had the highest observed pooled success, **82.5% (33/40, 95% Wilson interval 68.1% to 91.3%)**. Its pooled estimate exceeded 80%, while the screwdriver result was 75%. The pruned ACT variant lost **17.5 percentage points** against its own baseline. SmolVLA at five and seven steps tied at **47.5%**, though the class counts differed. At matched step counts, the pruned and distilled SmolVLA lost **40.0 points at five steps** and **35.0 points at three steps** against the corresponding unpruned model. The observed gaps exceed the project's five-point optimization allowance. [Physical evaluation](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#21-live-pick-success-rates-across-all-tested-variants) [Acceptance criteria](https://github.com/DmytroYolkin/Numbat/issues/65)

![Scatterplot showing offline joint mean absolute error against physical pick rate for six models with both measurements](assets/numbat-technical-report/offline-error-vs-physical-picks.png)

*Figure 7. Offline joint mean absolute error versus physical pick success. The six labeled models share an offline evaluation on 64 frames from 28 episodes and have reported 40-attempt physical results. The seven-step model has no matching offline row in this comparison.* [Matched metrics](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#3-offline-validation-accuracy-vs-real-world-reality-gap)

Three-step SmolVLA had the lowest offline joint error, **1.299°**, and picked successfully in **15/40** attempts. ACT had higher joint error, **2.064°**, and more successful physical picks, **33/40**. Both had 100% offline gripper-close accuracy. This metric scores agreement with recorded actions. A physical grasp also depends on alignment, contact, and holding the object through the lift. The evaluation cites ACT's faster updates and trained wrist-camera encoder as possible contributors. The trial series did not vary those factors independently. [Offline and physical comparison](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#3-offline-validation-accuracy-vs-real-world-reality-gap)

### Jetson performance during model evaluation

The Jetson Orin Nano ran in 15 W mode. The evaluation identifies the ACT baseline and three-step SmolVLA latency figures and free-RAM readings as measured on-device. Its five-step SmolVLA figure is TensorRT timing. The latency boundaries and concurrent workloads differ across models. The table keeps those conditions with the values. [On-device compute table and measurement notes](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#4-on-device-compute-latency-memory-power--energy-efficiency-g-04-g-06-sys-01)

| Variant | Jetson latency reported | Reported free RAM | Energy per attempt / successful pick (estimated) |
|---|---|---|---|
| ACT v2 baseline | 61 / 78 / 83 ms p50 / p95 / p99, end-to-end policy call | 1.35 GB with navigation and YOLO | 441 / 535 J |
| ACT v2 pruned | 58 ms p50, reported aggregate | 1.22 GB with navigation and YOLO | 428 / 659 J |
| SmolVLA v2, 5 steps | 306 ms p50, TensorRT | 0.50 GB reported in the concurrent-workload comparison. Navigation was paused for policy use. | 585 / 1,232 J |
| SmolVLA v2, 3 steps | 324 / 395 / 413 ms p50 / p95 / p99, measured live call | 0.48 GB reported in the concurrent-workload comparison. Navigation was paused for policy use. | 538 / 1,433 J |

Estimated energy per attempt uses average power × average trial duration. Dividing by the observed pick rate accounts for unsuccessful attempts. For ACT v2 that is **10.5 W × 42 s = 441 J** per attempt and **441 J ÷ (33/40) ≈ 535 J** per successful pick. The report lists some latency tail values and power as estimates. The linked PR provides aggregate tables, with per-attempt run sheets and raw telemetry still needed to independently validate the test conditions and timing distributions. [Compute and energy notes](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#4-on-device-compute-latency-memory-power--energy-efficiency-g-04-g-06-sys-01)

### Simulation-trained policy transfer

The LoRA model trained on 1,000 simulated episodes achieved **0/38** successful closed-loop simulated picks. The evaluation reports **32/38 collisions**, often near the bumper, and a **0.3 mm median maximum lift**. It separately reports **0/40** for physical transfer attempts. These results cover grasp execution by the simulation-trained policy. The navigation simulator results below cover a different subsystem. [Closed-loop simulation](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#22-detailed-simulation-closed-loop-benchmark-smolvla-lora-r16-1000-sim-episodes) [Physical transfer summary](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/project-report.md#4-physical-robot-pick-evaluation--efficiency-benchmarks-2026-12-17)

## 5. Verification and results

| Evidence class | Test and result | Source |
|---|---|---|
| **Physical robot** | YDLidar published 31 scans in 5 s, or 6.19 Hz. The device had to be mapped into the driver container. | [EC-06](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/19-ec-06-run-check-on-robot-and-close-gaps.md) |
| **Physical robot** | Wrist calibration used 34 checkerboard frames and achieved 0.2377 px RMS reprojection error. Concurrent capture measured 29.80 fps for the wrist and 14.84 Hz for base color and depth. | [EC-09](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/22-ec-09-mount-and-calibrate-wrist-camera.md) |
| **Physical robot** | Arm feedback sustained 20.00 Hz over 1,200 active-motion samples. For five motions with three replays each, three motions stayed within ±0.5 mm and two had endpoint repeatability radii of 0.82 mm and 1.49 mm. | [EC-04](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/20-ec-04-measure-joint-state-rate-and-record-replay.md) |
| **Physical robot** | Calibrated arena scan locked with 9.83 m² of connected observed floor, 850 occupied cells and 24/24 populated wall sectors. Heading in the map still shifted by −10.6°. | [Live mapping record](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/live_nav/README.md#calibrated-scan-and-supervised-80-cm-waypoint) |
| **Physical robot** | On the supervised 50 cm repeat, wheel/IMU estimated 50.6 cm and LiDAR registration 51.1 cm. For the later 80 cm waypoint, they estimated 80.9 and 81.3 cm while the map reported 87.3 cm. An external monitor cancelled the final turn in the latter run, and the final mapped heading was 9.4° short. These are sensor estimates without an external distance reference. | [Physical waypoint checks](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/live_nav/README.md#supervised-50-cm-repeat) |
| **Physical robot** | The 15 December four-class model gave 0/4 picks. The 16 December follow-up reports one carry-and-hold pick and intermittent grasp failures. There is no denominator for a follow-up success rate. | [VLA live trial record](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/reports/65-vla-live-trials-and-dataset-redesign-proposal.md) |
| **Physical robot, fixed-zone picks** | The 17 December evaluation reports 33/40 for ACT baseline, 26/40 for pruned ACT, and 19/40 each for five- and seven-step SmolVLA. These trials measured picking only. | [Model evaluation](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md) |
| **Physical Jetson, synthetic input** | Hybrid TensorRT yielded 647.59/652.65/653.70 ms p50/p95/p99 over 100 warmed-up forward passes. | [Raw benchmark JSON](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/assets/157/trt-smolvla-hybrid-100.json) |
| **Simulation** | The nine-test collision-checked navigation suite reported 9/9 passes and zero simulated wall or item hits. A later simulation reported bumper gaps of 8.7, 8.8 and 9.0 cm for boxes 1, 2 and 4. | [Stress suite](https://github.com/DmytroYolkin/Numbat/pull/227), [Latest nav checks](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/live_nav/README.md#calibrated-scan-and-supervised-80-cm-waypoint) |
| **Fake robot** | Mission Control reported 17 passing tests, including a full automatic three-object run in the fake backend and recovery from interruption. Physical release and whole-task repeatability remain open. | [Mission Control verification](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/229-mission-control-demo-site.md) |
| **GitHub Actions** | The final audited main revision passed the Python, benchmark, and VLA smoke jobs. The ROS job reported 409 tests, three failures, and one skipped. Failures covered the mock metrics stream, arm goal-change interlock, and full-stack bring-up. | [Workflow files](https://github.com/DmytroYolkin/Numbat/tree/befdf65e0dfefbfe7777a5aafc68d716cfac4296/.github/workflows), [ROS job log](https://github.com/DmytroYolkin/Numbat/actions/runs/50039096647) |

### Status against selected requirements

The project requirement register defines the thresholds below. The status reflects the available evidence at the pinned revisions. [Requirement register](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/context/01-numbat-context.md#13-requirement-register-ids-derived-for-tracking)

| Requirement | Acceptance target | Status |
|---|---|---|
| SYS-01, concurrent edge workload | 20 Hz control-loop deadline and ≥ 1 GB free system RAM with all components active | **Memory target reported in the ACT pick configuration.** ACT baseline left 1.35 GB free with navigation and YOLO. The sustained control deadline across the complete mission remains open. |
| NAV-12, station alignment | ≤ 2 cm and 3° error, 30 measured dockings per station | **Open on hardware.** Simulated bumper gaps are measured against the configured target gap. |
| PER-01, object perception | ≥ 90% recall and ≥ 95% precision per class | **Below target** in the candidate evaluation for eraser and small block. |
| SPE-01, command recognition | ≥ 143/150 correct commands and 0/100 false actions | **Below target.** Tuned small.en scored 125/150 and 8/100 respectively. |
| VLA-01, pick | ≥ 80% qualifying success, with a pick held for 3 s after lifting at least 5 cm | **Pooled point estimate above target in the reported fixed-zone ACT test.** 33/40 overall, with 18/20 glue sticks and 15/20 screwdrivers. The interval spans 80%. |
| VLA-02, place | ≥ 16/20 placements into the correct box from a valid carrying state | **Open on hardware.** Placement was exercised on the fake backend. |
| VLA-03, optimization | ≤ 5 percentage points lost after optimization | **Below target** for the measured 20% pruning variants compared with their corresponding baselines. |
| TSK-01, fully sorted mission | ≥ 7/10 physical runs fully sorted with the robot back at home | **Open on hardware.** The full sequence and recovery were exercised with the fake backend. |

## 6. Demo and technical handover

For simulation and software checks, start with the ROS 2 Jazzy Docker setup and the documented mock launch. The live-navigation simulation and the fake Mission Control backend test different paths. The ROS simulation exercises mapping and motion logic using synthetic sensor observations. The fake backend exercises mission sequencing and operator recovery. [Development setup](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/docs/dev-setup.md) [Live-nav test commands](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/live_nav/README.md#verification) [Fake demo command](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/demo/README.md)

For a supervised robot session, follow the lab and demo runbooks. Start the driver and camera stack, check the Jetson inference services and ROS communication, and lock the arena map while checking the live LiDAR overlay. Mission Control runs on the laptop and connects to the navigation page (8888), VLA dashboard (8892), and release/telemetry agent (8893). Confirm object identity and box spacing before manipulation. Check the release motion with an empty gripper before an integrated run, as recorded in the handover issue. [Lab runbook](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/docs/lab-runbook.md) [Demo runbook](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/docs/demo-runbook.md) [Mission Control setup](https://github.com/DmytroYolkin/Numbat/pull/230)

The dashboard exposes CPU, GPU and memory use, temperature, action chunk timing, image age, and operator-marked trial outcomes. Log the selected checkpoint, commanded object and actual outcome for each run. Keep manually completed steps visible in the outcome record. The original control-page heartbeat and the later Mission Control manual-recovery controls belong to distinct integration paths. The topic contract and the service documentation identify which controls each path uses. [VLA dashboard telemetry](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/docs/FINAL_DELIVERABLES.md#deliverable-5--live-computing--task-performance-dashboard-5) [Mission Control behavior](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/demo/README.md)

## 7. Limitations and engineering lessons

The next physical validation steps are a measured docking series, release checks, pick trials with randomized positions and clutter, and the planned ten whole missions. The audited evidence also lacks the final demo video. In those trials, log the parsed command and the outcome of each mission phase. This makes it possible to distinguish a misunderstood command from a failed approach, pick, or release. [Docking issue](https://github.com/DmytroYolkin/Numbat/issues/37) [Live A/B issue](https://github.com/DmytroYolkin/Numbat/issues/83) [Full mission evaluation](https://github.com/DmytroYolkin/Numbat/issues/75)

Three changes explain much of the progress. First, sensor overlays and independent motion estimates revealed map distortion that a successful lock status alone hid. Second, inspecting demonstrations exposed label and gripper-target errors that were hidden in the aggregate action loss. Third, numerical parity checks prevented the faster full-FP16 engine from becoming the deployed baseline. [Mapping and odometry checks](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/tools/live_nav/README.md) [Dataset correction](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/docs/FINAL_DELIVERABLES.md) [Precision comparison](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/157-vla-runtime-jetpack5.md)

## Appendix A. Milestone and source index

| Milestone | Evidence |
|---|---|
| ROS and benchmark foundations | [Container and CI](https://github.com/DmytroYolkin/Numbat/pull/91), [Interfaces](https://github.com/DmytroYolkin/Numbat/pull/92), [Benchmark harness](https://github.com/DmytroYolkin/Numbat/pull/90) |
| Development on mocks and physical measurements | [Mock coordinator](https://github.com/DmytroYolkin/Numbat/pull/116), [Hardware audit](https://github.com/DmytroYolkin/Numbat/pull/154), [Arm replay](https://github.com/DmytroYolkin/Numbat/pull/155) |
| Perception and data collection | [Floor frame capture](https://github.com/DmytroYolkin/Numbat/pull/198), [Batch 1 labels](https://github.com/DmytroYolkin/Numbat/pull/202), [Released YOLO model](https://github.com/DmytroYolkin/Numbat/releases/tag/yolo26n-seg-v1) |
| Edge deployment and live navigation | [TensorRT validation](https://github.com/DmytroYolkin/Numbat/pull/195), [Live sensor fixes](https://github.com/DmytroYolkin/Numbat/pull/228), [Merged navigation update](https://github.com/DmytroYolkin/Numbat/pull/231) |
| 17 December fixed-zone pick evaluation | [Model results PR](https://github.com/DmytroYolkin/Numbat/pull/232), [Pinned result tables](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md) |
| Demo integration | [Mission Control](https://github.com/DmytroYolkin/Numbat/pull/230), [Front-placed SmolVLA release](https://github.com/DmytroYolkin/Numbat/releases/tag/vla-pick-front-wrist-20k-20261215) |

The versioned audit baseline is GitHub `main` at `befdf65`. The pushed experiment revisions are `9e08460` for the initial VLA deliverables and `0e1b737` for the YOLO candidate study. The 17 December pick outcomes and related compute results come from PR #232 at `b4e9964`. [Pinned evaluation](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md) The Jetson benchmark JSON, public release bundles, and committed plots support reproducibility. Some robot-side raw trial logs and candidate training outputs are referenced by the issue reports as session-local artifacts. [Main revision](https://github.com/DmytroYolkin/Numbat/commit/befdf65e0dfefbfe7777a5aafc68d716cfac4296) [VLA revision](https://github.com/DmytroYolkin/Numbat/commit/9e084603336e2147685fece9a1376d5990b5f220) [YOLO revision](https://github.com/DmytroYolkin/Numbat/commit/0e1b7377dab0e557ed507ccb90513a06fc0f1264)

## Appendix B. Benchmark conditions and artifacts

| SmolVLA runtime on Jetson | Timed runs | p50 / p95 / p99 latency | Maximum action difference | Disposition |
|---|---:|---|---:|---|
| CPU FP32 | 3 | 14,480 ms (p50 only) | Reference | Baseline |
| TensorRT all-FP16 | 100 | 432.51 / 440.97 / 441.66 ms | 0.74090 | Rejected after parity failure |
| TensorRT all-FP32 | 100 | 706.37 / 709.41 / 710.35 ms | 0.00112 | Valid parity |
| TensorRT hybrid | 100 | 647.59 / 652.65 / 653.70 ms | 0.00608 | Fastest tested configuration with acceptable parity |

The TensorRT measurements used ten warm-up passes and 100 timed synthetic inputs on the stationary Jetson in its 15 W mode. The hybrid run reached 3,626.71 MiB process RSS and 5,630 MB of total system RAM in the sampled telemetry. Process RSS and system RAM describe different scopes. [Benchmark report](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/157-vla-runtime-jetpack5.md) [Raw JSON and power logs](https://github.com/DmytroYolkin/Numbat/tree/befdf65e0dfefbfe7777a5aafc68d716cfac4296/reports/assets/157)

For a repeatable physical evaluation, the course requirement calls for at least 16 successes in 20 pick trials per class and the same threshold for placement. The whole-task test is planned as ten runs. Record the initial object position, model and engine, map revision, final dock gap, whether grip was sustained through transport, the box reached, and any manual intervention. Version the data and label which runs use an external distance reference. [Pick and place criteria](https://github.com/DmytroYolkin/Numbat/blob/befdf65e0dfefbfe7777a5aafc68d716cfac4296/context/01-numbat-context.md#manipulation-vla) [Whole-task acceptance plan](https://github.com/DmytroYolkin/Numbat/issues/75)
