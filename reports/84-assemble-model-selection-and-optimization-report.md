# #84 Model selection and optimization report

**Status** · Interim for [issue #84](https://github.com/DmytroYolkin/Numbat/issues/84)

The [Numbat technical report](../docs/numbat-technical-report.md#4-vla-data-model-selection-and-edge-optimization) consolidates the model selection rationale, Jetson constraints, optimization results and graphs.

## Results and decisions

- **Offline validation.** Three-step SmolVLA had the lowest joint mean absolute error at 1.299° on the shared validation set. The test used 64 frames from 28 episodes. [Offline metrics](https://github.com/DmytroYolkin/Numbat/blob/9e084603336e2147685fece9a1376d5990b5f220/vla/train/metrics/20261216-v2-a100-suite-comparison.json)
- **Physical picks.** ACT v2 led the reported fixed-zone series at 33/40. The best SmolVLA variants reached 19/40. The report plots class counts and pooled Wilson intervals, and compares each pruned model with its corresponding baseline. [Physical evaluation](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md)
- **Jetson deployment.** Hybrid TensorRT passed the original numerical parity benchmark after full FP16 failed. During the later model evaluation, ACT v2 reportedly left 1.35 GB of free RAM with navigation and YOLO active. The technical report labels measured timing and estimated energy. [Original TensorRT experiment](157-vla-runtime-jetpack5.md) · [Later compute results](https://github.com/DmytroYolkin/Numbat/blob/b4e9964552cb0d0d585aec35683634527e53cfdc/docs/evaluation-and-optimization-report.md#4-on-device-compute-latency-memory-power--energy-efficiency-g-04-g-06-sys-01)

## Follow-up

Retain the per-attempt run sheet and raw telemetry for independent replication. Randomized physical pick trials, measured station docking, placement and the planned full-mission series remain open.
