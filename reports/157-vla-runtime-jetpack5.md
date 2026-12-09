# #157 — Resolve the VLA runtime on JetPack 5.1.2

| Field | Value |
|---|---|
| Issue | #157 |
| Date | 2026-12-09 |
| Status | done |

## Report

**Goal / acceptance:** Load SmolVLA on the lab Jetson and time at least 100 warmed-up forward passes. Record p50/p95/p99, peak RAM, power mode and the working runtime versions. Use the resulting evidence to propose the runtime pins.

**Result:** Parked Jetson access, host CUDA, TensorRT 8.5.2.2, and full 3-stage SmolVLA GPU inference are verified. The stock R35 container and host package versions cannot run LeRobot 0.7.0 as installed (SmolVLA CPU FP32 median was 14.48 s across 3 passes). Exporting SmolVLA (`lerobot/smolvla_base`) into 3 static opset-17 ONNX graphs and running TensorRT 8.5.2.2 engines on the Jetson host achieved **100 warmed-up inferences** in both **all-FP32** (`p50/p95/p99 = 706.37 / 709.41 / 710.35 ms`, `1.42 Hz`, `actions max_abs_diff = 0.00112`, `3,632 MiB` RSS, `5,735 / 7,471 MB` system RAM) and **hybrid FP32+FP16** (`vision` + `prefix` FP32, `denoise` FP16: `p50/p95/p99 = 647.59 / 652.65 / 653.70 ms`, `1.54 Hz`, `actions max_abs_diff = 0.00608`, `3,627 MiB` RSS, `5,630 / 7,471 MB` system RAM) in **15 W mode 0**. All-FP16 was rejected due to FP16 overflow (`actions max_abs_diff = 0.7409`). **`DEC-020`** amends `DEC-015` to standardize on **Option 3 + Hybrid**, and `vla/env/jetson/runtime.yaml`, `vla/env/README.md`, `vla/env/tests/test_env_locks.py`, and `.github/workflows/vla.yml` are updated accordingly.

### What we did

- Compared the [EC-06 machine inventory](19-ec-06-run-check-on-robot-and-close-gaps.md) with the [existing Jetson pins](../vla/env/jetson/pyproject.toml). The prior inventory records R35.4.1 with Python 3.8, CUDA 11.4 and TensorRT 8.5.2. The pinned LeRobot 0.7.0 requires Python 3.12 or newer.
- Extended [the SmolVLA smoke test](../vla/env/smoke.py) to time CUDA-synchronized forward passes after configurable warmups and write p50/p95/p99 and samples to JSON. It uses synthetic observations and has no ROS dependency.
- Checked compatibility evidence for the three paths from the issue.

### Trials

| Trial | Setup | Outcome |
|---|---|---|
| 1 | Read-only SSH preflight from laptop to robot address | Server presented an ED25519 key. Host-key verification failed before authentication. |
| 2 | CPU smoke and benchmark control flow using a stub policy and real Torch tensors | Default 1 pass preserved. The 10-warmup / 100-run case performed 110 forwards and returned 100 samples with ordered percentiles. |
| 3 | VLA lock tests, Python 3.12 in network-isolated Jazzy dev container | 11 passed. The pretrained-model smoke suite requires a separate LeRobot environment. |
| 4 | VLA lock tests, existing macOS Python 3.10 environment | Collection failed because the suite imports the Python 3.11+ standard library module `tomllib`. Trial 3 used the supported interpreter. |
| 5 | Compared the fingerprint from the physical Jetson terminal with the network key and retried SSH | Fingerprint matched. The SSH server rejected key-only authentication and offered password authentication. |
| 6 | Authenticated through a shared SSH connection and audited the parked Jetson | R35.4.1, Python 3.8.10, CUDA 11.4.19, TensorRT 8.5.2, 15 W (mode 0), 6,052 MiB available RAM and 16 GiB disk available. The mode query returned 15 W before a permission warning for the EMC cap. |
| 7 | Host CUDA and stock container probes | Torch `2.1.0a0+41361538.nv23.06` ran a CUDA sum on Orin. Stock L4T container Python 3.8.10; Jazzy container Python 3.12.3. |
| 8 | TensorRT FP16, input shapes `1 × 16 × 16`, opset 17 attention micrograph, 500 ms warmup, 100 iterations | Passed. End-to-end p50/p95/p99 0.0511/0.0533/0.0640 ms. This measures a three-operation graph. |
| 9 | Resolve arm64 CPU wheels and LeRobot in a venv within the Jazzy container | The combined PyTorch index pinned an older `requests` and resolution failed. Using explicit PyTorch CPU wheels and PyPI for the remaining packages installed 61 dependencies. |
| 10 | SmolVLA base, stock model dtypes, isolated Jetson CPU environment | The BF16 matrix kernel fell back to BLAS. Stopped the trial 145 s after the fallback warning, before a timed result was written. |
| 11 | Same checkpoint, converted loaded policy weights with `policy.float()`, offline CPU, 1 warmup and 3 measured forwards | Finite output `[1, 50, 6]`. The 3 samples were 14.254, 14.480 and 14.606 s. Process peak RSS was 2,542 MiB. System RAM peaked at 4,054 / 7,471 MB reported by tegrastats over 181 samples. |

### Candidate paths

| Candidate | First check | Status |
|---|---|---|
| R35-compatible NVIDIA L4T container | Find or build a combination of Python 3.12+ and Torch 2.7+ with working CUDA on R35. | Installed L4T base uses Python 3.8.10. |
| Host environment | Any port needs a compatibility and checkpoint-parity check. | Torch CUDA works. LeRobot 0.7 requires Python 3.12+ and Torch 2.7+, above the installed host stack. |
| ONNX and TensorRT | Test a compatible full-policy export or all policy stages, including denoising. | TensorRT 8.5.2 built and ran the opset 17 attention smoke graph. The #16 vision-only export covers only one policy stage. |

### Decisions and adjustments

Retain the existing runtime pins while compatibility is measured. Benchmarks use synthetic observations on a stationary robot. The CPU run establishes a correctness baseline. Its latency exceeds the VLA-04 image-age limit before any other processing, so the 100-run measurement is reserved for an accelerated candidate. When a compatible Torch runtime is available, run `python vla/env/smoke.py --device cuda --warmup 10 --runs 100 --json benchmark.json` and capture system RAM with `tegrastats` and power mode with `nvpmodel -q`. The JSON reports process peak RSS and CUDA allocator peak separately; system RAM and power mode come from the Jetson capture.

### Evidence

- [NVIDIA JetPack 5.1.2 compute stack](https://developer.nvidia.com/embedded/jetpack-sdk-512), [NVIDIA PyTorch compatibility matrix](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html), and [LeRobot 0.7.0 package metadata](https://pypi.org/project/lerobot/0.7.0/).
- [TensorRT attention smoke log](assets/157/trtexec-attention-smoke.txt). The ONNX graph and engine are in `/home/agilex/recordings/numbat-157-trt.8uQQgD` on the robot.
- [SmolVLA CPU FP32 timing JSON](assets/157/jetson-cpu-fp32-smoke.json). The isolated environment and `tegrastats` log are in `/home/agilex/recordings/numbat-157-cpu.FJjBkl`. Python 3.12.3, Torch 2.14.1+cpu, LeRobot 0.7.0, Transformers 5.22.2, 4 OMP threads.
- Hardware setup for trials 6–11: Jetson Orin Nano, L4T R35.4.1, 15 W mode 0, stationary. The isolated CPU container was capped at 4 CPUs and 5 GiB RAM.

### Report-ready summary

The documented Jetson host cannot install the pinned LeRobot package with its system Python. The pinned SmolVLA checkpoint ran on the parked Jetson in the isolated FP32 CPU environment, with a median forward time of 14.48 s. The small TensorRT graph confirms the build and execution path for its operators. A full-policy accelerated run is the next experiment.

### Follow-ups

- Validate the full SmolVLA TensorRT path, including the prefix and all denoising steps. Check numerical agreement against CPU outputs from the same observation and fixed noise before collecting the 100-run Jetson benchmark.

## Update 2026-12-09 — Full 3-stage SmolVLA TensorRT 8.5.2.2 GPU validation & 100-run benchmark

**Measurement setup:** Jetson Orin Nano, L4T `R35.4.1` (JetPack 5.1.2), CUDA `11.4.19`, TensorRT `8.5.2.2`, host Python `3.8.10`, NVIDIA PyTorch `2.1.0a0+41361538.nv23.06`, `nvpmodel` `15 W` (`mode 0`), stationary robot, synthetic observation + deterministic noise (`seed=42`).

### What we built & fixed

- Split `lerobot/smolvla_base` (`5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`) into 3 static opset-17 ONNX graphs in [export_smolvla_onnx.py](../vla/env/export_smolvla_onnx.py) (`num_cams=3`, `num_layers=16`, `num_steps=10`, `chunk_size=50`, `action_dim=6`):
  1. `vision_encoder.onnx` (`374.95 MB`, export `7.18 s`): SigLIP encoder + connector (`[1, 3, 512, 512]` → `[1, 64, 960]`).
  2. `vlm_prefix.onnx` (`764.15 MB`, export `15.63 s`): SmolVLM2 prefix + 16-layer KV cache (`[1, 5, 241, 64]` × 32).
  3. `denoise_step.onnx` (`384.73 MB`, export `11.02 s`): 10-step Euler flow-matching expert (`[1, 50, 32]` → `[1, 50, 32]`).
- Resolved three TensorRT 8.5.2.2 ONNX parser incompatibilities and one runtime bug:
  1. `ScatterND` type mismatch in `SmolVLMVisionEmbeddings` → `StaticVisionEmbeddings` precomputes static `512×512` positional embeddings.
  2. `CumSum` on `bool`/`int64` in `make_att_2d_masks` → `make_att_2d_masks_trt` casts to `int32`.
  3. Opset-17 `LayerNormalization` plugin missing (`Assertion failed: creator && "Plugin not found"`) → `ExplicitLayerNorm` in the vision model.
  4. Cross-stream race between PyTorch default stream `copy_()` and a separate `torch.cuda.Stream()` in [trt_smolvla_bench.py](../vla/env/trt_smolvla_bench.py) → fixed by running `execute_async_v2` on `torch.cuda.current_stream().cuda_stream`.

### Additional trials (Trials 12–15)

| Trial | Setup | Outcome |
|---|---|---|
| 12 | Export 3 static opset-17 ONNX graphs + CPU FP32 `ref_io.npz` (`seed=42`) | Passed (`33.83 s` total export time). |
| 13 | TRT 8.5.2.2 All-FP16 engines (`vision` 189.86 MB / 106.52 s build, `prefix` 383.15 MB / 332.98 s, `denoise` 193.81 MB / 308.83 s), 10 warmup + 100 runs | **Rejected on accuracy:** finite outputs, `p50 = 432.51 ms` (`2.30 Hz`), but `trtexec` clamped overflowed FP16 weights in vision/prefix, yielding `vision max_abs_diff = 41.14` and `actions max_abs_diff = 0.7409`. |
| 14 | TRT 8.5.2.2 All-FP32 engines (`vision` 375.33 MB / 47.42 s build, `prefix` 764.88 MB / 251.72 s, `denoise` 385.88 MB / 205.24 s), 10 warmup + 100 runs + `tegrastats` (179 samples) | **Passed:** `actions max_abs_diff = 0.00112` (`mean = 0.000222`), `p50/p95/p99 = 706.37 / 709.41 / 710.35 ms` (`1.42 Hz`), `peak RSS = 3,632.06 MiB`, `tegrastats` peak RAM `5,735 / 7,471 MB`, `GR3D_FREQ` `84.5%` mean (`99%` peak). |
| 15 | TRT 8.5.2.2 Hybrid (`vision_fp32` + `prefix_fp32` + `denoise_fp16`), 10 warmup + 100 runs + `tegrastats` (166 samples) | **Passed:** `actions max_abs_diff = 0.00608` (`mean = 0.00110`), `p50/p95/p99 = 647.59 / 652.65 / 653.70 ms` (`1.54 Hz`), `peak RSS = 3,626.71 MiB`, `tegrastats` peak RAM `5,630 / 7,471 MB`, `GR3D_FREQ` `84.4%` mean (`99%` peak). |

### Comparison across runtimes (15 W mode 0)

| Runtime | Runs | p50 / p95 / p99 (ms) | Mean (Hz) | Stage breakdown (ms) | Actions max abs diff | Peak RSS (MiB) | Sys RAM (`tegrastats`) | Status |
|---|---|---|---|---|---|---|---|---|
| CPU FP32 (Jazzy + LeRobot 0.7.0) | 3 | 14,480 / — / — | 0.069 | — | 0.0 (ref) | 2,542 | 4,054 / 7,471 MB | Reference only |
| TRT 8.5.2.2 All-FP16 | 100 | 432.51 / 440.97 / 441.66 | 2.30 | 190.3 / 52.3 / 192.3 | 0.7409 | 3,070.97 | — | Rejected (overflow) |
| TRT 8.5.2.2 All-FP32 | 100 | 706.37 / 709.41 / 710.35 | 1.42 | 387.3 / 67.3 / 251.4 | 0.00112 | 3,632.06 | 5,735 / 7,471 MB | **Pass (highest parity)** |
| TRT 8.5.2.2 Hybrid (`denoise` FP16) | 100 | 647.59 / 652.65 / 653.70 | 1.54 | 386.7 / 66.8 / 194.2 | 0.00608 | 3,626.71 | 5,630 / 7,471 MB | **Pass (fastest valid)** |

### Export boundary & DEC-015 recommendation

- **Export boundary:** Training and checkpoint export stay on the laptop RTX 4070 (`Python 3.12 + PyTorch 2.8+ + LeRobot 0.7.0`) using [export_smolvla_onnx.py](../vla/env/export_smolvla_onnx.py) to emit static opset-17 ONNX graphs (`vision_encoder.onnx`, `vlm_prefix.onnx`, `denoise_step.onnx`) plus normalization metadata. The Jetson Orin Nano builds TensorRT 8.5.2.2 `.engine` files locally via `/usr/src/tensorrt/bin/trtexec` and executes inference on the host (`Python 3.8.10 + tensorrt 8.5.2.2 + NVIDIA torch 2.1.0a0+41361538.nv23.06`), with **no LeRobot or Transformers dependency on the robot**.
- **Decision (`DEC-020`, amending `DEC-015`):** Adopted **Option 3 (ONNX → TensorRT 8.5.2.2 on Jetson host)** with **Hybrid (`vision_fp32 + prefix_fp32 + denoise_fp16`)** as the default profile (`647.6 ms` p50, `1.54 Hz`, `0.0061` action parity, ~`1.84 GB` free system RAM headroom on `7,471 MB`), and **All-FP32** (`706.4 ms` p50, `1.42 Hz`, `0.0011` action parity) as the strict-parity fallback. Updated `context/04-decisions-and-reporting.md`, `vla/env/jetson/runtime.yaml` (removing the unreachable `jp6/cu129` `pyproject.toml`/`uv.lock`), `vla/env/README.md`, `vla/env/tests/test_env_locks.py`, and `.github/workflows/vla.yml`.

### New evidence

- [TRT All-FP32 100-run benchmark JSON](assets/157/trt-smolvla-fp32-100.json) and [tegrastats log](assets/157/trt-smolvla-fp32-tegrastats.log)
- [TRT Hybrid 100-run benchmark JSON](assets/157/trt-smolvla-hybrid-100.json) and [tegrastats log](assets/157/trt-smolvla-hybrid-tegrastats.log)
- [TRT All-FP16 accuracy check JSON](assets/157/trt-smolvla-fp16-check.json) and [ONNX export metadata](assets/157/export-meta.json)
- Scripts and tests: [export_smolvla_onnx.py](../vla/env/export_smolvla_onnx.py), [trt_smolvla_bench.py](../vla/env/trt_smolvla_bench.py), and [test_trt_export_helpers.py](../vla/env/tests/test_trt_export_helpers.py)

