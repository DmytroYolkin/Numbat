# #157 — Resolve the VLA runtime on JetPack 5.1.2

| Field | Value |
|---|---|
| Issue | #157 |
| Date | 2026-12-09 |
| Status | interim |

## Report

**Goal / acceptance:** Load SmolVLA on the lab Jetson and time at least 100 warmed-up forward passes. Record p50/p95/p99, peak RAM, power mode and the working runtime versions. Use the resulting evidence to propose the runtime pins.

**Result:** Parked Jetson access, host CUDA and TensorRT are verified. The stock R35 container and host package versions cannot run the current LeRobot pin as installed. SmolVLA returned finite actions on CPU in 14.48 s median across 3 timed FP32 passes. A small TensorRT attention graph passed. Full-policy GPU execution and the 100-run measurement remain open.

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
