# #157 — Resolve the VLA runtime on JetPack 5.1.2

| Field | Value |
|---|---|
| Issue | #157 |
| Date | 2026-12-09 |
| Status | interim |

## Report

**Goal / acceptance:** Load SmolVLA on the lab Jetson and time at least 100 warmed-up forward passes. Record p50/p95/p99, peak RAM, power mode and the working runtime versions. Use the resulting evidence to propose the runtime pins.

**Result:** Preflight and measurement preparation only. The robot terminal confirmed the ED25519 fingerprint. Key-only SSH authentication was rejected, so the hardware audit awaits an authenticated session. Jetson inference timings and runtime selection are pending.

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

### Candidate paths

| Candidate | First check | Status |
|---|---|---|
| R35-compatible NVIDIA L4T container | Inspect already installed images for a usable Python and CUDA-enabled Torch combination. A newer interpreter alone cannot use the older wheel built for CPython 3.8. | Awaiting hardware audit |
| Host environment | Verify the existing Torch/CUDA install. Any host-side SmolVLA port needs an explicit compatibility and checkpoint-parity check. | The pinned LeRobot wheel is incompatible with the Python 3.8 host recorded in EC-06 |
| ONNX and TensorRT | Verify TensorRT build tools, then test a compatible full-policy export or all policy stages, including denoising. | The #16 vision-only export is insufficient to establish full SmolVLA inference |

### Decisions and adjustments

Retain the existing runtime pins while compatibility is measured. Benchmarks use synthetic observations on a stationary robot. When a compatible Torch runtime is available, run `python vla/env/smoke.py --device cuda --warmup 10 --runs 100 --json benchmark.json` and capture system RAM with `tegrastats` and power mode with `nvpmodel -q`. The JSON reports process peak RSS and CUDA allocator peak separately; system RAM and power mode come from the Jetson capture.

### Evidence

- [NVIDIA JetPack 5.1.2 compute stack](https://developer.nvidia.com/embedded/jetpack-sdk-512), [NVIDIA PyTorch compatibility matrix](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html), and [LeRobot 0.7.0 package metadata](https://pypi.org/project/lerobot/0.7.0/).
- Preparation ran on the Apple M4 laptop. Hardware, software versions and power mode for the first Jetson run are pending a fresh inventory.

### Report-ready summary

The documented Jetson host cannot install the pinned LeRobot package with its system Python. The smoke harness can now capture comparable forward-pass timings when a compatible runtime is available. The lab test is pending an authenticated SSH session.

### Follow-ups

- Inventory the parked Jetson through an authenticated SSH session.
- Run one warmed forward pass in each viable runtime before scheduling the 100-run measurement.
