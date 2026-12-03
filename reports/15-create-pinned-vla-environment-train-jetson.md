# #15 — [vla] Create pinned VLA environment (train + Jetson)

| Field | Value |
|---|---|
| Issue | #15 |
| PR | #95 |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | interim: Jetson lock waits for #19; second-teammate install pending |

## Report

**Goal / acceptance:** SYS-03, R-03, DEC-001, context/01 §10.1.
1. A fresh install from the lockfile succeeds on a laptop/GPU machine.
2. The Jetson lockfile is prepared, and updated to the JetPack version found in #19.
3. The smoke test runs in CI on CPU.

**Result:** partial (by design: part 2 needs #19).
- (1) **pass**:
  - CPU lock, fresh install in a clean `python:3.12-slim` container: 2 min 44 s, then the smoke test passes.
  - CUDA lock, fresh install in a clean container on the laptop RTX 4070: 25 min 16 s (download-bound), `torch.cuda.is_available()` = True, then the smoke test passes on the GPU.
- (2) **prepared**: `vla/env/jetson/uv.lock` is locked for JetPack 6 + CUDA 12.9 + Python 3.12. It must be re-checked with #19's JetPack version (see Adjustments).
- (3) **pass**: `vla.yml` CI job: lock check, fresh install, tests and the smoke test (see PR checks).

### What we did
- `vla/env/train/`: `pyproject.toml` + `uv.lock` for x86-64 (Linux and Windows).
  - Pins: LeRobot 0.7.0 (`smolvla`, `peft`, `training` extras), PyTorch 2.14.1 / torchvision 0.29.1, Transformers 5.22.2, PEFT 0.22.0, Accelerate 1.16.0, NumPy 2.2.6. 132 packages, each with a sha256 hash.
  - Two mutually exclusive extras give the same PyTorch version built two ways: `cu126` for GPU training, `cpu` for CI and laptops without an NVIDIA GPU.
- `vla/env/jetson/`: `pyproject.toml` + `uv.lock` for the Jetson (linux-aarch64): the same LeRobot 0.7.0 (`smolvla`, `peft`), PyTorch 2.8.0 / torchvision 0.23.0 from the Jetson AI Lab index (`jp6/cu129`), no training or dataset tools. **Draft until #19.**
- `vla/env/smoke.py`:
  - loads the SmolVLA config of `lerobot/smolvla_base`, pinned to commit `5e8d12a6…` (the baseline in `config/models.yaml`);
  - loads all weights with `strict=True` and builds LeRobot's pre/post-processors;
  - runs one forward pass on a synthetic observation (3 cameras 256 × 256, 6 joints, an instruction);
  - checks for one finite 50 × 6 action chunk and writes the versions, timings and peak memory as JSON.
  - The same script is the Jetson check (`--device cuda`).
- `vla/env/tests/`:
  - `test_env_locks.py`: every direct dependency is an exact pin; the same LeRobot version on both targets; CPU/GPU builds are the same PyTorch version, each from its index; every locked file has a hash; no training tools in the Jetson lock; the smoke model is the configured baseline.
  - `test_smoke.py`: the forward pass on CPU, and that `rclpy` cannot be imported in the VLA environment.
- `tools/tests/test_vla_isolation.py` (runs in the ROS CI job): no ROS package (`package.xml`, `setup.py`, …) and no ROS image layer (`docker/Dockerfile`) depends on LeRobot, Transformers, PEFT, Accelerate or PyTorch.
- `.github/workflows/vla.yml`, job `vla (env + SmolVLA CPU smoke test)`, on a plain runner (not the ROS image):
  1. `uv lock --check` for both targets;
  2. `uv sync --frozen --extra cpu`;
  3. pytest + smoke run, with the checkpoint cached between runs.
- `vla/env/README.md`: install, smoke test, the Jetson assumptions table for #19, how to update a pin. Main README: a pointer to the VLA environment.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Version survey (PyPI, download.pytorch.org, pypi.jetson-ai-lab.io) on 2026-12-03 | LeRobot 0.7.0 (2026-11-05) needs **Python ≥ 3.12** (all releases since 0.5.0) and torch 2.7–2.15. PyTorch 2.15.0 has CUDA builds only for cu132 (driver ≥ 580); **2.14.1** has cu126 and cpu. Jetson AI Lab `jp6/cu126`: torch 2.8–2.11, **cp310 only**; `jp6/cu129`: torch 2.8.0 **cp312**; `sbsa/cu130`: torch 2.9–2.11 cp312 | The Python version, not PyTorch, drives the Jetson choice (see Decisions) |
| 2 | `uv lock` of `train/` | 132 packages in 9.9 s | torch / torchvision locked three times: PyPI (no extra), `+cpu`, `+cu126` |
| 3 | **Fresh install of the CPU lock** in a clean `python:3.12-slim-bookworm` container, empty cache | `uv sync --frozen --extra cpu`: **2 min 44 s**; torch 2.14.1+cpu, LeRobot 0.7.0, Transformers 5.22.2, PEFT 0.22.0 | — |
| 4 | Smoke test, CPU, cold Hugging Face cache | **pass**: 450.0 M parameters, action chunk [1, 50, 6], finite. Config 0.58 s, load 240.7 s (includes the 0.9 GB download), forward 3.61 s, peak RSS 2589 MB | — |
| 5 | Checkpoint vs. model with `load_vlm_weights=False` | 500 tensors in the checkpoint, 500 in the model, 0 missing, 0 unexpected | The backbone is built from its config and gets all weights from the policy file, so the separate 1 GB SmolVLM2 download is not needed. The smoke test now loads with `strict=True` |
| 6 | Smoke test, CPU, warm cache, 2 runs | load **15.6 / 15.8 s**, forward **3.50 / 3.43 s**, peak RSS **2605 / 2604 MB** | 10 flow-matching steps, 50-action chunk |
| 7 | **Fresh install of the CUDA lock** in a clean container with `--gpus all` (RTX 4070 Laptop, 8 GB) | `uv sync --frozen --extra cu126`: **25 min 16 s** (user CPU 1 min 41 s, the rest download); torch 2.14.1+cu126, CUDA 12.6, GPU found | The cu126 build brings ≈ 3 GB of NVIDIA wheels. It runs on driver 555 (CUDA 12.5) through CUDA minor-version compatibility |
| 8 | Smoke test, CUDA, 2 runs | **pass** both. Load 20.9 / 16.8 s, forward 2.03 / 1.85 s, peak GPU memory 1210 MB, peak RSS 3231 / 3207 MB | One cold call that includes CUDA initialisation. Not a latency measurement (that needs warm-up and ≥ 100 runs, `numbat_bench`) |
| 9 | `uv lock` of `jetson/` | 66 packages in **13 min 59 s**; torch 2.8.0 / torchvision 0.23.0 from `jp6/cu129`; LeRobot 0.7.0, Transformers 5.22.2, NumPy 2.2.6 | Slow, see errors. `uv lock --check` of both locks afterwards: 0.5 s, offline, no cache, so CI does not pay this cost |
| 10 | `pytest vla/env/tests` in the CPU environment (container of trial 3) | **13/13 passed** in 35.3 s | `tools/tests` incl. the new isolation test: 28/28 |
| 11 | CI `vla` job on PR #95 ([run 47198182193](https://github.com/DmytroYolkin/Numbat/actions/runs/47198182193)), GitHub `ubuntu-24.04` runner, empty HF cache | **pass**, job 1 min 28 s: lock check < 1 s; fresh install 11 s (90 packages); tests 13/13 in 42 s; smoke run load 5.6 s, forward 8.07 s, peak RSS 2660 MB | 4-vCPU runner, so the forward pass is slower than on the laptop |

Measurement setup: Windows 11 laptop, AMD Ryzen 9 7940HX (32 threads), RTX 4070 Laptop GPU 8 GB (driver 555.97, CUDA 12.5), Docker Desktop 27.5.1 (WSL2), uv 0.11.26. CPU numbers come from a container with all 32 threads, FP32, PyTorch 2.14.1+cpu. **These are not robot numbers.** Jetson latency and memory come from EC-07 with `numbat_bench`.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| No PyTorch for the Jetson that fits LeRobot ≥ 0.5 on stock JetPack 6 | JetPack 6 CUDA 12.6 wheels exist only for Python 3.10; LeRobot needs 3.12 | Jetson draft uses the `jp6/cu129` cp312 build (torch 2.8.0); the CUDA 12.9 libraries must come with the VLA container or venv. Alternatives listed for #19 |
| `uv lock` of the Jetson target was slow | The Jetson index is a devpi server without range requests, so uv downloads each torch wheel (≈ 274 MB) to read its metadata | Waited; one-time cost, later locks reuse the uv cache |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| uv projects (`pyproject.toml` + `uv.lock`) | `pip-compile` requirements files; conda env file; a Docker image only | One lock with hashes covers Linux + Windows and both CPU/GPU builds; `uv sync --frozen` is a one-command fresh install; `uv lock --check` in CI catches a stale lock; uv also installs Python 3.12 where it is missing (Jetson host, lab PCs) | — |
| LeRobot 0.7.0 on both targets | Older LeRobot 0.4.4 (last with Python 3.10) to match JetPack 6 wheels | Same code for training and inference avoids checkpoint/processor format drift; 0.4.x predates a year of SmolVLA fixes and the processor pipeline | — |
| PyTorch 2.14.1 (cu126) for training | 2.15.0 (newest) | 2.15.0 has CUDA builds only for CUDA 13.2 (driver ≥ 580). The laptop has driver 555; cloud GPUs often lag. cu126 runs on any driver ≥ 525 | — |
| Jetson: PyTorch 2.8.0 from `jp6/cu129`, Python 3.12 | cp310 + LeRobot 0.4.4; build PyTorch from source on the Orin (hours, 8 GB RAM); `sbsa/cu130` (JetPack 7 only) | Only cp312 build for JetPack 6; meets LeRobot's `torch ≥ 2.7`. #19 confirms or switches (README table) | — |
| Train and robot torch versions differ (2.14.1 vs 2.8.0) | Pin training to 2.8.0 too | Checkpoints are safetensors and independent of the PyTorch version; the success rates that count are measured on the robot (VLA-01/02/03) | — |
| Smoke test with the real pretrained checkpoint, cached in CI | Random weights from the config only (no download) | Also proves the download, the pinned revision and strict weight loading; the cache makes later CI runs fast | — |
| `load_vlm_weights=False` when loading the policy | LeRobot default (`true` in the checkpoint config) | Trial 5: the policy file already has all 500 tensors; saves a 1 GB download and RAM | — |
| Isolation test on the ROS side | Rely on review | SYS-03 is a hard rule; a test is cheaper than finding torch in the robot's ROS environment | — |

### Adjustments
- None to the design. The Python 3.12 requirement of LeRobot narrows R-03 / EC-06: #19 must record the JetPack version and whether CUDA 12.9 (JetPack 6) or CUDA 13 (JetPack 7) user-space libraries can run in a second container or a venv without `sudo`. JetPack 5 would leave no GPU path for LeRobot ≥ 0.5 (README table).

### Evidence
- Files: `vla/env/` (`train/`, `jetson/`, `smoke.py`, `tests/`, `README.md`), `tools/tests/test_vla_isolation.py`, `.github/workflows/vla.yml`.
- CI: the `vla (env + SmolVLA CPU smoke test)` job on this PR, artifact `vla-smoke-cpu` (smoke JSON).

### Report-ready summary
The VLA runs in its own pinned Python 3.12 environments, separate from ROS: one for training on x86-64 GPUs (or CPU) and one for the robot's Jetson. Both use LeRobot 0.7.0, so a fine-tuned checkpoint runs unchanged on the robot. Lockfiles (uv) pin every package with its hash. A fresh install worked in a clean container on CPU (2 min 44 s) and on the laptop GPU. A smoke test loads the pretrained SmolVLA (450 M parameters) and produces one 50-step action chunk. It runs in CI on every pull request (CPU forward pass 3.5 s, 2.6 GB RAM), and a test fails if VLA libraries enter the ROS workspace. The Jetson lock assumes JetPack 6 with CUDA 12.9 libraries and Python 3.12, because LeRobot no longer supports JetPack 6's Python 3.10; it is confirmed in the robot check (#19).

### Follow-ups
- #19 (EC-06): record JetPack / CUDA / Python on the robot, choose venv or second container, then update `vla/env/jetson/` and run `smoke.py --device cuda` on the Jetson (acceptance 2).
- Second teammate: fresh install from the README on their machine (verification).
- #23 (EC-07): Jetson load/latency/memory of SmolVLA with this environment and `numbat_bench`.
- #16 (EC-08): the LoRA dry run on a public set is the first real use of `train/ --extra cu126`.
- #57 (recording), #55 (adapter): recording runs in `train/`; the adapter is the only bridge between `jetson/` and ROS.
- #64, #77: compiled FP16 baseline and TensorRT/INT8 path on the Jetson. Decide there whether TensorRT goes through `trtexec` or `onnxruntime-gpu` (README table).
