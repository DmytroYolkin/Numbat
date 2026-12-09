# vla/env — pinned VLA environments

The VLA (SmolVLA, LeRobot) runs in its **own Python environment**, never in the ROS workspace or the ROS container (SYS-03, R-03). It reaches ROS only through the adapter (#55). `tools/tests/test_vla_isolation.py` fails CI if a ROS package or the ROS image picks up these libraries.

| Target | Folder | For | Python | Key pins |
|---|---|---|---|---|
| Training / laptop | [`train/`](train/) | LoRA fine-tuning on an x86-64 NVIDIA GPU (cloud, lab PC, laptop); CPU work and CI | 3.12 | LeRobot 0.7.0 (`smolvla`, `peft`, `training`), PyTorch 2.14.1 (`+cu126` or `+cpu`), Transformers 5.22.2, PEFT 0.22.0 |
| Robot runtime | [`jetson/runtime.yaml`](jetson/runtime.yaml) | Inference on the Jetson Orin Nano (aarch64, JetPack 5.1.2) | 3.8.10 | Host `tensorrt==8.5.2.2`, NVIDIA `torch==2.1.0a0+41361538.nv23.06` (CUDA 11.4.19); TensorRT Hybrid engines, no LeRobot (`DEC-020`) |

The laptop `train/` folder has a `pyproject.toml` and `uv.lock` (every package, exact version and sha256 hash). Per `DEC-020` (#157), the robot `jetson/` folder pins the host TensorRT 8.5.2.2 runtime in `runtime.yaml`: training and static opset-17 ONNX export run in `train/`, while the Jetson compiles and runs TensorRT engines without LeRobot.

## Install (fresh, from the lockfile)

Needs [uv](https://docs.astral.sh/uv/) ≥ 0.11 (`pip install uv` works too). uv downloads Python 3.12 itself if the machine has none.

```bash
# GPU machine (NVIDIA driver ≥ 525, CUDA 12.x): training
uv sync --frozen --extra cu126 --project vla/env/train
# Laptop without NVIDIA GPU, or CI
uv sync --frozen --extra cpu --project vla/env/train
```

- Always pass exactly one of `--extra cu126` / `--extra cpu`. Without it, PyTorch comes from PyPI, which is built for CUDA 13 and needs driver ≥ 580.
- The environment is created in `vla/env/train/.venv` (git-ignored). Use it with `uv run --project vla/env/train <command>` or activate it.
- `--frozen` installs exactly what is in `uv.lock` and never re-resolves.
- Linux x86-64 and Windows x86-64 are locked. On Windows, WSL2 or Docker is the tested path.

## Smoke test

Loads the SmolVLA config and weights (`lerobot/smolvla_base`, pinned commit in [`smoke.py`](smoke.py)) and runs one forward pass on a synthetic observation (3 cameras, 6 joints, instruction). Checks one finite action chunk of 50 × 6. The first run downloads the ~0.9 GB checkpoint into the Hugging Face cache.

```bash
uv run --project vla/env/train python vla/env/smoke.py                  # CPU
uv run --project vla/env/train python vla/env/smoke.py --device cuda    # GPU
uv run --project vla/env/train pytest vla/env/tests                     # lock checks + smoke test
```

CI (`.github/workflows/vla.yml`) runs on every PR: both locks are up to date (`uv lock --check`), a fresh install of the CPU build, the tests and the smoke test.

Measured (2026-12-03, #15 report), one cold call each: CPU in Docker on a 32-thread laptop: load 15.6 s (warm cache), forward 3.5 s, peak RAM 2.6 GB; RTX 4070 Laptop: forward 1.9 s, 1.2 GB GPU memory. Not a performance number for the robot: Jetson numbers come from EC-07 (#23) with `numbat_bench`.

## Jetson runtime (`DEC-020`, #157)

Per `DEC-020` (amending `DEC-015`), the lab Jetson Orin Nano runs **JetPack 5.1.2 (L4T `R35.4.1`, CUDA `11.4.19`, TensorRT `8.5.2.2`)** with host Python `3.8.10` and NVIDIA PyTorch `2.1.0a0+41361538.nv23.06`. Lab rules forbid `sudo` / JetPack upgrades, and `LeRobot 0.7.0` requires Python `3.12+` and PyTorch `2.7+`. Instead of running LeRobot on the robot:

1. **Export on laptop / `vla/env/train`:** `uv run --project vla/env/train python vla/env/export_smolvla_onnx.py --out <dir>` emits 3 static opset-17 ONNX graphs (`vision_encoder.onnx`, `vlm_prefix.onnx`, `denoise_step.onnx`) plus `ref_io.npz` parity reference.
2. **Build & run on Jetson (`vla/env/jetson/runtime.yaml`):** compile engines once with `/usr/src/tensorrt/bin/trtexec` using the **Hybrid** profile (`vision` FP32, `prefix` FP32, `denoise` FP16; `647.6 ms` p50, `1.54 Hz`, `0.0061` max action diff) and verify + benchmark with `python3 vla/env/trt_smolvla_bench.py`.

## Updating a pin

1. Change the pin in `vla/env/train/pyproject.toml` (for example `lerobot[...]==0.8.0`); keep `torch`/`torchvision` equal in the base list and both extras of `train/`.
2. `uv lock --project vla/env/train`, then run the smoke test and ONNX export check (`vla/env/export_smolvla_onnx.py`).
3. Commit `pyproject.toml` + `uv.lock` (or `vla/env/jetson/runtime.yaml` if the Jetson host stack changes) in one PR with an issue and a report. A new model checkpoint revision is changed in `smoke.py` (`MODEL_REVISION`).
