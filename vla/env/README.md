# vla/env — pinned VLA environments

The VLA (SmolVLA, LeRobot) runs in its **own Python environment**, never in the ROS workspace or the ROS container (SYS-03, R-03). It reaches ROS only through the adapter (#55). `tools/tests/test_vla_isolation.py` fails CI if a ROS package or the ROS image picks up these libraries.

| Target | Folder | For | Python | Key pins |
|---|---|---|---|---|
| Training / laptop | [`train/`](train/) | LoRA fine-tuning on an x86-64 NVIDIA GPU (cloud, lab PC, laptop); CPU work and CI | 3.12 | LeRobot 0.7.0 (`smolvla`, `peft`, `training`), PyTorch 2.14.1 (`+cu126` or `+cpu`), Transformers 5.22.2, PEFT 0.22.0 |
| Robot runtime | [`jetson/`](jetson/) | Inference on the Jetson Orin Nano (aarch64) | 3.12 | LeRobot 0.7.0 (`smolvla`, `peft`), PyTorch 2.8.0 / torchvision 0.23.0 from the Jetson AI Lab index (CUDA 12.9). **Draft until #19** |

Each folder has a `pyproject.toml` (direct pins) and a `uv.lock` (every package, exact version and sha256 hash). Both use **the same LeRobot version**, so a checkpoint trained with `train/` runs unchanged with `jetson/`.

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

## Jetson lock: draft, finished in #19

`jetson/uv.lock` is prepared for the most likely robot setup. **#19 (EC-06) decides it.** After #19, update the assumptions below and re-lock.

| Assumption | Why | If #19 finds otherwise |
|---|---|---|
| Python 3.12 | LeRobot ≥ 0.5 requires it | Never 3.10: stay on 3.12 via a uv-managed interpreter (venv) or a container |
| JetPack 6.x (L4T r36, Ubuntu 22.04) | Orin Nano's current production JetPack | **JetPack 7 / CUDA 13**: switch the index to `https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple` (cp312 torch 2.9–2.11 there). **JetPack 5**: no cp312 GPU PyTorch exists → raise R-03 (container with a newer L4T base, or a lab upgrade) |
| CUDA 12.9 user-space libraries | The Jetson AI Lab index has cp312 PyTorch for JetPack 6 only as `cu129` (2.8.0). `jp6/cu126` (JetPack's stock CUDA 12.6) has only cp310 | Lab rules forbid `sudo apt`: CUDA 12.9 comes inside a second container (needs the NVIDIA container runtime) or as pip-installed CUDA libraries in the venv; verify with the smoke test |
| Location: venv in the group folder **or** a second container | context/01 §10.1; lab rules | #19 picks one and documents it here |
| TensorRT from JetPack (not pip) | Jetson TensorRT ships with JetPack; its Python bindings match the system Python (3.10), not 3.12 | Use the `trtexec` CLI on the exported ONNX file (#64, #77), or `onnxruntime-gpu` (cp312 wheels on the same index) with the TensorRT provider |

On the robot, the same smoke test proves the environment works:

```bash
uv sync --frozen --project vla/env/jetson
uv run --project vla/env/jetson python vla/env/smoke.py --device cuda --json smoke-jetson.json
```

## Updating a pin

1. Change the pin in `pyproject.toml` (for example `lerobot[...]==0.8.0`). Keep LeRobot equal in `train/` and `jetson/`; keep `torch`/`torchvision` equal in the base list and both extras of `train/`.
2. `uv lock --project vla/env/train` (and `jetson`), then run the smoke test.
3. Commit `pyproject.toml` + `uv.lock` in one PR with an issue and a report. A new model checkpoint revision is changed in `smoke.py` (`MODEL_REVISION`).
