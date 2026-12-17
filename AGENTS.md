# Numbat Agent Instructions

Instructions for AI coding agents (Antigravity, Codex, Cursor, Claude Code, Copilot) working in this repository.

## 1. Keep the Living Work Log Updated
- After every meaningful experiment, bug fix, training run, or design pivot, append a **one-sentence plain-English entry** (`YYYY-MM-DD — What was tried / problem -> solution`) to [`docs/work-log.md`](docs/work-log.md).
- Keep entries concise and understandable without heavy library jargon.

## 2. Repository Workflow & Specs (`CONTRIBUTING.md`)
- Work on an issue/feature branch — **never push directly to `main`**.
- Keep per-issue technical reports in `reports/<N>-<slug>.md` (following `reports/TEMPLATE.md`) so CI `report-check` passes.
- Keep object, box, arena, and model parameters in `config/` (never hardcode them in nodes).
- Record any approved design/parameter/architecture change with a `DEC-xxx` entry in `context/04-decisions-and-reporting.md`.

## 3. No Large Binaries, Weights, or Secrets in Git
- **Never commit** raw recordings, images/rosbags, `.zip` datasets, or model weights (`*.safetensors`, `*.pt`, `*.onnx`, `*.engine`).
- Publish trained model checkpoints to **GitHub Releases** and store raw/filtered datasets on **Google Drive**.
- Never commit passwords, API tokens, or unblurred photos of people.

## 4. Robot & Architecture Boundaries
- Keep ML/PyTorch/LeRobot packages **out of `ros2_ws/`** (`vla/`, `laptop/`, `perception/`, `bench/`, `tools/`, `docs/`, `context/` stay `COLCON_IGNORE`). Connect ML policies to ROS 2 through `vla/policy/` and `numbat_vla_adapter`.
- **Never use `sudo`** on the robot.
- Keep safety guards active on live runs (`numbat_chunk_guard`, `SAF-03` heartbeat, speed/joint clamping, and physical E-STOP readiness).

## 5. Verification Before Finishing
- Run the relevant unit tests (e.g., `pytest vla/policy/tests -v` or package `pytest`/`colcon test`) after edits.
- Check `git status` before committing to ensure no unintended weights, datasets, or secrets are staged.
