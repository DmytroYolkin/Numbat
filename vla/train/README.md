# vla/train — fine-tuning SmolVLA

Runs in the pinned training environment ([`vla/env/train`](../env/README.md), `--extra cu126` on a GPU). EC-08 (#16) proved the pipeline on a public set; our own demos (#57, #60, #63) use the same steps.

## Pipeline (dry run, #16)

```bash
uv sync --frozen --extra cu126 --project vla/env/train
# 1. public myCobot 280 set at a pinned commit, repaired for LeRobot 0.7 (see the script's docstring)
uv run --project vla/env/train python vla/train/prepare_public_dataset.py --out datasets/mycobot280-pick-place
# 2. LoRA fine-tuning: 1000 steps, batch 16, 3 of 15 episodes held out for validation loss
uv run --project vla/env/train bash vla/train/dry_run_lora.sh datasets/mycobot280-pick-place outputs/dry1
# 3. merge the adapter, save + strict reload, torch.compile, ONNX export
uv run --project vla/env/train python vla/train/export_check.py \
    --checkpoint outputs/dry1/checkpoints/last/pretrained_model --data datasets/mycobot280-pick-place \
    --out outputs/dry1/export --device cuda
```

- `datasets/` and `outputs/` are git-ignored. Checkpoints and ONNX files are not committed; reports link them.
- The dry-run model is **only** for testing the optimization scripts (#77–#79). It is never the final model, and the public set is never mixed into our training data.
- Video decoding uses `--dataset.video_backend=pyav`. `torchcodec`, LeRobot's default, needs system FFmpeg libraries, which the pinned environment cannot provide.
- `torch.compile` needs a C compiler (`gcc`) on the machine. Triton builds its kernels with it.

## Training GPU (EC-08, R-07)

| Option | GPU | Access | Cost | Limits / notes |
|---|---|---|---|---|
| **Team laptop (Dmytro)** — used for #16 | RTX 4070 Laptop, 8 GB | Docker Desktop (WSL2) with `--gpus all`, or WSL2 directly; driver ≥ 525 | free | 8 GB VRAM: batch 16 used 5.65 GB peak. Laptop clocks vary with heat (update step 0.95–1.57 s). Only when the laptop is free |
| Hugging Face Jobs | L4 24 GB / A10G 24 GB / L40S 48 GB / A100 80 GB | `lerobot-train … --job.target=<flavor>` (LeRobot submits the job); needs a paying HF account (PRO or org credits) and `--trackio.space_id` for logs | **0.80 / 1.00 / 1.80 / 2.50 USD/h**, billed per minute (live `GET /api/jobs/hardware`, 2026-12-03) | Data must be on the Hub (private repo is fine); image `huggingface/lerobot-gpu`, so pin the LeRobot version in the job |
| RunPod (pods) | RTX 4090 24 GB / L40S 48 GB / A100 80 GB | Web console + SSH; run our lock with `uv sync --frozen --extra cu126` | Community ≈ 0.34 / 0.79 / 1.19–1.39 USD/h; Secure ≈ 0.89 / 1.09 / 1.79–2.19 USD/h (third-party snapshots, Nov 2026, check live prices) | Credit card; storage billed separately; Community pods can be reclaimed |
| Lab / university GPU | TBD | Ask course staff (#19 / supervisor) | TBD | Not checked in #16 |

**Decision for now:** LoRA dry runs and the pilot loop (#60) run on the team laptop. The full training on our 440 demo episodes (#63) is planned on HF Jobs or RunPod if the laptop is too slow or busy. Measured on the laptop: 1.24 s/step at batch 16, so about 21 min per 1k steps. Real runs use more steps and larger batches. The cost must be estimated in #63 from a short timed run on the chosen GPU, not extrapolated from the laptop.
