#!/bin/bash
# EC-08 (#16): LoRA fine-tuning dry run of SmolVLA on the public myCobot 280 set.
# Proves the pipeline before our own demos exist; the result is NEVER the final model.
#
#   bash vla/train/dry_run_lora.sh <data_dir> <output_dir> [extra lerobot-train args]
#
# Runs in the pinned training environment (vla/env/train, --extra cu126). <data_dir> comes from
# vla/train/prepare_public_dataset.py. Defaults: 1000 steps, batch 16, LoRA r=16 (alpha 16) on
# LeRobot's SmolVLA default targets, bf16 autocast, 3 of 15 episodes held out for validation loss.
set -euo pipefail
DATA=${1:?data dir from prepare_public_dataset.py}
OUT=${2:?output dir (must not exist)}
shift 2

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --dataset.repo_id=isYes/mycobot280-pick-place \
  --dataset.root="$DATA" \
  --dataset.video_backend=pyav \
  --dataset.eval_split=0.2 \
  --rename_map='{"observation.images.front": "observation.images.camera1"}' \
  --policy.empty_cameras=2 \
  --peft.method_type=LORA \
  --peft.r=16 \
  --peft.lora_alpha=16 \
  --batch_size=16 \
  --steps=1000 \
  --log_freq=50 \
  --eval_steps=100 \
  --save_freq=500 \
  --num_workers=4 \
  --seed=1000 \
  --accelerator.mixed_precision=bf16 \
  --output_dir="$OUT" \
  --job_name="$(basename "$OUT")" \
  "$@"
