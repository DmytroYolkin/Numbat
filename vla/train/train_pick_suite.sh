#!/usr/bin/env bash
# End-to-end reproducible Numbat pick training, evaluation & optimization workflow.
#
# Stages:
#   1. Dataset QA                — verify episode completeness, zero drops/failures, specimen split integrity
#   2. Split-safe LeRobot export — export strict train/ and val/ datasets (zero specimen leakage; test never exported)
#   3. Prompt comparison probe   — compare candidate pick instructions for glue_stick vs small_block
#   4. Train all 4 models        — smolvla_1cam, smolvla_2cam, act (class-conditioned), xvla (+ 4-bit PTQ handoff)
#   5. Offline evaluation        — open-loop joint/gripper RMSE, horizon breakdown, by-class & by-specimen reports
#   6. Export check              — LoRA merge, strict reload, torch.compile, vision ONNX verification
#   7. Jetson ONNX export        — full export handoff for Jetson Orin Nano TensorRT build
#   8. Optimization suite        — INT8 PTQ / pruning / distillation calibrated strictly on val split
#
# Usage:
#   bash vla/train/train_pick_suite.sh <raw_demos_root> <output_root>
#
# Environment overrides:
#   MODELS="all"                  # or comma-separated subset: smolvla_1cam,smolvla_2cam,act,xvla
#   STEPS=3000                    # training steps per model
#   DEVICE="cuda"                 # cuda | cpu
#   SEED=1000
#   REPO_ID="numbat/local-demonstrations"
#   XVLA_PATH="lerobot/xvla-base" # or 2toINF/X-VLA-SoftFold
#   QUANTIZE_XVLA_BITS=4          # 4 or 8
#   DRY_RUN=0                     # set DRY_RUN=1 to validate commands without launching GPU training
#   SKIP_EXPORT=0                 # set SKIP_EXPORT=1 if TRAIN_DATA / VAL_DATA already exist
#   TRAIN_DATA="<out>/datasets/pick-train"
#   VAL_DATA="<out>/datasets/pick-val"
set -euo pipefail

RAW_ROOT=${1:?Usage: bash vla/train/train_pick_suite.sh <raw_demos_root> <output_root>}
OUT_ROOT=${2:?Usage: bash vla/train/train_pick_suite.sh <raw_demos_root> <output_root>}

MODELS=${MODELS:-all}
STEPS=${STEPS:-3000}
DEVICE=${DEVICE:-cuda}
SEED=${SEED:-1000}
REPO_ID=${REPO_ID:-numbat/local-demonstrations}
XVLA_PATH=${XVLA_PATH:-lerobot/xvla-base}
QUANTIZE_XVLA_BITS=${QUANTIZE_XVLA_BITS:-4}
DRY_RUN=${DRY_RUN:-0}
SKIP_EXPORT=${SKIP_EXPORT:-0}

DATA_ROOT=${DATA_ROOT:-"$OUT_ROOT/datasets"}
TRAIN_DATA=${TRAIN_DATA:-"$DATA_ROOT/pick-train"}
VAL_DATA=${VAL_DATA:-"$DATA_ROOT/pick-val"}
RUNS_DIR="$OUT_ROOT/runs"
EVAL_DIR="$OUT_ROOT/eval"
EXPORT_DIR="$OUT_ROOT/export_check"
JETSON_DIR="$OUT_ROOT/jetson_onnx"
OPT_DIR="$OUT_ROOT/optimize"

UV_PY=(uv run --frozen --no-sync --project vla/env/train python)
mkdir -p "$OUT_ROOT" "$EVAL_DIR" "$EXPORT_DIR" "$JETSON_DIR" "$OPT_DIR"

echo "========================================================================"
echo "Numbat Multi-Model Pick Suite"
echo "  RAW_ROOT           : $RAW_ROOT"
echo "  OUT_ROOT           : $OUT_ROOT"
echo "  MODELS             : $MODELS (steps=$STEPS, device=$DEVICE, seed=$SEED)"
echo "  DRY_RUN            : $DRY_RUN"
echo "========================================================================"

# ------------------------------------------------------------------------------
# Stage 1: Dataset QA (completeness, drop reasons, motion failures, specimen splits)
# ------------------------------------------------------------------------------
echo "[Stage 1/8] Dataset QA..."
if [ -f "vla/recording/qa_dataset.py" ]; then
  "${UV_PY[@]}" vla/recording/qa_dataset.py --source "$RAW_ROOT" --out "$OUT_ROOT/qa_report"
elif [ -f "vla/recording/qa.py" ]; then
  "${UV_PY[@]}" vla/recording/qa.py --source "$RAW_ROOT" --out "$OUT_ROOT/qa_report"
else
  "${UV_PY[@]}" - "$RAW_ROOT" "$OUT_ROOT/qa_summary.json" <<'PY'
import json, sys
from pathlib import Path

raw_root, out_file = Path(sys.argv[1]), Path(sys.argv[2])
episodes = sorted(raw_root.rglob("episode-*/episode.json"))
summary = {"raw_root": str(raw_root), "total": len(episodes), "exportable": 0, "invalid": [], "by_split": {}, "by_class": {}}
for ep_json in episodes:
    data = json.loads(ep_json.read_text(encoding="utf-8"))
    meta = data.get("metadata") or {}
    split = str(meta.get("split", "unknown"))
    cls = str(meta.get("class_id", "unknown"))
    summary["by_split"][split] = summary["by_split"].get(split, 0) + 1
    summary["by_class"][cls] = summary["by_class"].get(cls, 0) + 1
    if data.get("exportable") and not data.get("dropped_frames") and not data.get("motion_failures"):
        summary["exportable"] += 1
    else:
        summary["invalid"].append(str(ep_json.parent))
out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
if summary["total"] == 0 or summary["invalid"]:
    raise SystemExit(f"QA failed: total={summary['total']}, invalid={len(summary['invalid'])}")
PY
fi

# ------------------------------------------------------------------------------
# Stage 2: Split-safe LeRobot export (strict train / val specimen separation)
# ------------------------------------------------------------------------------
echo "[Stage 2/8] Split-safe LeRobot export..."
if [ "$SKIP_EXPORT" = "1" ]; then
  echo "  Skipping export (SKIP_EXPORT=1); using TRAIN_DATA=$TRAIN_DATA and VAL_DATA=$VAL_DATA"
elif [ -f "vla/recording/export_splits.py" ]; then
  "${UV_PY[@]}" vla/recording/export_splits.py \
    --source "$RAW_ROOT" \
    --train-out "$TRAIN_DATA" \
    --val-out "$VAL_DATA" \
    --repo-id "$REPO_ID"
else
  # Expects raw episodes pre-grouped under <raw_root>/train and <raw_root>/val per config/specimens.yaml
  if [ ! -d "$TRAIN_DATA" ]; then
    "${UV_PY[@]}" vla/recording/export.py \
      --source "$RAW_ROOT/train" \
      --output "$TRAIN_DATA" \
      --repo-id "$REPO_ID"
  fi
  if [ ! -d "$VAL_DATA" ]; then
    "${UV_PY[@]}" vla/recording/export.py \
      --source "$RAW_ROOT/val" \
      --output "$VAL_DATA" \
      --repo-id "$REPO_ID"
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Empirical prompt comparison probe (glue_stick vs small_block/cube)
# ------------------------------------------------------------------------------
echo "[Stage 3/8] Prompt comparison probe..."
PROBE_ARGS=(--out "$OUT_ROOT/prompt_probe" --device "$DEVICE")
if [ "$DRY_RUN" = "1" ]; then
  PROBE_ARGS+=(--no-model)
fi
"${UV_PY[@]}" vla/train/prompt_probe.py "${PROBE_ARGS[@]}"

# ------------------------------------------------------------------------------
# Stage 4: Train all 4 models sequentially (strict val root -> eval_split=0.0)
# ------------------------------------------------------------------------------
echo "[Stage 4/8] Multi-model training ($MODELS)..."
TRAIN_ARGS=(
  --models "$MODELS"
  --data-root "$TRAIN_DATA"
  --val-root "$VAL_DATA"
  --output-dir "$RUNS_DIR"
  --repo-id "$REPO_ID"
  --steps "$STEPS"
  --device "$DEVICE"
  --seed "$SEED"
  --xvla-path "$XVLA_PATH"
  --quantize-xvla-bits "$QUANTIZE_XVLA_BITS"
)
if [ "$DRY_RUN" = "1" ]; then
  TRAIN_ARGS+=(--dry-run)
fi
"${UV_PY[@]}" vla/train/train_models.py "${TRAIN_ARGS[@]}"

if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY_RUN=1] Stages 5-8 skipped because no checkpoints were trained."
  echo "Review commands and summaries under: $RUNS_DIR/suite_train_summary.md"
  exit 0
fi

# ------------------------------------------------------------------------------
# Stage 5: Offline open-loop evaluation on strict held-out val split
# ------------------------------------------------------------------------------
echo "[Stage 5/8] Offline evaluation on $VAL_DATA..."
for MODEL_DIR in "$RUNS_DIR"/*; do
  [ -d "$MODEL_DIR" ] || continue
  MODEL_NAME=$(basename "$MODEL_DIR")
  if [ -d "$MODEL_DIR/merged_policy" ]; then
    CKPT="$MODEL_DIR/merged_policy"
  elif [ -d "$MODEL_DIR/lerobot_run/checkpoints/last/pretrained_model" ]; then
    CKPT="$MODEL_DIR/lerobot_run/checkpoints/last/pretrained_model"
  else
    echo "  Skipping $MODEL_NAME (no checkpoint found)"
    continue
  fi
  echo "  Evaluating $MODEL_NAME ($CKPT)..."
  "${UV_PY[@]}" vla/train/eval_offline.py \
    --checkpoint "$CKPT" \
    --data-root "$VAL_DATA" \
    --repo-id "$REPO_ID" \
    --device "$DEVICE" \
    --out "$EVAL_DIR/$MODEL_NAME"
done

# ------------------------------------------------------------------------------
# Stage 6: Export check (merge diff, strict reload, torch.compile, vision ONNX)
# ------------------------------------------------------------------------------
echo "[Stage 6/8] Export check on LoRA SmolVLA checkpoints..."
for SMOL_NAME in smolvla_1cam smolvla_2cam; do
  LORA_CKPT="$RUNS_DIR/$SMOL_NAME/lerobot_run/checkpoints/last/pretrained_model"
  if [ -d "$LORA_CKPT" ]; then
    echo "  Running export_check.py on $SMOL_NAME..."
    "${UV_PY[@]}" vla/train/export_check.py \
      --checkpoint "$LORA_CKPT" \
      --data "$VAL_DATA" \
      --repo-id "$REPO_ID" \
      --device "$DEVICE" \
      --onnx vision \
      --out "$EXPORT_DIR/$SMOL_NAME"
  fi
done

# ------------------------------------------------------------------------------
# Stage 7: Jetson ONNX export handoff (TensorRT engine is built on Jetson Orin Nano)
# ------------------------------------------------------------------------------
echo "[Stage 7/8] Jetson ONNX export..."
WINNER_MERGED="$RUNS_DIR/smolvla_1cam/merged_policy"
if [ ! -d "$WINNER_MERGED" ] && [ -d "$RUNS_DIR/smolvla_2cam/merged_policy" ]; then
  WINNER_MERGED="$RUNS_DIR/smolvla_2cam/merged_policy"
fi
if [ -f "vla/optimize/export_jetson_onnx.py" ] && [ -d "$WINNER_MERGED" ]; then
  "${UV_PY[@]}" vla/optimize/export_jetson_onnx.py \
    --checkpoint "$WINNER_MERGED" \
    --data-root "$VAL_DATA" \
    --out "$JETSON_DIR"
elif [ -d "$EXPORT_DIR/smolvla_1cam" ]; then
  cp -f "$EXPORT_DIR/smolvla_1cam"/vision_encoder.onnx* "$JETSON_DIR/" 2>/dev/null || true
  echo "  Copied vision_encoder ONNX artifacts to $JETSON_DIR (build TensorRT engine on Jetson per vla/env/README.md)."
fi

# ------------------------------------------------------------------------------
# Stage 8: Optimization suite (#77 INT8 PTQ / pruning / distillation on val split)
# ------------------------------------------------------------------------------
echo "[Stage 8/8] VLA optimization suite (docs/optimization-protocol.md)..."
if [ -f "vla/optimize/run_optimization_suite.py" ] && [ -d "$WINNER_MERGED" ]; then
  "${UV_PY[@]}" vla/optimize/run_optimization_suite.py \
    --checkpoint "$WINNER_MERGED" \
    --calib-root "$VAL_DATA" \
    --out "$OPT_DIR"
elif [ -d "$WINNER_MERGED" ]; then
  "${UV_PY[@]}" vla/optimize/int8_ptq.py \
    --checkpoint "$WINNER_MERGED" \
    --calib-samples 256 \
    --out "$OPT_DIR/77-int8-ptq"
fi

echo "========================================================================"
echo "Pick suite finished. Key artifacts:"
echo "  Prompt probe   : $OUT_ROOT/prompt_probe/prompt_probe.md"
echo "  Train summary  : $RUNS_DIR/suite_train_summary.md"
echo "  Offline evals  : $EVAL_DIR/*/eval_offline.md"
echo "  Export checks  : $EXPORT_DIR/*/export_check.json"
echo "  Jetson ONNX    : $JETSON_DIR"
echo "  Optimization   : $OPT_DIR"
echo "========================================================================"
