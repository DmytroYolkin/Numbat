#!/usr/bin/env bash
# Build a TensorRT FP16 engine from an exported YOLO-seg ONNX file on the Jetson (#40).
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 <onnx_path> [engine_path]" >&2
    exit 2
fi

ONNX_PATH="$1"
ENGINE_PATH="${2:-${ONNX_PATH%.onnx}_fp16.engine}"

if [[ ! -f "$ONNX_PATH" ]]; then
    echo "ERROR: ONNX file not found: $ONNX_PATH" >&2
    exit 1
fi

if command -v trtexec >/dev/null 2>&1; then
    TRTEXEC="trtexec"
elif [[ -x /usr/src/tensorrt/bin/trtexec ]]; then
    TRTEXEC="/usr/src/tensorrt/bin/trtexec"
else
    echo "ERROR: trtexec not found on PATH or /usr/src/tensorrt/bin/trtexec" >&2
    exit 1
fi

mkdir -p "$(dirname "$ENGINE_PATH")"
"$TRTEXEC" \
    --onnx="$ONNX_PATH" \
    --saveEngine="$ENGINE_PATH" \
    --fp16 \
    --memPoolSize=workspace:1024M

ls -lh "$ENGINE_PATH"
sha256sum "$ENGINE_PATH"
