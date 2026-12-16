#!/usr/bin/env bash
# One-command Jetson bring-up for live SLAM + Nav2 + TensorRT FP16 YOLO-seg + AprilTag dashboard.
# Assumes `numbat-drivers` (ROS_DOMAIN_ID=2) is already running on the Jetson.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/home/agilex/numbat_models}"
ONNX_NAME="yolo26n-seg-opt_480x640_std.onnx"
ONNX_PATH="$MODEL_DIR/$ONNX_NAME"
ENGINE_PATH="$MODEL_DIR/yolo26n-seg-opt_480x640_fp16.engine"
ONNX_URL="https://github.com/DmytroYolkin/Numbat/releases/download/yolo26n-seg-v1/$ONNX_NAME"
LOG_DIR="/home/agilex/friday-logs/live-dash"
TRT_PORT=8895

# Hardware wall-normal calibration (16 Dec). Never change the orientation
# of incoming scans underneath a frozen map. Legacy snapshots used 0°.
if [[ -n "${NUMBAT_RESUME_DIR:-}" ]]; then
  NUMBAT_SCAN_YAW_DEG="$(python3 -c 'import json,sys; print(float(json.load(open(sys.argv[1])).get("scan_yaw_deg", 0.0)))' "$NUMBAT_RESUME_DIR/state.json")"
fi
export NUMBAT_SCAN_YAW_DEG="${NUMBAT_SCAN_YAW_DEG:--9.3}"
python3 -c 'import os,sys; yaw=float(os.environ["NUMBAT_SCAN_YAW_DEG"]); sys.exit(0 if -180 <= yaw <= 180 else "Invalid scan yaw")'
echo "[jetson_up] Scan yaw correction: $NUMBAT_SCAN_YAW_DEG degrees"

mkdir -p "$MODEL_DIR" "$LOG_DIR"

if [[ ! -f "$ONNX_PATH" ]]; then
  echo "[jetson_up] Downloading $ONNX_NAME..."
  curl -fsSL "$ONNX_URL" -o "$ONNX_PATH"
fi

# Build TensorRT FP16 engine once on the Jetson host if trtexec is available
if [[ ! -f "$ENGINE_PATH" ]]; then
  if command -v trtexec >/dev/null 2>&1 || [[ -x /usr/src/tensorrt/bin/trtexec ]]; then
    echo "[jetson_up] Building TensorRT FP16 engine (one-time ~60s)..."
    bash "$REPO_ROOT/tools/build_trt_engine.sh" "$ONNX_PATH" "$ENGINE_PATH"
  else
    echo "[jetson_up] trtexec not found; will fall back to CPU ONNX inside container."
  fi
fi

# Start host-side GPU TensorRT YOLO HTTP server if engine + tensorrt Python are available
USE_TRT=0
pkill -f "jetson_yolo_trt_server.py" >/dev/null 2>&1 || true
if [[ -f "$ENGINE_PATH" ]] && python3 -c "import tensorrt, torch, cv2" >/dev/null 2>&1; then
  echo "[jetson_up] Starting TensorRT FP16 YOLO server on 127.0.0.1:$TRT_PORT..."
  nohup python3 -u "$REPO_ROOT/tools/live_nav/jetson_yolo_trt_server.py" \
    --engine "$ENGINE_PATH" --port "$TRT_PORT" > "$LOG_DIR/yolo_trt.log" 2>&1 &
  for _ in $(seq 1 20); do
    if curl -fsS "http://127.0.0.1:$TRT_PORT/health" >/dev/null 2>&1; then
      USE_TRT=1
      echo "[jetson_up] TensorRT FP16 YOLO server healthy!"
      break
    fi
    sleep 0.5
  done
fi

docker rm -f numbat-nav-live >/dev/null 2>&1 || true

DASH_EXTRA=""
OBJ_CMD=""
if [[ "$USE_TRT" == "1" ]]; then
  DASH_EXTRA="--yolo-trt-url http://127.0.0.1:$TRT_PORT/infer"
  OBJ_CMD="echo '[jetson_up] Using host TensorRT FP16 YOLO HTTP server'"
else
  echo "[jetson_up] Falling back to container 480x640 CPU ONNX (objects_on_map.launch.py)..."
  OBJ_CMD="ros2 launch numbat_target_memory objects_on_map.launch.py backend:=onnx weights:=$ONNX_PATH rviz:=false > \$LOG/objects.log 2>&1 &"
fi

# IMPORTANT: set ONLY ROS_DOMAIN_ID=2 (do NOT set RMW_IMPLEMENTATION=rmw_cyclonedds_cpp)
docker run -d --name numbat-nav-live --network host \
  -e NUMBAT_RESUME_DIR -e NUMBAT_SCAN_YAW_DEG -e ROS_DOMAIN_ID=2 -e ROS_LOG_DIR=/home/agilex/friday-logs/ros \
  -v /home/agilex:/home/agilex \
  limo-lab:jazzy-cam bash -lc "
    source /opt/ros/jazzy/setup.bash
    source /home/agilex/numbat_build/nav/install/setup.bash
    export PYTHONPATH=/home/agilex/numbat_build/pydeps:/home/agilex/Numbat/config:\${PYTHONPATH:-}
    cd '$REPO_ROOT'
    LOG='$LOG_DIR'
    python3 -u tools/live_nav/imu_odom_relay.py > \$LOG/imu_odom.log 2>&1 &
    python3 -u tools/live_nav/scan_relay_fixed.py > \$LOG/scan_relay.log 2>&1 &
    $OBJ_CMD
    sleep 2
    exec python3 -u tools/live_nav/numbat_live_dashboard.py \
      --port 8888 --tag-size-m 0.050 $DASH_EXTRA > \$LOG/dash.log 2>&1
  "

echo "[jetson_up] numbat-nav-live started! Open http://$(hostname -I | awk '{print $1}'):8888"
