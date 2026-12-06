#!/usr/bin/env bash
# #111 measurement: full-rate perception preset vs record_frames.sh (<= 1 Hz) on the same mock camera.
# Usage (dev container, workspace built and sourced): measure_capture.sh <synthetic|noise> [seconds] [out_dir]
set -euo pipefail
SOURCE="${1:-synthetic}"; SECONDS_REC="${2:-60}"; OUT="${3:-/tmp/numbat_111}"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
rm -rf "$OUT/$SOURCE"; mkdir -p "$OUT/$SOURCE"

CAM_ARGS=(-p rate_hz:=30.0 -p width:=640 -p height:=400)
if [[ "$SOURCE" == "noise" ]]; then
  python3 "$HERE/make_noise_frames.py" "$OUT/noise_frames" 30
  CAM_ARGS+=(-p source:=folder -p "path:=$OUT/noise_frames")
fi
"$(ros2 pkg prefix numbat_mock)/lib/numbat_mock/camera_replay" --ros-args "${CAM_ARGS[@]}" > "$OUT/$SOURCE/camera.log" 2>&1 &
CAM=$!
trap 'kill -INT $CAM 2>/dev/null; wait $CAM 2>/dev/null || true' EXIT
sleep 3

# Both recorders run at the same time on the same stream.
bash "$REPO/tools/record_perception.sh" --duration "$SECONDS_REC" --output "$OUT/$SOURCE/full" > "$OUT/$SOURCE/full.log" 2>&1 &
FULL=$!
bash "$REPO/tools/record_frames.sh" --duration "$SECONDS_REC" --output "$OUT/$SOURCE/frames" > "$OUT/$SOURCE/frames.log" 2>&1 &
FRAMES=$!
wait $FULL; wait $FRAMES
python3 "$HERE/analyse_bags.py" "$OUT/$SOURCE/full" "$OUT/$SOURCE/frames" --label "$SOURCE" --json "$OUT/$SOURCE/result.json"
grep -h "frame_capture stats" "$OUT/$SOURCE/frames.log" | tail -1 || true
