#!/usr/bin/env bash
# Rosbag2 recording presets for Numbat (#10): nav, perception, vla (MCAP + zstd_fast).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=tools/lab_common.sh
source "$SCRIPT_DIR/lab_common.sh"

usage() {
  cat <<'EOF'
Usage: tools/bag_presets.sh <nav|perception|vla> [OPTIONS]

Options:
  --output DIR       Output bag directory (default: <bag root>/numbat_<preset>_<ts>)
  --duration SEC     Stop recording cleanly after SEC seconds (SIGTERM)
  --storage TYPE     mcap (default) or sqlite3
  --max-rate HZ      perception only: record matching colour + depth + camera_info at most HZ
                     times per second (by capture stamp) instead of the full camera rate. Starts
                     numbat_capture.node (frame_capture) and records its /capture/* topics (#111).
                     tools/record_frames.sh = perception --max-rate 1.
  --max-pair-skew-ms MS
                     With --max-rate: largest colour/depth stamp difference kept as a pair
                     (default: the node's max_pair_skew_ms, 20 ms)
  --dry-run          Print the ros2 bag command without executing
  --list-topics      Print the preset's topic list (one per line) and exit
  --allow-default-domain
                     In the lab container, do not stop when ROS_DOMAIN_ID is unset or 0
  -h, --help         Show this help

Bag root: $NUMBAT_BAG_DIR if set; else /group/bags in the lab container (survives container
re-creation, visible from the host); else /tmp/numbat_bags (dev container, CI, laptop).
In the lab container ROS_DOMAIN_ID must be set and non-zero (G-15).
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

PRESET="$1"
if [[ "$PRESET" == "-h" || "$PRESET" == "--help" ]]; then
  usage
  exit 0
fi
shift

OUTPUT_DIR=""
DURATION=""
STORAGE="mcap"
DRY_RUN=0
LIST_TOPICS=0
ALLOW_DEFAULT_DOMAIN=0
MAX_RATE=""
MAX_PAIR_SKEW_MS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      [[ $# -ge 2 ]] || { echo "error: --output requires a directory" >&2; exit 2; }
      OUTPUT_DIR="$2"; shift 2 ;;
    --duration)
      [[ $# -ge 2 ]] || { echo "error: --duration requires seconds" >&2; exit 2; }
      DURATION="$2"; shift 2 ;;
    --storage)
      [[ $# -ge 2 ]] || { echo "error: --storage requires mcap or sqlite3" >&2; exit 2; }
      STORAGE="$2"; shift 2 ;;
    --max-rate)
      [[ $# -ge 2 ]] || { echo "error: --max-rate requires a rate in Hz" >&2; exit 2; }
      MAX_RATE="$2"; shift 2 ;;
    --max-pair-skew-ms)
      [[ $# -ge 2 ]] || { echo "error: --max-pair-skew-ms requires milliseconds" >&2; exit 2; }
      MAX_PAIR_SKEW_MS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --list-topics) LIST_TOPICS=1; shift ;;
    --allow-default-domain) ALLOW_DEFAULT_DOMAIN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PRESET" in
  nav)
    TOPICS=(
      /tf /tf_static /odom /odometry/filtered /imu /scan /amcl_pose /map
      /cmd_vel /cmd_vel_nav /cmd_vel_smoothed /battery_state /task_status
      /control_heartbeat /tag_detections
    ) ;;
  perception)
    TOPICS=(
      /camera/color/image_raw /camera/color/camera_info /camera/depth/image_raw
      /detections /targets /tf /tf_static /odom /task_status
    ) ;;
  vla)
    TOPICS=(
      /wrist_camera/image_raw
      /camera/color/image_raw /camera/color/camera_info
      /joint_states /action_chunks /interlock/base_stopped
      /tf /tf_static /task_status
    ) ;;
  *)
    echo "error: unknown preset '$PRESET' (expected: nav, perception, vla)" >&2
    exit 2 ;;
esac

positive_number() { [[ "$1" =~ ^[0-9]*\.?[0-9]+$ && ! "$1" =~ ^0*\.?0*$ ]]; }
CAPTURE_CMD=()
if [[ -n "$MAX_RATE" ]]; then
  [[ "$PRESET" == "perception" ]] || { echo "error: --max-rate is only for the perception preset" >&2; exit 2; }
  positive_number "$MAX_RATE" || { echo "error: --max-rate must be a positive number (Hz), got '$MAX_RATE'" >&2; exit 2; }
  # python3 -m, not ros2 run: ros2 run can leave its child running when it is signalled.
  CAPTURE_CMD=(python3 -m numbat_capture.node --ros-args -p "max_rate_hz:=$MAX_RATE")
  if [[ -n "$MAX_PAIR_SKEW_MS" ]]; then
    positive_number "$MAX_PAIR_SKEW_MS" || { echo "error: --max-pair-skew-ms must be a positive number" >&2; exit 2; }
    CAPTURE_CMD+=(-p "max_pair_skew_ms:=$MAX_PAIR_SKEW_MS")
  fi
  # Full-rate camera topics are replaced by the throttled, paired copies.
  KEPT=()
  for t in "${TOPICS[@]}"; do
    case "$t" in
      /camera/color/image_raw|/camera/color/camera_info|/camera/depth/image_raw) ;;
      *) KEPT+=("$t") ;;
    esac
  done
  TOPICS=(/capture/color/image_raw /capture/color/camera_info /capture/depth/image_raw "${KEPT[@]}")
elif [[ -n "$MAX_PAIR_SKEW_MS" ]]; then
  echo "error: --max-pair-skew-ms needs --max-rate" >&2
  exit 2
fi

if [[ "$LIST_TOPICS" -eq 1 ]]; then
  printf '%s\n' "${TOPICS[@]}"
  exit 0
fi

if numbat_in_lab; then
  numbat_require_domain_id "$ALLOW_DEFAULT_DOMAIN" "required in the lab container"
fi

if [[ -z "$OUTPUT_DIR" ]]; then
  BAG_ROOT="$(numbat_default_bag_root)"
  TS="$(date +%Y%m%d_%H%M%S)"
  OUTPUT_DIR="${BAG_ROOT}/numbat_${PRESET}_${TS}"
fi

case "$STORAGE" in
  mcap)
    STORAGE_ARGS=(--storage mcap --storage-preset-profile zstd_fast) ;;
  sqlite3)
    STORAGE_ARGS=(--storage sqlite3 --compression-mode file --compression-format zstd) ;;
  *)
    echo "error: unsupported storage '$STORAGE' (expected: mcap, sqlite3)" >&2
    exit 2 ;;
esac

CMD=(ros2 bag record -o "$OUTPUT_DIR" "${STORAGE_ARGS[@]}")
if [[ ! -t 0 || -n "$DURATION" ]]; then
  CMD+=(--disable-keyboard-controls)
fi
CMD+=(--topics "${TOPICS[@]}")

if [[ "$DRY_RUN" -eq 1 ]]; then
  if [[ ${#CAPTURE_CMD[@]} -gt 0 ]]; then
    printf '[dry-run] (background)'
    printf ' %q' "${CAPTURE_CMD[@]}"
    printf '
'
  fi
  if [[ -n "$DURATION" ]]; then
    printf '[dry-run] timeout --kill-after=5s --signal=TERM %ss' "$DURATION"
    printf ' %q' "${CMD[@]}"
    printf '\n'
  else
    printf '[dry-run]'
    printf ' %q' "${CMD[@]}"
    printf '\n'
  fi
  exit 0
fi

mkdir -p "$(dirname "$OUTPUT_DIR")"

if [[ ${#CAPTURE_CMD[@]} -gt 0 ]]; then
  "${CAPTURE_CMD[@]}" &
  CAPTURE_PID=$!
  stop_capture() {
    if kill -0 "$CAPTURE_PID" 2>/dev/null; then
      kill -INT "$CAPTURE_PID" 2>/dev/null || true  # SIGINT: the node logs its final stats
      for _ in $(seq 1 50); do kill -0 "$CAPTURE_PID" 2>/dev/null || break; sleep 0.1; done
      kill -KILL "$CAPTURE_PID" 2>/dev/null || true
    fi
    wait "$CAPTURE_PID" 2>/dev/null || true
  }
  trap stop_capture EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  # Record only once the node is up: a node that fails to start (package not built, bad
  # parameter) must not leave a bag without camera frames.
  ready=0
  for _ in $(seq 1 40); do
    if ! kill -0 "$CAPTURE_PID" 2>/dev/null; then
      echo "error: the numbat_capture frame_capture node exited; is the package built and sourced?" >&2
      exit 1
    fi
    if ros2 topic list 2>/dev/null | grep -qx /capture/color/image_raw; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "error: frame_capture did not advertise /capture/color/image_raw within 20 s" >&2
    exit 1
  fi
fi

if [[ -n "$DURATION" ]]; then
  set +e
  timeout --kill-after=5s --signal=TERM "${DURATION}s" "${CMD[@]}"
  rc=$?
  set -e
  # 124 = timeout expired cleanly after sending SIGTERM so ros2 bag flushes metadata
  if [[ "$rc" -eq 0 || "$rc" -eq 124 ]]; then
    exit 0
  fi
  exit "$rc"
elif [[ ${#CAPTURE_CMD[@]} -gt 0 ]]; then
  # Not exec: the EXIT trap must stop the capture node when recording ends.
  set +e
  "${CMD[@]}"
  rc=$?
  set -e
  exit "$rc"
else
  exec "${CMD[@]}"
fi
