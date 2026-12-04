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
else
  exec "${CMD[@]}"
fi
