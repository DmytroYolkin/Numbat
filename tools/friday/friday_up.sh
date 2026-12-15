#!/usr/bin/env bash
# One-command bring-up for the Friday 2026-12-11 robot session (#208). Runs on the robot in robot_shell.sh nav
# (lab image, workspace built and sourced); the LIMO drivers run in their own container (drivers_up.sh).
#
#   tools/friday/friday_up.sh map                      # SLAM + web remote with the live map (stage 1)
#   tools/friday/friday_up.sh nav maps/arena_2026-12-11.yaml --initial-pose 0.4,0.4,0
#                                                      # Nav2 on the saved map + objects on the map + web remote
#   add --mock to run the same on numbat_mock at home (no drivers, no robot)
#
# Every process logs to $LOG_DIR; Ctrl-C stops all of them. The web remote forwards Nav2 (cmd_vel_auto)
# only while no operator command is live, under its own caps and E-STOP (#205).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MOCK=0; STAGE=""; MAP_YAML=""; PORT=8888; INITIAL_POSE=""; OBJECTS=1; RVIZ=false
BACKEND=onnx; WEIGHTS=""   # auto-selects yolo26n-seg-opt_480x640_std.onnx -> _640_std.onnx -> yolo11n-seg-b1.onnx
LASER="0.10 0.0 0.16 0.0"; CAMERA="0.10 0.0 0.174 0.0 -0.038 0.0"; SCAN_IN=/limo_cobot_3363/scan
LOG_DIR="${LOG_DIR:-$HOME/friday-logs/$(date +%Y-%m-%d_%H-%M-%S)}"
DRY_RUN=0

usage() {
  sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
  cat <<'EOF'
Options:
  --mock                     numbat_mock base, LiDAR and camera instead of the robot
  --initial-pose X,Y,YAW     nav: publish /initialpose (map frame, m, rad) once AMCL is up
  --backend B --weights W    nav: yolo_seg backend and weights (default onnx, prefers yolo26n-seg-opt_480x640_std.onnx)
  --no-objects               nav: skip YOLO + target memory
  --rviz                     also start RViz (needs a display)
  --laser "X Y Z YAW"        robot: base_link -> laser (measure on the robot)
  --camera "X Y Z R P Y"     robot: base_link -> camera_link
  --scan-in TOPIC            robot: driver scan topic ('' if the driver already publishes /scan in frame laser)
  --port N                   web remote port (default 8888)
  --dry-run                  print the commands only
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mock) MOCK=1 ;;
    --initial-pose) INITIAL_POSE="$2"; shift ;;
    --backend) BACKEND="$2"; shift ;;
    --weights) WEIGHTS="$2"; shift ;;
    --no-objects) OBJECTS=0 ;;
    --rviz) RVIZ=true ;;
    --laser) LASER="$2"; shift ;;
    --camera) CAMERA="$2"; shift ;;
    --scan-in) SCAN_IN="$2"; shift ;;
    --port) PORT="$2"; shift ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    map) STAGE=map ;;
    nav) STAGE=nav; MAP_YAML="${2:-}"; [[ -n "$MAP_YAML" ]] && shift ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
[[ -n "$STAGE" ]] || { usage >&2; exit 2; }
if [[ "$STAGE" == nav ]]; then
  [[ -n "$MAP_YAML" ]] || { echo "nav needs a map yaml (tools: ros2 run numbat_nav save_map NAME)" >&2; exit 2; }
  MAP_YAML="$(cd "$(dirname "$MAP_YAML")" && pwd)/$(basename "$MAP_YAML")"
  [[ -f "$MAP_YAML" ]] || { echo "map not found: $MAP_YAML" >&2; exit 2; }
fi
if [[ "$MOCK" -eq 0 && "${ROS_DOMAIN_ID:-0}" =~ ^0*$ ]]; then
  echo "error: ROS_DOMAIN_ID is ${ROS_DOMAIN_ID:-unset}; export the robot's ID (G-15)" >&2; exit 2
fi
if [[ -z "$WEIGHTS" ]]; then
  for cand in \
    "$HOME/numbat_models/yolo26n-seg-opt_480x640_std.onnx" \
    "$HOME/numbat_models/yolo26n-seg-opt_640_std.onnx" \
    "$HOME/numbat_models/yolo11n-seg-b1.onnx"; do
    if [[ -f "$cand" ]]; then
      WEIGHTS="$cand"
      break
    fi
  done
  [[ -n "$WEIGHTS" ]] || WEIGHTS="$HOME/numbat_models/yolo26n-seg-opt_480x640_std.onnx"
fi
if [[ "$MOCK" -eq 1 && "$OBJECTS" -eq 1 && "$BACKEND" != mock && ! -f "$WEIGHTS" ]]; then
  BACKEND=mock   # home test without the model file
fi

mkdir -p "$LOG_DIR"
PIDS=(); WATCH=()
start() {  # start NAME CMD...   (long-running: its exit stops the bring-up)
  local name="$1"; shift
  echo "[friday_up] $name: $*" | tee -a "$LOG_DIR/commands.txt"
  [[ "$DRY_RUN" -eq 1 ]] && return 0
  setsid "$@" > "$LOG_DIR/$name.log" 2>&1 &
  PIDS+=($!)
  [[ "$name" == initial_pose ]] || WATCH+=($!)
}
stop_all() {
  [[ ${#PIDS[@]} -eq 0 ]] && return 0
  echo "[friday_up] stopping ${#PIDS[@]} processes"
  for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null || true; done
  for _ in $(seq 1 20); do
    local alive=0; for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [[ $alive -eq 0 ]] && break; sleep 0.5
  done
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null || true; done
  PIDS=()
}
trap 'stop_all; exit 0' INT TERM
trap 'stop_all' EXIT

# --- robot frames (the drivers publish odom -> base_link only) or the mock robot -----------------------
if [[ "$MOCK" -eq 0 ]]; then
  start frames ros2 launch numbat_nav robot_frames.launch.py laser_xyz_yaw:="$LASER" camera_xyz_rpy:="$CAMERA" \
    scan_in:="$SCAN_IN"
elif [[ "$STAGE" == nav ]]; then
  start mock_base ros2 run numbat_mock mock_base --ros-args -p publish_map_to_odom:=false \
    -p start_x:=0.5 -p start_y:=0.5
  # the simulated LiDAR sees the mock world (3 x 3 m arena, origin at its corner); pass that same yaml as the
  # nav map for a home test, or a SLAM map saved from the mock map stage plus a matching --initial-pose
  start mock_scan ros2 run numbat_mock mock_scan --ros-args -p start_x:=0.5 -p start_y:=0.5 \
    -p world_yaml:="$(ros2 pkg prefix numbat_mock)/share/numbat_mock/config/worlds/arena_3x3.yaml"
  [[ "$OBJECTS" -eq 1 ]] && start mock_camera ros2 run numbat_mock camera_replay
  [[ -z "$INITIAL_POSE" ]] && INITIAL_POSE="0.5,0.5,0"
fi

# --- stage ---------------------------------------------------------------------------------------------
if [[ "$STAGE" == map ]]; then
  start slam ros2 launch numbat_nav slam.launch.py mock:=$([[ $MOCK -eq 1 ]] && echo true || echo false)
  start web_teleop python3 -u "$REPO/tools/capture43/web_teleop.py" --map --port "$PORT"
  NEXT="drive the whole arena slowly, then: ros2 run numbat_nav save_map arena_$(date +%Y-%m-%d)"
else
  start nav2 ros2 launch numbat_nav nav2.launch.py map:="$MAP_YAML" odom_topic:=/odom cmd_vel_out:=cmd_vel_auto
  if [[ "$OBJECTS" -eq 1 ]]; then
    start objects ros2 launch numbat_target_memory objects_on_map.launch.py backend:="$BACKEND" \
      weights:="$WEIGHTS" rviz:="$RVIZ"
  fi
  MARKERS=(); [[ "$OBJECTS" -eq 1 ]] && MARKERS=(--markers targets/markers)
  start web_teleop python3 -u "$REPO/tools/capture43/web_teleop.py" --map --auto-topic /cmd_vel_auto "${MARKERS[@]}" \
    --port "$PORT"
  if [[ -n "$INITIAL_POSE" ]]; then
    IFS=, read -r IX IY IYAW <<< "$INITIAL_POSE"
    QZ=$(python3 -c "import math; print(math.sin($IYAW / 2))"); QW=$(python3 -c "import math; print(math.cos($IYAW / 2))")
    POSE="{header: {frame_id: map}, pose: {pose: {position: {x: $IX, y: $IY}, orientation: {z: $QZ, w: $QW}},
      covariance: [0.04,0,0,0,0,0, 0,0.04,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,0,0,0,0,0.03]}}"
    # AMCL listens once it is active; repeat a few times so a slow start does not miss it
    start initial_pose bash -c "sleep 8; for i in 1 2 3; do ros2 topic pub --once /initialpose \
      geometry_msgs/msg/PoseWithCovarianceStamped '$POSE'; sleep 3; done"
  fi
  NEXT="goals: tick \"click = Nav2 goal\" on the web map, or tools/capture_yolo/capture_yolo.py start --mode auto|teleop ..."
fi
[[ "$RVIZ" == true && "$STAGE" == map ]] && start rviz rviz2 -d \
  "$(ros2 pkg prefix numbat_target_memory)/share/numbat_target_memory/rviz/numbat_map.rviz"

[[ "$DRY_RUN" -eq 1 ]] && exit 0
echo "[friday_up] $STAGE up ($([[ $MOCK -eq 1 ]] && echo mock || echo robot)); logs: $LOG_DIR"
echo "[friday_up] web remote: http://<robot-ip>:$PORT   next: $NEXT"
echo "[friday_up] Ctrl-C stops everything"
# exit (and stop the rest) as soon as any process ends, so a dead driver is never silent
wait -n "${WATCH[@]}" || true
for p in "${WATCH[@]}"; do kill -0 "$p" 2>/dev/null || echo "[friday_up] a process exited; see $LOG_DIR"; done
