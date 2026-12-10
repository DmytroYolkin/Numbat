#!/usr/bin/env bash
# Robot host: open a shell (or run one command) in a lab image with the Numbat workspace built and sourced (#208).
#
#   tools/friday/robot_shell.sh setup        # once: build both workspaces, install Python deps, check imports
#   tools/friday/robot_shell.sh nav  [CMD…]  # limo-lab:jazzy-cam  — Nav2, SLAM, objects, YOLO capture, wrist usb_cam
#   tools/friday/robot_shell.sh arm  [CMD…]  # ros2-jazzy-limo-arm — recording_arm (pymycobot, /dev/ttyACM0),
#                                            # run_session.py, arm_jog.py
#
# The lab images split the packages (EC-06, reports/19): Nav2 / slam_toolbox / usb_cam are only in
# limo-lab:jazzy-cam, pymycobot only in ros2-jazzy-limo-arm. Each image gets its own colcon build
# (~/numbat_build/<role>, same layout as #60: build, then source). Python deps that the images lack
# (onnxruntime, jsonschema) go to ~/numbat_build/pydeps. Home is mounted at the same path, so ~/recordings,
# ~/numbat_models and ~/friday-logs mean the same inside and outside. Host network: every container and the
# drivers container share ROS_DOMAIN_ID. Options: --build (rebuild first), --dry-run (print docker run).
set -euo pipefail
: "${ROS_DOMAIN_ID:?export ROS_DOMAIN_ID=<robot id> first (G-15)}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NAV_IMAGE="${NAV_IMAGE:-limo-lab:jazzy-cam}"
ARM_IMAGE="${ARM_IMAGE:-ros2-jazzy-limo-arm:20261126}"
ARM_DEV="${ARM_DEV:-/dev/ttyACM0}"
BUILD_ROOT="${BUILD_ROOT:-$HOME/numbat_build}"
PYDEPS="$BUILD_ROOT/pydeps"
BUILD=0; DRY=0

[[ $# -gt 0 ]] || { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
ROLE="$1"; shift
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build) BUILD=1; shift ;;
    --dry-run) DRY=1; shift ;;
    *) break ;;
  esac
done

if [[ "$ROLE" == setup ]]; then
  # --no-deps: onnxruntime would pull numpy 2 into PYTHONPATH and shadow the image numpy that cv_bridge needs
  "$0" nav --build bash -c 'python3 -c "import jsonschema" 2>/dev/null || python3 -m pip install -q --target "$PYDEPS" jsonschema
    python3 -c "import onnxruntime" 2>/dev/null \
      || python3 -m pip install -q --target "$PYDEPS" --no-deps onnxruntime flatbuffers
    python3 tools/friday/robot_check.py nav' || true
  "$0" arm --build python3 tools/friday/robot_check.py arm || true
  echo "setup done: fix any FAIL above before the session (runbook §3)"
  exit 0
fi

case "$ROLE" in
  nav) IMAGE="$NAV_IMAGE"; NAME="numbat-nav-$$"
       DEVS=(); for d in /dev/video*; do [[ -e "$d" ]] && DEVS+=(--device "$d"); done
       [[ -d /dev/v4l ]] && DEVS+=(-v /dev/v4l:/dev/v4l:ro) ;;
  arm) IMAGE="$ARM_IMAGE"; NAME="numbat-arm-$$"
       DEVS=(); [[ -e "$ARM_DEV" ]] && DEVS+=(--device "$ARM_DEV") || echo "warning: $ARM_DEV not found (arm power / USB?)" >&2 ;;
  *) echo "role must be setup, nav or arm" >&2; exit 2 ;;
esac
WS="$BUILD_ROOT/$ROLE"
mkdir -p "$WS" "$PYDEPS" "$HOME/recordings" "$HOME/friday-logs" "$HOME/numbat_models"
MOUNTS=(-v "$HOME:$HOME")
[[ "$REPO/" == "$HOME/"* ]] || MOUNTS+=(-v "$REPO:$REPO")
TTY=(-i); [[ -t 0 && -t 1 ]] && TTY=(-it)
[[ $# -gt 0 ]] || set -- bash

INNER='set -e
source /opt/ros/jazzy/setup.bash
cd "$WS"
if [[ "$BUILD" == 1 || ! -f install/setup.bash ]]; then
  echo "[robot_shell] colcon build in $WS (first time ~1-3 min)"
  colcon build --symlink-install --base-paths "$REPO" --event-handlers console_direct- > build.log 2>&1 \
    || { tail -30 build.log; echo "[robot_shell] build FAILED, see $WS/build.log"; exit 1; }
fi
source install/setup.bash
export PYTHONPATH="$PYDEPS:$REPO/config:${PYTHONPATH:-}"
cd "$REPO"
exec "$@"'

CMD=(docker run --rm "${TTY[@]}" --name "$NAME" --network host --ipc host
  -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" -e HOME="$HOME" -e ROS_LOG_DIR="$HOME/friday-logs/ros"
  -e WS="$WS" -e REPO="$REPO" -e PYDEPS="$PYDEPS" -e BUILD="$BUILD"
  --user "$(id -u):$(id -g)" --group-add 20 --group-add 44 --group-add 46
  "${DEVS[@]}" "${MOUNTS[@]}" "$IMAGE" bash -c "$INNER" robot_shell "$@")
if [[ "$DRY" -eq 1 ]]; then printf '%q ' "${CMD[@]}"; echo; exit 0; fi
exec "${CMD[@]}"
