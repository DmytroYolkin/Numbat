#!/usr/bin/env bash
# One-command lab bring-up for Numbat (#10): pull, build, source, launch layer (no sudo).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DO_PULL=1
DO_BUILD=1
STRICT_PULL=0
DRY_RUN=0
SCENARIO="nominal"
WS_OVERRIDE=""
LAYER=""

usage() {
  cat <<'EOF'
Usage: tools/lab_up.sh [OPTIONS] <layer>

One-command bring-up (no sudo): pull, colcon build, source, and launch <layer>.

Layers:
  mock               Build and launch numbat_mock (mock_robot.launch.py)
  arm                Build and run numbat_arm_driver (arm_driver node)
  record_nav         Run tools/record_nav.sh (forwards extra args after --)
  record_perception  Run tools/record_perception.sh
  record_vla         Run tools/record_vla.sh
  drivers|localization|nav|perception|control
                     Robot mission layers (fail closed until their launch PRs land)

Options:
  --no-pull          Skip git pull --ff-only
  --no-build         Skip colcon build
  --strict-pull      Fail if git pull cannot fast-forward or tree is dirty
  --dry-run          Print planned commands without executing
  --ws PATH          Override colcon workspace root (default: /group/ws or ros2_ws)
  --scenario NAME    Mock scenario for 'mock' layer (default: nominal)
  -h, --help         Show this help
EOF
}

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-pull) DO_PULL=0; shift ;;
    --no-build) DO_BUILD=0; shift ;;
    --strict-pull) STRICT_PULL=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --ws)
      [[ $# -ge 2 ]] || { echo "error: --ws requires a path" >&2; exit 2; }
      WS_OVERRIDE="$2"; shift 2 ;;
    --scenario)
      [[ $# -ge 2 ]] || { echo "error: --scenario requires a name" >&2; exit 2; }
      SCENARIO="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -*) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    *)
      if [[ -z "$LAYER" ]]; then
        LAYER="$1"; shift
      else
        EXTRA_ARGS+=("$1"); shift
      fi ;;
  esac
done

if [[ -z "$LAYER" ]]; then
  echo "error: missing <layer>" >&2
  usage >&2
  exit 2
fi

case "$LAYER" in
  record_nav) exec "$SCRIPT_DIR/record_nav.sh" "${EXTRA_ARGS[@]}" ;;
  record_perception) exec "$SCRIPT_DIR/record_perception.sh" "${EXTRA_ARGS[@]}" ;;
  record_vla) exec "$SCRIPT_DIR/record_vla.sh" "${EXTRA_ARGS[@]}" ;;
esac

resolve_ws() {
  if [[ -n "$WS_OVERRIDE" ]]; then
    echo "$WS_OVERRIDE"
  elif [[ -n "${NUMBAT_WS:-}" ]]; then
    echo "$NUMBAT_WS"
  elif [[ -d "/group/ws/src" ]]; then
    echo "/group/ws"
  else
    echo "$REPO_ROOT/ros2_ws"
  fi
}

WS_ROOT="$(resolve_ws)"
ROS_DISTRO_NAME="${ROS_DISTRO:-jazzy}"
ROS_SETUP="/opt/ros/${ROS_DISTRO_NAME}/setup.bash"

run_step() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

source_ros_setup() {
  local setup_file="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] source $setup_file"
    return 0
  fi
  if [[ ! -f "$setup_file" ]]; then
    echo "error: ROS setup file not found: $setup_file" >&2
    exit 1
  fi
  set +u
  # shellcheck disable=SC1090
  source "$setup_file"
  set -u
}

case "$LAYER" in
  mock)
    PKG="numbat_mock"
    LAUNCH_CMD=(ros2 launch numbat_mock mock_robot.launch.py "scenario:=${SCENARIO}")
    ;;
  arm)
    PKG="numbat_arm_driver"
    LAUNCH_CMD=(ros2 run numbat_arm_driver arm_driver)
    ;;
  drivers)
    echo "error: layer 'drivers' launch files are not implemented yet (tracked in #19 / #22)." >&2
    exit 1 ;;
  localization)
    echo "error: layer 'localization' launch files are not implemented yet (tracked in #32 / #33)." >&2
    exit 1 ;;
  nav)
    echo "error: layer 'nav' launch files are not implemented yet (tracked in #25)." >&2
    exit 1 ;;
  perception)
    echo "error: layer 'perception' launch files are not implemented yet (tracked in #41)." >&2
    exit 1 ;;
  control)
    echo "error: layer 'control' launch files are not implemented yet (tracked in #49 / #67)." >&2
    exit 1 ;;
  *)
    echo "error: unknown layer '$LAYER'" >&2
    usage >&2
    exit 2 ;;
esac

echo "lab_up: layer=$LAYER ws=$WS_ROOT ros_distro=$ROS_DISTRO_NAME ros_domain_id=${ROS_DOMAIN_ID:-0}"

if [[ "$DO_PULL" -eq 1 ]]; then
  if [[ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)" ]]; then
    if [[ "$STRICT_PULL" -eq 1 ]]; then
      echo "error: working tree is dirty and --strict-pull is set" >&2
      exit 1
    fi
    echo "lab_up: warning: working tree has local changes; skipping git pull" >&2
  else
    if ! run_step git -C "$REPO_ROOT" pull --ff-only; then
      if [[ "$STRICT_PULL" -eq 1 ]]; then
        exit 1
      fi
      echo "lab_up: warning: git pull --ff-only failed (offline?); continuing with local tree" >&2
    fi
  fi
fi

source_ros_setup "$ROS_SETUP"

if [[ "$DO_BUILD" -eq 1 ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] (cd $WS_ROOT && colcon build --packages-up-to $PKG)"
  else
    (cd "$WS_ROOT" && colcon build --packages-up-to "$PKG")
  fi
fi

source_ros_setup "$WS_ROOT/install/setup.bash"

if [[ "$DRY_RUN" -eq 1 ]]; then
  run_step "${LAUNCH_CMD[@]}" "${EXTRA_ARGS[@]}"
else
  exec "${LAUNCH_CMD[@]}" "${EXTRA_ARGS[@]}"
fi
