#!/usr/bin/env bash
# Launch the local ROS 2 Jazzy hardware-in-the-loop simulator + live_nav dashboard in Docker.
# Usage:
#   bash tools/live_nav/sim_up.sh          # interactive UI at http://localhost:8888 (Ctrl-C stops)
#   bash tools/live_nav/sim_up.sh --e2e    # build (if needed), run all 5 automated E2E tests, and exit
#   REBUILD=1 bash tools/live_nav/sim_up.sh --e2e
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODE="interactive"
if [[ "${1:-}" == "--e2e" ]]; then
  MODE="e2e"
fi

echo "[sim_up] Checking / building numbat_interfaces, numbat_nav, numbat_station_align, numbat_mock in numbat_sim_ws..."
docker run --rm \
  -e "REBUILD=${REBUILD:-0}" \
  -v "$REPO_ROOT:/repo:ro" \
  -v numbat_sim_ws:/ws \
  numbat-dev:jazzy bash -lc '
    set -e
    if [[ -f /ws/install/setup.bash && "${REBUILD:-0}" != "1" ]]; then
      echo "[sim_up] Using cached /ws/install (set REBUILD=1 to force rebuild)"
      exit 0
    fi
    source /opt/ros/jazzy/setup.bash
    mkdir -p /ws/src
    for pkg in numbat_interfaces numbat_nav numbat_station_align numbat_mock; do
      rm -rf "/ws/src/$pkg"
      cp -r "/repo/ros2_ws/src/$pkg" "/ws/src/$pkg"
    done
    cd /ws
    colcon build --packages-select numbat_interfaces numbat_nav numbat_station_align numbat_mock --symlink-install
  '

docker rm -f numbat-sim-test >/dev/null 2>&1 || true

INNER_CMD='
  set -e
  source /opt/ros/jazzy/setup.bash
  source /ws/install/setup.bash
  export PYTHONPATH=/repo/config:${PYTHONPATH:-}
  LOG=/home/agilex/friday-logs/live-dash
  mkdir -p "$LOG"

  python3 -u /repo/tools/live_nav/sim_limo_arena.py > "$LOG/sim.log" 2>&1 &
  ros2 launch numbat_nav robot_frames.launch.py \
    laser_xyz_yaw:="0.10 0.0 0.16 0.0" \
    camera_xyz_rpy:="0.10 0.0 0.174 0.0 -0.038 0.0" \
    scan_in:=/unused_scan_topic > "$LOG/frames.log" 2>&1 &
  python3 -u /repo/tools/live_nav/scan_relay_fixed.py > "$LOG/scan_relay.log" 2>&1 &
  ros2 launch numbat_nav nav2.launch.py launch_localization:=false \
    map:=/ws/install/numbat_nav/share/numbat_nav/maps/test_arena.yaml \
    odom_topic:=/odom cmd_vel_out:=cmd_vel_auto > "$LOG/nav2.log" 2>&1 &
  sleep 5
  python3 -u /repo/tools/live_nav/numbat_live_dashboard.py \
    --port 8888 --tag-size-m 0.050 \
    --slam-params /repo/tools/live_nav/slam_clean.yaml \
    --frozen-loc /repo/tools/live_nav/frozen_loc.launch.py \
    --log-dir "$LOG" > "$LOG/dash.log" 2>&1 &
'

if [[ "$MODE" == "e2e" ]]; then
  echo "[sim_up] Running 9-test automated E2E stress suite..."
  docker run --rm --name numbat-sim-test \
    -v "$REPO_ROOT:/repo:ro" \
    -v numbat_sim_ws:/ws \
    -v /tmp:/tmp_host \
    numbat-dev:jazzy bash -lc "$INNER_CMD
      set +e
      python3 -u /repo/tools/live_nav/run_sim_e2e.py
      rc=\$?
      cp -f /tmp/sim_verify_map.png /tmp/sim_verify_frame.jpg /tmp/sim_verify_overview.png /tmp_host/ 2>/dev/null || true
      if [[ \$rc -ne 0 ]]; then
        for f in sim frames scan_relay slam loc nav2 dash; do
          echo \"=== \$f.log (last 25 lines) ===\"
          tail -n 25 \"/home/agilex/friday-logs/live-dash/\$f.log\" 2>/dev/null || true
        done
      fi
      exit \$rc
    "
else
  echo "[sim_up] Starting interactive simulator at http://localhost:8888 (Ctrl-C to stop)..."
  docker run --rm -it --name numbat-sim-test -p 8888:8888 \
    -v "$REPO_ROOT:/repo:ro" \
    -v numbat_sim_ws:/ws \
    numbat-dev:jazzy bash -lc "$INNER_CMD
      echo 'Dashboard ready at http://localhost:8888'
      wait
    "
fi
