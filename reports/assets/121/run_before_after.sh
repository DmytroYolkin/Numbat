#!/usr/bin/env bash
# #121: stress-run the original (before) or fixed (after) rate test inside the dev container.
# Usage: run_before_after.sh <before|after> [runs] [busy]. The "before" test runs from a copy in
# /tmp/b (inside the container), laid out like the repo so its conftest finds config/.
REPO=/group/ws/src/numbat
HERE="$REPO/reports/assets/121"
source /group/ws/install/setup.bash  # before set -u: setup.bash reads unset variables
set -uo pipefail
if [[ "$1" == "before" ]]; then
  T=/tmp/b/ros2_ws/src/numbat_arm_driver/test
  mkdir -p "$T"
  ln -sfn "$REPO/config" /tmp/b/config
  cp "$REPO/ros2_ws/src/numbat_arm_driver/test/conftest.py" "$T/"
  cp "$HERE/test_node_before.py.txt" "$T/test_before_121.py"
  cd "$T" && bash "$HERE/stress_rate_test.sh" test_before_121.py "${2:-20}" "${3:-4}"
else
  cd "$REPO/ros2_ws/src/numbat_arm_driver/test" && bash "$HERE/stress_rate_test.sh" test_node.py "${2:-20}" "${3:-4}"
fi
