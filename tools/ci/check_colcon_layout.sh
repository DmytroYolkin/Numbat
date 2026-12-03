#!/bin/bash
# The repo is cloned into <ws>/src on the robot. colcon must find packages only in ros2_ws/src;
# every other top-level folder carries COLCON_IGNORE (#1). Run from the colcon workspace root.
set -euo pipefail
repo_rel="${1:-src/numbat}"
bad=$(colcon list --paths-only 2>/dev/null | grep -v "^${repo_rel}/ros2_ws/src/" || true)
if [ -n "$bad" ]; then
  echo "::error::colcon found packages outside ${repo_rel}/ros2_ws/src (add COLCON_IGNORE):"
  echo "$bad"
  exit 1
fi
echo "colcon layout OK: $(colcon list --names-only 2>/dev/null | wc -l) package(s), all under ${repo_rel}/ros2_ws/src"
