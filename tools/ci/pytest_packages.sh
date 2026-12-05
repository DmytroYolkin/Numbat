#!/bin/bash
# Run pytest for each Python package of the repo (CPU only). Inside the dev container this uses the
# Jazzy apt libraries (python3-yaml, python3-jsonschema, numpy, matplotlib), i.e. what the robot has.
# vla/ is tested in its own pinned environment (#15), not here, except vla/policy (stdlib + numpy: the
# IPC protocol the ROS adapter imports, #55).
set -uo pipefail
cd "$(dirname "$0")/../.."
status=0
ran=0
for dir in config bench laptop perception perception/detection_eval vla/policy tools; do
  # only folders with real test files (stale __pycache__ from other branches does not count)
  [ -n "$(find "$dir/tests" -maxdepth 2 -name 'test_*.py' -print -quit 2>/dev/null)" ] || continue
  if [ -f "$dir/pyproject.toml" ]; then
    pip install -q --no-build-isolation -e "$dir" || { echo "::error::pip install $dir failed"; status=1; continue; }
  fi
  echo "::group::pytest $dir"
  python3 -m pytest -q -p no:cacheprovider "$dir/tests" || status=1
  echo "::endgroup::"
  ran=$((ran + 1))
done
echo "pytest ran for $ran package(s); exit $status"
exit $status
