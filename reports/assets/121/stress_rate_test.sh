#!/usr/bin/env bash
# #121: run the arm-driver rate test N times while BUSY CPU-bound processes compete for the CPUs.
# Start the container with a small CPU quota to mimic a shared 2-vCPU runner, e.g.
#   docker run --cpus=2 ... bash stress_rate_test.sh <test_file> 20 4
# Prints one line per run and a pass count.
set -uo pipefail
TEST_FILE="$1"; RUNS="${2:-20}"; BUSY="${3:-4}"
PIDS=()
for _ in $(seq 1 "$BUSY"); do python3 -c "while True: pass" & PIDS+=($!); done
trap 'kill "${PIDS[@]}" 2>/dev/null' EXIT
pass=0
for i in $(seq 1 "$RUNS"); do
  out=$(python3 -m pytest -q -s -p no:cacheprovider "$TEST_FILE::test_joint_read_loop_rate_and_guarded_command" 2>&1)
  rc=$?
  rate=$(grep -o "observed rate: .*Hz" <<<"$out" | head -1)
  why=$(grep -E "^E  +(assert|AssertionError)" <<<"$out" | head -1)
  [[ $rc -eq 0 ]] && pass=$((pass + 1))
  echo "run $i: rc=$rc ${rate:-} ${why:-}"
done
echo "PASSED $pass / $RUNS (busy processes: $BUSY, nproc: $(nproc))"
