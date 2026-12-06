#!/usr/bin/env bash
# Dataset frame capture (#111): perception preset with colour + depth + camera_info pairs at <= 1 Hz.
# Pass --max-rate HZ to change the rate; every other option is bag_presets.sh's.
set -euo pipefail
exec "$(dirname "$0")/bag_presets.sh" perception --max-rate 1 "$@"
