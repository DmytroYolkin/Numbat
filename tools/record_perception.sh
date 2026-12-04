#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname "$0")/bag_presets.sh" perception "$@"
