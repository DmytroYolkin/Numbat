#!/usr/bin/env bash
# Host: start base + camera + web teleop in container numbat43-drivers (detached).
set -euo pipefail
ROOT=/home/agilex/recordings/yolo-bulk-43
LOGS=$ROOT/drivers-$(date +%Y-%m-%d_%H-%M-%S)
mkdir -p "$LOGS"
docker rm -f numbat43-drivers >/dev/null 2>&1 || true
docker run -d --name numbat43-drivers --network host -e ROS_DOMAIN_ID=2 \
  --user 1000:1000 --group-add 20 --group-add 44 --group-add 46 \
  --device /dev/ttyTHS0 --device /dev/bus/usb \
  -v /home/agilex/numbat_lab:/lab:ro -v "$LOGS":/logs \
  ros2-jazzy-limo-arm:20261126 bash /lab/drivers_inner.sh
echo "logs: $LOGS"
