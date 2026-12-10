#!/usr/bin/env bash
# Robot host: start the LIMO drivers for the Friday session (#208) in container numbat-drivers (detached):
# limo_base, YDLidar, DaBai (depth registered, 15 fps). No web teleop here: friday_up.sh runs the web remote
# (with the live map and Nav2 forwarding). Based on tools/capture43/drivers_up.sh (#43) + EC-06 LiDAR mapping.
#   ROS_DOMAIN_ID=<robot id> tools/friday/drivers_up.sh      # logs: ~/recordings/friday/drivers-<time>/
set -euo pipefail
: "${ROS_DOMAIN_ID:?export ROS_DOMAIN_ID=<robot id> first (G-15)}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${DRIVERS_IMAGE:-ros2-jazzy-limo-arm:20261126}"
LIDAR_DEV="${LIDAR_DEV:-/dev/ttyUSB0}"
LOGS="$HOME/recordings/friday/drivers-$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOGS"
[[ -e "$LIDAR_DEV" ]] || { echo "LiDAR device $LIDAR_DEV not found (ls /dev/ttyUSB*; set LIDAR_DEV=...)" >&2; exit 2; }
docker rm -f numbat-drivers >/dev/null 2>&1 || true
docker run -d --name numbat-drivers --network host -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" \
  --user 1000:1000 --group-add 20 --group-add 44 --group-add 46 \
  --device /dev/ttyTHS0 --device "$LIDAR_DEV":/dev/ydlidar --device /dev/bus/usb \
  -v "$HERE":/friday:ro -v "$LOGS":/logs \
  "$IMAGE" bash /friday/drivers_inner.sh
echo "logs: $LOGS"
echo "check: ros2 topic hz /odom (~50 Hz), /limo_cobot_3363/scan (6-12 Hz), /camera/color/image_raw (~15 Hz)"
