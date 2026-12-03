#!/bin/bash
# Source ROS 2 Jazzy and, if built, the Numbat workspace; then run the command.
set -e
source /opt/ros/jazzy/setup.bash
if [ -f /group/ws/install/setup.bash ]; then
  source /group/ws/install/setup.bash
fi
exec "$@"
