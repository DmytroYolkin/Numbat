#!/usr/bin/env bash
# Runs INSIDE the container: limo_base + DaBai + web teleop. Logs to /logs.
export ROS_HOME=/tmp/ros ROS_LOG_DIR=/tmp/ros-log
cd /tmp
ros2 launch limo_base limo_base.launch.py > /logs/limo_base.log 2>&1 &
ros2 launch orbbec_camera dabai.launch.py camera_name:=camera depth_registration:=true color_fps:=15 depth_fps:=15 enable_ir:=false enable_point_cloud:=false > /logs/camera.log 2>&1 &
python3 -u /lab/web_teleop.py > /logs/web_teleop.log 2>&1 &
stop_all() { kill -INT $(jobs -p) 2>/dev/null; sleep 3; kill $(jobs -p) 2>/dev/null; }
trap 'stop_all; exit 0' INT TERM
wait -n
echo "$(date) a driver process exited; stopping all" >> /logs/drivers.log
stop_all
