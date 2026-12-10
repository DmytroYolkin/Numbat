#!/usr/bin/env bash
# Runs INSIDE numbat-drivers: limo_base + YDLidar + DaBai. Logs to /logs; any driver exit stops all.
export ROS_HOME=/tmp/ros ROS_LOG_DIR=/tmp/ros-log
cd /tmp
# EC-06: the YDLidar launch lives in the LIMO bringup package and binds /dev/ydlidar (mapped by drivers_up.sh)
LIDAR_LAUNCH="${LIDAR_LAUNCH:-$(find /opt /root /home -path '*share*' -name lidar.launch.py 2>/dev/null | head -1)}"
echo "$(date) lidar launch: ${LIDAR_LAUNCH:-NOT FOUND}" >> /logs/drivers.log
ros2 launch limo_base limo_base.launch.py > /logs/limo_base.log 2>&1 &
[[ -n "$LIDAR_LAUNCH" ]] && ros2 launch "$LIDAR_LAUNCH" > /logs/lidar.log 2>&1 &
ros2 launch orbbec_camera dabai.launch.py camera_name:=camera depth_registration:=true color_fps:=15 depth_fps:=15 \
  enable_ir:=false enable_point_cloud:=false > /logs/camera.log 2>&1 &
stop_all() { kill -INT $(jobs -p) 2>/dev/null; sleep 3; kill $(jobs -p) 2>/dev/null; }
trap 'stop_all; exit 0' INT TERM
wait -n
echo "$(date) a driver process exited; stopping all" >> /logs/drivers.log
stop_all
