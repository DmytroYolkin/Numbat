#!/usr/bin/env bash
# Host: record one #43 block.
# Usage: rec_block.sh <train|val|test|bg> <dim|bright|directional> <light|dark> <A|B|C|D|R> [duration_s] [note]
#   Layout A/B/C/D = object rotation 0/90/180/270 deg; objects shift one spot per layout. R = random free placement.
set -euo pipefail
SPLIT=$1; LIGHT=$2; FLOOR=$3; LAYOUT=$4; DUR=${5:-75}; NOTE=${6:-}
case $LAYOUT in A) ROT=0;; B) ROT=90;; C) ROT=180;; D) ROT=270;; R) ROT=random;; *) echo "layout must be A|B|C|D|R" >&2; exit 2;; esac
case $SPLIT in
  train) SPEC="screwdriver_01 screwdriver_04 eraser_01 eraser_04 glue_stick_01 glue_stick_04 small_block_01 small_block_02 small_block_05";;
  val)   SPEC="screwdriver_03 eraser_02 glue_stick_03 small_block_03";;
  test)  SPEC="screwdriver_02 eraser_03 glue_stick_02 small_block_04 small_block_06";;
  bg)    SPEC="";;
  *) echo "split must be train|val|test|bg" >&2; exit 2;;
esac
TS=$(date +%Y-%m-%d_%H-%M-%S)
SID=${TS}-${SPLIT}-${LIGHT}-${FLOOR}floor-layout${LAYOUT}
D=/home/agilex/recordings/yolo-bulk-43/$SID
mkdir -p "$D"
cat > "$D/session.yaml" <<YAML
issue: 43
session_id: $SID
split: $SPLIT
specimens: [$(echo $SPEC | sed 's/ /, /g')]
lighting: $LIGHT
floor: $FLOOR
layout: $LAYOUT
object_rotation_deg: $ROT   # relative to the zone's far edge; see layout plan (spots 1-9, shift +1 per layout)
duration_s: $DUR
robot: agilex@10.32.4.57, nvpmodel 15W mode 0, image ros2-jazzy-limo-arm:20261126
camera: DaBai DC1, dabai.launch.py depth_registration:=true color_fps:=15 depth_fps:=15
teleop: web_teleop.py :8888, |vx|<=0.20 m/s (0.4 m/s^2 ramp), |wz|<=0.6 rad/s, deadman 0.3 s
arm_hold_deg: [-10.1, 121.4, -135.1, 12.7, 9.5, -136.1]  # servos locked; differs from config carry_pose_deg
note: "$NOTE"
YAML
docker rm -f numbat43-rec >/dev/null 2>&1 || true
docker run --rm --name numbat43-rec --network host -e ROS_DOMAIN_ID=2 \
  --user 1000:1000 --group-add 20 --group-add 44 --group-add 46 \
  -v /home/agilex/numbat_ws:/ws:ro -v "$D":/capture_out \
  ros2-jazzy-limo-arm:20261126 bash -c "
    export ROS_HOME=/tmp/ros ROS_LOG_DIR=/tmp/ros-log; cd /tmp
    source /ws/ros2_ws/install/setup.bash
    ros2 node list > /capture_out/nodes.txt 2>&1
    ros2 topic list > /capture_out/topics.txt 2>&1
    ros2 param dump /camera/camera > /capture_out/camera-params.yaml 2>&1
    /ws/tools/record_frames.sh --duration $DUR --output /capture_out/bag > /capture_out/recorder.log 2>&1; echo \$? > /capture_out/recorder-exit.txt
    ros2 bag info /capture_out/bag > /capture_out/bag-info.txt 2>&1
    du -sb /capture_out/bag > /capture_out/bag-size.txt"
(cd "$D" && find bag -type f -exec sha256sum {} + > SHA256SUMS)
echo "== $D"
echo "exit: $(cat "$D/recorder-exit.txt")"
grep -E 'Duration|Bag size|/capture/' "$D/bag-info.txt" || true
grep 'frame_capture stats' "$D/recorder.log" | tail -1 || true
