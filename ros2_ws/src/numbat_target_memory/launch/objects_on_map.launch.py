"""Objects on the map (#204): yolo_seg → target_memory → target_markers (+ RViz).

Robot (camera driver, TF and map/AMCL or SLAM already running):
  ros2 launch numbat_target_memory objects_on_map.launch.py weights:=$HOME/numbat_models/yolo11n-seg-b1.pt
Swap the model: only weights:= (and backend:= for .onnx / .engine).

Home replay of a #43 capture bag (no robot): the bag's /capture/* camera topics are remapped to camera/*,
odom → base_link comes from the bag, and static map → odom and base_link → camera_link stand in for
localisation and the camera mount (#43 floor fit: optical centre 0.174 m above the floor, 2.2° up).
The #43 recorder kept about 0.75 frames/s, so in replay a candidate needs its 3 frames within 6 s (not 2 s)
and is forgotten after 6 s (not 3 s); on the robot (10 Hz) target_memory keeps its defaults.
  ros2 launch numbat_target_memory objects_on_map.launch.py bag:=<capture>/bag backend:=onnx weights:=best.onnx
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch_ros.actions import Node

ARGS = (
    ("backend", "pytorch", "yolo_seg backend: pytorch (.pt) | onnx (.onnx) | tensorrt (.engine) | mock"),
    ("weights", os.path.expanduser("~/numbat_models/yolo26n-seg-opt_480x640_std.onnx"),
     "model weights; yolo26n-seg-opt (#45) by default"),
    ("conf", "0.40", "yolo_seg conf_threshold"),
    ("show_candidates", "false", "draw unconfirmed candidate markers on the map"),
    ("rviz", "false", "start RViz with rviz/numbat_map.rviz"),
    ("bag", "", "replay this #43 capture bag instead of the live camera (sim time)"),
    ("rate", "1.0", "bag playback rate"),
    ("camera_xyz_rpy", "0.10 0.0 0.174 0.0 -0.038 0.0",
     "replay only: base_link → camera_link (m, rad); measured from the #43 floor fit"),
    ("config_dir", "", "folder with objects.yaml etc.; empty = repo config/"),
)


def _actions(context):
    a = {name: context.launch_configurations[name] for name, _, _ in ARGS}
    replay = bool(a["bag"])
    show_candidates = a["show_candidates"].strip().lower() == "true"
    common = {"use_sim_time": replay}
    if a["config_dir"]:
        common["config_dir"] = a["config_dir"]
    mem_extra = (
        {"confirm_frames": 3, "confirm_window_s": 6.0, "candidate_timeout_s": 6.0, "turn_settle_s": 0.4}
        if replay else
        {"confirm_frames": 4, "confirm_window_s": 2.5, "confirm_min_span_s": 0.4,
         "min_score": 0.40, "min_confirm_score": 0.55, "max_confirm_std_m": 0.12,
         "max_observation_range_m": 2.2, "max_confirm_range_m": 1.8,
         "max_turn_rate_radps": 0.25, "turn_settle_s": 0.6, "miss_demote_frames": 10}
    )
    actions = [
        Node(package="numbat_yolo_seg", executable="yolo_seg", name="yolo_seg", output="screen",
             parameters=[{**common, "backend": a["backend"], "weights_path": os.path.expanduser(a["weights"]),
                          "conf_threshold": float(a["conf"])}]),
        Node(package="numbat_target_memory", executable="target_memory", name="target_memory", output="screen",
             parameters=[{**common, **mem_extra}]),
        Node(package="numbat_target_memory", executable="target_markers", name="target_markers", output="screen",
             parameters=[{**common, "show_candidates": show_candidates}]),
    ]
    if replay:
        x, y, z, roll, pitch, yaw = (float(v) for v in a["camera_xyz_rpy"].split())
        actions += [
            ExecuteProcess(name="bag_play", output="screen", cmd=[
                "ros2", "bag", "play", a["bag"], "--clock", "--rate", a["rate"],
                "--topics", "/capture/color/image_raw", "/capture/depth/image_raw", "/capture/color/camera_info",
                "/tf", "/tf_static", "/odom",
                "--remap", "/capture/color/image_raw:=/camera/color/image_raw",
                "/capture/depth/image_raw:=/camera/depth/image_raw",
                "/capture/color/camera_info:=/camera/color/camera_info"]),
            Node(package="tf2_ros", executable="static_transform_publisher", name="map_to_odom",
                 arguments=["--frame-id", "map", "--child-frame-id", "odom"], parameters=[common]),
            Node(package="tf2_ros", executable="static_transform_publisher", name="base_to_camera",
                 arguments=["--x", str(x), "--y", str(y), "--z", str(z), "--roll", str(roll),
                            "--pitch", str(pitch), "--yaw", str(yaw),
                            "--frame-id", "base_link", "--child-frame-id", "camera_link"], parameters=[common]),
        ]
    if context.launch_configurations["rviz"].lower() == "true":
        rviz_cfg = os.path.join(get_package_share_directory("numbat_target_memory"), "rviz", "numbat_map.rviz")
        actions.append(Node(package="rviz2", executable="rviz2", name="rviz2", arguments=["-d", rviz_cfg],
                            parameters=[common], output="screen"))
    return actions


def generate_launch_description():
    return LaunchDescription([*(DeclareLaunchArgument(n, default_value=d, description=t) for n, d, t in ARGS),
                              OpaqueFunction(function=_actions)])
