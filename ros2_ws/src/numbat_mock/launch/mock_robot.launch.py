"""Mock robot stack (#6): base + navigation, arm, base camera, wrist camera, control link.

  ros2 launch numbat_mock mock_robot.launch.py                          # nominal
  ros2 launch numbat_mock mock_robot.launch.py scenario:=failed_pick
  ros2 launch numbat_mock mock_robot.launch.py camera_source:=bag camera_path:=/data/run1
Scenarios = parameter files in share/numbat_mock/config/scenarios/ (or scenario_file:=<path>).
Any parameter can also be changed while running: ros2 param set /mock_arm fail_picks 2
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SCENARIO_DIR = os.path.join(get_package_share_directory("numbat_mock"), "config", "scenarios")
SCENARIOS = sorted(f[:-5] for f in os.listdir(SCENARIO_DIR) if f.endswith(".yaml"))


def _nodes(context):
    scenario = LaunchConfiguration("scenario").perform(context)
    scenario_file = LaunchConfiguration("scenario_file").perform(context)
    if not scenario_file:
        if scenario not in SCENARIOS:
            raise RuntimeError(f"unknown scenario {scenario!r}; available: {SCENARIOS}")
        scenario_file = os.path.join(SCENARIO_DIR, f"{scenario}.yaml")
    camera = {"source": LaunchConfiguration("camera_source").perform(context),
              "path": LaunchConfiguration("camera_path").perform(context)}
    nodes = [
        LogInfo(msg=f"numbat_mock: scenario file {scenario_file}"),
        Node(package="numbat_mock", executable="mock_base", name="mock_base", parameters=[scenario_file],
             output="screen"),
        Node(package="numbat_mock", executable="mock_arm", name="mock_arm", parameters=[scenario_file],
             output="screen"),
        Node(package="numbat_mock", executable="camera_replay", name="camera_replay",
             parameters=[camera, scenario_file], output="screen"),
        Node(package="numbat_mock", executable="mock_control_link", name="mock_control_link",
             parameters=[scenario_file], output="screen"),
    ]
    if LaunchConfiguration("wrist_camera").perform(context).lower() == "true":
        nodes.append(Node(package="numbat_mock", executable="camera_replay", name="wrist_camera_replay",
                          parameters=[{"color_topic": "wrist_camera/image_raw",
                                       "info_topic": "wrist_camera/camera_info",
                                       "frame_id": "wrist_camera_optical_frame",
                                       "publish_depth": False, "rate_hz": 30.0,
                                       "width": 640, "height": 480}, scenario_file],
                          output="screen"))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="nominal", description=f"one of {SCENARIOS}"),
        DeclareLaunchArgument("scenario_file", default_value="", description="own parameter file instead"),
        DeclareLaunchArgument("camera_source", default_value="synthetic", description="synthetic | folder | bag"),
        DeclareLaunchArgument("camera_path", default_value="", description="folder or bag for the base camera"),
        DeclareLaunchArgument("wrist_camera", default_value="true", description="also run a synthetic wrist camera"),
        OpaqueFunction(function=_nodes),
    ])
