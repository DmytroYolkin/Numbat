"""Map the arena with slam_toolbox (online async) — NAV-02, #31, #203.

    ros2 launch numbat_nav slam.launch.py                      # robot: /scan + odom → base_footprint TF
    ros2 launch numbat_nav slam.launch.py mock:=true           # home test: numbat_mock base + simulated LiDAR
    ros2 run numbat_nav save_map arena_2026-12-11              # when the map is complete
    ros2 run numbat_nav arena_from_map maps/arena_2026-12-11.yaml --write

slam_toolbox publishes map → odom, so nothing else may (no AMCL, no mock map → odom). With mock:=true the
mock base runs with publish_map_to_odom:=false and mock_scan ray-casts a 3 × 3 m world map; drive it with
/cmd_vel (web_teleop, teleop_twist_keyboard or a test).
"""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    nav_share = get_package_share_directory("numbat_nav")
    slam_share = get_package_share_directory("slam_toolbox")
    mock = LaunchConfiguration("mock")
    params = LaunchConfiguration("slam_params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(slam_share, "launch", "online_async_launch.py")),
        launch_arguments={"slam_params_file": params, "use_sim_time": use_sim_time, "autostart": "true"}.items(),
    )

    def mock_world_default() -> str:
        try:
            return os.path.join(get_package_share_directory("numbat_mock"), "config", "worlds", "arena_3x3.yaml")
        except Exception:
            return ""

    mock_nodes = [
        Node(package="numbat_mock", executable="mock_base", name="mock_base", output="screen",
             condition=IfCondition(mock),
             parameters=[{"publish_map_to_odom": False, "start_x": LaunchConfiguration("start_x"),
                          "start_y": LaunchConfiguration("start_y")}]),
        Node(package="numbat_mock", executable="mock_scan", name="mock_scan", output="screen",
             condition=IfCondition(mock),
             parameters=[{"world_yaml": LaunchConfiguration("world"), "start_x": LaunchConfiguration("start_x"),
                          "start_y": LaunchConfiguration("start_y")}]),
    ]

    return LaunchDescription([
        DeclareLaunchArgument("mock", default_value="false",
                              description="true: numbat_mock base + simulated LiDAR instead of the robot"),
        DeclareLaunchArgument("slam_params_file", default_value=os.path.join(nav_share, "config", "slam_toolbox.yaml")),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("world", default_value=mock_world_default(),
                              description="mock only: world map the simulated LiDAR sees"),
        DeclareLaunchArgument("start_x", default_value="1.5", description="mock only: start x in the world map"),
        DeclareLaunchArgument("start_y", default_value="1.5", description="mock only: start y in the world map"),
        slam,
        *mock_nodes,
    ])
