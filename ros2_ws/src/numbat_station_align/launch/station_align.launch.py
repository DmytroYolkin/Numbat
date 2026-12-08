"""Launch station_align docking node (#30, NAV-12)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("config_dir", default_value="", description="Config folder path"),
        DeclareLaunchArgument("cmd_vel_topic", default_value="/cmd_vel_smoothed", description="Output Twist topic"),
        Node(
            package="numbat_station_align",
            executable="station_align",
            name="station_align",
            output="screen",
            parameters=[{
                "config_dir": LaunchConfiguration("config_dir"),
                "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
            }],
        ),
    ])
