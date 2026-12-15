"""Launch Nav2 map_server + amcl only for a frozen static map."""
from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml

from numbat_nav.params import default_base_params_path


def _setup(context, *args, **kwargs):
    map_yaml = LaunchConfiguration("map")
    base_yaml = str(default_base_params_path())
    configured_base = ParameterFile(
        RewrittenYaml(
            source_file=base_yaml,
            root_key="",
            param_rewrites={"odom_topic": "/odom", "yaml_filename": map_yaml},
            convert_types=True,
        ),
        allow_substs=True,
    )
    tf_remaps = [("/tf", "tf"), ("/tf_static", "tf_static")]
    return [
        Node(
            package="nav2_map_server",
            executable="map_server",
            name="map_server",
            output="screen",
            parameters=[configured_base],
            remappings=tf_remaps,
        ),
        Node(
            package="nav2_amcl",
            executable="amcl",
            name="amcl",
            output="screen",
            parameters=[configured_base],
            remappings=tf_remaps,
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_localization",
            output="screen",
            parameters=[{"autostart": True}, {"node_names": ["map_server", "amcl"]}],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("map", description="Path to saved static map yaml"),
        OpaqueFunction(function=_setup),
    ])
