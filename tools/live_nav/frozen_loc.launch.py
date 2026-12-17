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
            param_rewrites={"odom_topic": "/odom_imu", "yaml_filename": map_yaml},
            convert_types=True,
        ),
        allow_substs=True,
    )
    amcl_overrides = {
        "odom_frame_id": "odom_imu",
        "base_frame_id": "base_footprint_imu",
        "alpha1": 0.05,
        "alpha2": 0.05,
        # Forward travel comes from measured wheel speed. Avoid injecting
        # substantial translation noise during IMU-measured in-place turns.
        "alpha3": 0.025,
        "alpha4": 0.005,
        "max_beams": 180,
        "laser_max_range": 5.0,
        "sigma_hit": 0.10,
        "update_min_d": 0.04,
        "update_min_a": 0.06,
        "min_particles": 800,
        "max_particles": 3000,
        "transform_tolerance": 0.5,
    }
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
            parameters=[configured_base, amcl_overrides],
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
