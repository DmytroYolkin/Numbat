"""Launch Nav2 + AMCL for Numbat with switchable controller (rpp, dwb, mppi)."""
from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml

from numbat_nav.params import (
    VALID_CONTROLLERS,
    controller_params_path,
    default_base_params_path,
    default_map_path,
)


def _launch_setup(context, *args, **kwargs):
    controller = LaunchConfiguration("controller").perform(context).strip().lower()
    if controller not in VALID_CONTROLLERS:
        valid = ", ".join(VALID_CONTROLLERS)
        raise ValueError(f"Unsupported controller {controller!r}; expected one of: {valid}")

    map_yaml = LaunchConfiguration("map")
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")
    launch_localization = LaunchConfiguration("launch_localization")
    odom_topic = LaunchConfiguration("odom_topic")
    log_level = LaunchConfiguration("log_level")
    cmd_vel_out = LaunchConfiguration("cmd_vel_out").perform(context).strip() or "cmd_vel"

    base_yaml = str(default_base_params_path())
    ctrl_yaml = str(controller_params_path(controller))

    configured_base = ParameterFile(
        RewrittenYaml(
            source_file=base_yaml,
            root_key="",
            param_rewrites={
                "odom_topic": odom_topic,
                "yaml_filename": map_yaml,
            },
            convert_types=True,
        ),
        allow_substs=True,
    )
    configured_ctrl = ParameterFile(ctrl_yaml, allow_substs=True)

    tf_remaps = [("/tf", "tf"), ("/tf_static", "tf_static")]
    loc_nodes = ["map_server", "amcl"]
    nav_nodes = [
        "controller_server",
        "planner_server",
        "behavior_server",
        "bt_navigator",
        "velocity_smoother",
        "collision_monitor",
    ]

    localization_group = GroupAction(
        condition=IfCondition(launch_localization),
        actions=[
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                output="screen",
                parameters=[configured_base],
                arguments=["--ros-args", "--log-level", log_level],
                remappings=tf_remaps,
            ),
            Node(
                package="nav2_amcl",
                executable="amcl",
                name="amcl",
                output="screen",
                parameters=[configured_base],
                arguments=["--ros-args", "--log-level", log_level],
                remappings=tf_remaps,
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_localization",
                output="screen",
                parameters=[{"autostart": autostart}, {"node_names": loc_nodes}],
                arguments=["--ros-args", "--log-level", log_level],
            ),
        ],
    )

    navigation_group = GroupAction(
        actions=[
            Node(
                package="nav2_controller",
                executable="controller_server",
                name="controller_server",
                output="screen",
                parameters=[configured_base, configured_ctrl],
                arguments=["--ros-args", "--log-level", log_level],
                remappings=tf_remaps + [("cmd_vel", "cmd_vel_nav")],
            ),
            Node(
                package="nav2_planner",
                executable="planner_server",
                name="planner_server",
                output="screen",
                parameters=[configured_base],
                arguments=["--ros-args", "--log-level", log_level],
                remappings=tf_remaps,
            ),
            Node(
                package="nav2_behaviors",
                executable="behavior_server",
                name="behavior_server",
                output="screen",
                parameters=[configured_base],
                arguments=["--ros-args", "--log-level", log_level],
                remappings=tf_remaps + [("cmd_vel", "cmd_vel_nav")],
            ),
            Node(
                package="nav2_bt_navigator",
                executable="bt_navigator",
                name="bt_navigator",
                output="screen",
                parameters=[configured_base],
                arguments=["--ros-args", "--log-level", log_level],
                remappings=tf_remaps,
            ),
            Node(
                package="nav2_velocity_smoother",
                executable="velocity_smoother",
                name="velocity_smoother",
                output="screen",
                parameters=[configured_base],
                arguments=["--ros-args", "--log-level", log_level],
                remappings=tf_remaps + [("cmd_vel", "cmd_vel_nav")],
            ),
            Node(
                package="nav2_collision_monitor",
                executable="collision_monitor",
                name="collision_monitor",
                output="screen",
                parameters=[configured_base],
                arguments=["--ros-args", "--log-level", log_level],
                remappings=tf_remaps + ([("cmd_vel", cmd_vel_out)] if cmd_vel_out != "cmd_vel" else []),
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_navigation",
                output="screen",
                parameters=[{"autostart": autostart}, {"node_names": nav_nodes}],
                arguments=["--ros-args", "--log-level", log_level],
            ),
        ],
    )

    return [
        SetParameter("use_sim_time", use_sim_time),
        localization_group,
        navigation_group,
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            SetEnvironmentVariable("RCUTILS_LOGGING_BUFFERED_STREAM", "1"),
            DeclareLaunchArgument(
                "controller",
                default_value="rpp",
                description="Nav2 local controller plugin: rpp, dwb, or mppi.",
            ),
            DeclareLaunchArgument(
                "map",
                default_value=str(default_map_path()),
                description="Path to the static occupancy grid YAML file.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use simulation clock if true.",
            ),
            DeclareLaunchArgument(
                "autostart",
                default_value="true",
                description="Automatically transition Nav2 lifecycle nodes to active.",
            ),
            DeclareLaunchArgument(
                "launch_localization",
                default_value="true",
                description="Launch map_server and amcl alongside navigation.",
            ),
            DeclareLaunchArgument(
                "odom_topic",
                default_value="/odometry/filtered",
                description="Odometry topic consumed by Nav2 nodes.",
            ),
            DeclareLaunchArgument(
                "cmd_vel_out",
                default_value="cmd_vel",
                description="Topic of the final (collision-checked) command. cmd_vel_auto when web_teleop "
                "owns the wheels and forwards Nav2 under its caps and E-STOP (#205 capture).",
            ),
            DeclareLaunchArgument(
                "log_level",
                default_value="info",
                description="ROS 2 node log level.",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
