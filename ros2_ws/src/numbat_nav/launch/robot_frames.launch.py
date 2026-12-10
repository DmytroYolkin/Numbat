"""Robot frames for the Friday session (#208, DEC-004): what the LIMO lab drivers do not publish.

limo_base publishes odom -> base_link (base_link at floor height; #43 bags). SLAM, AMCL and Nav2 use
base_footprint, `laser` and camera_link, so this adds static base_link -> base_footprint / laser / camera_link
and relays the namespaced YDLidar scan to /scan in frame `laser`.

  ros2 launch numbat_nav robot_frames.launch.py laser_xyz_yaw:="0.10 0.0 0.16 0.0"
Measure the laser and camera mounts on the robot (tape, cm) and pass them; the defaults are estimates:
camera from the #43 floor fit (optical centre 0.174 m above the floor, 2.2 deg up), laser TBD.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node

ARGS = (
    ("laser_xyz_yaw", "0.10 0.0 0.16 0.0", "base_link -> laser: x y z (m) yaw (rad); MEASURE on Friday"),
    ("camera_xyz_rpy", "0.10 0.0 0.174 0.0 -0.038 0.0", "base_link -> camera_link: x y z (m) roll pitch yaw (rad)"),
    ("scan_in", "/limo_cobot_3363/scan", "driver scan topic (empty = no relay, driver already on /scan)"),
)


def _static(name, parent, child, x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    return Node(package="tf2_ros", executable="static_transform_publisher", name=name, arguments=[
        "--x", str(x), "--y", str(y), "--z", str(z), "--roll", str(roll), "--pitch", str(pitch), "--yaw", str(yaw),
        "--frame-id", parent, "--child-frame-id", child])


def _actions(context):
    a = {n: context.launch_configurations[n] for n, _, _ in ARGS}
    lx, ly, lz, lyaw = (float(v) for v in a["laser_xyz_yaw"].split())
    cx, cy, cz, cr, cp, cyaw = (float(v) for v in a["camera_xyz_rpy"].split())
    actions = [
        _static("base_link_to_footprint", "base_link", "base_footprint", 0.0, 0.0, 0.0),
        _static("base_link_to_laser", "base_link", "laser", lx, ly, lz, yaw=lyaw),
        _static("base_link_to_camera", "base_link", "camera_link", cx, cy, cz, cr, cp, cyaw),
    ]
    if a["scan_in"]:
        actions.append(Node(package="numbat_nav", executable="scan_relay", name="scan_relay", output="screen",
                            parameters=[{"input": a["scan_in"], "output": "/scan", "frame_id": "laser"}]))
    return actions


def generate_launch_description():
    return LaunchDescription([*(DeclareLaunchArgument(n, default_value=d, description=t) for n, d, t in ARGS),
                              OpaqueFunction(function=_actions)])
