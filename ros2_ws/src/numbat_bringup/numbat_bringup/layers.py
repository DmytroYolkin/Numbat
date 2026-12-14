"""Per-layer launch descriptions shared by launch/*.launch.py (DEL-01, #68).

Layers (context/01 §10.3, §10.5; the coordinator and metrics belong to the control layer):
  drivers       base, LiDAR, base camera, wrist camera
  localization  map (+ AMCL / EKF on the robot)
  navigation    NavigateToPose provider + search_planner + approach_planner
  perception    yolo_seg + target_memory
  manipulation  arm + vla_adapter + vla_policy process (own environment, SYS-03)
  control       control-page link (rosbridge) + coordinator + metrics

mock:=true   every layer runs robot-free on numbat_mock stand-ins and the repo's own nodes.
mock:=false  robot mode fails closed until the robot bring-up is verified (#68): the odom → base_footprint
             owner is still open (#32, NAV-01, DEC-004) and no layer has been started on the robot yet.

Values that are TBD in config/ are never filled in here (DEC-010): pass them as launch arguments
(pick_zone_override, fallback_range_m, a config_dir with docking poses) or the node stops with its TBD error.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

LAYERS = ("drivers", "localization", "navigation", "perception", "manipulation", "control")

COMMON_ARGS = (
    ("mock", "false", "true: numbat_mock stands in for the robot; false: robot mode (not verified yet, fails closed)"),
    ("config_dir", "", "folder with objects.yaml etc.; empty = $NUMBAT_CONFIG_DIR, else the repo's config/"),
    ("scenario", "nominal", "numbat_mock scenario, share/numbat_mock/config/scenarios (mock only)"),
    ("scenario_file", "", "own scenario parameter file instead of scenario (mock only)"),
    ("log_level", "info", "log level of every node"),
)

LAYER_ARGS = {
    "drivers": (
        ("camera_source", "synthetic", "base camera stand-in: synthetic | folder | bag (mock only)"),
        ("camera_path", "", "folder or bag for camera_source (mock only)"),
        ("wrist_camera", "true", "also start the wrist camera"),
    ),
    "localization": (
        ("map", "", "map yaml; empty = the numbat_nav test arena map"),
    ),
    "navigation": (
        ("pick_zone_override", "", "approach_planner pick zone [x0, y0, x1, y1, ...] (m) while robot.yaml "
                                   "arm.pick_zone_polygon_m is TBD (#21); empty = from config"),
        ("fallback_range_m", "0.0", "search_planner range (m) where models.yaml detection_range_m is TBD; "
                                    "0 = from config only"),
    ),
    "perception": (),
    "manipulation": (
        ("policy", "dummy", "vla_policy --policy: dummy (deterministic chunks) or module:Class"),
        ("policy_endpoint", "unix:///tmp/numbat_vla.sock", "IPC endpoint between vla_adapter and vla_policy"),
        ("use_base_image", "false", "also send base camera frames to vla_policy (2-cam mode)"),
        ("request_ahead_s", "0.2", "seconds before chunk end to prefetch the next chunk (async chunking)"),
    ),
    "control": (
        ("control_link", "true", "start mock_control_link in mock mode (set false when the real laptop server is connected)"),
        ("rosbridge", "true", "start rosbridge_websocket for the laptop control server"),
        ("rosbridge_port", "9090", "rosbridge websocket port"),
    ),
}

ROBOT_NOT_VERIFIED = (
    "numbat_bringup: robot mode of layer '{layer}' is not verified yet (#68: the odom -> base_footprint owner (#32) "
    "is open, NAV-01 / DEC-004, and no robot run was made). Use mock:=true."
)


def repo_root() -> Path:
    """$NUMBAT_REPO_ROOT, else the checkout this package was built from (colcon --symlink-install)."""
    env = os.environ.get("NUMBAT_REPO_ROOT")
    root = Path(env) if env else Path(__file__).resolve().parents[4]
    if not (root / "config" / "objects.yaml").is_file():
        raise RuntimeError(f"numbat_bringup: no Numbat repository at {root}; build with --symlink-install "
                           "or set NUMBAT_REPO_ROOT")
    return root


class Args:
    """Launch arguments of one layer, read in an OpaqueFunction."""

    def __init__(self, context):
        self.context = context

    def __call__(self, name: str) -> str:
        return LaunchConfiguration(name).perform(self.context).strip()

    def flag(self, name: str) -> bool:
        value = self(name).lower()
        if value not in ("true", "false"):
            raise RuntimeError(f"numbat_bringup: {name} must be true or false, got {value!r}")
        return value == "true"

    def config(self) -> dict:
        """config_dir parameter for nodes that read config/ (only when given; else the node's own lookup)."""
        return {"config_dir": self("config_dir")} if self("config_dir") else {}

    def ros_args(self) -> list[str]:
        return ["--ros-args", "--log-level", self("log_level")]

    def scenario_file(self) -> str:
        if self("scenario_file"):
            return self("scenario_file")
        folder = Path(get_package_share_directory("numbat_mock")) / "config" / "scenarios"
        path = folder / f"{self('scenario')}.yaml"
        if not path.is_file():
            available = sorted(p.stem for p in folder.glob("*.yaml"))
            raise RuntimeError(f"numbat_bringup: unknown scenario {self('scenario')!r}; available: {available}")
        return str(path)


def _node(a: Args, package: str, executable: str, name: str, params=(), **kwargs) -> Node:
    return Node(package=package, executable=executable, name=name, parameters=list(params),
                arguments=a.ros_args(), output="screen", **kwargs)


# ---------------------------------------------------------------------------------------------- mock layers
def _drivers(a: Args) -> list:
    """numbat_mock base (also stands in for AMCL's map -> odom and Nav2's NavigateToPose) and cameras."""
    scenario = a.scenario_file()
    nodes = [
        _node(a, "numbat_mock", "mock_base", "mock_base", [scenario]),
        _node(a, "numbat_mock", "camera_replay", "camera_replay",
              [{"source": a("camera_source"), "path": a("camera_path")}, scenario]),
    ]
    if a.flag("wrist_camera"):
        nodes.append(_node(a, "numbat_mock", "camera_replay", "wrist_camera_replay", [
            {"color_topic": "wrist_camera/image_raw", "info_topic": "wrist_camera/camera_info",
             "frame_id": "wrist_camera_optical_frame", "publish_depth": False}, scenario]))
    return nodes


def _localization(a: Args) -> list:
    """map_server with the arena map; AMCL is not needed in mock (mock_base publishes map -> odom)."""
    map_yaml = a("map")
    if not map_yaml:
        from numbat_nav.params import default_map_path
        map_yaml = str(default_map_path())
    return [
        _node(a, "nav2_map_server", "map_server", "map_server", [{"yaml_filename": map_yaml}]),
        _node(a, "nav2_lifecycle_manager", "lifecycle_manager", "lifecycle_manager_localization",
              [{"autostart": True, "node_names": ["map_server"]}]),
    ]


def _navigation(a: Args) -> list:
    """search_planner + approach_planner; NavigateToPose comes from mock_base (drivers layer) in mock."""
    search = a.config()
    fallback = float(a("fallback_range_m") or 0.0)
    if fallback > 0.0:
        search["fallback_range_m"] = fallback
    approach = a.config()
    if a("pick_zone_override"):
        zone = yaml.safe_load(a("pick_zone_override"))
        if not isinstance(zone, list) or len(zone) < 6 or len(zone) % 2:
            raise RuntimeError("numbat_bringup: pick_zone_override must be [x0, y0, x1, y1, x2, y2, ...]")
        approach["pick_zone_override"] = [float(v) for v in zone]
    return [
        _node(a, "numbat_search_planner", "search_planner", "search_planner", [search]),
        _node(a, "numbat_approach_planner", "approach_planner", "approach_planner", [approach]),
    ]


def _perception(a: Args) -> list:
    return [
        _node(a, "numbat_yolo_seg", "yolo_seg", "yolo_seg", [{**a.config(), "backend": "mock"}]),
        _node(a, "numbat_target_memory", "target_memory", "target_memory", [a.config()]),
    ]


def _manipulation(a: Args) -> list:
    """MockArm as the arm (joint states, arm/carry_pose), vla_policy process, vla_adapter serving `manipulate`.

    Same wiring as numbat_vla_adapter/test/test_mock_stack.py: MockArm's scripted `manipulate` is moved aside.
    """
    policy_path = str(repo_root() / "vla" / "policy")
    pythonpath = os.pathsep.join(p for p in (policy_path, os.environ.get("PYTHONPATH", "")) if p)
    endpoint = a("policy_endpoint")
    adapter_params = {
        **a.config(),
        "endpoint": endpoint,
        "use_base_image": a.flag("use_base_image"),
        "request_ahead_s": float(a("request_ahead_s")),
    }
    return [
        _node(a, "numbat_mock", "mock_arm", "mock_arm", [a.scenario_file()],
              remappings=[("manipulate", "mock_arm/manipulate")]),
        ExecuteProcess(name="vla_policy", output="screen", additional_env={"PYTHONPATH": pythonpath},
                       cmd=["python3", "-m", "numbat_vla_policy.server", "--policy", a("policy"),
                            "--endpoint", endpoint]),
        _node(a, "numbat_vla_adapter", "vla_adapter", "vla_adapter", [adapter_params]),
    ]


def _control(a: Args) -> list:
    """Control-page link + coordinator + metrics. mock_control_link sends the laptop server's heartbeat unless disabled."""
    fake_tegrastats = str(Path(get_package_prefix("numbat_mock")) / "lib" / "numbat_mock" / "fake_tegrastats")
    nodes = []
    if a.flag("control_link"):
        nodes.append(_node(a, "numbat_mock", "mock_control_link", "mock_control_link", [a.scenario_file()]))
    nodes.extend([
        # No AMCL in mock: the coordinator must not wait for amcl_pose.
        _node(a, "numbat_coordinator", "coordinator", "coordinator", [{**a.config(), "require_localization": False}]),
        _node(a, "numbat_metrics", "metrics", "metrics", [{**a.config(), "tegrastats_command": [fake_tegrastats]}]),
    ])
    if a.flag("rosbridge"):
        nodes.append(_node(a, "rosbridge_server", "rosbridge_websocket", "rosbridge_websocket",
                           [{"port": int(a("rosbridge_port"))}]))
    return nodes


MOCK_LAYERS = {"drivers": _drivers, "localization": _localization, "navigation": _navigation,
               "perception": _perception, "manipulation": _manipulation, "control": _control}


# ------------------------------------------------------------------------------------------ descriptions
def _declare(args) -> list:
    return [DeclareLaunchArgument(name, default_value=default, description=desc) for name, default, desc in args]


def layer_actions(layer: str, context) -> list:
    """Actions of one layer for the given launch context (raises in robot mode)."""
    a = Args(context)
    if not a.flag("mock"):
        raise RuntimeError(ROBOT_NOT_VERIFIED.format(layer=layer))
    return MOCK_LAYERS[layer](a)


def layer_launch(layer: str) -> LaunchDescription:
    if layer not in LAYERS:
        raise ValueError(f"unknown layer {layer!r}; layers: {LAYERS}")
    return LaunchDescription([*_declare(COMMON_ARGS), *_declare(LAYER_ARGS[layer]),
                              OpaqueFunction(function=lambda context: layer_actions(layer, context))])


def bringup_launch() -> LaunchDescription:
    """All layers; <layer>:=false leaves one out. Every layer argument is also a bringup argument."""
    toggles = [(layer, "true", f"start the {layer} layer") for layer in LAYERS]
    layer_args = [arg for layer in LAYERS for arg in LAYER_ARGS[layer]]
    groups = [GroupAction([OpaqueFunction(function=lambda context, layer=layer: layer_actions(layer, context))],
                          condition=IfCondition(LaunchConfiguration(layer))) for layer in LAYERS]
    return LaunchDescription([*_declare(COMMON_ARGS), *_declare(toggles), *_declare(layer_args), *groups])
