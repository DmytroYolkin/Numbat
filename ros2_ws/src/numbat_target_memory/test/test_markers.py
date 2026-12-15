"""TargetArray → RViz MarkerArray (#204)."""
from __future__ import annotations

import math

from visualization_msgs.msg import Marker

from numbat_interfaces.msg import Target, TargetArray
from numbat_target_memory.markers import class_boxes, label, targets_to_markers

BOXES = {"screwdriver": 1, "eraser": 2, "glue_stick": 3, "small_block": 4}


def target(i, cls, state="confirmed", x=1.0, y=0.5, obs=5, size=float("nan"), std=0.01):
    t = Target(id=i, object_class=cls, state=state, observations=obs, size_mm=size, position_std_m=std)
    t.pose.header.frame_id = "map"
    t.pose.pose.position.x, t.pose.pose.position.y = x, y
    t.pose.pose.orientation.w = 1.0
    return t


def msg(*targets):
    m = TargetArray(targets=list(targets))
    m.header.frame_id = "map"
    return m


def by_ns(arr, ns):
    return [m for m in arr.markers if m.ns == ns]


def test_deleteall_then_one_body_and_label_per_target():
    arr = targets_to_markers(msg(target(1, "screwdriver"), target(2, "small_block", "candidate", 2.0, 1.0)), BOXES)
    assert arr.markers[0].action == Marker.DELETEALL
    bodies = by_ns(arr, "targets")
    assert [b.id for b in bodies] == [1, 2]
    assert bodies[0].pose.position.x == 1.0 and bodies[1].pose.position.y == 1.0
    assert bodies[1].color.a < bodies[0].color.a            # candidate is faded
    assert bodies[1].type == Marker.CUBE
    labels = by_ns(arr, "target_labels")
    assert labels[0].text.startswith("#1 screwdriver → box 1 · confirmed")


def test_empty_list_clears_everything():
    arr = targets_to_markers(msg(), BOXES)
    assert len(arr.markers) == 1 and arr.markers[0].action == Marker.DELETEALL


def test_label_small_block_size_and_failures():
    t = target(7, "small_block", size=31.4)
    t.attempts = 2
    assert label(t, BOXES) == "#7 small_block → box 4 · confirmed · 5 obs · 2 fail · 31 mm"


def test_stations_with_measured_pose_only():
    stations = [
        {"name": "home", "pose": {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0}},
        {"name": "box_1", "box": 1, "pose": {"x_m": 2.5, "y_m": 0.3, "yaw_deg": 90.0}},
        {"name": "box_2", "box": 2, "pose": {"x_m": "TBD", "y_m": "TBD", "yaw_deg": "TBD"}},
    ]
    arr = targets_to_markers(msg(), BOXES, stations)
    st = by_ns(arr, "stations")
    assert len(st) == 2
    assert math.isclose(st[1].pose.orientation.z, math.sin(math.radians(45)))
    assert [m.text for m in by_ns(arr, "station_labels")] == ["home", "box 1"]


def test_class_boxes_from_config():
    from numbat_target_memory.node import import_numbat_config
    from numbat_target_memory.node import REPO_CONFIG
    assert class_boxes(import_numbat_config().load_config(str(REPO_CONFIG)).objects) == BOXES


def test_hide_candidates_when_disabled():
    arr = targets_to_markers(
        msg(target(1, "screwdriver", "confirmed"), target(2, "small_block", "candidate", 2.0, 1.0)),
        BOXES,
        show_candidates=False,
    )
    assert [b.id for b in by_ns(arr, "targets")] == [1]
    assert [t.id for t in by_ns(arr, "target_labels")] == [1]
