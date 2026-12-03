"""Python types of numbat_interfaces import, construct and carry the agreed constants."""
import pytest

from numbat_interfaces.action import AlignStation, Manipulate
from numbat_interfaces.msg import (ActionChunk, Detection, DetectionArray, Target, TargetArray, TaskCommand,
                                   TaskReport, TaskStatus)
from numbat_interfaces.srv import ApproachPose, NextLookout, UpdateTarget


def test_task_command():
    c = TaskCommand(command_id="c1", task_id="", action=TaskCommand.ACTION_COLLECT, object_class="screwdriver",
                    scope=TaskCommand.SCOPE_ALL, source=TaskCommand.SOURCE_VOICE)
    assert c.action == "collect"
    assert {TaskCommand.ACTION_COLLECT, TaskCommand.ACTION_SORT, TaskCommand.ACTION_PAUSE,
            TaskCommand.ACTION_CONTINUE, TaskCommand.ACTION_STOP} == {"collect", "sort", "pause", "continue", "stop"}


def test_task_status_phases_match_context_section_6():
    phases = [TaskStatus.PHASE_COMMAND, TaskStatus.PHASE_WHERE_AM_I, TaskStatus.PHASE_SEARCH,
              TaskStatus.PHASE_APPROACH, TaskStatus.PHASE_PICK, TaskStatus.PHASE_PLACE, TaskStatus.PHASE_RETURN]
    assert phases == list(range(7))
    s = TaskStatus(state=TaskStatus.STATE_PAUSING, paused=False, objects_per_box=[0, 1, 0, 0],
                   battery_voltage=float("nan"), last_command_reply=TaskStatus.REPLY_BUSY)
    assert list(s.objects_per_box) == [0, 1, 0, 0]


def test_class_names_are_strings_not_enums():
    # Class names come from config/objects.yaml (DEC-010): any string must be accepted.
    for msg in (TaskCommand(object_class="small_block"), Detection(object_class="new_class"),
                Target(object_class="glue_stick"), Manipulate.Goal(object_class="eraser")):
        assert isinstance(msg.object_class, str)


def test_detections_and_targets():
    d = Detection(object_class="eraser", score=0.9, x_min=1.0, y_min=2.0, x_max=30.0, y_max=20.0)
    d.mask.encoding = "mono8"
    arr = DetectionArray(image_width=640, image_height=640, detections=[d])
    assert arr.detections[0].score == pytest.approx(0.9)
    t = TargetArray(targets=[Target(id=1, state=Target.STATE_CANDIDATE, size_mm=float("nan"))])
    assert t.targets[0].state == "candidate"


def test_action_chunk():
    c = ActionChunk(goal_id="g1", phase=TaskStatus.PHASE_PICK, sequence=3, gripper=[1.0, 0.0])
    c.trajectory.joint_names = [f"j{i}" for i in range(1, 7)]
    assert c.phase == 4 and len(c.gripper) == 2


def test_report_actions_services():
    TaskReport(completed=True, objects_per_box=[3, 3, 3, 2], failure_causes=["grasp"], failure_counts=[1])
    g = Manipulate.Goal(goal_id="g1", primitive=Manipulate.Goal.PRIMITIVE_PLACE, box=2, timeout_s=30.0)
    assert g.box == 2
    assert Manipulate.Result.OUTCOME_UNCERTAIN == "uncertain"
    assert Manipulate.Feedback(stage="executing").stage == "executing"
    assert AlignStation.Goal(station="home").station == "home"
    assert NextLookout.Response(has_lookout=False).has_lookout is False
    assert ApproachPose.Request(target_id=4, attempt=1).attempt == 1
    assert UpdateTarget.Request(target_id=4, state=Target.STATE_DONE).state == "done"


def test_cpp_headers_installed():
    """C++ users include e.g. numbat_interfaces/msg/task_command.hpp; check every type got a header."""
    import os
    from pathlib import Path

    include = os.environ.get("NUMBAT_INTERFACES_INCLUDE")
    if not include:
        pytest.skip("run through colcon test (sets NUMBAT_INTERFACES_INCLUDE)")
    expected = ["msg/task_command.hpp", "msg/task_status.hpp", "msg/task_report.hpp", "msg/detection.hpp",
                "msg/detection_array.hpp", "msg/target.hpp", "msg/target_array.hpp", "msg/action_chunk.hpp",
                "srv/next_lookout.hpp", "srv/approach_pose.hpp", "srv/update_target.hpp",
                "action/manipulate.hpp", "action/align_station.hpp"]
    missing = [h for h in expected if not (Path(include) / h).is_file()]
    assert not missing, f"missing C++ headers in {include}: {missing}"
