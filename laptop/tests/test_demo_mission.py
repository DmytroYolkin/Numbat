"""Mission runner against the fake robot pages (real HTTP, no ROS, sped up)."""
from __future__ import annotations

import time

import pytest

from numbat_laptop.demo.fake_robot import serve
from numbat_laptop.demo.mission import DONE, FAILED, INTERRUPTED, SKIPPED, WAITING, MissionController
from numbat_laptop.demo.robot import RobotLink
from numbat_laptop.demo.skills import SKILLS, Settings

BOXES = {"screwdriver": 1, "eraser": 2, "glue_stick": 3, "small_block": 4}


@pytest.fixture()
def rig():
    robot, urls, servers = serve(speed=20.0)
    link = RobotLink(urls, timeout_s=2.0)
    ctl = MissionController(link, BOXES, Settings(), poll_s=0.02)
    yield robot, link, ctl
    ctl.interrupt("teardown")
    for s in servers:
        s.shutdown()


def wait_for(pred, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def steps(ctl):
    return [(it.name, st.skill, st.status, st.mode) for it in ctl.mission.items for st in it.steps]


def test_plan_orders_screwdrivers_nearest_first_and_ends_home(rig):
    robot, link, ctl = rig
    items = ctl.plan("screwdriver", link.get("nav", "/state"))
    assert [it.nav_id for it in items[:-1]] == [1, 4, 6]
    assert [s.skill for s in items[0].steps] == ["drive_to_object", "vla_pick", "secure_grip", "drive_to_box", "release"]
    assert items[0].box == 1
    assert [s.skill for s in items[-1].steps] == ["go_home"]


def test_hand_pick_for_classes_the_vla_does_not_handle(rig):
    robot, link, ctl = rig
    items = ctl.plan("eraser", link.get("nav", "/state"))
    assert items[0].steps[1].skill == "hand_pick"
    assert items[0].box == 2


def test_full_automatic_run(rig):
    robot, link, ctl = rig
    assert ctl.start("screwdriver", command="collect all screwdrivers", source="voice")["ok"]
    assert wait_for(lambda: ctl.mission.state == "finished", 60)
    assert all(st == DONE and mode == "auto" for _, _, st, mode in steps(ctl))
    assert not [t for t in robot.targets if t["class"] == "screwdriver"]   # all went into box 1
    phases = [p["skill"] for p in ctl.phases]
    assert phases[:5] == ["drive_to_object", "vla_pick", "secure_grip", "drive_to_box", "release"]
    assert phases[-1] == "go_home"


def test_failed_step_switches_to_manual_then_mark_done_and_resume(rig):
    robot, link, ctl = rig
    robot.fail_next.add("tag")                       # first box docking times out
    ctl.start("screwdriver")
    assert wait_for(lambda: ctl.mission.mode == "manual" and not ctl.busy())
    cur_item, cur_step = ctl.current()
    assert cur_step.skill == "drive_to_box" and cur_step.status == FAILED
    assert "Timed out docking" in cur_step.message
    assert ctl.mark_done()["ok"]                     # operator drove it by hand
    assert cur_step.status == DONE and cur_step.mode == "manual"
    assert ctl.current()[1].skill == "release"
    assert ctl.run_step()["ok"]                      # run Release with the button: labelled manual
    assert wait_for(lambda: not ctl.busy())
    assert cur_item.steps[4].status == DONE and cur_item.steps[4].mode == "manual"
    assert ctl.resume_auto()["ok"]
    assert wait_for(lambda: ctl.mission.state == "finished", 60)
    later = [s for it in ctl.mission.items[1:] for s in it.steps]
    assert all(s.mode == "auto" and s.status == DONE for s in later)


def test_interrupt_during_vla_pick(rig):
    robot, link, ctl = rig
    ctl.start("screwdriver")
    assert wait_for(lambda: ctl._running_skill == "vla_pick" and robot.episode["state"] == "running")
    assert ctl.interrupt("voice")["ok"]
    assert wait_for(lambda: not ctl.busy())
    item, step = ctl.current()
    assert step.skill == "vla_pick" and step.status == INTERRUPTED
    assert ctl.mission.mode == "manual"
    assert robot.episode["state"] == "canceled"
    assert item.steps[0].mode == "auto" and item.steps[0].status == DONE   # finished steps keep their label


def test_interrupt_while_driving_stops_the_base(rig):
    robot, link, ctl = rig
    ctl.start("screwdriver")
    assert wait_for(lambda: robot.job["active"])
    ctl.interrupt("button")
    assert wait_for(lambda: not ctl.busy())
    assert ctl.current()[1].status == INTERRUPTED
    assert robot.job["status"] == "Cancelled"


def test_skip_object_and_skip_step(rig):
    robot, link, ctl = rig
    robot.fail_next.add("item")
    ctl.start("screwdriver")
    assert ctl.set_include("obj6", False)["ok"]
    assert wait_for(lambda: ctl.mission.mode == "manual" and not ctl.busy())
    assert ctl.skip()["ok"]
    assert ctl.mission.items[0].steps[0].status == SKIPPED
    assert ctl.current()[1].skill == "vla_pick"
    assert not ctl.mission.items[2].include
    assert ctl.set_include("obj1", False)["ok"] is False      # already in progress


def test_new_command_during_run_is_held_then_queued(rig):
    robot, link, ctl = rig
    ctl.start("screwdriver")
    res = ctl.start("glue_stick", command="collect all glue sticks")
    assert res["pending"] and ctl.pending["object_class"] == "glue_stick"
    assert ctl.queue_pending()["ok"] and ctl.pending is None
    assert wait_for(lambda: ctl.mission.object_class == "glue_stick", 90)
    assert wait_for(lambda: ctl.mission.state == "finished", 60)


def test_queue_after_the_run_already_finished_starts_now(rig):
    robot, link, ctl = rig
    ctl.start("glue_stick")
    ctl.start("screwdriver", command="collect all screwdrivers")
    assert wait_for(lambda: ctl.mission.state == "finished", 60)
    assert ctl.pending is not None
    assert ctl.queue_pending()["ok"]
    assert ctl.mission.object_class == "screwdriver" and ctl.mission.state == "running"


def test_end_run_skips_open_steps(rig):
    robot, link, ctl = rig
    ctl.start("screwdriver")
    assert wait_for(lambda: ctl._running_skill == "vla_pick")
    ctl.end(go_home=False)
    assert ctl.mission.state == "ended"
    assert not any(s.status == WAITING for _, s in ctl._all_steps(ctl.mission))


def test_estop_blocks_driving(rig):
    robot, link, ctl = rig
    robot.estop = True
    ctl.start("screwdriver")
    assert wait_for(lambda: ctl.mission.mode == "manual")
    assert "E-STOP" in ctl.current()[1].message


def test_no_objects_on_map(rig):
    robot, link, ctl = rig
    robot.targets = []
    res = ctl.start("screwdriver")
    assert not res["ok"] and "Scan the map" in res["message"]


def test_adhoc_skill_refused_while_automatic(rig):
    robot, link, ctl = rig
    ctl.start("screwdriver")
    assert not ctl.run_skill("go_home")["ok"]


def test_custom_skill_registration():
    from numbat_laptop.demo.skills import skill

    @skill("test_wave", "Wave")
    def wave(ctx, target):
        return "waved"

    assert SKILLS["test_wave"].label == "Wave"
    SKILLS.pop("test_wave")
