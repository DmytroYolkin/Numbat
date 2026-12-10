"""Robot-free tests for the #207 arm jog: command -> IK -> joint targets, deadman, E-STOP, limits, episodes."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (_REPO_ROOT / "vla" / "recording", _REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from arm_jog import MAX_STEP_M, SPEED_MPS, Jogger, JogState, JogWorker, episode_metadata  # noqa: E402
from numbat_config import load_config  # noqa: E402
from pick_expert import MOCK_GRASP_OVERRIDES, MockArmTransport, ScriptedPickExpert  # noqa: E402
from session_runner import load_objects_catalog  # noqa: E402

CONFIG_DIR = _REPO_ROOT / "config"


@pytest.fixture()
def rig():
    cfg = load_config(CONFIG_DIR)
    carry = [math.radians(v) for v in cfg.robot["arm"]["carry_pose_deg"]]
    transport = MockArmTransport(carry, initial_gripper=1.0)
    expert = ScriptedPickExpert.from_config(transport, config_dir=CONFIG_DIR, grasp_overrides=MOCK_GRASP_OVERRIDES)
    expert.move_to_staging(1.0)                       # "Ready": gripper down above the pick zone
    transport.executed_commands.clear()
    return transport, expert


def _tcp(expert, joints):
    return expert.kin.tcp_in_base_footprint(joints)[:3, 3]


@pytest.mark.parametrize("axis,index", [("x", 0), ("y", 1), ("z", 2)])
def test_jog_moves_tcp_one_step_along_base_axis(rig, axis, index):
    transport, expert = rig
    jog = Jogger(expert)
    cur, _ = transport.read_joints()
    for sign in (1, -1):
        target = jog.next_target(cur, {axis: sign}, "normal")          # 3 cm/s x 0.1 s
        d = _tcp(expert, target) - _tcp(expert, cur)
        assert d[index] == pytest.approx(sign * SPEED_MPS["normal"] * 0.1, abs=5e-4)
        assert np.linalg.norm(np.delete(d, index)) < 5e-4          # no cross-talk
        assert max(abs(a - b) for a, b in zip(target, cur)) < math.radians(6)   # small joint step


def test_jog_yaw_keeps_position(rig):
    transport, expert = rig
    jog = Jogger(expert)
    cur, _ = transport.read_joints()
    target = jog.next_target(cur, {"yaw": 1}, "coarse")
    assert np.linalg.norm(_tcp(expert, target) - _tcp(expert, cur)) < 5e-4
    assert jog.tcp_bf(target)[3] == pytest.approx(jog.tcp_bf(cur)[3] + 3.0, abs=0.2)   # 30 deg/s x 0.1 s


def test_step_scales_with_tick_time_and_is_capped(rig):
    transport, expert = rig
    jog = Jogger(expert)
    cur, _ = transport.read_joints()
    for dt, expected in ((0.25, SPEED_MPS["normal"] * 0.25), (2.0, MAX_STEP_M)):   # slow driver; long stall
        d = _tcp(expert, jog.next_target(cur, {"x": 1}, "normal", dt)) - _tcp(expert, cur)
        assert d[0] == pytest.approx(expected, abs=5e-4)


def _worker(transport, expert):
    state = JogState()
    catalog = load_objects_catalog(CONFIG_DIR / "objects.yaml")
    return state, JogWorker(state, expert, transport, lambda f: episode_metadata(f, "test-jog", "train", catalog))


def test_deadman_estop_and_label_equals_target(rig):
    transport, expert = rig
    state, worker = _worker(transport, expert)
    assert worker.tick() == "idle"                       # no command yet
    state.command({"x": 1}, "normal", 1.0)
    assert worker.tick() == "moved"
    assert transport.published_labels[-1] == transport.executed_commands[-1]   # recorder action = sent target
    state.stamp = time.monotonic() - 1.0                 # button released > 0.3 s ago
    assert worker.tick() == "idle"
    state.command({"x": 1}, "normal", 1.0)
    state.actions.append(("estop", {}))
    assert worker.tick() == "idle" and state.estop
    n = len(transport.executed_commands)
    state.command({"x": 1}, "normal", 1.0)
    assert worker.tick() == "idle" and len(transport.executed_commands) == n
    state.actions.append(("reset", {}))
    state.command({"x": 1}, "normal", 1.0)
    assert worker.tick() == "moved"


def test_floor_limit_stops_without_sending(rig):
    transport, expert = rig
    state, worker = _worker(transport, expert)
    results = []
    for _ in range(200):                                 # 200 x 10 mm down: must hit a limit, never the floor
        state.command({"z": -1}, "coarse", 1.0)
        worker.last_tick = None                          # mock time does not advance: nominal 0.1 s per tick
        results.append(worker.tick())
        if results[-1] == "limit":
            break
    assert results[-1] == "limit"
    assert _tcp(expert, transport.read_joints()[0])[2] > 0.0
    assert "limit" in state.status["msg"]


def test_episode_start_stop_and_metadata(rig):
    transport, expert = rig
    state, worker = _worker(transport, expert)
    state.actions.append(("start", {"class_id": "eraser", "specimen_id": "eraser_02"}))
    worker.tick()
    assert transport.recording_active and state.status["recording"]
    meta = transport.active_metadata
    assert meta["collection_method"] == "teleop_jog" and meta["class_id"] == "eraser"
    assert meta["specimen_id"] == "eraser_02" and meta["instruction"] and meta["box_id"].startswith("box")
    state.command({"x": 1}, "normal", 0.0)
    worker.tick()
    state.actions.append(("stop", {}))
    worker.tick()
    assert not transport.recording_active and state.status["episodes"] == 1
    with pytest.raises(ValueError):
        episode_metadata({"class_id": "banana"}, "s", "train", load_objects_catalog(CONFIG_DIR / "objects.yaml"))
