import json

import pytest
from numbat_recording.session import Session


META = dict(instruction="Put the mock block in the box", class_id="mock-block", box_id="mock-box",
            specimen_id="MOCK-ONLY", position_cell="mock-A1", session_id="mock-session", distractor=False)
NAMES = [f"joint{i}" for i in range(1, 7)]


def make_session(tmp_path):
    return Session(tmp_path, META, NAMES)


def inputs(s, t):
    s.update("base", t, (4, 3, bytes([10, 20, 30]) * 12), 100 + t)
    s.update("wrist", t, (4, 3, bytes([40, 50, 60]) * 12), 200 + t)
    s.update("state", t, [0.0] * 6 + [0.4])
    s.dispatched(t, [0.01] * 6 + [0.5])


def test_complete_episode_metadata_clocks_and_distinct_action(tmp_path):
    s = make_session(tmp_path)
    s.start(10)
    for i in range(20):
        t = 10 + i / 10
        inputs(s, t)
        s.tick(t)
    path, report = s.stop(12)
    assert report["exportable"] and report["effective_rate_hz"] == 10
    assert report["frames_recorded"] == 20 and report["dropped_frames"] == 0
    assert report["metadata"] == META
    assert report["frames"][0]["action"] != report["frames"][0]["observation.state"]
    assert report["frames"][0]["source_stamp_s"]["base"] != report["frames"][0]["source_stamp_s"]["wrist"]
    assert len(list(path.glob("*.png"))) == 40
    assert json.loads((path / "episode.json").read_text())["exportable"]


@pytest.mark.parametrize("bad", ["base", "wrist", "state", "action", "skew", "scheduler", "motion"])
def test_invalid_episode_never_silently_exports(tmp_path, bad):
    s = make_session(tmp_path)
    s.start(10)
    inputs(s, 10)
    if bad in s.cache:
        s.cache[bad].clear()
    elif bad == "action":
        s.target = None
    elif bad == "skew":
        s.cache["base"].clear()
        s.update("base", 9.89, (4, 3, bytes(36)))
    elif bad == "motion":
        s.invalidate("guard rejected motion")
    s.tick(10)
    if bad == "scheduler":
        inputs(s, 10.3)
        s.tick(10.3)
    _, report = s.stop(11)
    assert not report["exportable"]
    assert report["dropped_frames"] or report["motion_failures"]


def test_controls_are_edges_and_discard_does_not_remove_saved_episodes(tmp_path):
    s = make_session(tmp_path)
    s.buttons([1], 0)
    pending = s.pending
    s.buttons([1], 0.1)
    assert s.pending == pending
    inputs(s, 0.1)
    s.tick(0.1)
    s.buttons([], 0.15)
    path, _ = s.buttons([2], 0.2)
    s.buttons([1], 1)
    s.buttons([3], 1.1)
    assert path.exists() and not list(tmp_path.glob(".pending-*"))
    s.buttons([], 2)
    s.buttons([1, 2], 2.1)
    assert s.pending is None


def test_cache_bound_and_bad_inputs(tmp_path):
    s = make_session(tmp_path)
    for i in range(200):
        inputs(s, i)
    assert all(len(q) == 32 for q in s.cache.values())
    with pytest.raises(ValueError):
        s.update("state", 201, [0] * 6 + [2])
    with pytest.raises(ValueError):
        s.update("base", 201, (4, 3, b"short"))
    with pytest.raises(ValueError):
        Session(tmp_path, {}, NAMES)


def test_timer_phase_and_small_jitter_do_not_create_false_drops(tmp_path):
    s = make_session(tmp_path)
    s.start(0.02)
    for t in (0.09, 0.189, 0.291, 0.389):
        inputs(s, t)
        s.tick(t)
    _, report = s.stop(0.49)
    assert report["exportable"] and report["frames_recorded"] == 4
    assert [r["timestamp"] for r in report["frames"]] == [0, 0.1, 0.2, 0.3]


def test_failure_between_episodes_clears_previous_target(tmp_path):
    s = make_session(tmp_path)
    inputs(s, 1)
    s.invalidate("motion failed before start")
    assert s.target is None
    s.start(1)
    s.tick(1)
    _, report = s.stop(1.1)
    assert report["drop_reasons"] == {"scheduler": 0, "no_dispatched_action": 1}
    assert not report["exportable"]


def test_per_episode_metadata_and_action_source_label(tmp_path):
    s = Session(tmp_path, joint_names=NAMES, action_source="label")
    with pytest.raises(ValueError):
        s.start(0.0)
    ep1_meta = {**META, "specimen_id": "SPEC-1", "position_cell": "r180_t10"}
    ep2_meta = {**META, "specimen_id": "SPEC-2", "position_cell": "r220_t-15", "distractor": True}
    s.start(0.0, metadata=ep1_meta)
    for i in range(5):
        t = i / 10
        s.update("base", t, (4, 3, bytes([10, 20, 30]) * 12))
        s.update("wrist", t, (4, 3, bytes([40, 50, 60]) * 12))
        s.update("state", t, [0.0] * 6 + [0.4])
        s.dispatched(t, [0.99] * 6 + [0.1])  # must be ignored in label mode
        s.label(t, [0.25] * 6 + [0.8])
        s.tick(t)
    _, rep1 = s.stop(0.5)
    assert rep1["exportable"] and rep1["action_source"] == "label"
    assert rep1["metadata"] == ep1_meta
    assert rep1["frames"][0]["action"] == [0.25] * 6 + [0.8]

    s.start(2.0, metadata=ep2_meta)
    for i in range(3):
        t = 2.0 + i / 10
        s.update("base", t, (4, 3, bytes([10, 20, 30]) * 12))
        s.update("wrist", t, (4, 3, bytes([40, 50, 60]) * 12))
        s.update("state", t, [0.1] * 6 + [0.3])
        s.label(t, [0.35] * 6 + [0.6])
        s.tick(t)
    _, rep2 = s.stop(2.3)
    assert rep2["exportable"] and rep2["metadata"] == ep2_meta


def test_50ms_skew_threshold_drops_60ms_skew(tmp_path):
    s = make_session(tmp_path)
    assert s.max_skew == 0.05
    s.start(10.0)
    s.update("base", 9.94, (4, 3, bytes(36)))
    s.update("wrist", 10.0, (4, 3, bytes(36)))
    s.update("state", 10.0, [0.0] * 6 + [0.4])
    s.dispatched(10.0, [0.01] * 6 + [0.5])
    s.tick(10.0)
    _, report = s.stop(10.1)
    assert not report["exportable"]
    assert report["drop_reasons"]["receive_skew"] == 1


@pytest.mark.parametrize("fmt,ext", [("jpeg", "jpg"), ("ppm", "ppm")])
def test_image_formats(tmp_path, fmt, ext):
    s = Session(tmp_path, META, NAMES, image_format=fmt)
    s.start(0.0)
    inputs(s, 0.0)
    s.tick(0.0)
    path, report = s.stop(0.1)
    assert report["exportable"] and report["image_format"] == fmt
    assert len(list(path.glob(f"*.{ext}"))) == 2
