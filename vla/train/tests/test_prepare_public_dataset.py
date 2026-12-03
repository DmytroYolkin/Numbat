"""Repairs of the public dry-run dataset (#16), on small synthetic tables with the same defects."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("lerobot", reason="run inside the VLA training environment (vla/env/README.md)")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_public_dataset as prep  # noqa: E402

FPS = 30
VEC = {"dtype": "float32", "shape": [6], "names": ["a"] * 6}
FEATURES = {
    "action": dict(VEC),
    "observation.state": dict(VEC),
    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    "frame_index": {"dtype": "int64", "shape": [1], "names": None},
    "episode_index": {"dtype": "int64", "shape": [1], "names": None},
    "index": {"dtype": "int64", "shape": [1], "names": None},
    "observation.images.front": {"dtype": "video", "shape": [240, 424, 3], "names": None},
}
LENGTHS = [4, 3]  # two episodes


def broken_table() -> pa.Table:
    """Like isYes/mycobot280-pick-place: 7 values, per-episode index, jittered float64 timestamps."""
    rows = sum(LENGTHS)
    frame = np.concatenate([np.arange(n) for n in LENGTHS])
    episode = np.concatenate([[e] * n for e, n in enumerate(LENGTHS)])
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(rows, 7)).astype(np.float32).tolist()
    return pa.table({
        "action": pa.array(vectors, pa.list_(pa.float32())),
        "observation.state": pa.array(vectors, pa.list_(pa.float32())),
        "timestamp": pa.array(frame / FPS + rng.uniform(-0.2, 0.2, rows), pa.float64()),
        "frame_index": pa.array(frame, pa.int64()),
        "episode_index": pa.array(episode, pa.int64()),
        "index": pa.array(frame, pa.int64()),  # restarts per episode: the defect
    })


def episodes_table() -> pa.Table:
    starts = np.cumsum([0] + LENGTHS[:-1])
    return pa.table({
        "episode_index": list(range(len(LENGTHS))),
        "dataset_from_index": starts.tolist(),
        "dataset_to_index": (starts + LENGTHS).tolist(),
    })


def test_global_index_from_episode_ranges():
    table, log = prep.fix_global_index(broken_table(), episodes_table())
    assert table.column("index").to_pylist() == list(range(sum(LENGTHS)))
    assert log and "global" in log[0]


def test_global_index_left_alone_when_correct():
    table, _ = prep.fix_global_index(broken_table(), episodes_table())
    again, log = prep.fix_global_index(table, episodes_table())
    assert log == [] and again.equals(table)


def test_global_index_rejects_inconsistent_episode_table():
    episodes = episodes_table().set_column(2, "dataset_to_index", pa.array([5, 7]))
    with pytest.raises(ValueError, match="do not fill"):
        prep.fix_global_index(broken_table(), episodes)


def test_timestamps_become_frame_index_over_fps():
    table, log = prep.fix_timestamps(broken_table(), FPS)
    frames = np.asarray(table.column("frame_index").to_pylist())
    assert np.allclose(table.column("timestamp").to_pylist(), frames / FPS)
    assert "frame_index/30" in log[0]
    _, log_again = prep.fix_timestamps(table, FPS)
    assert log_again == []


def test_cast_to_declared_types_keeps_values():
    features = json.loads(json.dumps(FEATURES))
    for name in ("action", "observation.state"):
        features[name]["shape"] = [7]
    before = broken_table()
    table, changed = prep.fix_table(before, features)
    assert table.schema.field("action").type == pa.list_(pa.float32(), 7)
    assert table.schema.field("timestamp").type == pa.float32()
    assert np.allclose(table.column("action").to_pylist(), before.column("action").to_pylist())
    assert {c.split(":")[0] for c in changed} == {"action", "observation.state", "timestamp"}


def test_cast_refuses_wrong_length():
    with pytest.raises(pa.ArrowInvalid):
        prep.fix_table(broken_table(), FEATURES)  # 7 values, 6 declared


def test_metadata_repaired_for_seven_values(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps({"fps": FPS, "features": FEATURES}))
    six = {"min": [0] * 6, "max": [0] * 6, "mean": [0] * 6, "std": [0] * 6, "count": [1]}
    (meta / "stats.json").write_text(json.dumps({"action": six, "observation.state": six}))
    table = broken_table()
    log = prep.repair_metadata(tmp_path, [table])
    info = json.loads((meta / "info.json").read_text())
    stats = json.loads((meta / "stats.json").read_text())
    assert info["features"]["action"]["shape"] == [7]
    assert info["features"]["action"]["names"][-1] == "gripper.pos"
    expected_mean = np.asarray(table.column("action").to_pylist()).mean(axis=0)
    assert np.allclose(stats["action"]["mean"], expected_mean, atol=1e-5)
    assert len(stats["observation.state"]["std"]) == 7
    assert len(log) == 4


def test_metadata_refuses_unknown_length(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps({"fps": FPS, "features": FEATURES}))
    (meta / "stats.json").write_text("{}")
    five = broken_table().set_column(0, "action", pa.array([[0.0] * 5] * sum(LENGTHS), pa.list_(pa.float32())))
    with pytest.raises(ValueError, match="no names known"):
        prep.repair_metadata(tmp_path, [five])
