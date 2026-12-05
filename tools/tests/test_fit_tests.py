"""Navigation fit-test tools (#26): each metric on synthetic data with a known error.

Pure-Python tests run everywhere (CI python job). Bag tests need rosbag2_py (dev container, CI ros job)
and run the real command line on synthetic MCAP bags.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from fit_tests import arena, geometry, metrics, synth  # noqa: E402
from fit_tests.geometry import Pose2D  # noqa: E402
from fit_tests.stops import detect_stops  # noqa: E402

FIT = ROOT / "tools" / "fit_test.py"


# ------------------------------------------------------------------ geometry and stops


def test_geometry_helpers():
    assert geometry.point_to_polyline(1.0, 0.03, [(0, 0), (2, 0)]) == pytest.approx(0.03)
    assert geometry.point_to_polyline(3.0, 0.0, [(0, 0), (2, 0)]) == pytest.approx(1.0)  # past the end
    x, y, yaw = geometry.compose((1.0, 0.0, math.pi / 2), (1.0, 0.0, 0.0))
    assert (x, y, yaw) == pytest.approx((1.0, 1.0, math.pi / 2))
    assert geometry.wrap(math.radians(350)) == pytest.approx(math.radians(-10))
    s = [Pose2D(0, 0, 0, math.radians(170)), Pose2D(1, 1, 0, math.radians(-170))]
    mid = geometry.interpolate(s, 0.5)
    assert mid.x == pytest.approx(0.5) and abs(math.degrees(mid.yaw)) == pytest.approx(180)  # across ±180°
    assert geometry.interpolate(s, 5.0) is None


def test_detect_stops_finds_each_dwell():
    series, _ = synth.stops_scenario(synth.ARENA_MARKS[:4], [(0, 0)] * 4)
    stops = detect_stops(series)
    assert len(stops) == 4
    assert all(2.0 <= s.duration <= 3.1 for s in stops)


# ------------------------------------------------------------------ metrics with known errors

MARK_ERRORS = [(3.0, 1.0)] * 8 + [(7.0, 0.5), (2.0, 4.0)]  # marks 9 (7 cm) and 10 (4°) fail


def test_amcl_errors_match_the_injected_errors():
    series, expected = synth.stops_scenario(synth.ARENA_MARKS, MARK_ERRORS)
    rows = metrics.stop_errors(series, series, synth.ARENA_MARKS, **metrics.NAV03)
    assert [r["target"] for r in rows] == [e["target"] for e in expected]
    for r, e in zip(rows, expected):
        assert r["err_cm"] == pytest.approx(e["err_cm"], abs=0.05)
        assert r["err_deg"] == pytest.approx(e["err_deg"], abs=0.05)
    assert [r["pass"] for r in rows] == [True] * 8 + [False, False]
    assert metrics.success_rows(rows)[-1] == ("all", 8, 10)


def test_amcl_order_and_unmatched_stop():
    series, _ = synth.stops_scenario(synth.ARENA_MARKS[:3], [(1.0, 0.0)] * 3)
    rows = metrics.stop_errors(series, series, synth.ARENA_MARKS, order=["1", "2", "3"], **metrics.NAV03)
    assert [r["target"] for r in rows] == ["1", "2", "3"]
    far = [("far", Pose2D(0, 9.0, 9.0, 0.0))]
    rows = metrics.stop_errors(series, series, far, **metrics.NAV03)
    assert rows and all(r["target"] == "" and r["pass"] is None for r in rows)
    assert metrics.success_rows(rows) == []  # unmatched stops are listed, not counted


@pytest.mark.parametrize("end_error, passes", [(0.2, True), (0.29, True), (0.4, False)])
def test_drift_loop(end_error, passes):
    series, exp = synth.loop_scenario(end_error)
    r = metrics.drift_loop(series)
    assert r["length_m"] == pytest.approx(exp["length_m"], rel=0.01)
    assert r["end_error_m"] == pytest.approx(end_error, abs=1e-3)
    assert r["drift_m_per_10m"] == pytest.approx(end_error * 10 / exp["length_m"], rel=0.01)
    assert r["pose_rate_hz"] == pytest.approx(50, rel=0.01)
    assert r["pass"] is passes


def test_drift_rate_below_30hz_fails():
    series, _ = synth.loop_scenario(0.1, hz=25.0)
    r = metrics.drift_loop(series)
    assert r["pass_drift"] and not r["pass_rate"] and not r["pass"]


def test_tracking_error_and_rate():
    poses, paths, cmds, exp = synth.tracking_scenario(amp_m=0.03)
    r = metrics.tracking_run(poses, paths, cmds)
    assert r["max_cm"] == pytest.approx(exp["max_cm"], abs=0.05)
    assert r["mean_cm"] == pytest.approx(100 * 0.03 * 2 / math.pi, abs=0.1)  # mean |sin| = 2/π
    assert r["controller_rate_hz"] == pytest.approx(20, rel=0.02)
    assert r["pass_mean"] and r["pass_p95"] and r["pass_max"] and r["pass_rate"]
    poses, paths, cmds, _ = synth.tracking_scenario(amp_m=0.0, offset_m=0.06, cmd_hz=15)
    r = metrics.tracking_run(poses, paths, cmds)
    assert r["mean_cm"] == pytest.approx(6.0, abs=0.05)
    assert not r["pass_mean"] and not r["pass_rate"]


def test_tracking_uses_the_latest_plan():
    poses, _, cmds, _ = synth.tracking_scenario(amp_m=0.0)
    t_mid = poses[len(poses) // 2].t
    paths = [(99.0, [(0.5, 1.5), (3.5, 1.5)]), (t_mid, [(0.5, 1.0), (3.5, 1.0)])]  # replanned halfway
    r = metrics.tracking_run(poses, paths, cmds)
    assert r["max_cm"] == pytest.approx(50.0, abs=0.1) and r["p95_cm"] == pytest.approx(50.0, abs=0.1)
    assert r["mean_cm"] == pytest.approx(25.0, abs=1.0)


def test_docking_measured_and_success_table():
    rows = metrics.docking_measured([
        {"station": "box_1", "dx_cm": "1.0", "dy_cm": "1.0", "dyaw_deg": "-2"},
        {"station": "box_1", "dx_cm": "2.0", "dy_cm": "0.5", "dyaw_deg": "0"},
        {"station": "home", "dx_cm": "0", "dy_cm": "0", "dyaw_deg": "3.5"},
    ])
    assert [r["pass"] for r in rows] == [True, False, False]
    assert metrics.success_rows(rows, group="target") == [("box_1", 1, 2), ("home", 0, 1), ("all", 1, 3)]
    from fit_tests import output

    table, md = output.success([("all", 16, 20)])
    assert table[0]["ci95_low"] == pytest.approx(0.584, abs=1e-3)  # numbat_bench Wilson CI (#7)
    assert "16/20" in md
    with pytest.raises(SystemExit):
        metrics.docking_measured([{"station": "x", "dx_cm": "a", "dy_cm": "0", "dyaw_deg": "0"}])


def test_repo_arena_is_tbd_and_never_guessed(tmp_path):
    with pytest.raises(SystemExit, match="TBD"):
        arena.floor_marks()
    with pytest.raises(SystemExit, match="TBD"):
        arena.docking_poses()
    cfg = synth.write_arena(ROOT / "config", tmp_path)
    marks = arena.floor_marks(cfg)
    assert [m[0] for m in marks] == [m[0] for m in synth.ARENA_MARKS]
    assert marks[3][1].x == pytest.approx(synth.ARENA_MARKS[3][1].x, abs=1e-4)
    assert [d[0] for d in arena.docking_poses(cfg)] == ["home", "box_1", "box_2", "box_3", "box_4"]


# ------------------------------------------------------------------ command line on synthetic bags


def _fit(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(FIT), *args, "--no-plot"], capture_output=True, text=True, check=False)


def _rows(out: Path) -> list[dict]:
    with (out / "rows.csv").open() as f:
        return list(csv.DictReader(f))


@pytest.fixture
def ros_bags():
    pytest.importorskip("rosbag2_py")
    pytest.importorskip("rclpy")


def test_cli_amcl_on_bag(ros_bags, tmp_path):
    cfg = synth.write_arena(ROOT / "config", tmp_path / "cfg")
    series, expected = synth.stops_scenario(synth.ARENA_MARKS, MARK_ERRORS)
    bag = synth.write_pose_bag(tmp_path / "amcl_bag", series)
    res = _fit("amcl", str(bag), "--config-dir", str(cfg), "--out", str(tmp_path / "out"))
    assert res.returncode == 0, res.stderr
    rows = _rows(tmp_path / "out")
    assert [r["target"] for r in rows] == [e["target"] for e in expected]
    for r, e in zip(rows, expected):  # through TF map→odom (rotated) ∘ odom→base
        assert float(r["err_cm"]) == pytest.approx(e["err_cm"], abs=0.1)
        assert float(r["err_deg"]) == pytest.approx(e["err_deg"], abs=0.1)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    table = next(iter(summary["success"].values()))
    assert table[-1]["successes"] == 8 and table[-1]["trials"] == 10
    assert "Wilson" in (tmp_path / "out" / "summary.md").read_text()


def test_cli_amcl_refuses_tbd_arena(ros_bags, tmp_path):
    series, _ = synth.stops_scenario(synth.ARENA_MARKS[:2], [(0, 0)] * 2)
    bag = synth.write_pose_bag(tmp_path / "b", series)
    res = _fit("amcl", str(bag), "--out", str(tmp_path / "out"))
    assert res.returncode != 0 and "TBD" in res.stderr


def test_cli_drift_on_bags(ros_bags, tmp_path):
    bags = []
    for name, err, hz in [("good", 0.2, 50.0), ("bad", 0.4, 50.0), ("slow", 0.1, 25.0)]:
        series, _ = synth.loop_scenario(err, hz=hz)
        bags.append(str(synth.write_pose_bag(tmp_path / name, series)))
    res = _fit("drift", *bags, "--out", str(tmp_path / "out"))
    assert res.returncode == 0, res.stderr
    rows = {r["bag"]: r for r in _rows(tmp_path / "out")}
    assert float(rows["good"]["drift_m_per_10m"]) == pytest.approx(0.2, abs=0.005)
    assert float(rows["bad"]["drift_m_per_10m"]) == pytest.approx(0.4, abs=0.005)
    assert float(rows["slow"]["pose_rate_hz"]) == pytest.approx(25, rel=0.02)
    assert [rows[b]["pass"] for b in ("good", "bad", "slow")] == ["True", "False", "False"]


def test_cli_tracking_on_bags(ros_bags, tmp_path):
    bags = []
    for name, amp, off in [("run1", 0.03, 0.0), ("run2", 0.0, 0.06)]:
        poses, paths, cmds, _ = synth.tracking_scenario(amp, off)
        bags.append(str(synth.write_pose_bag(tmp_path / name, poses, paths=paths, cmd_times=cmds)))
    res = _fit("tracking", *bags, "--out", str(tmp_path / "out"))
    assert res.returncode == 0, res.stderr
    rows = {r["bag"]: r for r in _rows(tmp_path / "out")}
    assert float(rows["run1"]["max_cm"]) == pytest.approx(3.0, abs=0.1)
    assert float(rows["run2"]["mean_cm"]) == pytest.approx(6.0, abs=0.1)
    assert float(rows["run1"]["controller_rate_hz"]) == pytest.approx(20, rel=0.03)
    assert rows["run1"]["pass_max"] == "True" and rows["run2"]["pass_mean"] == "False"


def test_cli_docking_bag_and_measured(ros_bags, tmp_path):
    cfg = synth.write_arena(ROOT / "config", tmp_path / "cfg")
    errors = [(1.0, 1.0), (1.5, 2.0), (3.0, 1.0), (1.0, 3.5), (0.5, 0.5)]  # box_2, box_3 fail
    series, _ = synth.stops_scenario(synth.ARENA_DOCKING, errors)
    bag = synth.write_pose_bag(tmp_path / "dock", series)
    res = _fit("docking", str(bag), "--config-dir", str(cfg), "--out", str(tmp_path / "out"))
    assert res.returncode == 0, res.stderr
    rows = _rows(tmp_path / "out")
    assert [r["target"] for r in rows] == ["home", "box_1", "box_2", "box_3", "box_4"]
    assert [r["pass"] for r in rows] == ["True", "True", "False", "False", "True"]

    measured = tmp_path / "measured.csv"
    measured.write_text("station,run,dx_cm,dy_cm,dyaw_deg\nbox_1,1,0.5,0.5,1\nbox_1,2,2.5,0,0\n")
    res = _fit("docking", "--measured", str(measured), "--out", str(tmp_path / "out2"))
    assert res.returncode == 0, res.stderr
    assert [r["pass"] for r in _rows(tmp_path / "out2")] == ["True", "False"]
