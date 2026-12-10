"""capture_yolo (#205): session files, goal sampling, and — where ROS 2 and numbat_mock are installed —
both capture modes end to end on the mock (start → drive → stop/time limit → QA)."""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "capture_yolo"))
import capture_yolo as cy  # noqa: E402
import random_goals as rg  # noqa: E402

SQUARE = [(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0)]


def test_specimens_per_split_follow_dec019():
    spec = yaml.safe_load((REPO / "config" / "specimens.yaml").read_text(encoding="utf-8"))["specimens"]
    for split in ("train", "val", "test"):
        ids = cy.specimens_for(split)
        assert ids and ids == [s["id"] for s in spec if s["split"] == split]
    assert cy.specimens_for("bg") == []
    assert set(cy.specimens_for("train")).isdisjoint(cy.specimens_for("test"))


def test_session_yaml_is_what_prepare_labelling_reads():
    a = SimpleNamespace(split="val", light="bright", floor="light", layout="R1", minutes=2.5, mode="auto",
                        rate=1.0, note='cardboard "v2"')
    sid = cy.session_name(__import__("datetime").datetime(2026, 12, 11, 10, 0, 0), a)
    assert sid == "2026-12-11_10-00-00-val-bright-lightfloor-layoutR1-auto"
    meta = yaml.safe_load(cy.session_yaml(a, sid, ["eraser_02", "small_block_03"]))
    assert meta["split"] == "val" and meta["specimens"] == ["eraser_02", "small_block_03"]
    assert meta["duration_s"] == 150 and meta["mode"] == "auto" and meta["note"] == 'cardboard "v2"'


def test_goals_stay_inside_with_margin():
    rng = random.Random(1)
    last = None
    for _ in range(200):
        x, y, yaw = rg.sample_goal(SQUARE, 0.55, rng, last)
        assert 0.55 <= x <= 2.45 and 0.55 <= y <= 2.45 and -math.pi <= yaw <= math.pi
        last = (x, y)


def test_goals_in_a_rotated_polygon():
    c, s = math.cos(0.3), math.sin(0.3)
    poly = [(1 + c * x - s * y, 2 + s * x + c * y) for x, y in SQUARE]
    rng = random.Random(2)
    for _ in range(100):
        x, y, _ = rg.sample_goal(poly, 0.5, rng)
        assert rg.inside(poly, x, y) and rg.edge_distance(poly, x, y) >= 0.5


def test_margin_too_large_is_an_error():
    with pytest.raises(ValueError):
        rg.sample_goal(SQUARE, 1.6, random.Random(0), tries=200)


def test_parse_polygon_and_tbd_arena(tmp_path):
    assert rg.parse_polygon("0,0 3,0 3,3") == [(0, 0), (3, 0), (3, 3)]
    with pytest.raises(ValueError):
        rg.parse_polygon("0,0 3,0")
    arena = tmp_path / "arena.yaml"
    arena.write_text("floor_polygon_m: TBD\n", encoding="utf-8")
    assert rg.arena_polygon(arena) is None
    arena.write_text("floor_polygon_m: [[0, 0], [3, 0], [3, 3], [0, 3]]\n", encoding="utf-8")
    assert rg.arena_polygon(arena) == SQUARE


def test_depth_obstacle_band():
    np = pytest.importorskip("numpy")
    d = np.full((480, 640), 2.0, np.float32)
    assert not rg.depth_obstacle(d, 0.4)
    d[400:, :] = 0.2                       # floor in the lower rows: not an obstacle
    assert not rg.depth_obstacle(d, 0.4)
    d[200:260, 300:400] = 0.35             # something close in the middle band
    assert rg.depth_obstacle(d, 0.4)


def test_start_refuses_a_second_session(tmp_path, monkeypatch):
    (tmp_path / "active.json").write_text(json.dumps({"pid": os.getpid(), "session": "x"}), encoding="utf-8")
    rc = cy.main(["--root", str(tmp_path), "start", "--split", "train", "--layout", "R1", "--minutes", "1",
                  "--mode", "teleop"])
    assert rc == 1


# ------------------------------------------------------------------------------ mock end to end
def _ros_ready() -> bool:
    if shutil.which("ros2") is None or os.name == "nt":
        return False
    r = subprocess.run(["ros2", "pkg", "prefix", "numbat_mock"], capture_output=True, text=True)
    return r.returncode == 0


ros = pytest.mark.skipif(not _ros_ready(), reason="needs ROS 2 with numbat_mock built (dev container)")


def _domain_args() -> str:
    return "" if os.environ.get("ROS_DOMAIN_ID", "0") not in ("", "0") else "--allow-default-domain"


@pytest.fixture
def mock_robot():
    procs = [subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
             for cmd in (["ros2", "run", "numbat_mock", "mock_base", "--ros-args", "-p", "nav_speed_mps:=0.2"],
                         ["ros2", "run", "numbat_mock", "camera_replay"])]
    time.sleep(3.0)
    yield
    for p in procs:
        os.killpg(p.pid, signal.SIGINT)
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def _wait_phase(root: Path, timeout: float) -> dict:
    t_end = time.time() + timeout
    while time.time() < t_end:
        sts = [json.loads(p.read_text(encoding="utf-8")) for p in root.glob("*/status.json")]
        if sts and sts[0].get("phase") in ("done", "failed"):
            return sts[0]
        time.sleep(1.0)
    raise AssertionError("capture did not finish: " + "\n".join(p.read_text() for p in root.glob("*/capture.log")))


def _check_session(root: Path, st: dict) -> Path:
    sd = next(p.parent for p in root.glob("*/status.json"))
    log = (sd / "capture.log").read_text(encoding="utf-8")
    assert st["phase"] == "done", log
    assert (sd / "bag").is_dir() and (sd / "SHA256SUMS").read_text().strip()
    assert "/capture/color/image_raw" in (sd / "bag-info.txt").read_text()
    ex = json.loads((sd / "qa" / "exclude.json").read_text())
    # frames after QA spacing: a loaded CI runner gave only 3 in a 24 s session
    assert ex["total"] >= 3 and (sd / "qa" / "qa.json").is_file()
    assert not (root / "active.json").exists()
    return sd


@ros
def test_auto_mode_on_the_mock(tmp_path, mock_robot):
    rc = cy.main(["--root", str(tmp_path), "start", "--split", "train", "--layout", "M1", "--minutes", "0.6",
                  "--mode", "auto", "--recorder-args=" + _domain_args(),
                  "--drive-args=--polygon '-1,-1 2,-1 2,2 -1,2' --margin 0.5 --obstacle-m 0 --look-s 1 --seed 3"])
    assert rc == 0
    st = _wait_phase(tmp_path, 120)
    sd = _check_session(tmp_path, st)
    log = (sd / "capture.log").read_text()
    assert st["stopped_by"] == "time limit" and "goal 1:" in log and "goals_reached=" in log
    assert int(log.split("goals_reached=")[1].split()[0]) >= 1


@ros
def test_teleop_mode_on_the_mock_with_stop(tmp_path, mock_robot):
    port = 18888
    tele = subprocess.Popen([sys.executable, str(REPO / "tools" / "capture43" / "web_teleop.py"), "--map",
                             "--auto-topic", "/cmd_vel_auto", "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        rc = cy.main(["--root", str(tmp_path), "start", "--split", "test", "--layout", "M2", "--minutes", "5",
                      "--mode", "teleop", "--recorder-args=" + _domain_args()])
        assert rc == 0
        time.sleep(6.0)
        url = f"http://127.0.0.1:{port}"
        for _ in range(40):                                    # 4 s forward, deadman refreshed every 0.1 s
            urllib.request.urlopen(urllib.request.Request(url + "/cmd?vx=0.2&wz=0", method="POST"), timeout=2)
            time.sleep(0.1)
        status = json.loads(urllib.request.urlopen(url + "/status", timeout=2).read())
        trail = json.loads(urllib.request.urlopen(url + "/trail", timeout=2).read())
        assert status["src"] == "operator" and 0.05 < status["max_vx"] <= 0.2 + 1e-6
        assert trail["pose"] is not None and len(trail["trail"]) >= 3     # robot moved ≥ 10 cm on the map
        time.sleep(4.0)
        assert cy.main(["--root", str(tmp_path), "stop", "--wait", "90"]) == 0
        st = json.loads(next(tmp_path.glob("*/status.json")).read_text())
        assert st["stopped_by"] == "stop command"
        _check_session(tmp_path, st)
    finally:
        os.killpg(tele.pid, signal.SIGINT)
        tele.wait(timeout=10)
