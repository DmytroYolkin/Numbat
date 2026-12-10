#!/usr/bin/env python3
"""On-demand YOLO data capture (#205): one command to start, one to stop, one to ask.

  capture_yolo.py start --split train --layout R1 --minutes 10 --mode auto [--light bright --floor light]
  capture_yolo.py status
  capture_yolo.py stop

Runs where ROS runs (the robot's container, or numbat-dev at home), with the drivers, the map and, for
--mode auto, Nav2 already up (docs/friday-2026-12-11.md). `start` returns at once; a detached supervisor
  1. writes <root>/<session>/session.yaml (specimens of the split from config/specimens.yaml),
  2. records colour + registered depth + camera_info (≤ --rate Hz), /tf (map → odom from AMCL), /odom
     with tools/bag_presets.sh perception --max-rate, for --minutes or until `stop`,
  3. --mode auto: drives random Nav2 goals in arena.yaml floor_polygon_m (random_goals.py), or the
     2 × 2 m geofenced ring (capture43/auto_perimeter.py) while the polygon is TBD;
     --mode teleop: the operator drives with web_teleop (http://<robot>:8888, --map shows the arena),
  4. then writes bag-info.txt and SHA256SUMS and runs capture43/qa_bag.py and qa_select.py.
Progress is in <session>/status.json and <session>/capture.log; <root>/active.json names the running session.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shlex
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_ROOT = Path(os.environ.get("NUMBAT_CAPTURE_ROOT", Path.home() / "recordings" / "yolo-capture"))
SPLITS = ("train", "val", "test", "bg")
MODES = ("auto", "teleop")
DRIVE_EXIT = {0: "time limit", 2: "E-STOP", 3: "depth obstacle", 4: "Nav2 failures", 5: "no polygon"}


# ------------------------------------------------------------------------------ session files
def specimens_for(split: str, specimens_yaml: Path | None = None) -> list[str]:
    """Specimen ids of one split (DEC-019, config/specimens.yaml); bg = none."""
    if split == "bg":
        return []
    import yaml
    data = yaml.safe_load((specimens_yaml or REPO / "config" / "specimens.yaml").read_text(encoding="utf-8"))
    return [s["id"] for s in data["specimens"] if s.get("split") == split]


def session_name(now: dt.datetime, a) -> str:
    return f"{now:%Y-%m-%d_%H-%M-%S}-{a.split}-{a.light}-{a.floor}floor-layout{a.layout}-{a.mode}"


def session_yaml(a, sid: str, specimens: list[str]) -> str:
    def q(v: str) -> str:
        return json.dumps(v, ensure_ascii=False)
    return "\n".join([
        "issue: 205",
        f"session_id: {sid}",
        f"split: {a.split}",
        f"specimens: [{', '.join(specimens)}]",
        f"lighting: {a.light}",
        f"floor: {a.floor}",
        f"layout: {a.layout}",
        "object_rotation_deg: random",
        f"duration_s: {int(a.minutes * 60)}",
        f"mode: {a.mode}",
        f"rate_hz: {a.rate}",
        f"arena: {q('3 x 3 m cardboard walls, no floor tape (DEC-021)')}",
        f"note: {q(a.note)}",
        "",
    ])


def write_status(sd: Path, **kw) -> None:
    path = sd / "status.json"
    st = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    st.update(kw, updated=time.time())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                   # a finished child of this process is a zombie, not alive
        return Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
    except (OSError, IndexError):
        return True


def sha256sums(sd: Path) -> None:
    lines = []
    for f in sorted((sd / "bag").rglob("*")):
        if f.is_file():
            h = hashlib.sha256()
            with f.open("rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            lines.append(f"{h.hexdigest()}  {f.relative_to(sd).as_posix()}")
    (sd / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------ supervisor
class Stop(Exception):
    pass


def _signal_session(sid: int, sig: int) -> None:
    """Signal every process of the session (started with start_new_session, so sid = its pid). Not only the
    process group: `timeout` in bag_presets.sh moves `ros2 bag record` into a group of its own."""
    if subprocess.run(["pkill", f"-{int(sig)}", "-s", str(sid)], capture_output=True).returncode > 1:
        try:
            os.killpg(sid, sig)
        except ProcessLookupError:
            pass


def _stop_session(p: subprocess.Popen | None, sig=signal.SIGTERM, timeout=20.0) -> None:
    """SIGTERM like bag_presets' own --duration end (ros2 bag flushes the mcap), then SIGKILL."""
    if p is None:
        return
    if p.poll() is None:
        _signal_session(p.pid, sig)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _signal_session(p.pid, signal.SIGKILL)
            p.wait(timeout=5)
    t_end = time.time() + timeout                     # ros2 bag may outlive the shell briefly (not the ros2 daemon)
    while time.time() < t_end and subprocess.run(["pgrep", "-s", str(p.pid), "-f", "bag record"],
                                                           capture_output=True).returncode == 0:
        time.sleep(0.2)


def supervise(sd: Path) -> int:
    cfg = json.loads((sd / "capture.json").read_text(encoding="utf-8"))
    log = (sd / "capture.log").open("a", encoding="utf-8", buffering=1)

    def say(msg: str) -> None:
        log.write(f"{dt.datetime.now():%H:%M:%S} {msg}\n")

    def on_signal(*_):
        raise Stop()
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    duration = int(cfg["minutes"] * 60)
    rec_cmd = [str(REPO / "tools" / "bag_presets.sh"), "perception", "--max-rate", str(cfg["rate"]),
               "--duration", str(duration), "--output", str(sd / "bag")] + cfg.get("recorder_args", [])
    rec = drive = None
    stopped_by = "time limit"
    try:
        say("recorder: " + " ".join(rec_cmd))
        rec = subprocess.Popen(rec_cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write_status(sd, phase="recording", started=time.time(), duration_s=duration)
        time.sleep(cfg.get("drive_delay_s", 4.0))         # recorder up before the robot moves
        if cfg["mode"] == "auto":
            drive_min = max(0.1, (duration - cfg.get("drive_delay_s", 4.0) - 3.0) / 60.0)   # ends before the recorder
            goal_cmd = [sys.executable, str(HERE / "random_goals.py"), "--minutes", f"{drive_min:.3f}"]
            goal_cmd += cfg.get("drive_args", [])
            say("drive: " + " ".join(goal_cmd))
            drive = subprocess.Popen(goal_cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            time.sleep(2.0)
            if drive.poll() == 5:                          # floor_polygon_m TBD → geofenced ring
                ring = [sys.executable, str(REPO / "tools" / "capture43" / "auto_perimeter.py"), str(duration)]
                say("no polygon; fallback: " + " ".join(ring))
                drive = subprocess.Popen(ring, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        else:
            say("teleop: drive with web_teleop (http://<robot>:8888)")
        while rec.poll() is None:
            if drive is not None and drive.poll() not in (None, 0):
                stopped_by = DRIVE_EXIT.get(drive.returncode, f"drive exit {drive.returncode}")
                say(f"drive stopped: {stopped_by}; stopping the recorder")
                break
            time.sleep(0.5)
    except Stop:
        stopped_by = "stop command"
        say("stop requested")
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)     # a second stop must not break the QA step
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        _stop_session(drive, signal.SIGINT)
        _stop_session(rec, signal.SIGTERM, 30.0)
    write_status(sd, phase="qa", stopped_by=stopped_by, recorded_s=round(time.time() - read_json(sd / "status.json")["started"], 1))
    say(f"recording ended ({stopped_by})")
    ok = (sd / "bag").is_dir()
    if ok:
        info = subprocess.run(["ros2", "bag", "info", str(sd / "bag")], capture_output=True, text=True)
        (sd / "bag-info.txt").write_text(info.stdout + info.stderr, encoding="utf-8")
        sha256sums(sd)
        for script in ("qa_bag.py", "qa_select.py"):
            r = subprocess.run([sys.executable, str(REPO / "tools" / "capture43" / script), str(sd)],
                               stdout=log, stderr=subprocess.STDOUT)
            say(f"{script}: exit {r.returncode}")
            ok = ok and r.returncode == 0
    ex = read_json(sd / "qa" / "exclude.json") or {}
    write_status(sd, phase="done" if ok else "failed", frames=ex.get("total"), kept=ex.get("kept"))
    say(f"done: frames={ex.get('total')} kept={ex.get('kept')} ok={ok}")
    active = read_json(Path(cfg["root"]) / "active.json")
    if active and active.get("session") == str(sd):
        (Path(cfg["root"]) / "active.json").unlink(missing_ok=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------ commands
def cmd_start(a) -> int:
    root = Path(a.root)
    active = read_json(root / "active.json")
    if active and alive(active["pid"]):
        print(f"already capturing: {active['session']} (capture_yolo.py stop)", file=sys.stderr)
        return 1
    specimens = a.specimens.split(",") if a.specimens else specimens_for(a.split)
    sid = session_name(dt.datetime.now(), a)
    sd = root / sid
    sd.mkdir(parents=True)
    (sd / "session.yaml").write_text(session_yaml(a, sid, specimens), encoding="utf-8")
    cfg = dict(root=str(root), mode=a.mode, minutes=a.minutes, rate=a.rate,
               drive_args=shlex.split(a.drive_args),
               recorder_args=shlex.split(a.recorder_args))
    (sd / "capture.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    write_status(sd, phase="starting", mode=a.mode, split=a.split)
    p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_supervise", str(sd)],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, close_fds=True)
    (root / "active.json").write_text(json.dumps(dict(pid=p.pid, session=str(sd), started=time.time())),
                                      encoding="utf-8")
    print(f"capturing {a.minutes:g} min ({a.mode}, {a.split}, {len(specimens)} specimens) -> {sd}")
    if a.mode == "teleop":
        print("drive with web_teleop: http://<robot>:8888  (STOP = Space)")
    return 0


def describe(sd: Path) -> str:
    st = read_json(sd / "status.json") or {}
    phase = st.get("phase", "?")
    parts = [f"{sd.name}: {phase}"]
    if phase == "recording" and st.get("started"):
        parts.append(f"{time.time() - st['started']:.0f}/{st.get('duration_s', 0)} s")
    if st.get("stopped_by"):
        parts.append(f"stopped by {st['stopped_by']}")
    if st.get("frames") is not None:
        parts.append(f"frames {st['frames']}, kept {st.get('kept')}")
    return " · ".join(parts)


def cmd_status(a) -> int:
    root = Path(a.root)
    active = read_json(root / "active.json")
    if active and alive(active["pid"]):
        print("active  " + describe(Path(active["session"])))
    else:
        print("no capture running")
    for sd in sorted((p for p in root.glob("*/status.json")), reverse=True)[: a.last]:
        if not active or str(sd.parent) != active.get("session"):
            print("        " + describe(sd.parent))
    return 0


def cmd_stop(a) -> int:
    root = Path(a.root)
    active = read_json(root / "active.json")
    if not active or not alive(active["pid"]):
        print("no capture running")
        return 0
    sd = Path(active["session"])
    os.kill(active["pid"], signal.SIGINT)
    t_end = time.time() + a.wait
    while time.time() < t_end and alive(active["pid"]):
        time.sleep(0.5)
    print(describe(sd))
    return 0 if not alive(active["pid"]) else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_supervise"]:
        return supervise(Path(argv[1]))
    ap = argparse.ArgumentParser(description="On-demand YOLO data capture (#205)")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="sessions folder ($NUMBAT_CAPTURE_ROOT)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="start a capture session in the background")
    s.add_argument("--split", choices=SPLITS, required=True)
    s.add_argument("--layout", required=True, help="free tag, e.g. R1 (random placement 1)")
    s.add_argument("--minutes", type=float, required=True)
    s.add_argument("--mode", choices=MODES, required=True)
    s.add_argument("--light", default="bright", help="dim | bright | directional")
    s.add_argument("--floor", default="light", help="light | dark")
    s.add_argument("--rate", type=float, default=1.0, help="max colour+depth pairs per second")
    s.add_argument("--specimens", default="", help="comma list instead of the split's list")
    s.add_argument("--note", default="")
    s.add_argument("--drive-args", default="",
                   help='extra random_goals.py arguments, e.g. --drive-args="--margin 0.6"')
    s.add_argument("--recorder-args", default="", help="extra bag_presets.sh arguments")
    st = sub.add_parser("status", help="running session and the last ones")
    st.add_argument("--last", type=int, default=5)
    sp = sub.add_parser("stop", help="stop the running session (then QA runs)")
    sp.add_argument("--wait", type=float, default=120.0, help="seconds to wait for QA to finish")
    a = ap.parse_args(argv)
    if a.cmd == "start" and a.minutes <= 0:
        ap.error("--minutes must be > 0")
    return {"start": cmd_start, "status": cmd_status, "stop": cmd_stop}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
