#!/usr/bin/env python3
"""2-button hybrid kinesthetic VLA recorder: hand-guide to object -> Close & Return to carry pose."""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import signal
import stat
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as RosImage

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (_HERE, _REPO_ROOT / "config"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numbat_config import load_config  # noqa: E402
from pymycobot import MyCobot280  # noqa: E402

FPS = 10
DT = 1.0 / FPS
LIFT_J4_DEG = 105.0
RAW_ROOT = Path("/home/agilex/recordings/demos-raw")
ARCHIVE_ROOT = RAW_ROOT.with_name("demos-rejected")
EPISODE_NAME = re.compile(r"episode-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}")
JPEG_NAME = re.compile(r"(base|wrist)_[0-9]{6}\.jpg")


def active_episodes() -> list[Path]:
    return sorted(
        path for path in RAW_ROOT.glob("episode-*")
        if EPISODE_NAME.fullmatch(path.name) and not path.is_symlink()
        and (path / "episode.json").is_file()
    )


def episode_numbers(paths: list[Path], session_id: str) -> dict[str, int]:
    registry = RAW_ROOT / ".review-numbers.json"
    try:
        numbers = json.loads(registry.read_text(encoding="utf-8"))
    except FileNotFoundError:
        numbers = {}
    names = {path.name for path in paths}
    for path in ARCHIVE_ROOT.glob("episode-*"):
        if not EPISODE_NAME.fullmatch(path.name) or path.name in numbers or path.is_symlink():
            continue
        try:
            episode = json.loads((path / "episode.json").read_text(encoding="utf-8"))
            if episode["metadata"]["session_id"] == session_id:
                names.add(path.name)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    missing = sorted(names.difference(numbers))
    if missing:
        start = max(numbers.values(), default=0) + 1
        numbers.update((name, number) for number, name in enumerate(missing, start))
        RAW_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=RAW_ROOT, delete=False) as handle:
            json.dump(numbers, handle)
            staged = Path(handle.name)
        try:
            staged.replace(registry)
        finally:
            staged.unlink(missing_ok=True)
    return numbers


def review_index(paths: list[Path], numbers: dict[str, int]) -> list[dict]:
    episodes = []
    for path in sorted(paths, key=lambda path: numbers[path.name], reverse=True):
        try:
            episode = json.loads((path / "episode.json").read_text(encoding="utf-8"))
            meta = episode["metadata"]
            episodes.append({
                "name": path.name, "number": numbers[path.name],
                "fps": episode["fps"], "frames": len(episode["frames"]),
                "class_id": meta["class_id"], "specimen_id": meta["specimen_id"],
                "split": meta["split"],
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return episodes
JOINT_NAMES = [f"joint{i + 1}" for i in range(6)]
SPECIMENS = {
    "screwdriver": ("big", "small"),
    "eraser": ("green", "purple", "pink"),
    "glue_stick": ("big", "small"),
    "cube": ("purple", "cyan", "wood"),
}


class ArmIO:
    def __init__(self, port: str = "/dev/ttyACM0", baud: int = 115200) -> None:
        self.lock = threading.Lock()
        self.mc = MyCobot280(port, baudrate=baud, timeout=0.1)

    def read_state(self) -> tuple[list[float], float]:
        with self.lock:
            angles = None
            for _ in range(3):
                angles = self.mc.get_angles()
                if isinstance(angles, (tuple, list)) and len(angles) == 6:
                    break
                time.sleep(0.015)
            grip = None
            for _ in range(3):
                grip = self.mc.get_gripper_value()
                if not isinstance(grip, bool) and isinstance(grip, (int, float)) and math.isfinite(grip) and 0 <= grip <= 100:
                    break
                time.sleep(0.015)
        if not isinstance(angles, (tuple, list)) or len(angles) != 6:
            raise RuntimeError(f"invalid angles: {angles}")
        if grip is None or not (0 <= grip <= 100):
            grip = 50.0
        return [float(a) for a in angles], float(grip) / 100.0

    def release(self, keep_gripper_open: bool = True) -> None:
        with self.lock:
            if keep_gripper_open:
                for sid in range(1, 7):
                    self.mc.release_servo(sid)
                    time.sleep(0.015)
                self.mc.set_gripper_value(100, 60)
            else:
                self.mc.release_all_servos()

    def send_angles(self, deg: list[float], speed: int = 45) -> None:
        with self.lock:
            self.mc.send_angles([float(a) for a in deg], int(speed))

    def set_gripper(self, val_0_100: int, speed: int = 60) -> None:
        with self.lock:
            self.mc.set_gripper_value(int(max(0, min(100, val_0_100))), int(speed))


class CamCache(Node):
    def __init__(self) -> None:
        super().__init__("kinesthetic_cam_cache")
        self.lock = threading.Lock()
        self.imgs: dict[str, np.ndarray | None] = {"base": None, "wrist": None}
        self.counts: dict[str, int] = {"base": 0, "wrist": 0}
        self.create_subscription(RosImage, "/camera/color/image_raw", lambda m: self._cb("base", m), qos_profile_sensor_data)
        self.create_subscription(RosImage, "/wrist_camera/image_raw", lambda m: self._cb("wrist", m), qos_profile_sensor_data)

    def _cb(self, key: str, msg: RosImage) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))[:, :, :3]
        if "bgr" in msg.encoding.lower():
            arr = arr[:, :, ::-1]
        arr = np.ascontiguousarray(arr)
        with self.lock:
            self.imgs[key] = arr
            self.counts[key] += 1

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            b, w = self.imgs["base"], self.imgs["wrist"]
            c = dict(self.counts)
        if b is None or w is None:
            raise RuntimeError(f"missing camera frame (counts={c})")
        return b, w


class RecorderApp:
    def __init__(self, arm: ArmIO, cams: CamCache, carry_deg: list[float], catalog: dict, session_id: str) -> None:
        self.arm = arm
        self.cams = cams
        self.carry_deg = list(carry_deg)
        self.catalog = catalog
        self.session_id = session_id

        self.lock = threading.Lock()
        self.state = "idle"  # idle | recording | closing | moving
        self.msg = "ready: press 1. START to relax arm & begin recording"
        saved = active_episodes()
        self.episodes = len(saved)
        self.last_ep = saved[-1].name if saved else ""
        self.frames: list[tuple[list[float], np.ndarray, np.ndarray]] = []
        self.meta: dict[str, Any] = {}
        self.last_deg: list[float] = list(carry_deg)
        self.last_grip: float = 0.95
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _capture_sample(self) -> None:
        deg, grip = self.arm.read_state()
        b, w = self.cams.snapshot()
        s7 = [math.radians(a) for a in deg] + [max(0.0, min(1.0, grip))]
        with self.lock:
            self.last_deg, self.last_grip = deg, grip
            if self.state in ("recording", "closing"):
                self.frames.append((s7, b, w))

    def _loop(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(0.02, next_t - now))
                continue
            next_t = max(now, next_t + DT)
            with self.lock:
                st = self.state
            if st in ("recording", "closing"):
                try:
                    self._capture_sample()
                except Exception as e:
                    with self.lock:
                        self.msg = f"capture err: {e}"
            else:
                try:
                    deg, grip = self.arm.read_state()
                    with self.lock:
                        self.last_deg, self.last_grip = deg, grip
                except Exception:
                    pass

    def start_episode(self, form: dict) -> tuple[bool, str]:
        cls = form.get("class_id")
        if not isinstance(cls, str) or cls not in self.catalog or cls not in SPECIMENS:
            return False, f"unknown class {cls}"
        split = form.get("split")
        if split not in ("train", "val"):
            return False, "select train or val"
        specimen = form.get("specimen_id")
        if specimen not in SPECIMENS[cls]:
            return False, f"select a specimen for {cls}"
        info = self.catalog[cls]
        with self.lock:
            if self.state != "idle":
                return False, f"busy ({self.state})"
            self.frames = []
            self.meta = {
                "instruction": info["pick_instruction"],
                "class_id": cls,
                "box_id": f"box {info['box']}",
                "specimen_id": specimen,
                "position_cell": "kinesthetic",
                "session_id": self.session_id,
                "distractor": bool(form.get("distractor", False)),
                "episode_id": uuid.uuid4().hex,
                "split": split,
                "task_type": "pick",
                "collection_method": "kinesthetic_hybrid",
            }
            self.state = "moving"
            self.msg = "opening gripper & relaxing arm..."
        self.arm.set_gripper(100, 60)
        deadline = time.monotonic() + 1.4
        while time.monotonic() < deadline:
            try:
                _, g_now = self.arm.read_state()
                if g_now >= 0.90:
                    break
            except Exception:
                pass
            time.sleep(0.08)
        self.arm.release(keep_gripper_open=True)
        with self.lock:
            self.state = "recording"
            self.msg = f"RECORDING {cls} ({specimen}): guide arm to object, then press 2. CLOSE & RETURN"
        return True, "started"

    def close_and_return(self) -> tuple[bool, str]:
        with self.lock:
            if self.state != "recording":
                return False, f"not recording (state={self.state})"
            self.state = "closing"
            self.msg = "locking arm & closing gripper..."
        threading.Thread(target=self._do_close_return, daemon=True).start()
        return True, "closing"

    def _do_close_return(self) -> None:
        try:
            cur_deg, _ = self.arm.read_state()
            self.arm.send_angles(cur_deg, 50)
            time.sleep(0.15)
            self.arm.set_gripper(0, 65)
            time.sleep(1.0)
            cur_deg, _ = self.arm.read_state()
            if cur_deg[3] < 100.0:
                with self.lock:
                    self.msg = "lifting j4 to 105 deg..."
                lift_deg = list(cur_deg)
                lift_deg[3] = LIFT_J4_DEG
                self.arm.send_angles(lift_deg, 45)
                lift_deadline = time.monotonic() + 2.5
                while time.monotonic() < lift_deadline:
                    cur_deg, _ = self.arm.read_state()
                    if cur_deg[3] >= 100.0:
                        break
                    time.sleep(0.1)
                time.sleep(0.15)
            with self.lock:
                self.msg = "returning to starting pose..."
            self.arm.send_angles(self.carry_deg, 45)
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline:
                cur_deg, _ = self.arm.read_state()
                if max(abs(a - b) for a, b in zip(cur_deg, self.carry_deg)) <= 3.5:
                    break
                time.sleep(0.1)
            time.sleep(0.2)
            with self.lock:
                self.state = "moving"
                frames = list(self.frames)
                meta = dict(self.meta)
            if len(frames) < 2:
                raise RuntimeError(f"too few frames ({len(frames)})")
            ep_name = self._save_episode(frames, meta)
            with self.lock:
                self.episodes += 1
                self.last_ep = ep_name
                self.state = "idle"
                self.msg = f"SAVED {ep_name} ({len(frames)} frames, {len(frames)/FPS:.1f}s). Ready for next!"
        except Exception as e:
            with self.lock:
                self.state = "idle"
                self.msg = f"SAVE FAILED: {e}"

    def _save_episode(self, frames: list[tuple[list[float], np.ndarray, np.ndarray]], meta: dict) -> str:
        RAW_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        ep_name = f"episode-{stamp}-{meta['episode_id'][:8]}"
        tmp_dir = RAW_ROOT / f".pending-{ep_name}"
        out_dir = RAW_ROOT / ep_name
        tmp_dir.mkdir(parents=True, exist_ok=True)

        rows = []
        n = len(frames)
        for i, (s7, b_rgb, w_rgb) in enumerate(frames):
            next_s7 = frames[i + 1][0] if i + 1 < n else s7
            b_file = f"base_{i:06d}.jpg"
            w_file = f"wrist_{i:06d}.jpg"
            Image.fromarray(b_rgb).save(tmp_dir / b_file, format="JPEG", quality=92)
            Image.fromarray(w_rgb).save(tmp_dir / w_file, format="JPEG", quality=92)
            rows.append({
                "frame_index": i,
                "timestamp": round(i / FPS, 6),
                "observation.state": [round(v, 6) for v in s7],
                "action": [round(v, 6) for v in next_s7],
                "base": b_file,
                "wrist": w_file,
            })

        episode = {
            "schema_version": 1,
            "exportable": True,
            "fps": FPS,
            "joint_names": JOINT_NAMES,
            "units": {"positions": "rad", "gripper": "normalized_open_0_to_1"},
            "frames_recorded": n,
            "scheduled_slots": n,
            "dropped_frames": 0,
            "motion_failures": 0,
            "metadata": meta,
            "frames": rows,
        }
        (tmp_dir / "episode.json").write_text(json.dumps(episode) + "\n", encoding="utf-8")
        tmp_dir.rename(out_dir)
        return ep_name

    def replay_last(self) -> tuple[bool, str]:
        eps = sorted(p for p in RAW_ROOT.glob("episode-*") if p.is_dir())
        if not eps:
            return False, "no episodes to replay"
        with self.lock:
            if self.state != "idle":
                return False, f"busy ({self.state})"
            self.state = "moving"
            ep_dir = eps[-1]
            self.msg = f"replaying {ep_dir.name}..."
        threading.Thread(target=self._do_replay, args=(ep_dir,), daemon=True).start()
        return True, "replaying"

    def _do_replay(self, ep_dir: Path) -> None:
        try:
            ep = json.loads((ep_dir / "episode.json").read_text())
            rows = ep["frames"]
            if not rows:
                raise RuntimeError("empty episode")
            s0 = rows[0]["observation.state"]
            self.arm.send_angles([math.degrees(v) for v in s0[:6]], 45)
            self.arm.set_gripper(round(s0[6] * 100), 60)
            time.sleep(1.5)
            last_g = round(s0[6] * 100)
            for row in rows:
                t0 = time.monotonic()
                act = row["action"]
                self.arm.send_angles([math.degrees(v) for v in act[:6]], 55)
                g_cmd = round(act[6] * 100)
                if abs(g_cmd - last_g) >= 5:
                    self.arm.set_gripper(g_cmd, 65)
                    last_g = g_cmd
                dt_left = DT - (time.monotonic() - t0)
                if dt_left > 0:
                    time.sleep(dt_left)
            with self.lock:
                self.state = "idle"
                self.msg = f"REPLAY DONE: {ep_dir.name} ({len(rows)} frames, {len(rows)/FPS:.1f}s)"
        except Exception as e:
            with self.lock:
                self.state = "idle"
                self.msg = f"REPLAY FAILED: {e}"

    def discard(self) -> tuple[bool, str]:
        with self.lock:
            self.state = "idle"
            self.frames = []
            self.msg = "discarded — locking arm at current pose"
        try:
            cur_deg, _ = self.arm.read_state()
            self.arm.send_angles(cur_deg, 45)
        except Exception:
            pass
        return True, "discarded"

    def review_episodes(self) -> list[dict]:
        with self.lock:
            paths = active_episodes()
            return review_index(paths, episode_numbers(paths, self.session_id))

    def relabel_episode(self, form: dict) -> tuple[bool, str]:
        name, class_id, specimen = (form.get(key) for key in ("name", "class_id", "specimen_id"))
        if not isinstance(name, str) or not EPISODE_NAME.fullmatch(name):
            return False, "Invalid episode"
        if not isinstance(class_id, str) or class_id not in SPECIMENS or class_id not in self.catalog:
            return False, "Choose an object class"
        if specimen not in SPECIMENS[class_id]:
            return False, "Choose a specimen for that class"

        with self.lock:
            folder = RAW_ROOT / name
            metadata_path = folder / "episode.json"
            if folder not in active_episodes() or metadata_path.is_symlink():
                return False, "Episode is unavailable"
            try:
                data = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata = data["metadata"]
                if not isinstance(metadata, dict) or metadata.get("task_type") != "pick":
                    return False, "This episode is not a pick recording"
                info = self.catalog[class_id]
                metadata.update(
                    class_id=class_id,
                    specimen_id=specimen,
                    instruction=info["pick_instruction"],
                    box_id=f"box {info['box']}",
                )
                mode = stat.S_IMODE(metadata_path.stat().st_mode)
                staged = None
                try:
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as handle:
                        staged = Path(handle.name)
                        json.dump(data, handle)
                        handle.write("\n")
                    staged.chmod(mode)
                    staged.replace(metadata_path)
                finally:
                    if staged is not None:
                        staged.unlink(missing_ok=True)
            except (OSError, ValueError, TypeError, KeyError) as error:
                return False, f"Could not update episode label: {error}"
        return True, "Episode label updated"

    def archive_episode(self, name: Any) -> tuple[bool, str]:
        if not isinstance(name, str) or not EPISODE_NAME.fullmatch(name):
            return False, "Invalid episode"
        with self.lock:
            if self.state != "idle":
                return False, "Wait until recording has finished"
            path = RAW_ROOT / name
            paths = active_episodes()
            if path not in paths:
                return False, "Episode is unavailable"
            try:
                number = episode_numbers(paths, self.session_id)[name]
                ARCHIVE_ROOT.mkdir(parents=True, exist_ok=True)
                target = ARCHIVE_ROOT / name
                if target.exists():
                    return False, "An archive with this name already exists"
                path.rename(target)
            except OSError as error:
                return False, f"Could not archive episode: {error}"
            remaining = active_episodes()
            self.episodes = len(remaining)
            self.last_ep = remaining[-1].name if remaining else ""
            self.msg = f"Archived episode {number}"
            return True, self.msg

    def status_dict(self) -> dict[str, Any]:
        with self.lock:
            st = {
                "state": self.state,
                "msg": self.msg,
                "episodes": self.episodes,
                "last_episode": self.last_ep,
                "frames": len(self.frames),
                "joints_deg": [round(a, 1) for a in self.last_deg],
                "gripper": round(self.last_grip, 2),
            }
        with self.cams.lock:
            st["base_frames"] = self.cams.counts["base"]
            st["wrist_frames"] = self.cams.counts["wrist"]
        return st


PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1">
<title>Numbat Kinesthetic Recorder</title><style>
body{background:#111;color:#eee;font-family:sans-serif;margin:10px auto;max-width:920px;padding:0 10px}
.cams{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin:8px 0}
.cams img{width:48%;min-width:250px;max-width:440px;border-radius:8px;background:#000;border:1px solid #333}
.bigrow{display:flex;gap:12px;margin:12px 0;flex-wrap:wrap}
.big{flex:1;min-width:220px;font-size:24px;font-weight:bold;padding:24px 16px;border:none;border-radius:10px;color:#fff;cursor:pointer}
.start{background:#16a34a}.close{background:#2563eb}.big:disabled{opacity:0.4;cursor:not-allowed}
.smallrow{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
button.sm{font-size:15px;padding:10px 14px;border-radius:6px;border:1px solid #444;background:#222;color:#eee;cursor:pointer}
button.warn{background:#991b1b;border-color:#dc2626}
.meta{background:#1b1b1b;padding:10px;border-radius:8px;border:1px solid #333;display:flex;gap:10px;flex-wrap:wrap;align-items:center}
select,input{font-size:16px;padding:6px;background:#2a2a2a;color:#eee;border:1px solid #555;border-radius:4px}
#st{background:#1b1b1b;padding:10px;border-radius:8px;border:1px solid #333;font-family:monospace;white-space:pre-wrap;font-size:13px;margin-top:8px}
</style></head><body>
<h2>Numbat Hybrid Kinesthetic Recorder</h2>
<div class=cams>
  <img id=camBase alt="Base camera">
  <img id=camWrist alt="Wrist camera">
</div>
<div class=meta>
  <label>Class <select id=cls>CLASSES</select></label>
  <label>Specimen <select id=spec></select></label>
  <label>Split <select id=split><option>train</option><option>val</option></select></label>
</div>
<div class=bigrow>
  <button id=btnStart class="big start" onclick="post('/start',{class_id:cls.value,specimen_id:spec.value,split:split.value})">1. START<br><small>Relax arm &amp; record</small></button>
  <button id=btnClose class="big close" onclick="post('/close_return',{})">2. CLOSE &amp; RETURN<br><small>Grasp, lift &amp; save</small></button>
</div>
<div class=smallrow>
  <button class="sm warn" onclick="post('/discard',{})">Discard</button>
  <button class="sm" onclick="post('/replay',{})">Replay Last (moves arm)</button>
  <a class="sm" href="/review" target="_blank" rel="noopener">Watch Saved Episodes</a>
  <button class=sm onclick="post('/open_grip',{})">Open Gripper</button>
  <button class=sm onclick="post('/carry',{})">Go to Carry Pose</button>
  <button class=sm onclick="post('/relax',{})">Relax Arm</button>
</div>
<div id=st>loading...</div>
<script>
camBase.src='/base.mjpg';
camWrist.src='/wrist.mjpg';
const specimensByClass = SPECIMEN_OPTIONS;
function updateSpecimens() {
  const specimens = specimensByClass[cls.value] || [];
  spec.replaceChildren(...specimens.map(name => new Option(name, name)));
}
cls.addEventListener('change', updateSpecimens);
updateSpecimens();
async function post(u,b) {
  const response = await fetch(u,{method:'POST',body:JSON.stringify(b)});
  const result = await response.json();
  if (!result.ok) window.alert(result.msg);
  poll();
}
function poll(){
  fetch('/status').then(r=>r.json()).then(s=>{
    btnStart.disabled=(s.state!=='idle');
    btnClose.disabled=(s.state!=='recording');
    st.textContent=JSON.stringify(s,null,1);
  });
}
setInterval(poll,300);
poll();
</script></body></html>"""


REVIEW_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Numbat Episode Review</title>
<style>
body{background:#111;color:#eee;font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 12px}
.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
select,button{font:inherit;padding:8px} input{width:100%;margin:12px 0}
details{margin:12px 0}
summary{cursor:pointer;width:fit-content}
details form{margin-top:8px}
.views{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:12px}
figure{margin:0} figcaption{margin-bottom:5px} img{width:100%;background:#000;aspect-ratio:4/3;object-fit:contain}
a{color:#8ed2ff}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid #444;text-align:left}
th:nth-last-child(-n+3),td:nth-last-child(-n+3){text-align:right}
.subtotal,.grand-total{background:#242424;font-weight:650}
</style></head>
<body><a href="/">Recorder</a><h1>Review saved episodes</h1>
<div class="controls">
<label>Episode <select id="episode"></select></label>
<button id="play" disabled>Play</button>
<button id="archive" disabled>Archive episode</button>
<button id="refresh">Refresh list</button>
</div>
<details id="labelEditor" hidden>
<summary>Edit label</summary>
<form id="labelForm" class="controls">
<label>Class <select id="labelClass" required></select></label>
<label>Specimen <select id="labelSpecimen" required></select></label>
<button id="saveLabel" type="submit">Save label</button>
</form>
</details>
<label>Frame <output id="position">0 / 0</output><input id="frame" type="range" min="0" max="0" value="0" disabled></label>
<div class="views">
<figure><figcaption>Base camera</figcaption><img id="base" alt="Saved base camera frame"></figure>
<figure><figcaption>Wrist camera</figcaption><img id="wrist" alt="Saved wrist camera frame"></figure>
</div>
<p id="message" role="status"></p>
<h2 id="count-heading">Active dataset counts</h2>
<table aria-labelledby="count-heading">
<thead><tr><th scope="col">Class</th><th scope="col">Specimen</th><th scope="col">Train</th><th scope="col">Val</th><th scope="col">Total</th></tr></thead>
<tbody id="counts"></tbody>
</table>
<script>
const episode = document.querySelector('#episode');
const frame = document.querySelector('#frame');
const position = document.querySelector('#position');
const play = document.querySelector('#play');
const archive = document.querySelector('#archive');
const refresh = document.querySelector('#refresh');
const message = document.querySelector('#message');
const cameras = [...document.querySelectorAll('figure img')];
const countBody = document.querySelector('#counts');
const specimenCatalog = REVIEW_SPECIMEN_CATALOG;
const labelEditor = document.querySelector('#labelEditor');
const labelForm = document.querySelector('#labelForm');
const labelClass = document.querySelector('#labelClass');
const labelSpecimen = document.querySelector('#labelSpecimen');
const saveLabel = document.querySelector('#saveLabel');
labelClass.replaceChildren(new Option('Choose class', ''), ...Object.keys(specimenCatalog).map(
  name => new Option(name.replaceAll('_', ' '), name)));
let entries = [];
let timer = null;
let savingLabel = false;

function pause() {
  clearInterval(timer);
  timer = null;
  play.textContent = 'Play';
}
function render(index) {
  const item = entries[episode.selectedIndex];
  if (!item || !item.frames) return;
  frame.value = index;
  position.value = (index + 1) + ' / ' + item.frames;
  const number = String(index).padStart(6, '0');
  for (const camera of cameras) {
    camera.src = '/review/image/' + item.name + '/' + camera.id + '_' + number + '.jpg';
  }
}
function updateLabelButton() {
  const item = entries[episode.selectedIndex];
  saveLabel.disabled = savingLabel || !item || !labelClass.value || !labelSpecimen.value
    || (labelClass.value === item.class_id && labelSpecimen.value === item.specimen_id);
}
function setLabelSpecimens(selected = '') {
  const options = specimenCatalog[labelClass.value] || [];
  labelSpecimen.replaceChildren(new Option('Choose specimen', ''),
    ...options.map(name => new Option(name, name)));
  labelSpecimen.value = options.includes(selected) ? selected : '';
  updateLabelButton();
}
function selectEpisode() {
  pause();
  const item = entries[episode.selectedIndex];
  const canPlay = Boolean(item && item.frames);
  play.disabled = frame.disabled = !canPlay;
  archive.disabled = !item;
  labelEditor.hidden = !item;
  labelEditor.open = false;
  labelClass.value = item && Object.hasOwn(specimenCatalog, item.class_id) ? item.class_id : '';
  setLabelSpecimens(item?.specimen_id);
  frame.max = canPlay ? item.frames - 1 : 0;
  if (canPlay) render(0);
  else {
    frame.value = 0;
    position.value = '0 / 0';
    for (const camera of cameras) camera.removeAttribute('src');
  }
}
function renderCounts(items) {
  const groups = new Map(Object.entries(specimenCatalog).map(([classId, names]) => [
    classId, new Map(names.map(name => [name, {train: 0, val: 0, total: 0}])),
  ]));
  for (const item of items) {
    if (!groups.has(item.class_id)) groups.set(item.class_id, new Map());
    const specimens = groups.get(item.class_id);
    if (!specimens.has(item.specimen_id)) {
      specimens.set(item.specimen_id, {train: 0, val: 0, total: 0});
    }
    const count = specimens.get(item.specimen_id);
    if (item.split === 'train') count.train++;
    if (item.split === 'val') count.val++;
    count.total++;
  }
  const rows = [];
  function row(classId, specimen, count, style) {
    const element = document.createElement('tr');
    if (style) element.className = style;
    for (const value of [classId, specimen, count.train, count.val, count.total]) {
      const cell = document.createElement('td');
      cell.textContent = value;
      element.append(cell);
    }
    rows.push(element);
  }
  const grand = {train: 0, val: 0, total: 0};
  for (const [classId, specimens] of groups) {
    const label = classId.replaceAll('_', ' ');
    const subtotal = {train: 0, val: 0, total: 0};
    for (const [name, count] of specimens) {
      row(label, name, count);
      subtotal.train += count.train;
      subtotal.val += count.val;
      subtotal.total += count.total;
    }
    row(label, 'All specimens', subtotal, 'subtotal');
    grand.train += subtotal.train;
    grand.val += subtotal.val;
    grand.total += subtotal.total;
  }
  row('All classes', 'All specimens', grand, 'grand-total');
  countBody.replaceChildren(...rows);
}
async function loadEpisodes() {
  pause();
  const previous = episode.value;
  const response = await fetch('/review/episodes');
  if (!response.ok) throw new Error('Could not load saved episodes');
  entries = await response.json();
  renderCounts(entries);
  episode.replaceChildren(...entries.map(item => new Option(
    [item.number, item.class_id, item.specimen_id, item.split].join(' · '), item.name)));
  if (entries.some(item => item.name === previous)) episode.value = previous;
  message.textContent = entries.length ? '' : 'No saved episodes yet.';
  selectEpisode();
}
function updateList() {
  loadEpisodes().catch(error => { message.textContent = error.message; });
}
episode.addEventListener('change', selectEpisode);
labelClass.addEventListener('change', () => setLabelSpecimens());
labelSpecimen.addEventListener('change', updateLabelButton);
labelForm.addEventListener('submit', async event => {
  event.preventDefault();
  const item = entries[episode.selectedIndex];
  if (!item || saveLabel.disabled) return;
  const body = {name: item.name, class_id: labelClass.value, specimen_id: labelSpecimen.value};
  pause();
  savingLabel = true;
  updateLabelButton();
  try {
    const response = await fetch('/review/relabel', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok || !result.ok) throw new Error(result.msg || 'Could not save label');
    await loadEpisodes();
    message.textContent = 'Updated label for episode ' + item.number;
  } catch (error) {
    message.textContent = error.message;
  } finally {
    savingLabel = false;
    updateLabelButton();
  }
});
frame.addEventListener('input', () => { pause(); render(Number(frame.value)); });
refresh.addEventListener('click', updateList);
play.addEventListener('click', () => {
  if (timer !== null) { pause(); return; }
  const item = entries[episode.selectedIndex];
  if (Number(frame.value) === item.frames - 1) render(0);
  play.textContent = 'Pause';
  timer = setInterval(() => {
    const next = Number(frame.value) + 1;
    if (next >= item.frames) pause();
    else render(next);
  }, 1000 / item.fps);
});
archive.addEventListener('click', async () => {
  const item = entries[episode.selectedIndex];
  if (!item || !window.confirm('Archive episode ' + item.number + ' and exclude it from the dataset?')) return;
  const name = item.name;
  pause();
  archive.disabled = true;
  try {
    const response = await fetch('/review/archive', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({name}),
    });
    const result = await response.json();
    if (!result.ok) throw new Error(result.msg);
    await loadEpisodes();
    message.textContent = result.msg;
  } catch (error) {
    message.textContent = error.message;
  } finally {
    archive.disabled = !episode.value;
  }
});
updateList();
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-id", default="fri-kin-01")
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--no-start-motion", action="store_true", help="Open the recorder without commanding the carry pose")
    args = ap.parse_args()

    cfg = load_config(str(_REPO_ROOT / "config"))
    carry_deg = [float(a) for a in cfg.robot["arm"]["carry_pose_deg"]]
    from session_runner import load_objects_catalog
    catalog = load_objects_catalog(_REPO_ROOT / "config" / "objects.yaml")
    catalog["cube"] = {**catalog["small_block"], "pick_instruction": "pick up the cube"}
    classes = [class_id for class_id in SPECIMENS if class_id in catalog]

    rclpy.init()
    cams = CamCache()
    threading.Thread(target=lambda: rclpy.spin(cams), daemon=True).start()
    arm = ArmIO()
    if not args.no_start_motion:
        arm.send_angles(carry_deg, 45)
    app = RecorderApp(arm, cams, carry_deg, catalog, args.session_id)
    page = PAGE.replace("CLASSES", "".join(f"<option>{c}</option>" for c in classes))
    page = page.replace("SPECIMEN_OPTIONS", json.dumps(SPECIMENS)).encode()
    review_page = REVIEW_PAGE.replace("REVIEW_SPECIMEN_CATALOG", json.dumps(SPECIMENS)).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a): pass
        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream_mjpg(self, key: str):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while not app._stop.is_set():
                    with cams.lock:
                        arr = cams.imgs.get(key)
                    if arr is not None:
                        buf = io.BytesIO()
                        Image.fromarray(arr).save(buf, format="JPEG", quality=75)
                        jpg = buf.getvalue()
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode()
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def do_GET(self):
            if self.path == "/base.mjpg":
                return self._stream_mjpg("base")
            if self.path == "/wrist.mjpg":
                return self._stream_mjpg("wrist")
            if self.path == "/":
                return self._send(200, page, "text/html")
            if self.path == "/status":
                return self._send(200, json.dumps(app.status_dict()).encode())
            if self.path == "/review":
                return self._send(200, review_page, "text/html; charset=utf-8")
            if self.path == "/review/episodes":
                return self._send(200, json.dumps(app.review_episodes()).encode())
            if self.path.startswith("/review/image/"):
                parts = self.path.split("/")
                if len(parts) == 5 and EPISODE_NAME.fullmatch(parts[3]) and JPEG_NAME.fullmatch(parts[4]):
                    folder = RAW_ROOT / parts[3]
                    frame_path = folder / parts[4]
                    if not folder.is_symlink() and not frame_path.is_symlink():
                        try:
                            return self._send(200, frame_path.read_bytes(), "image/jpeg")
                        except OSError:
                            pass
            self._send(404, b"{}")

        def do_POST(self):
            try:
                n = min(int(self.headers.get("Content-Length", 0)), 4096)
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            if not isinstance(body, dict):
                return self._send(400, b"{}")
            if self.path == "/review/archive":
                ok, m = app.archive_episode(body.get("name"))
            elif self.path == "/review/relabel":
                ok, m = app.relabel_episode(body)
            elif self.path == "/start":
                ok, m = app.start_episode(body)
            elif self.path == "/close_return":
                ok, m = app.close_and_return()
            elif self.path == "/discard":
                ok, m = app.discard()
            elif self.path == "/replay":
                ok, m = app.replay_last()
            elif self.path == "/open_grip":
                arm.set_gripper(95, 60)
                ok, m = True, "opened"
            elif self.path == "/carry":
                arm.send_angles(carry_deg, 45)
                ok, m = True, "carry"
            elif self.path == "/relax":
                arm.release()
                ok, m = True, "relaxed"
            else:
                return self._send(404, b"{}")
            self._send(200, json.dumps({"ok": ok, "msg": m}).encode())

    def _sig(*_a):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"kinesthetic recorder on :{args.port} (session {args.session_id})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app._stop.set()
        cams.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
