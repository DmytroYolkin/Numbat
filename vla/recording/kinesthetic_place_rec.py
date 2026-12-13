#!/usr/bin/env python3
"""Hybrid kinesthetic Place demonstration recorder (#62 / #141).

Workflow on the robot:
  0. HOLD OBJECT   - Move arm to carry_pose_deg (config/robot.yaml) and close gripper
                     to hold the object placed by the operator.
  1. START PLACE   - Relax arm servos (release_all_servos) while keeping gripper closed,
                     and record base + wrist images and 7-D state at 10 Hz as the
                     operator guides the object over the target box (box_1..box_4).
  2. DROP & RETURN - Lock arm at current pose, open gripper (100), hold for 0.6 s
                     while still recording, return smoothly to carry_pose_deg with
                     gripper open while still recording, then save the episode.

Pure-Python helpers (config loading, episode building, saving, review numbering,
archiving, and PlaceRecorderApp with injectable arm/camera backends) are importable
without ROS (rclpy/sensor_msgs) or hardware SDKs (pymycobot).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

FPS = 10
DT = 1.0 / FPS
DEFAULT_PORT = 8092
DEFAULT_HOLD_GRIP = 20
DEFAULT_OPEN_GRIP = 100
DEFAULT_DROP_HOLD_S = 0.6
RAW_ROOT = Path("/home/agilex/recordings/place-raw")
ARCHIVE_ROOT = RAW_ROOT.with_name("place-rejected")
ENV_CONFIG_DIR = "NUMBAT_CONFIG_DIR"

EPISODE_NAME = re.compile(r"episode-[0-9]{8}-[0-9]{6}-[a-f0-9]{8}")
JPEG_NAME = re.compile(r"(base|wrist)_[0-9]{6}\.jpg")
JOINT_NAMES: list[str] = [f"joint{i + 1}" for i in range(6)]


def default_config_dir() -> Path:
    """Resolve config directory from $NUMBAT_CONFIG_DIR or repository config/."""
    env = os.environ.get(ENV_CONFIG_DIR)
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "config"


def default_archive_root(raw_root: Path | str = RAW_ROOT) -> Path:
    """Return sibling place-rejected archive directory for a given raw_root."""
    return Path(raw_root).with_name("place-rejected")


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def clamp_grip(value: int | float) -> int:
    """Clamp a gripper command to the myCobot [0, 100] integer range."""
    if not _is_finite_number(value):
        raise ValueError(f"Invalid gripper value: {value!r}")
    return int(max(0, min(100, round(float(value)))))


def load_place_config(
    config_dir: Path | str | None = None,
    *,
    default_hold_grip: int = DEFAULT_HOLD_GRIP,
) -> dict[str, Any]:
    """Load canonical place classes, specimens, carry pose, and limits from config/*.yaml (DEC-010)."""
    import yaml  # Lazy import so module import only needs stdlib + numpy.

    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    objects_data = yaml.safe_load((cfg_dir / "objects.yaml").read_text(encoding="utf-8"))
    specimens_data = yaml.safe_load((cfg_dir / "specimens.yaml").read_text(encoding="utf-8"))
    robot_data = yaml.safe_load((cfg_dir / "robot.yaml").read_text(encoding="utf-8"))

    arm_cfg = robot_data["arm"]
    carry_pose_deg = [float(a) for a in arm_cfg["carry_pose_deg"]]
    if len(carry_pose_deg) != 6 or not all(math.isfinite(a) for a in carry_pose_deg):
        raise ValueError(f"Invalid carry_pose_deg in robot.yaml: {carry_pose_deg!r}")

    joint_limits_deg = [
        {
            "joint": str(lim["joint"]),
            "min": float(lim["min"]),
            "max": float(lim["max"]),
        }
        for lim in arm_cfg["joint_limits_deg"]
    ]
    serial_cfg = arm_cfg.get("serial") or {}
    serial = {
        "port": str(serial_cfg.get("port", "/dev/ttyACM0")),
        "baud": int(serial_cfg.get("baud", 115200)),
    }

    grasp_by_class = arm_cfg.get("grasp_by_class") or {}
    hold_default = clamp_grip(default_hold_grip)

    catalog: dict[str, dict[str, Any]] = {}
    for entry in objects_data["classes"]:
        class_id = str(entry["name"])
        box_id = int(entry["box"])
        if box_id < 1:
            raise ValueError(f"Invalid box id {box_id!r} for class {class_id!r}")
        place_instruction = str(entry["place_instruction"])
        pick_instruction = str(entry["pick_instruction"])

        # Honor per-class close_value from robot.yaml when measured (not "TBD"), else default_hold_grip.
        class_grasp = grasp_by_class.get(class_id) or {}
        raw_close = class_grasp.get("close_value")
        if _is_finite_number(raw_close) and 0.0 <= float(raw_close) <= 1.0:
            class_hold_grip = clamp_grip(float(raw_close) * 100.0)
        else:
            raw_obj_grip = entry.get("hold_grip")
            if _is_finite_number(raw_obj_grip):
                class_hold_grip = clamp_grip(raw_obj_grip)
            else:
                class_hold_grip = hold_default

        catalog[class_id] = {
            "id": int(entry["id"]),
            "class_id": class_id,
            "box_id": box_id,
            "box_station": f"box_{box_id}",
            "optional": bool(entry.get("optional", False)),
            "pick_instruction": pick_instruction,
            "place_instruction": place_instruction,
            "grasp_part": str(entry.get("grasp_part", "")),
            "hold_grip": class_hold_grip,
        }

    specimens_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    specimens_by_id: dict[str, dict[str, Any]] = {}
    for raw_spec in specimens_data["specimens"]:
        spec_id = str(raw_spec["id"])
        cls = str(raw_spec["class"])
        split = str(raw_spec["split"]).strip().lower()
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unexpected split {split!r} for specimen {spec_id!r}")
        spec = {
            "id": spec_id,
            "class_id": cls,
            "split": split,
            "colour": str(raw_spec.get("colour", "")),
            "brand": str(raw_spec.get("brand", "")),
            "notes": str(raw_spec.get("notes", "")),
        }
        specimens_by_id[spec_id] = spec
        specimens_by_class[cls].append(spec)

    for cls in catalog:
        specimens_by_class.setdefault(cls, [])

    place_cfg = arm_cfg.get("place") or {}
    place_settings: dict[str, Any] = {}
    for key, val in place_cfg.items():
        if _is_finite_number(val):
            place_settings[key] = float(val)

    return {
        "config_dir": cfg_dir,
        "catalog": catalog,
        "class_order": list(catalog.keys()),
        "specimens_by_class": dict(specimens_by_class),
        "specimens_by_id": specimens_by_id,
        "carry_pose_deg": carry_pose_deg,
        "joint_limits_deg": joint_limits_deg,
        "serial": serial,
        "place_settings": place_settings,
    }


def active_episodes(raw_root: Path | str = RAW_ROOT) -> list[Path]:
    """Return sorted active episode directories containing episode.json."""
    root = Path(raw_root)
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.glob("episode-*")
        if EPISODE_NAME.fullmatch(path.name)
        and not path.is_symlink()
        and (path / "episode.json").is_file()
    )


def episode_numbers(
    paths: list[Path],
    session_id: str,
    *,
    raw_root: Path | str = RAW_ROOT,
    archive_root: Path | str | None = None,
) -> dict[str, int]:
    """Assign and atomically persist monotonic review numbers across active and archived episodes."""
    raw_dir = Path(raw_root)
    arch_dir = Path(archive_root) if archive_root is not None else default_archive_root(raw_dir)
    registry = raw_dir / ".review-numbers.json"
    try:
        numbers = json.loads(registry.read_text(encoding="utf-8"))
    except FileNotFoundError:
        numbers = {}
    if not isinstance(numbers, dict):
        numbers = {}

    names = {path.name for path in paths}
    if arch_dir.exists():
        for path in arch_dir.glob("episode-*"):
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
        start = max((int(v) for v in numbers.values()), default=0) + 1
        numbers.update((name, number) for number, name in enumerate(missing, start))
        raw_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=raw_dir, delete=False) as handle:
            json.dump(numbers, handle)
            staged = Path(handle.name)
        try:
            staged.replace(registry)
        finally:
            staged.unlink(missing_ok=True)
    return numbers


def review_index(paths: list[Path], numbers: dict[str, int]) -> list[dict[str, Any]]:
    """Build descending review-number metadata summaries for active episodes."""
    episodes: list[dict[str, Any]] = []
    for path in sorted(paths, key=lambda p: numbers[p.name], reverse=True):
        try:
            episode = json.loads((path / "episode.json").read_text(encoding="utf-8"))
            meta = episode["metadata"]
            episodes.append({
                "name": path.name,
                "number": numbers[path.name],
                "fps": episode["fps"],
                "frames": len(episode["frames"]),
                "class_id": meta["class_id"],
                "box_id": meta.get("box_id"),
                "instruction": meta.get("instruction", ""),
                "specimen_id": meta["specimen_id"],
                "split": meta["split"],
            })
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return episodes


def build_place_metadata(
    *,
    class_id: Any,
    specimen_id: Any,
    catalog: dict[str, dict[str, Any]],
    specimens_by_id: dict[str, dict[str, Any]],
    session_id: str,
    requested_split: Any = None,
    hold_grip: int | float | None = None,
    distractor: bool = False,
    allow_test_specimen: bool = False,
    episode_id: str | None = None,
) -> dict[str, Any]:
    """Validate class/specimen/split isolation and construct canonical Place episode metadata."""
    if not isinstance(class_id, str) or class_id not in catalog:
        raise ValueError(f"Unknown place class {class_id!r}")
    if not isinstance(specimen_id, str) or specimen_id not in specimens_by_id:
        raise ValueError(f"Unknown specimen {specimen_id!r} for class {class_id!r}")

    spec = specimens_by_id[specimen_id]
    if spec["class_id"] != class_id:
        raise ValueError(
            f"Specimen {specimen_id!r} belongs to class {spec['class_id']!r}, not {class_id!r}"
        )

    spec_split = str(spec["split"])
    if requested_split is not None and str(requested_split).strip() != "":
        req_split = str(requested_split).strip().lower()
        if req_split != spec_split:
            raise ValueError(
                f"Split isolation violation: specimen {specimen_id!r} is assigned to "
                f"{spec_split!r} in specimens.yaml, cannot record as {req_split!r}"
            )

    if spec_split == "test" and not allow_test_specimen:
        raise ValueError(
            f"Held-out TEST specimen {specimen_id!r} selected! Recording into dataset is blocked "
            f"unless explicitly confirmed for test evaluation."
        )

    info = catalog[class_id]
    resolved_grip = clamp_grip(info["hold_grip"] if hold_grip is None else hold_grip)
    meta: dict[str, Any] = {
        "task": "place",
        "task_type": "place",
        "class_id": class_id,
        "box_id": int(info["box_id"]),
        "box_station": str(info["box_station"]),
        "instruction": str(info["place_instruction"]),
        "specimen_id": specimen_id,
        "split": spec_split,
        "session_id": str(session_id),
        "method": "kinesthetic_place",
        "collection_method": "kinesthetic_place",
        "position_cell": "kinesthetic_place",
        "distractor": bool(distractor),
        "hold_grip": resolved_grip,
        "episode_id": episode_id or uuid.uuid4().hex,
    }
    if spec_split == "test":
        meta["test_specimen_warning"] = True
    return meta


def build_episode_dict(
    states_7d: Sequence[Sequence[float]],
    meta: dict[str, Any],
    *,
    fps: int = FPS,
    joint_names: Sequence[str] = JOINT_NAMES,
) -> dict[str, Any]:
    """Build a schema_version=1 episode.json payload compatible with qa_demos.py and export.py."""
    n = len(states_7d)
    if n < 2:
        raise ValueError(f"Episode requires at least 2 frames, got {n}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    joints = list(joint_names)
    if len(joints) != 6:
        raise ValueError(f"Expected 6 joint_names, got {len(joints)}")

    cleaned_states: list[list[float]] = []
    for idx, raw_s7 in enumerate(states_7d):
        s7 = [float(v) for v in raw_s7]
        if len(s7) != 7 or not all(math.isfinite(v) for v in s7):
            raise ValueError(f"Invalid 7-D state at frame {idx}: {raw_s7!r}")
        if not 0.0 <= s7[6] <= 1.0:
            raise ValueError(f"Gripper state out of [0, 1] at frame {idx}: {s7[6]!r}")
        cleaned_states.append(s7)

    rows: list[dict[str, Any]] = []
    for i, s7 in enumerate(cleaned_states):
        next_s7 = cleaned_states[i + 1] if i + 1 < n else s7
        rows.append({
            "frame_index": i,
            "timestamp": round(i / fps, 6),
            "observation.state": [round(v, 6) for v in s7],
            "action": [round(v, 6) for v in next_s7],
            "base": f"base_{i:06d}.jpg",
            "wrist": f"wrist_{i:06d}.jpg",
        })

    return {
        "schema_version": 1,
        "exportable": True,
        "fps": int(fps),
        "joint_names": joints,
        "units": {"positions": "rad", "gripper": "normalized_open_0_to_1"},
        "frames_recorded": n,
        "scheduled_slots": n,
        "dropped_frames": 0,
        "motion_failures": 0,
        "metadata": dict(meta),
        "frames": rows,
    }


def _save_rgb_jpeg(rgb: np.ndarray, dest: Path, *, quality: int = 92) -> None:
    from PIL import Image  # Lazy import (SYS-03).

    arr = np.asarray(rgb, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(dest, format="JPEG", quality=quality)


def _encode_rgb_jpeg(rgb: np.ndarray, *, quality: int = 80) -> bytes:
    from PIL import Image  # Lazy import (SYS-03).

    buf = io.BytesIO()
    arr = np.asarray(rgb, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def save_episode(
    frames: Sequence[tuple[Sequence[float], np.ndarray, np.ndarray]],
    meta: dict[str, Any],
    *,
    raw_root: Path | str = RAW_ROOT,
    fps: int = FPS,
    stamp: str | None = None,
) -> tuple[str, Path]:
    """Atomically write JPEG frames and episode.json into raw_root/episode-YYYYMMDD-HHMMSS-<hex8>."""
    if len(frames) < 2:
        raise RuntimeError(f"too few frames ({len(frames)})")

    raw_dir = Path(raw_root)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ep_id = str(meta.get("episode_id") or uuid.uuid4().hex)
    ep_meta = dict(meta)
    ep_meta["episode_id"] = ep_id
    ts_stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
    ep_name = f"episode-{ts_stamp}-{ep_id[:8]}"
    tmp_dir = raw_dir / f".pending-{ep_name}"
    out_dir = raw_dir / ep_name

    episode = build_episode_dict([f[0] for f in frames], ep_meta, fps=fps)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        for row, (_, b_rgb, w_rgb) in zip(episode["frames"], frames):
            _save_rgb_jpeg(b_rgb, tmp_dir / row["base"], quality=92)
            _save_rgb_jpeg(w_rgb, tmp_dir / row["wrist"], quality=92)
        (tmp_dir / "episode.json").write_text(json.dumps(episode) + "\n", encoding="utf-8")
        tmp_dir.rename(out_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return ep_name, out_dir


class ArmIO:
    """Thread-safe wrapper around MyCobot280 serial I/O (lazy-imports pymycobot)."""

    def __init__(self, port: str = "/dev/ttyACM0", baud: int = 115200, *, mc: Any = None) -> None:
        self.lock = threading.Lock()
        if mc is None:
            from pymycobot import MyCobot280  # Lazy import so tests run without hardware SDK.

            mc = MyCobot280(port, baudrate=baud, timeout=0.1)
        self.mc = mc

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
                if _is_finite_number(grip) and 0 <= grip <= 100:
                    break
                time.sleep(0.015)
        if not isinstance(angles, (tuple, list)) or len(angles) != 6:
            raise RuntimeError(f"invalid angles: {angles}")
        if grip is None or not _is_finite_number(grip) or not (0 <= grip <= 100):
            grip = 50.0
        return [float(a) for a in angles], float(grip) / 100.0

    def release(self) -> None:
        with self.lock:
            self.mc.release_all_servos()

    def send_angles(self, deg: Sequence[float], speed: int = 45) -> None:
        with self.lock:
            self.mc.send_angles([float(a) for a in deg], int(speed))

    def set_gripper(self, val_0_100: int, speed: int = 60) -> None:
        with self.lock:
            self.mc.set_gripper_value(clamp_grip(val_0_100), int(speed))


class CamCache:
    """Thread-safe base + wrist camera frame cache (lazy-imports rclpy/sensor_msgs)."""

    def __init__(
        self,
        *,
        connect_ros: bool = True,
        node_name: str = "kinesthetic_place_cam_cache",
        base_topic: str = "/camera/color/image_raw",
        wrist_topic: str = "/wrist_camera/image_raw",
    ) -> None:
        self.lock = threading.Lock()
        self.imgs: dict[str, np.ndarray | None] = {"base": None, "wrist": None}
        self.counts: dict[str, int] = {"base": 0, "wrist": 0}
        self.node: Any = None

        if connect_ros:
            import rclpy
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Image as RosImage

            self.node = rclpy.create_node(node_name)
            self.node.create_subscription(
                RosImage, base_topic, lambda m: self._cb("base", m), qos_profile_sensor_data
            )
            self.node.create_subscription(
                RosImage, wrist_topic, lambda m: self._cb("wrist", m), qos_profile_sensor_data
            )

    def _cb(self, key: str, msg: Any) -> None:
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, -1))[:, :, :3]
        if "bgr" in str(msg.encoding).lower():
            arr = arr[:, :, ::-1]
        self.update_frame(key, np.ascontiguousarray(arr))

    def update_frame(self, key: str, rgb: np.ndarray) -> None:
        if key not in self.imgs:
            raise KeyError(f"Unknown camera key {key!r}")
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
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

    def snapshot_one(self, key: str) -> np.ndarray | None:
        with self.lock:
            return self.imgs.get(key)

    def destroy_node(self) -> None:
        if self.node is not None:
            self.node.destroy_node()
            self.node = None


class PlaceRecorderApp:
    """State machine and 10 Hz recorder for hybrid kinesthetic Place demonstrations."""

    def __init__(
        self,
        arm: Any,
        cams: Any,
        carry_deg: Sequence[float],
        catalog: dict[str, dict[str, Any]],
        specimens_by_id: dict[str, dict[str, Any]],
        session_id: str,
        *,
        raw_root: Path | str = RAW_ROOT,
        archive_root: Path | str | None = None,
        fps: int = FPS,
        default_hold_grip: int = DEFAULT_HOLD_GRIP,
        open_grip: int = DEFAULT_OPEN_GRIP,
        drop_hold_s: float = DEFAULT_DROP_HOLD_S,
        prep_settle_s: float = 0.5,
        lock_settle_s: float = 0.15,
        return_settle_s: float = 0.2,
        carry_timeout_s: float = 3.5,
        return_timeout_s: float = 3.5,
        pose_tol_deg: float = 3.5,
        poll_interval_s: float = 0.1,
        allow_test_specimens: bool = False,
        start_loop: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.arm = arm
        self.cams = cams
        self.carry_deg = [float(a) for a in carry_deg]
        self.catalog = catalog
        self.specimens_by_id = specimens_by_id
        self.session_id = str(session_id)
        self.raw_root = Path(raw_root)
        self.archive_root = Path(archive_root) if archive_root is not None else default_archive_root(self.raw_root)
        self.fps = int(fps)
        self.dt = 1.0 / self.fps
        self.default_hold_grip = clamp_grip(default_hold_grip)
        self.open_grip = clamp_grip(open_grip)
        self.drop_hold_s = float(drop_hold_s)
        self.prep_settle_s = float(prep_settle_s)
        self.lock_settle_s = float(lock_settle_s)
        self.return_settle_s = float(return_settle_s)
        self.carry_timeout_s = float(carry_timeout_s)
        self.return_timeout_s = float(return_timeout_s)
        self.pose_tol_deg = float(pose_tol_deg)
        self.poll_interval_s = float(poll_interval_s)
        self.allow_test_specimens = bool(allow_test_specimens)
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn

        self.lock = threading.Lock()
        self.state = "idle"  # idle | prepping | recording | dropping | moving
        self.msg = "ready: press 0. HOLD OBJECT, then 1. START PLACE to relax arm & record"
        saved = active_episodes(self.raw_root)
        self.episodes = len(saved)
        self.last_ep = saved[-1].name if saved else ""
        self.frames: list[tuple[list[float], np.ndarray, np.ndarray]] = []
        self.meta: dict[str, Any] = {}
        self.last_deg: list[float] = list(self.carry_deg)
        self.last_grip: float = self.open_grip / 100.0
        self.last_hold_grip: int = self.default_hold_grip
        self.holding_object: bool = False
        self.last_error: str = ""
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._loop_thread: threading.Thread | None = None

        if start_loop:
            self._loop_thread = threading.Thread(target=self._loop, daemon=True)
            self._loop_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._loop_thread is not None and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=1.0)

    def wait_worker(self, timeout: float = 10.0) -> None:
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

    def _wait_for_pose(self, target_deg: list[float], timeout_s: float) -> bool:
        deadline = self._monotonic() + timeout_s
        while True:
            cur_deg, cur_grip = self.arm.read_state()
            with self.lock:
                self.last_deg, self.last_grip = cur_deg, cur_grip
            if max(abs(a - b) for a, b in zip(cur_deg, target_deg)) <= self.pose_tol_deg:
                return True
            if self._monotonic() >= deadline:
                return False
            self._sleep(self.poll_interval_s)

    def capture_sample(self) -> list[float]:
        """Read 6 joint angles + gripper and base/wrist frames, appending if recording or dropping."""
        deg, grip = self.arm.read_state()
        b, w = self.cams.snapshot()
        s7 = [math.radians(a) for a in deg] + [max(0.0, min(1.0, float(grip)))]
        with self.lock:
            self.last_deg, self.last_grip = deg, float(grip)
            if self.state in ("recording", "dropping"):
                self.frames.append((s7, b, w))
        return s7

    def _loop(self) -> None:
        next_t = self._monotonic()
        while not self._stop.is_set():
            now = self._monotonic()
            if now < next_t:
                self._sleep(min(0.02, next_t - now))
                continue
            next_t = max(now, next_t + self.dt)
            with self.lock:
                st = self.state
            if st in ("recording", "dropping"):
                try:
                    self.capture_sample()
                except Exception as exc:
                    with self.lock:
                        self.msg = f"capture err: {exc}"
            else:
                try:
                    deg, grip = self.arm.read_state()
                    with self.lock:
                        self.last_deg, self.last_grip = deg, grip
                except Exception:
                    pass

    def prep_hold_object(
        self,
        form: dict[str, Any] | None = None,
        *,
        blocking: bool = False,
    ) -> tuple[bool, str]:
        """Button 0 (HOLD OBJECT): move arm to carry_pose_deg and close gripper to hold object."""
        payload = form or {}
        raw_grip = payload.get("hold_grip")
        if raw_grip is None:
            cls = payload.get("class_id")
            if isinstance(cls, str) and cls in self.catalog:
                raw_grip = self.catalog[cls]["hold_grip"]
            else:
                raw_grip = self.default_hold_grip
        try:
            hold_grip = clamp_grip(raw_grip)
        except ValueError as exc:
            return False, str(exc)

        with self.lock:
            if self.state != "idle":
                return False, f"busy ({self.state})"
            self.state = "prepping"
            self.last_hold_grip = hold_grip
            self.last_error = ""
            self.msg = f"moving to carry pose & closing gripper to {hold_grip}..."

        if blocking:
            self._do_prep_hold(hold_grip)
            with self.lock:
                if self.last_error:
                    return False, self.msg
                return True, self.msg

        worker = threading.Thread(target=self._do_prep_hold, args=(hold_grip,), daemon=True)
        self._worker = worker
        worker.start()
        return True, "prepping"

    def _do_prep_hold(self, hold_grip: int) -> None:
        try:
            self.arm.send_angles(self.carry_deg, 45)
            self._wait_for_pose(self.carry_deg, timeout_s=self.carry_timeout_s)
            with self.lock:
                self.msg = f"closing gripper to {hold_grip} to hold object..."
            self.arm.set_gripper(hold_grip, 60)
            self._sleep(self.prep_settle_s)
            cur_deg, cur_grip = self.arm.read_state()
            with self.lock:
                self.last_deg, self.last_grip = cur_deg, cur_grip
                self.holding_object = True
                self.state = "idle"
                self.msg = (
                    f"HOLDING OBJECT at carry pose (grip={hold_grip}, measured={cur_grip:.2f}). "
                    f"Press 1. START PLACE to relax arm & record."
                )
        except Exception as exc:
            with self.lock:
                self.holding_object = False
                self.state = "idle"
                self.last_error = str(exc)
                self.msg = f"HOLD PREP FAILED: {exc}"

    def start_episode(self, form: dict[str, Any]) -> tuple[bool, str]:
        """Button 1 (START PLACE): relax arm servos (keeping gripper closed) and start 10 Hz recording."""
        raw_hold = form.get("hold_grip")
        if raw_hold is None:
            cls = form.get("class_id")
            if isinstance(cls, str) and cls in self.catalog:
                raw_hold = self.last_hold_grip if self.holding_object else self.catalog[cls]["hold_grip"]
            else:
                raw_hold = self.last_hold_grip

        try:
            meta = build_place_metadata(
                class_id=form.get("class_id"),
                specimen_id=form.get("specimen_id"),
                catalog=self.catalog,
                specimens_by_id=self.specimens_by_id,
                session_id=self.session_id,
                requested_split=form.get("split"),
                hold_grip=raw_hold,
                distractor=bool(form.get("distractor", False)),
                allow_test_specimen=bool(
                    self.allow_test_specimens or form.get("confirm_test_specimen", False)
                ),
            )
        except ValueError as exc:
            return False, str(exc)

        with self.lock:
            if self.state != "idle":
                return False, f"busy ({self.state})"
            self.frames = []
            self.meta = meta
            self.last_error = ""
            self.state = "moving"
            self.msg = "relaxing arm servos (keeping gripper closed)..."

        # Relax arm servos without opening the gripper so the held object stays gripped.
        try:
            self.arm.release()
        except Exception as exc:
            with self.lock:
                self.state = "idle"
                self.last_error = str(exc)
                self.msg = f"START FAILED: {exc}"
            return False, self.msg
        warn_prefix = "[TEST SPECIMEN] " if meta["split"] == "test" else ""
        with self.lock:
            self.state = "recording"
            self.msg = (
                f"{warn_prefix}RECORDING PLACE {meta['class_id']} -> {meta['box_station']} "
                f"({meta['specimen_id']}, {meta['split']}): guide held object over box, "
                f"then press 2. DROP & RETURN"
            )
        return True, "started"

    def drop_and_return(self, *, blocking: bool = False) -> tuple[bool, str]:
        """Button 2 (DROP & RETURN): open gripper, hold 0.6 s, return to carry pose, save episode."""
        with self.lock:
            if self.state != "recording":
                return False, f"not recording (state={self.state})"
            self.state = "dropping"
            self.last_error = ""
            self.msg = "locking arm & opening gripper to drop..."

        if blocking:
            self._do_drop_return()
            with self.lock:
                if self.last_error:
                    return False, self.msg
                return True, self.msg

        worker = threading.Thread(target=self._do_drop_return, daemon=True)
        self._worker = worker
        worker.start()
        return True, "dropping"

    def _do_drop_return(self) -> None:
        try:
            # 1. Lock arm at current drop pose before opening gripper.
            cur_deg, _ = self.arm.read_state()
            self.arm.send_angles(cur_deg, 50)
            self._sleep(self.lock_settle_s)

            # 2. Open gripper and hold for drop_hold_s (0.6 s) while still recording.
            self.arm.set_gripper(self.open_grip, 65)
            with self.lock:
                self.holding_object = False
                self.msg = f"gripper opened ({self.open_grip}), holding {self.drop_hold_s:.1f}s..."
            self._sleep(self.drop_hold_s)

            # 3. Return smoothly to carry_pose_deg (gripper open) while still recording.
            with self.lock:
                self.msg = "returning to carry pose (gripper open)..."
            self.arm.send_angles(self.carry_deg, 45)
            self._wait_for_pose(self.carry_deg, timeout_s=self.return_timeout_s)
            self._sleep(self.return_settle_s)

            # 4. Stop capturing new frames and atomically save episode.
            with self.lock:
                self.state = "moving"
                frames = list(self.frames)
                meta = dict(self.meta)

            ep_name, _ = save_episode(frames, meta, raw_root=self.raw_root, fps=self.fps)
            with self.lock:
                self.episodes = len(active_episodes(self.raw_root))
                self.last_ep = ep_name
                self.state = "idle"
                self.msg = (
                    f"SAVED {ep_name} ({len(frames)} frames, {len(frames) / self.fps:.1f}s). "
                    f"Ready for next!"
                )
        except Exception as exc:
            with self.lock:
                self.state = "idle"
                self.last_error = str(exc)
                self.msg = f"SAVE FAILED: {exc}"

    def replay_last(self, *, blocking: bool = False) -> tuple[bool, str]:
        eps = active_episodes(self.raw_root)
        if not eps:
            return False, "no episodes to replay"
        with self.lock:
            if self.state != "idle":
                return False, f"busy ({self.state})"
            self.state = "moving"
            self.last_error = ""
            ep_dir = eps[-1]
            self.msg = f"replaying {ep_dir.name}..."
        if blocking:
            self._do_replay(ep_dir)
            with self.lock:
                return (not bool(self.last_error)), self.msg
        worker = threading.Thread(target=self._do_replay, args=(ep_dir,), daemon=True)
        self._worker = worker
        worker.start()
        return True, "replaying"

    def _do_replay(self, ep_dir: Path) -> None:
        try:
            ep = json.loads((ep_dir / "episode.json").read_text(encoding="utf-8"))
            rows = ep["frames"]
            if not rows:
                raise RuntimeError("empty episode")
            s0 = rows[0]["observation.state"]
            self.arm.send_angles([math.degrees(v) for v in s0[:6]], 45)
            self.arm.set_gripper(round(s0[6] * 100), 60)
            self._sleep(1.5)
            last_g = round(s0[6] * 100)
            ep_dt = 1.0 / float(ep.get("fps") or self.fps)
            for row in rows:
                t0 = self._monotonic()
                act = row["action"]
                self.arm.send_angles([math.degrees(v) for v in act[:6]], 55)
                g_cmd = round(act[6] * 100)
                if abs(g_cmd - last_g) >= 5:
                    self.arm.set_gripper(g_cmd, 65)
                    last_g = g_cmd
                dt_left = ep_dt - (self._monotonic() - t0)
                if dt_left > 0:
                    self._sleep(dt_left)
            with self.lock:
                self.state = "idle"
                self.msg = f"REPLAY DONE: {ep_dir.name} ({len(rows)} frames, {len(rows) * ep_dt:.1f}s)"
        except Exception as exc:
            with self.lock:
                self.state = "idle"
                self.last_error = str(exc)
                self.msg = f"REPLAY FAILED: {exc}"

    def discard(self) -> tuple[bool, str]:
        with self.lock:
            self.state = "idle"
            self.frames = []
            self.holding_object = False
            self.msg = "discarded — locking arm at current pose"
        try:
            cur_deg, _ = self.arm.read_state()
            self.arm.send_angles(cur_deg, 45)
        except Exception:
            pass
        return True, "discarded"

    def review_episodes(self) -> list[dict[str, Any]]:
        with self.lock:
            paths = active_episodes(self.raw_root)
            nums = episode_numbers(
                paths, self.session_id, raw_root=self.raw_root, archive_root=self.archive_root
            )
            return review_index(paths, nums)

    def archive_episode(self, name: Any) -> tuple[bool, str]:
        if not isinstance(name, str) or not EPISODE_NAME.fullmatch(name):
            return False, "Invalid episode"
        with self.lock:
            if self.state != "idle":
                return False, "Wait until recording has finished"
            path = self.raw_root / name
            paths = active_episodes(self.raw_root)
            if path not in paths:
                return False, "Episode is unavailable"
            try:
                number = episode_numbers(
                    paths, self.session_id, raw_root=self.raw_root, archive_root=self.archive_root
                )[name]
                self.archive_root.mkdir(parents=True, exist_ok=True)
                target = self.archive_root / name
                if target.exists():
                    return False, "An archive with this name already exists"
                path.rename(target)
            except OSError as error:
                return False, f"Could not archive episode: {error}"
            remaining = active_episodes(self.raw_root)
            self.episodes = len(remaining)
            self.last_ep = remaining[-1].name if remaining else ""
            self.msg = f"Archived episode {number}"
            return True, self.msg

    def status_dict(self) -> dict[str, Any]:
        with self.lock:
            st: dict[str, Any] = {
                "task": "place",
                "state": self.state,
                "msg": self.msg,
                "episodes": self.episodes,
                "last_episode": self.last_ep,
                "frames": len(self.frames),
                "holding_object": self.holding_object,
                "hold_grip": self.last_hold_grip,
                "joints_deg": [round(a, 1) for a in self.last_deg],
                "gripper": round(self.last_grip, 2),
                "raw_root": str(self.raw_root),
            }
        with self.cams.lock:
            st["base_frames"] = self.cams.counts["base"]
            st["wrist_frames"] = self.cams.counts["wrist"]
        return st


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Numbat Kinesthetic Place Recorder</title><style>
body{background:#111;color:#eee;font-family:system-ui,sans-serif;margin:10px auto;max-width:960px;padding:0 10px}
.cams{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin:8px 0}
.cams img{width:48%;min-width:250px;max-width:460px;aspect-ratio:4/3;object-fit:contain;border-radius:8px;background:#000;border:1px solid #333}
.bigrow{display:flex;gap:12px;margin:12px 0;flex-wrap:wrap}
.big{flex:1;min-width:200px;font-size:21px;font-weight:bold;padding:22px 14px;border:none;border-radius:10px;color:#fff;cursor:pointer}
.prep{background:#d97706}.start{background:#16a34a}.drop{background:#2563eb}.big:disabled{opacity:0.4;cursor:not-allowed}
.smallrow{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0;align-items:center}
button.sm,a.sm{font-size:15px;padding:10px 14px;border-radius:6px;border:1px solid #444;background:#222;color:#eee;cursor:pointer;text-decoration:none;display:inline-block}
button.warn{background:#991b1b;border-color:#dc2626}
.meta{background:#1b1b1b;padding:12px;border-radius:8px;border:1px solid #333;display:flex;gap:12px;flex-wrap:wrap;align-items:center}
select,input{font-size:16px;padding:6px;background:#2a2a2a;color:#eee;border:1px solid #555;border-radius:4px}
.badge{display:inline-block;padding:4px 10px;border-radius:999px;font-weight:700;font-size:13px;text-transform:uppercase;letter-spacing:0.04em}
.badge-train{background:#14532d;color:#86efac;border:1px solid #22c55e}
.badge-val{background:#1e3a8a;color:#93c5fd;border:1px solid #3b82f6}
.badge-test{background:#7f1d1d;color:#fecaca;border:1px solid #ef4444}
.instr-bar{background:#18202c;border:1px solid #334155;border-radius:8px;padding:10px 12px;margin:8px 0;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
.instr-text{font-size:17px;font-weight:600;color:#e2e8f0}
.test-warn{display:none;background:#450a0a;border:2px solid #ef4444;color:#fecaca;padding:10px 12px;border-radius:8px;margin:8px 0;font-weight:600}
.test-warn.visible{display:block}
#st{background:#1b1b1b;padding:10px;border-radius:8px;border:1px solid #333;font-family:monospace;white-space:pre-wrap;font-size:13px;margin-top:8px}
</style></head><body>
<h2>Numbat Hybrid Kinesthetic Place Recorder</h2>
<div class="cams">
  <img id="camBase" alt="Base camera">
  <img id="camWrist" alt="Wrist camera">
</div>
<div class="meta">
  <label>Class <select id="cls"></select></label>
  <label>Specimen <select id="spec"></select></label>
  <span>Split <span id="splitBadge" class="badge badge-train">train</span></span>
  <label>Hold Grip <input id="holdGrip" type="range" min="0" max="100" value="DEFAULT_HOLD_GRIP" style="vertical-align:middle;width:110px"> <output id="holdGripOut">DEFAULT_HOLD_GRIP</output></label>
</div>
<div class="instr-bar">
  <span class="instr-text" id="instrText"></span>
  <span id="boxTag" style="font-family:monospace;color:#93c5fd"></span>
</div>
<div id="testWarn" class="test-warn" role="alert">
  WARNING: Held-out TEST specimen selected! Never record test specimens into train/val datasets.
</div>
<div class="bigrow">
  <button id="btnPrep" class="big prep" onclick="prepHold()">0. HOLD OBJECT<br><small>Carry pose &amp; close gripper</small></button>
  <button id="btnStart" class="big start" onclick="startPlace()">1. START PLACE<br><small>Relax arm &amp; record</small></button>
  <button id="btnDrop" class="big drop" onclick="post('/drop_return',{})">2. DROP &amp; RETURN<br><small>Open, hold 0.6s &amp; return</small></button>
</div>
<div class="smallrow">
  <button class="sm warn" onclick="post('/discard',{})">Discard</button>
  <button class="sm" onclick="post('/replay',{})">Replay Last (moves arm)</button>
  <a class="sm" href="/review" target="_blank" rel="noopener">Watch Saved Episodes</a>
  <button class="sm" onclick="post('/open_grip',{})">Open Gripper (100)</button>
  <button class="sm" onclick="post('/close_grip',{hold_grip:Number(holdGrip.value)})">Close Gripper</button>
  <button class="sm" onclick="post('/carry',{})">Go to Carry Pose</button>
  <button class="sm" onclick="post('/relax',{})">Relax Arm</button>
</div>
<div id="st">loading...</div>
<script>
const placeCatalog = PLACE_CATALOG_JSON;
const specimensByClass = SPECIMEN_CATALOG_JSON;
const mjpegPort = MJPEG_PORT_JSON;
const allowTestDefault = ALLOW_TEST_JSON;

const cls = document.querySelector('#cls');
const spec = document.querySelector('#spec');
const splitBadge = document.querySelector('#splitBadge');
const instrText = document.querySelector('#instrText');
const boxTag = document.querySelector('#boxTag');
const testWarn = document.querySelector('#testWarn');
const holdGrip = document.querySelector('#holdGrip');
const holdGripOut = document.querySelector('#holdGripOut');
const btnPrep = document.querySelector('#btnPrep');
const btnStart = document.querySelector('#btnStart');
const btnDrop = document.querySelector('#btnDrop');
const st = document.querySelector('#st');
const camBase = document.querySelector('#camBase');
const camWrist = document.querySelector('#camWrist');

if (mjpegPort > 0) {
  camBase.src = 'http://' + location.hostname + ':' + mjpegPort + '/base.mjpg';
  camWrist.src = 'http://' + location.hostname + ':' + mjpegPort + '/wrist.mjpg';
} else {
  function refreshCams() {
    const t = Date.now();
    camBase.src = '/cam/base.jpg?t=' + t;
    camWrist.src = '/cam/wrist.jpg?t=' + t;
  }
  refreshCams();
  setInterval(refreshCams, 250);
}

for (const [classId, info] of Object.entries(placeCatalog)) {
  cls.append(new Option(classId + ' (box ' + info.box_id + ')', classId));
}

function currentSpecimen() {
  const list = specimensByClass[cls.value] || [];
  return list.find(item => item.id === spec.value) || null;
}

function updateSpecimenInfo() {
  const info = placeCatalog[cls.value];
  const item = currentSpecimen();
  if (info) {
    instrText.textContent = '"' + info.place_instruction + '"';
    boxTag.textContent = 'Target: ' + info.box_station + ' (box_id=' + info.box_id + ')';
  }
  const split = item ? item.split : 'train';
  splitBadge.textContent = split;
  splitBadge.className = 'badge badge-' + split;
  testWarn.classList.toggle('visible', split === 'test');
}

function updateSpecimens() {
  const list = specimensByClass[cls.value] || [];
  spec.replaceChildren(...list.map(item => {
    const detail = [item.colour, item.brand].filter(Boolean).join(', ');
    const label = item.id + ' [' + item.split.toUpperCase() + ']' + (detail ? ' — ' + detail : '');
    return new Option(label, item.id);
  }));
  const info = placeCatalog[cls.value];
  if (info && typeof info.hold_grip === 'number') {
    holdGrip.value = String(info.hold_grip);
    holdGripOut.value = String(info.hold_grip);
  }
  updateSpecimenInfo();
}

cls.addEventListener('change', updateSpecimens);
spec.addEventListener('change', updateSpecimenInfo);
holdGrip.addEventListener('input', () => { holdGripOut.value = holdGrip.value; });
updateSpecimens();

async function post(url, body) {
  const response = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!result.ok) window.alert(result.msg);
  poll();
}

function prepHold() {
  post('/prep_hold', {class_id: cls.value, hold_grip: Number(holdGrip.value)});
}

function startPlace() {
  const item = currentSpecimen();
  const split = item ? item.split : 'train';
  let confirmTest = allowTestDefault;
  if (split === 'test' && !confirmTest) {
    confirmTest = window.confirm(
      'WARNING: ' + item.id + ' is a held-out TEST specimen!\\n' +
      'Only continue if you intentionally want a test-split evaluation recording.'
    );
    if (!confirmTest) return;
  }
  post('/start', {
    class_id: cls.value,
    specimen_id: spec.value,
    split: split,
    hold_grip: Number(holdGrip.value),
    confirm_test_specimen: confirmTest,
  });
}

function poll() {
  fetch('/status').then(r => r.json()).then(s => {
    btnPrep.disabled = (s.state !== 'idle');
    btnStart.disabled = (s.state !== 'idle');
    btnDrop.disabled = (s.state !== 'recording');
    st.textContent = JSON.stringify(s, null, 1);
  }).catch(() => {});
}
setInterval(poll, 300);
poll();
</script></body></html>"""


REVIEW_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Numbat Place Episode Review</title>
<style>
body{background:#111;color:#eee;font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 12px}
.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
select,button{font:inherit;padding:8px} input{width:100%;margin:12px 0}
.views{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:12px}
figure{margin:0} figcaption{margin-bottom:5px} img{width:100%;background:#000;aspect-ratio:4/3;object-fit:contain}
a{color:#8ed2ff}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;border-bottom:1px solid #444;text-align:left}
th:nth-last-child(-n+4),td:nth-last-child(-n+4){text-align:right}
.subtotal,.grand-total{background:#242424;font-weight:650}
</style></head>
<body><a href="/">Place Recorder</a><h1>Review saved place episodes</h1>
<div class="controls">
<label>Episode <select id="episode"></select></label>
<button id="play" disabled>Play</button>
<button id="archive" disabled>Archive episode</button>
<button id="refresh">Refresh list</button>
</div>
<label>Frame <output id="position">0 / 0</output><input id="frame" type="range" min="0" max="0" value="0" disabled></label>
<div class="views">
<figure><figcaption>Base camera</figcaption><img id="base" alt="Saved base camera frame"></figure>
<figure><figcaption>Wrist camera</figcaption><img id="wrist" alt="Saved wrist camera frame"></figure>
</div>
<p id="message" role="status"></p>
<h2 id="count-heading">Active place dataset counts</h2>
<table aria-labelledby="count-heading">
<thead><tr><th scope="col">Class</th><th scope="col">Specimen</th><th scope="col">Train</th><th scope="col">Val</th><th scope="col">Test</th><th scope="col">Total</th></tr></thead>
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
let entries = [];
let timer = null;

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
function selectEpisode() {
  pause();
  const item = entries[episode.selectedIndex];
  const canPlay = Boolean(item && item.frames);
  play.disabled = frame.disabled = !canPlay;
  archive.disabled = !item;
  frame.max = canPlay ? item.frames - 1 : 0;
  if (canPlay) render(0);
  else {
    frame.value = 0;
    position.value = '0 / 0';
    for (const camera of cameras) camera.removeAttribute('src');
  }
}
function renderCounts(items) {
  const groups = new Map(Object.entries(specimenCatalog).map(([classId, specs]) => [
    classId, new Map(specs.map(s => [s.id, {train: 0, val: 0, test: 0, total: 0}])),
  ]));
  for (const item of items) {
    if (!groups.has(item.class_id)) groups.set(item.class_id, new Map());
    const specimens = groups.get(item.class_id);
    if (!specimens.has(item.specimen_id)) {
      specimens.set(item.specimen_id, {train: 0, val: 0, test: 0, total: 0});
    }
    const count = specimens.get(item.specimen_id);
    if (item.split === 'train') count.train++;
    if (item.split === 'val') count.val++;
    if (item.split === 'test') count.test++;
    count.total++;
  }
  const rows = [];
  function row(classId, specimen, count, style) {
    const element = document.createElement('tr');
    if (style) element.className = style;
    for (const value of [classId, specimen, count.train, count.val, count.test, count.total]) {
      const cell = document.createElement('td');
      cell.textContent = value;
      element.append(cell);
    }
    rows.push(element);
  }
  const grand = {train: 0, val: 0, test: 0, total: 0};
  for (const [classId, specimens] of groups) {
    const label = classId.replaceAll('_', ' ');
    const subtotal = {train: 0, val: 0, test: 0, total: 0};
    for (const [name, count] of specimens) {
      row(label, name, count);
      subtotal.train += count.train;
      subtotal.val += count.val;
      subtotal.test += count.test;
      subtotal.total += count.total;
    }
    row(label, 'All specimens', subtotal, 'subtotal');
    grand.train += subtotal.train;
    grand.val += subtotal.val;
    grand.test += subtotal.test;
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
    [item.number, item.class_id, 'box ' + item.box_id, item.specimen_id, item.split].join(' · '),
    item.name)));
  if (entries.some(item => item.name === previous)) episode.value = previous;
  message.textContent = entries.length ? '' : 'No saved place episodes yet.';
  selectEpisode();
}
function updateList() {
  loadEpisodes().catch(error => { message.textContent = error.message; });
}
episode.addEventListener('change', selectEpisode);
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


def render_recorder_page(
    catalog: dict[str, dict[str, Any]],
    specimens_by_class: dict[str, list[dict[str, Any]]],
    *,
    default_hold_grip: int = DEFAULT_HOLD_GRIP,
    mjpeg_port: int = 0,
    allow_test_specimens: bool = False,
) -> bytes:
    """Render the Place recorder HTML page from loaded config catalogs."""
    html = PAGE.replace("PLACE_CATALOG_JSON", json.dumps(catalog))
    html = html.replace("SPECIMEN_CATALOG_JSON", json.dumps(specimens_by_class))
    html = html.replace("DEFAULT_HOLD_GRIP", str(clamp_grip(default_hold_grip)))
    html = html.replace("MJPEG_PORT_JSON", str(int(mjpeg_port)))
    html = html.replace("ALLOW_TEST_JSON", "true" if allow_test_specimens else "false")
    return html.encode("utf-8")


def render_review_page(specimens_by_class: dict[str, list[dict[str, Any]]]) -> bytes:
    """Render the Place review gallery HTML page from loaded specimens config."""
    return REVIEW_PAGE.replace("REVIEW_SPECIMEN_CATALOG", json.dumps(specimens_by_class)).encode("utf-8")


def make_http_handler(
    app: PlaceRecorderApp,
    page_bytes: bytes,
    review_page_bytes: bytes,
) -> type[BaseHTTPRequestHandler]:
    """Create a BaseHTTPRequestHandler bound to a PlaceRecorderApp instance."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/":
                return self._send(200, page_bytes, "text/html; charset=utf-8")
            if path == "/status":
                return self._send(200, json.dumps(app.status_dict()).encode("utf-8"))
            if path == "/review":
                return self._send(200, review_page_bytes, "text/html; charset=utf-8")
            if path == "/review/episodes":
                return self._send(200, json.dumps(app.review_episodes()).encode("utf-8"))
            if path in ("/cam/base.jpg", "/cam/wrist.jpg"):
                cam_key = "base" if path.endswith("base.jpg") else "wrist"
                frame = app.cams.snapshot_one(cam_key) if hasattr(app.cams, "snapshot_one") else None
                if frame is None:
                    return self._send(503, b"{}")
                try:
                    return self._send(200, _encode_rgb_jpeg(frame), "image/jpeg")
                except Exception:
                    return self._send(500, b"{}")
            if path.startswith("/review/image/"):
                parts = path.split("/")
                if len(parts) == 5 and EPISODE_NAME.fullmatch(parts[3]) and JPEG_NAME.fullmatch(parts[4]):
                    folder = app.raw_root / parts[3]
                    frame_path = folder / parts[4]
                    if not folder.is_symlink() and not frame_path.is_symlink():
                        try:
                            return self._send(200, frame_path.read_bytes(), "image/jpeg")
                        except OSError:
                            pass
            self._send(404, b"{}")

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                n = min(int(self.headers.get("Content-Length", 0)), 4096)
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                body = {}
            if not isinstance(body, dict):
                return self._send(400, b"{}")

            if path == "/review/archive":
                ok, m = app.archive_episode(body.get("name"))
            elif path == "/prep_hold":
                ok, m = app.prep_hold_object(body)
            elif path == "/start":
                ok, m = app.start_episode(body)
            elif path == "/drop_return":
                ok, m = app.drop_and_return()
            elif path == "/discard":
                ok, m = app.discard()
            elif path == "/replay":
                ok, m = app.replay_last()
            elif path == "/open_grip":
                app.arm.set_gripper(app.open_grip, 60)
                ok, m = True, f"opened ({app.open_grip})"
            elif path == "/close_grip":
                try:
                    grip_val = clamp_grip(body.get("hold_grip", app.default_hold_grip))
                except ValueError as exc:
                    ok, m = False, str(exc)
                else:
                    app.arm.set_gripper(grip_val, 60)
                    ok, m = True, f"closed ({grip_val})"
            elif path == "/carry":
                app.arm.send_angles(app.carry_deg, 45)
                ok, m = True, "carry"
            elif path == "/relax":
                app.arm.release()
                ok, m = True, "relaxed"
            else:
                return self._send(404, b"{}")
            self._send(200, json.dumps({"ok": ok, "msg": m}).encode("utf-8"))

    return Handler


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Hybrid kinesthetic Place demonstration recorder")
    ap.add_argument("--session-id", default="place-kin-01")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Web UI port (default: {DEFAULT_PORT})")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT, help=f"Raw episode output dir (default: {RAW_ROOT})")
    ap.add_argument("--archive-root", type=Path, default=None, help="Rejected episode archive dir (default: sibling place-rejected)")
    ap.add_argument("--config-dir", type=Path, default=None, help="Override config/ YAML directory")
    ap.add_argument("--hold-grip", type=int, default=DEFAULT_HOLD_GRIP, help=f"Default gripper hold value 0..100 (default: {DEFAULT_HOLD_GRIP})")
    ap.add_argument("--drop-hold-s", type=float, default=DEFAULT_DROP_HOLD_S, help=f"Hold time after opening gripper in seconds (default: {DEFAULT_DROP_HOLD_S})")
    ap.add_argument("--serial-port", default=None, help="Override myCobot serial port from config/robot.yaml")
    ap.add_argument("--baud", type=int, default=None, help="Override myCobot baud rate from config/robot.yaml")
    ap.add_argument("--mjpeg-port", type=int, default=0, help="External MJPEG server port (0 = built-in /cam/*.jpg preview)")
    ap.add_argument("--allow-test-specimens", action="store_true", help="Allow recording held-out test specimens without blocking")
    ap.add_argument("--no-start-motion", action="store_true", help="Open the recorder without commanding the carry pose on startup")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    cfg = load_place_config(args.config_dir, default_hold_grip=args.hold_grip)
    carry_deg = cfg["carry_pose_deg"]
    serial_port = args.serial_port or cfg["serial"]["port"]
    serial_baud = args.baud if args.baud is not None else cfg["serial"]["baud"]

    import rclpy  # Lazy import so module stays testable outside ROS.

    rclpy.init()
    cams = CamCache(connect_ros=True)
    threading.Thread(target=lambda: rclpy.spin(cams.node), daemon=True).start()
    arm = ArmIO(port=serial_port, baud=serial_baud)
    if not args.no_start_motion:
        arm.send_angles(carry_deg, 45)

    app = PlaceRecorderApp(
        arm=arm,
        cams=cams,
        carry_deg=carry_deg,
        catalog=cfg["catalog"],
        specimens_by_id=cfg["specimens_by_id"],
        session_id=args.session_id,
        raw_root=args.raw_root,
        archive_root=args.archive_root,
        default_hold_grip=args.hold_grip,
        drop_hold_s=args.drop_hold_s,
        allow_test_specimens=args.allow_test_specimens,
    )
    page_bytes = render_recorder_page(
        cfg["catalog"],
        cfg["specimens_by_class"],
        default_hold_grip=args.hold_grip,
        mjpeg_port=args.mjpeg_port,
        allow_test_specimens=args.allow_test_specimens,
    )
    review_page_bytes = render_review_page(cfg["specimens_by_class"])
    handler_cls = make_http_handler(app, page_bytes, review_page_bytes)

    def _sig(*_args: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    srv = ThreadingHTTPServer(("0.0.0.0", args.port), handler_cls)
    print(
        f"kinesthetic place recorder on :{args.port} "
        f"(session={args.session_id}, raw_root={app.raw_root})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        cams.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
