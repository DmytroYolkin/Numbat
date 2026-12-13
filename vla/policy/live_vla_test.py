#!/usr/bin/env python3
"""Live VLA test runner for Numbat robot trials (DEC-010, DEC-020, SYS-03).

Runs exported SmolVLA or ACT policies on the robot (ONNX Runtime or TensorRT) or offline
in ``--mock`` / ``--dry-run`` modes with safety limits loaded from ``config/robot.yaml``
and task instructions resolved from ``config/objects.yaml``.

Top-level imports are strictly Python stdlib + numpy (SYS-03); ``rclpy``, ``sensor_msgs``,
``pymycobot``, ``onnxruntime``, ``tensorrt``, ``torch``, and ``yaml`` are lazy-imported
only when needed at runtime.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from numbat_vla_policy.smolvla_trt import (  # noqa: E402
    PICK,
    PLACE,
    ActTrtPolicy,
    SmolVlaTrtPolicy,
)

DEFAULT_ROBOT_MODELS_ROOT: Path = Path.home() / "numbat_models" / "vla"
VARIANTS: Tuple[str, ...] = ("smolvla_1cam", "smolvla_2cam", "act")
BACKENDS: Tuple[str, ...] = ("onnx", "trt", "mock")
TASKS: Tuple[str, ...] = ("pick", "place")
DEFAULT_JOINT_LIMITS_DEG: Tuple[Tuple[float, float], ...] = tuple((-165.0, 165.0) for _ in range(6))
DEFAULT_SERIAL_PORT = "/dev/ttyACM0"
DEFAULT_SERIAL_BAUD = 115200
DEFAULT_BASE_TOPIC = "/camera/color/image_raw"
DEFAULT_WRIST_TOPIC = "/wrist_camera/image_raw"


# --------------------------------------------------------------------------- config helpers (DEC-010)


def find_config_dir(config_dir: Path | str | None = None) -> Path | None:
    """Locate the Numbat ``config/`` directory via explicit arg, ``NUMBAT_CONFIG_DIR``, or repo layout."""
    if config_dir is not None and str(config_dir).strip():
        p = Path(config_dir).expanduser()
        return p if p.is_dir() else None
    env = os.environ.get("NUMBAT_CONFIG_DIR", "").strip()
    if env:
        p = Path(env).expanduser()
        return p if p.is_dir() else None
    repo_cfg = _HERE.parents[1] / "config"
    return repo_cfg if (repo_cfg / "robot.yaml").is_file() else None


def _parse_robot_yaml_stdlib(text: str) -> Dict[str, Any]:
    """Minimal stdlib-only parser for the ``arm`` fields of ``config/robot.yaml``."""
    arm: Dict[str, Any] = {}
    m_carry = re.search(r"^\s*carry_pose_deg\s*:\s*\[([^\]]+)\]", text, flags=re.MULTILINE)
    if m_carry:
        items = [part.strip() for part in m_carry.group(1).split(",") if part.strip()]
        parsed_carry: List[Any] = []
        for item in items:
            if item.upper() == "TBD":
                parsed_carry.append("TBD")
            else:
                parsed_carry.append(float(item))
        arm["carry_pose_deg"] = parsed_carry

    limits: List[Dict[str, Any]] = []
    in_limits = False
    limits_indent = -1
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0]
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if re.match(r"^\s*joint_limits_deg\s*:", line):
            in_limits = True
            limits_indent = indent
            continue
        if in_limits:
            if indent <= limits_indent:
                in_limits = False
                continue
            m_min = re.search(r"\bmin\s*:\s*([-+]?\d+(?:\.\d+)?|TBD)\b", line)
            m_max = re.search(r"\bmax\s*:\s*([-+]?\d+(?:\.\d+)?|TBD)\b", line)
            if m_min and m_max:
                lo_s, hi_s = m_min.group(1), m_max.group(1)
                limits.append(
                    {
                        "min": lo_s if lo_s == "TBD" else float(lo_s),
                        "max": hi_s if hi_s == "TBD" else float(hi_s),
                    }
                )
                continue
            m_pair = re.search(
                r"\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]",
                line,
            )
            if m_pair:
                limits.append({"min": float(m_pair.group(1)), "max": float(m_pair.group(2))})
    if limits:
        arm["joint_limits_deg"] = limits

    m_serial = re.search(r"^\s*serial\s*:\s*\{([^}]+)\}", text, flags=re.MULTILINE)
    if m_serial:
        serial_cfg: Dict[str, Any] = {}
        for part in m_serial.group(1).split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                key = k.strip()
                val = v.strip().strip("\"'")
                serial_cfg[key] = int(val) if key == "baud" and val.isdigit() else val
        arm["serial"] = serial_cfg

    return {"arm": arm}


def _parse_objects_yaml_stdlib(text: str) -> Dict[str, Any]:
    """Minimal stdlib-only parser for ``classes`` in ``config/objects.yaml``."""
    classes: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    in_classes = False
    item_indent: Optional[int] = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if re.match(r"^classes\s*:\s*$", line):
            in_classes = True
            continue
        if not in_classes:
            continue
        if not line.startswith(" ") and not line.startswith("-"):
            break

        indent = len(line) - len(line.lstrip(" "))
        m_item = re.match(r"^\s*-\s+(.*)$", line)
        if m_item and (item_indent is None or indent == item_indent):
            item_indent = indent
            current = {}
            classes.append(current)
            rest = m_item.group(1).strip()
            m_inline_name = re.match(r"^name\s*:\s*([A-Za-z0-9_]+)\s*$", rest)
            if m_inline_name:
                current["name"] = m_inline_name.group(1)
            continue

        if current is None:
            continue
        m_name = re.match(r"^\s*name\s*:\s*([A-Za-z0-9_]+)\s*$", line)
        if m_name:
            current["name"] = m_name.group(1)
            continue
        m_pick = re.match(r"^\s*pick_instruction\s*:\s*(.+?)\s*$", line)
        if m_pick:
            current["pick_instruction"] = m_pick.group(1).strip("\"'")
            continue
        m_place = re.match(r"^\s*place_instruction\s*:\s*(.+?)\s*$", line)
        if m_place:
            current["place_instruction"] = m_place.group(1).strip("\"'")
            continue
        m_box = re.match(r"^\s*box\s*:\s*(\d+)\s*$", line)
        if m_box:
            current["box"] = int(m_box.group(1))
            continue
        m_syn = re.match(r"^\s*synonyms\s*:\s*\[([^\]]*)\]\s*$", line)
        if m_syn:
            current["synonyms"] = [
                s.strip().strip("\"'") for s in m_syn.group(1).split(",") if s.strip()
            ]
    return {"classes": [entry for entry in classes if "name" in entry]}


def _load_yaml_with_fallback(path: Path, stdlib_parser: Callable[[str], Dict[str, Any]]) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # lazy import (SYS-03)

        data = yaml.safe_load(text) or {}
        if isinstance(data, dict):
            return data
    except ImportError:
        pass
    return stdlib_parser(text)


def _parse_joint_limits_list(raw_limits: Any, source: Path | str = "joint_limits_deg") -> List[Tuple[float, float]]:
    if not isinstance(raw_limits, (list, tuple)) or len(raw_limits) != 6:
        raise ValueError(f"Expected 6 joint limits in {source}, got {raw_limits!r}")
    parsed: List[Tuple[float, float]] = []
    for idx, entry in enumerate(raw_limits):
        if isinstance(entry, dict):
            lo_raw, hi_raw = entry.get("min"), entry.get("max")
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            lo_raw, hi_raw = entry[0], entry[1]
        else:
            raise ValueError(f"Invalid joint limit entry at index {idx} in {source}: {entry!r}")
        if (
            isinstance(lo_raw, bool)
            or isinstance(hi_raw, bool)
            or not isinstance(lo_raw, (int, float))
            or not isinstance(hi_raw, (int, float))
        ):
            raise ValueError(f"Non-numeric or TBD joint limit at index {idx} in {source}: {entry!r}")
        lo, hi = float(lo_raw), float(hi_raw)
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"Invalid joint limit bounds ({lo}, {hi}) at index {idx} in {source}")
        parsed.append((lo, hi))
    return parsed


def load_robot_safety_config(config_dir: Path | str | None = None) -> Dict[str, Any]:
    """Load arm ``carry_pose_deg``, ``joint_limits_deg``, and ``serial`` from ``config/robot.yaml`` (DEC-010)."""
    cfg_dir = find_config_dir(config_dir)
    if cfg_dir is None or not (cfg_dir / "robot.yaml").is_file():
        raise FileNotFoundError(
            "config/robot.yaml not found; pass --config-dir or set NUMBAT_CONFIG_DIR"
        )
    robot_path = cfg_dir / "robot.yaml"
    data = _load_yaml_with_fallback(robot_path, _parse_robot_yaml_stdlib)
    arm_cfg = data.get("arm") or {}

    raw_carry = arm_cfg.get("carry_pose_deg")
    if not isinstance(raw_carry, (list, tuple)) or len(raw_carry) != 6:
        raise ValueError(f"Invalid or missing arm.carry_pose_deg in {robot_path}: {raw_carry!r}")
    carry_pose_deg: List[float] = []
    for val in raw_carry:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid or TBD value in arm.carry_pose_deg in {robot_path}: {raw_carry!r}")
        carry_pose_deg.append(float(val))

    if "joint_limits_deg" in arm_cfg and arm_cfg["joint_limits_deg"] is not None:
        joint_limits_deg = _parse_joint_limits_list(arm_cfg["joint_limits_deg"], source=robot_path)
    else:
        joint_limits_deg = list(DEFAULT_JOINT_LIMITS_DEG)

    serial_cfg = arm_cfg.get("serial") if isinstance(arm_cfg.get("serial"), dict) else {}
    port = str(serial_cfg.get("port") or DEFAULT_SERIAL_PORT)
    baud_raw = serial_cfg.get("baud", DEFAULT_SERIAL_BAUD)
    baud = int(baud_raw) if isinstance(baud_raw, (int, float)) and not isinstance(baud_raw, bool) else DEFAULT_SERIAL_BAUD

    return {
        "carry_pose_deg": carry_pose_deg,
        "joint_limits_deg": joint_limits_deg,
        "serial_port": port,
        "serial_baud": baud,
        "config_path": str(robot_path),
    }


def load_object_classes(config_dir: Path | str | None = None) -> List[Dict[str, Any]]:
    """Load class entries from ``config/objects.yaml`` (DEC-010)."""
    cfg_dir = find_config_dir(config_dir)
    if cfg_dir is None or not (cfg_dir / "objects.yaml").is_file():
        raise FileNotFoundError(
            "config/objects.yaml not found; pass --config-dir or set NUMBAT_CONFIG_DIR"
        )
    obj_path = cfg_dir / "objects.yaml"
    data = _load_yaml_with_fallback(obj_path, _parse_objects_yaml_stdlib)
    classes = data.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"No classes found in {obj_path}")
    return classes


# --------------------------------------------------------------------------- core pure-Python helpers


def resolve_model_dir(
    variant: str | None = "smolvla_1cam",
    model_dir: Path | str | None = None,
    models_root: Path | str | None = None,
) -> Path:
    """Resolve the model bundle directory from ``--model-dir`` or ``<models_root>/<variant>``."""
    if model_dir is not None and str(model_dir).strip():
        return Path(model_dir).expanduser()

    if variant is not None and str(variant).strip():
        norm_variant = str(variant).strip()
        if norm_variant not in VARIANTS:
            raise ValueError(
                f"Unknown variant {variant!r}; expected one of {', '.join(VARIANTS)}"
            )
        root = Path(models_root).expanduser() if (models_root is not None and str(models_root).strip()) else DEFAULT_ROBOT_MODELS_ROOT
        return root / norm_variant

    env_dir = os.environ.get("NUMBAT_VLA_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    raise ValueError("Provide --model-dir or --variant (or set NUMBAT_VLA_MODEL_DIR)")


def detect_policy_type(model_dir: Path | str) -> str:
    """Inspect ``export_meta.json`` inside ``model_dir`` and return ``'smolvla'`` or ``'act'``."""
    meta_path = Path(model_dir).expanduser() / "export_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"export_meta.json not found in {meta_path.parent}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    policy_type = str(meta.get("policy_type", "")).strip().lower()
    if policy_type not in ("smolvla", "act"):
        raise ValueError(
            f"Unsupported policy_type {policy_type!r} in {meta_path}; expected 'smolvla' or 'act'"
        )
    return policy_type


def resolve_instruction(
    instruction: str | None = None,
    class_name: str | None = None,
    task: str = "pick",
    config_dir: Path | str | None = None,
) -> str:
    """Resolve an instruction string directly or from ``config/objects.yaml`` via class + task (DEC-010)."""
    norm_task = str(task).strip().lower()
    if norm_task not in TASKS:
        raise ValueError(f"Invalid task {task!r}; expected one of {', '.join(TASKS)}")

    if instruction is not None and str(instruction).strip():
        return str(instruction).strip()

    if class_name is None or not str(class_name).strip():
        raise ValueError("Either instruction or class_name must be provided")

    query = " ".join(str(class_name).strip().lower().split())
    query_under = query.replace(" ", "_")
    query_space = query.replace("_", " ")

    classes = load_object_classes(config_dir)
    matched: Optional[Dict[str, Any]] = None
    available: List[str] = []

    for entry in classes:
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        available.append(name)
        name_low = name.lower()
        if query in (name_low, name_low.replace("_", " ")) or query_under == name_low:
            matched = entry
            break

    if matched is None:
        for entry in classes:
            syns = [
                " ".join(str(s).strip().lower().split())
                for s in (entry.get("synonyms") or [])
                if str(s).strip()
            ]
            if query in syns or query_space in syns:
                matched = entry
                break

    if matched is None:
        raise ValueError(
            f"Unknown class {class_name!r}; available classes in config/objects.yaml: {', '.join(available)}"
        )

    field = "pick_instruction" if norm_task == "pick" else "place_instruction"
    text = str(matched.get(field, "")).strip()
    if not text or text.upper() == "TBD":
        raise ValueError(f"Missing or TBD {field!r} for class {matched.get('name')!r} in config/objects.yaml")
    return text


def clamp_trajectory_deg(
    current_deg: Sequence[float],
    target_chunk_rad: Sequence[Sequence[float]] | np.ndarray,
    joint_limits_deg: Sequence[Sequence[float] | Dict[str, Any]],
    max_step_deg: float = 15.0,
) -> Tuple[List[List[float]], Dict[str, Any]]:
    """Convert an action chunk in radians to degrees with joint-limit and per-step delta clamping.

    Returns ``(clamped_deg_list, stats_dict)`` where ``stats_dict`` contains:
      - ``clamped_steps``: count of steps modified by step-delta or joint-limit clamping
      - ``step_clamped_steps``: count of steps whose raw delta exceeded ``max_step_deg``
      - ``max_raw_step_deg``: maximum raw per-joint delta (deg) prior to clamping
      - ``max_clamped_step_deg``: maximum actual per-joint delta (deg) after clamping
      - ``out_of_limits_count``: count of raw joint targets exceeding ``joint_limits_deg``
      - ``total_steps``: number of steps in the chunk
    """
    cur = np.asarray(current_deg, dtype=np.float64).reshape(-1)
    if cur.shape != (6,) or not np.isfinite(cur).all():
        raise ValueError(f"current_deg must have 6 finite values, got {current_deg!r}")

    if isinstance(max_step_deg, bool) or not math.isfinite(float(max_step_deg)) or float(max_step_deg) <= 0.0:
        raise ValueError(f"max_step_deg must be a positive finite number, got {max_step_deg!r}")
    step_limit = float(max_step_deg)

    limits = _parse_joint_limits_list(joint_limits_deg, source="joint_limits_deg")
    lim_min = np.asarray([lo for lo, _ in limits], dtype=np.float64)
    lim_max = np.asarray([hi for _, hi in limits], dtype=np.float64)

    chunk = np.asarray(target_chunk_rad, dtype=np.float64)
    if chunk.size == 0:
        return [], {
            "clamped_steps": 0,
            "step_clamped_steps": 0,
            "max_raw_step_deg": 0.0,
            "max_clamped_step_deg": 0.0,
            "out_of_limits_count": 0,
            "total_steps": 0,
        }
    if chunk.ndim != 2 or chunk.shape[1] != 6 or not np.isfinite(chunk).all():
        raise ValueError(f"target_chunk_rad must be finite with shape (T, 6), got {chunk.shape}")

    prev = cur.copy()
    clamped_list: List[List[float]] = []
    clamped_steps = 0
    step_clamped_steps = 0
    out_of_limits_count = 0
    max_raw_step_deg = 0.0
    max_clamped_step_deg = 0.0

    for target_rad in chunk:
        raw_deg = np.degrees(target_rad)
        raw_delta = raw_deg - prev
        raw_step = float(np.max(np.abs(raw_delta)))
        if raw_step > max_raw_step_deg:
            max_raw_step_deg = raw_step

        oob_mask = (raw_deg < lim_min) | (raw_deg > lim_max)
        oob_count = int(np.count_nonzero(oob_mask))
        out_of_limits_count += oob_count

        rate_clamped = bool(np.any(np.abs(raw_delta) > step_limit + 1e-9))
        if rate_clamped:
            step_clamped_steps += 1

        delta_clipped = np.clip(raw_delta, -step_limit, step_limit)
        clamped = np.clip(prev + delta_clipped, lim_min, lim_max)

        if rate_clamped or oob_count > 0:
            clamped_steps += 1

        actual_step = float(np.max(np.abs(clamped - prev)))
        if actual_step > max_clamped_step_deg:
            max_clamped_step_deg = actual_step

        clamped_list.append([float(v) for v in clamped])
        prev = clamped

    stats = {
        "clamped_steps": clamped_steps,
        "step_clamped_steps": step_clamped_steps,
        "max_raw_step_deg": max_raw_step_deg,
        "max_clamped_step_deg": max_clamped_step_deg,
        "out_of_limits_count": out_of_limits_count,
        "total_steps": len(clamped_list),
    }
    return clamped_list, stats


def compute_latency_stats(latencies_ms: Sequence[float]) -> Dict[str, Any]:
    """Compute count, min, mean, p50, p95, and max latency in milliseconds."""
    if not latencies_ms:
        return {
            "count": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min_ms": round(float(np.min(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


# --------------------------------------------------------------------------- hardware, ROS2, and mock adapters


class LiveArmIO:
    """Thread-safe MyCobot 280 serial adapter matching ``kinesthetic_rec.ArmIO`` (lazy pymycobot import)."""

    def __init__(self, port: str = DEFAULT_SERIAL_PORT, baud: int = DEFAULT_SERIAL_BAUD) -> None:
        from pymycobot import MyCobot280  # lazy import (SYS-03)

        self.lock = threading.Lock()
        self.mc = MyCobot280(port, baudrate=int(baud), timeout=0.1)

    def read_state(self) -> Tuple[List[float], float]:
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
                if (
                    not isinstance(grip, bool)
                    and isinstance(grip, (int, float))
                    and math.isfinite(grip)
                    and 0 <= grip <= 100
                ):
                    break
                time.sleep(0.015)
        if not isinstance(angles, (tuple, list)) or len(angles) != 6:
            raise RuntimeError(f"invalid arm angles read from serial: {angles!r}")
        if grip is None or isinstance(grip, bool) or not (0 <= float(grip) <= 100):
            grip = 50.0
        return [float(a) for a in angles], float(grip) / 100.0

    def send_angles(self, deg: Sequence[float], speed: int = 35) -> None:
        with self.lock:
            self.mc.send_angles([float(a) for a in deg], int(speed))

    def set_gripper(self, val_0_100: int, speed: int = 60) -> None:
        clamped = int(max(0, min(100, int(round(val_0_100)))))
        with self.lock:
            self.mc.set_gripper_value(clamped, int(speed))

    def close(self) -> None:
        return None


class LiveCamCache:
    """ROS 2 camera frame cache matching ``kinesthetic_rec.CamCache`` (lazy rclpy import)."""

    def __init__(
        self,
        required_cameras: Sequence[str] = ("base", "wrist"),
        *,
        base_topic: str = DEFAULT_BASE_TOPIC,
        wrist_topic: str = DEFAULT_WRIST_TOPIC,
        wait_timeout_s: float = 5.0,
    ) -> None:
        import rclpy  # lazy import (SYS-03)
        from rclpy.node import Node  # lazy import (SYS-03)
        from rclpy.qos import qos_profile_sensor_data  # lazy import (SYS-03)
        from sensor_msgs.msg import Image as RosImage  # lazy import (SYS-03)

        self._rclpy = rclpy
        self.required_cameras: Tuple[str, ...] = tuple(required_cameras)
        self.lock = threading.Lock()
        self.imgs: Dict[str, Optional[np.ndarray]] = {"base": None, "wrist": None}
        self.counts: Dict[str, int] = {"base": 0, "wrist": 0}
        self.stamps_ns: Dict[str, int] = {}
        self._owns_rclpy = False

        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True

        parent = self

        class _CamNode(Node):
            def __init__(self) -> None:
                super().__init__("numbat_live_vla_cam_cache")
                self.create_subscription(
                    RosImage,
                    base_topic,
                    lambda msg: parent._on_image("base", msg),
                    qos_profile_sensor_data,
                )
                self.create_subscription(
                    RosImage,
                    wrist_topic,
                    lambda msg: parent._on_image("wrist", msg),
                    qos_profile_sensor_data,
                )

        self._node = _CamNode()
        self._thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._thread.start()
        if wait_timeout_s > 0:
            self.wait_ready(wait_timeout_s)

    def _spin_loop(self) -> None:
        try:
            self._rclpy.spin(self._node)
        except Exception:
            pass

    def _on_image(self, key: str, msg: Any) -> None:
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        enc = str(msg.encoding).lower()
        channels = 4 if ("rgba" in enc or "bgra" in enc) else 3
        step = int(getattr(msg, "step", 0) or 0)
        if step > msg.width * channels:
            arr = raw.reshape((msg.height, step))[:, : msg.width * channels].reshape(
                (msg.height, msg.width, channels)
            )[:, :, :3]
        else:
            arr = raw.reshape((msg.height, msg.width, -1))[:, :, :3]
        if "bgr" in enc:
            arr = arr[:, :, ::-1]
        arr = np.ascontiguousarray(arr)
        with self.lock:
            self.imgs[key] = arr
            self.counts[key] += 1
            self.stamps_ns[key] = time.time_ns()

    def wait_ready(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            with self.lock:
                if all(self.imgs.get(k) is not None for k in self.required_cameras):
                    return
            time.sleep(0.05)
        with self.lock:
            missing = [k for k in self.required_cameras if self.imgs.get(k) is None]
            counts = dict(self.counts)
        raise RuntimeError(f"timed out waiting for camera frame(s) {missing} (counts={counts})")

    def snapshot(self) -> Dict[str, np.ndarray]:
        with self.lock:
            missing = [k for k in self.required_cameras if self.imgs.get(k) is None]
            if missing:
                raise RuntimeError(f"missing camera frame(s) {missing} (counts={dict(self.counts)})")
            return {k: v for k, v in self.imgs.items() if v is not None}

    def close(self) -> None:
        try:
            self._node.destroy_node()
        finally:
            if self._owns_rclpy:
                self._rclpy.try_shutdown()


class MockArmIO:
    """In-memory mock arm recording all commands for offline/CI runs."""

    def __init__(
        self,
        initial_deg: Sequence[float],
        initial_gripper: float = 0.95,
    ) -> None:
        self.angles_deg: List[float] = [float(a) for a in initial_deg]
        self.gripper: float = float(initial_gripper)
        self.sent_angles: List[Tuple[List[float], int]] = []
        self.sent_gripper: List[Tuple[int, int]] = []

    def read_state(self) -> Tuple[List[float], float]:
        return list(self.angles_deg), float(self.gripper)

    def send_angles(self, deg: Sequence[float], speed: int = 35) -> None:
        cmd = [float(a) for a in deg]
        self.angles_deg = cmd
        self.sent_angles.append((cmd, int(speed)))

    def set_gripper(self, val_0_100: int, speed: int = 60) -> None:
        clamped = int(max(0, min(100, int(round(val_0_100)))))
        self.gripper = clamped / 100.0
        self.sent_gripper.append((clamped, int(speed)))

    def close(self) -> None:
        return None


class MockCamCache:
    """Deterministic synthetic RGB camera provider for offline/CI runs."""

    def __init__(
        self,
        camera_keys: Sequence[str] = ("base", "wrist"),
        shape: Tuple[int, int, int] = (480, 640, 3),
        seed: int = 0,
    ) -> None:
        self.camera_keys: Tuple[str, ...] = tuple(camera_keys)
        self.shape = tuple(int(d) for d in shape)
        self._rng = np.random.default_rng(seed)
        self.frames_served = 0

    def snapshot(self) -> Dict[str, np.ndarray]:
        self.frames_served += 1
        out: Dict[str, np.ndarray] = {}
        for idx, key in enumerate(self.camera_keys):
            val = (40 + 30 * idx + self.frames_served * 7) % 256
            img = np.full(self.shape, val, dtype=np.uint8)
            img[:, :, idx % 3] = (val + 50) % 256
            out[key] = img
        return out

    def close(self) -> None:
        return None


class MockVlaPolicy:
    """Offline mock policy implementing the ``PolicyServer`` interface without model weights."""

    def __init__(
        self,
        *,
        chunk_size: int = 15,
        dt_s: float = 0.1,
        carry_pose_rad: Sequence[float] | None = None,
        step_rad: float = 0.03,
        done_after_chunks: int = 3,
        camera_keys: Sequence[str] = ("wrist",),
    ) -> None:
        self.chunk_size = int(chunk_size)
        self.dt_s = float(dt_s)
        self.carry_pose_rad = (
            np.asarray(carry_pose_rad, dtype=np.float64).reshape(6)
            if carry_pose_rad is not None
            else np.zeros(6, dtype=np.float64)
        )
        self.step_rad = float(step_rad)
        self.done_after_chunks = max(1, int(done_after_chunks))
        self.camera_keys: List[str] = list(camera_keys)
        self._goal_id = ""
        self._instruction = ""
        self._chunks = 0

    def info(self) -> Dict[str, Any]:
        return {
            "policy": "mock_vla",
            "chunk_size": self.chunk_size,
            "dt_s": self.dt_s,
            "units": "rad",
        }

    def reset(self, goal_id: str, instruction: str) -> None:
        self._goal_id = str(goal_id)
        self._instruction = str(instruction)
        self._chunks = 0

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        if str(obs.get("goal_id", "")) != self._goal_id:
            self.reset(str(obs.get("goal_id", "")), str(obs.get("instruction", "")))
        instruction = str(obs.get("instruction") or self._instruction)
        if not instruction:
            raise ValueError("observation requires a non-empty instruction")
        images = obs.get("images") or {}
        for cam in self.camera_keys:
            img = images.get(cam)
            if img is None or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                raise ValueError(f"observation missing valid HxWx3 uint8 {cam!r} image")

        joints = np.asarray(obs["joints"], dtype=np.float64).reshape(6)
        self._chunks += 1
        phase = int(obs.get("phase") or PICK)

        # Move slightly toward a pick/place offset, then back toward carry pose on final chunk
        if self._chunks >= self.done_after_chunks:
            target = self.carry_pose_rad
        else:
            offset = np.array([0.05, -0.10, -0.08, 0.06, -0.04, 0.05], dtype=np.float64)
            target = self.carry_pose_rad + offset

        steps = np.arange(1, self.chunk_size + 1, dtype=np.float64)[:, None] * self.step_rad
        diff = target - joints
        positions = joints + np.minimum(steps, np.abs(diff)) * np.sign(diff)
        grip_val = 0.35 if phase == PICK else 0.95
        done = self._chunks >= self.done_after_chunks
        return {
            "positions": positions.tolist(),
            "gripper": [grip_val] * self.chunk_size,
            "done": done,
            "outcome": "success" if done else "",
            "reason": f"mock chunk {self._chunks}/{self.done_after_chunks}",
        }


# --------------------------------------------------------------------------- policy factory


def load_vla_policy(
    model_dir: Path | str | None,
    backend: str = "onnx",
    *,
    num_steps: int | None = None,
    max_chunks: int = 6,
    dt_s: float = 0.1,
    carry_pose_rad: Sequence[float] | None = None,
    config_dir: Path | str | None = None,
    precision: str | None = None,
    seed: int | None = None,
    ort_providers: Sequence[str] | None = None,
    camera_keys: Sequence[str] | None = None,
    chunk_size: int = 15,
) -> Any:
    """Instantiate ``SmolVlaTrtPolicy``, ``ActTrtPolicy``, or ``MockVlaPolicy`` from ``model_dir`` + ``backend``."""
    if backend == "mock":
        return MockVlaPolicy(
            chunk_size=chunk_size,
            dt_s=dt_s,
            carry_pose_rad=carry_pose_rad,
            done_after_chunks=min(3, max_chunks),
            camera_keys=camera_keys or ("wrist",),
        )
    if backend not in ("onnx", "trt"):
        raise ValueError(f"Unknown backend {backend!r}; expected one of {', '.join(BACKENDS)}")
    if model_dir is None:
        raise ValueError("model_dir is required for 'onnx' and 'trt' backends")

    resolved_dir = Path(model_dir).expanduser()
    policy_type = detect_policy_type(resolved_dir)
    if policy_type == "smolvla":
        return SmolVlaTrtPolicy(
            resolved_dir,
            backend=backend,
            num_steps=num_steps,
            dt_s=dt_s,
            precision=precision,
            seed=seed,
            max_chunks=max_chunks,
            carry_pose_rad=carry_pose_rad,
            config_dir=config_dir,
            ort_providers=ort_providers,
        )
    return ActTrtPolicy(
        resolved_dir,
        backend=backend,
        dt_s=dt_s,
        precision=precision,
        max_chunks=max_chunks,
        carry_pose_rad=carry_pose_rad,
        config_dir=config_dir,
        ort_providers=ort_providers,
    )


def required_camera_keys(policy: Any, variant: str | None = None) -> Tuple[str, ...]:
    """Determine which ROS camera keys (``'wrist'``, ``'base'``) are needed for ``policy``."""
    cam_keys = list(getattr(policy, "camera_keys", []) or [])
    if cam_keys:
        if cam_keys in (["wrist"], ["camera1"]):
            return ("wrist",)
        if cam_keys == ["base"]:
            return ("base",)
        return ("base", "wrist")
    if variant == "smolvla_1cam":
        return ("wrist",)
    return ("base", "wrist")


# --------------------------------------------------------------------------- trial loop & reporting


def _normalize_images(snapshot: Any) -> Dict[str, np.ndarray]:
    if isinstance(snapshot, dict):
        return snapshot
    if isinstance(snapshot, (tuple, list)) and len(snapshot) == 2:
        return {"base": snapshot[0], "wrist": snapshot[1]}
    raise ValueError(f"Expected camera snapshot dict or (base, wrist) tuple, got {type(snapshot).__name__}")


def _normalize_score(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {"success": None, "label": "unscored", "notes": ""}
    if isinstance(raw, bool):
        return {"success": raw, "label": "success" if raw else "fail", "notes": ""}
    if isinstance(raw, dict):
        success = raw.get("success")
        label = str(raw.get("label") or ("success" if success is True else "fail" if success is False else "unscored"))
        notes = str(raw.get("notes", ""))
        return {**raw, "success": success, "label": label, "notes": notes}
    text = str(raw).strip().lower()
    if text in ("s", "y", "yes", "pass", "success", "1", "true"):
        return {"success": True, "label": "success", "notes": ""}
    if text in ("f", "n", "no", "fail", "failure", "0", "false"):
        return {"success": False, "label": "fail", "notes": ""}
    if text in ("p", "partial"):
        return {"success": False, "label": "partial", "notes": ""}
    return {"success": None, "label": text or "unscored", "notes": ""}


def _move_to_carry_pose(
    arm: Any,
    carry_pose_deg: Sequence[float],
    speed: int,
    *,
    open_gripper: bool,
    open_gripper_val: int,
    gripper_speed: int,
    tol_deg: float = 3.5,
    timeout_s: float = 4.0,
    poll_s: float = 0.1,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.perf_counter,
) -> None:
    if open_gripper:
        arm.set_gripper(open_gripper_val, gripper_speed)
        sleep_fn(0.4)
    target = [float(a) for a in carry_pose_deg]
    arm.send_angles(target, int(speed))
    start_t = clock_fn()
    max_polls = max(1, int(math.ceil(timeout_s / max(poll_s, 1e-3))))
    for _ in range(max_polls):
        cur_deg, _ = arm.read_state()
        if max(abs(a - b) for a, b in zip(cur_deg, target)) <= tol_deg:
            return
        if (clock_fn() - start_t) >= timeout_s:
            return
        sleep_fn(poll_s)


def format_markdown_report(report: Dict[str, Any]) -> str:
    """Format a live VLA trial report dictionary as concise Markdown."""
    cfg = report.get("config", {})
    lat = report.get("latency_ms", {})
    safety = report.get("safety", {})
    scoring = report.get("scoring", {})
    trials = report.get("trials", [])

    mode_parts: List[str] = []
    if cfg.get("dry_run"):
        mode_parts.append("DRY-RUN (no motor commands)")
    else:
        mode_parts.append("LIVE")
    if cfg.get("mock"):
        mode_parts.append("MOCK")

    lines: List[str] = [
        "# Numbat Live VLA Trial Report",
        "",
        "## Run Configuration",
        f"- **Timestamp**: `{report.get('timestamp', '')}`",
        f"- **Mode**: `{' / '.join(mode_parts)}`",
        f"- **Policy**: `{report.get('policy_info', {}).get('policy', 'unknown')}` (backend: `{cfg.get('backend', 'unknown')}`)",
        f"- **Model Dir**: `{cfg.get('model_dir', 'N/A')}`",
        f"- **Task**: `{cfg.get('task', '')}`",
        f"- **Instruction**: `{cfg.get('instruction', '')}`",
        f"- **Trials / Max Chunks / Exec Steps**: `{cfg.get('trials')}` / `{cfg.get('max_chunks')}` / `{cfg.get('exec_steps')}` @ `{cfg.get('dt_s')} s`",
        f"- **Safety Guards**: `max_step_deg={cfg.get('max_step_deg')}`, `speed={cfg.get('speed')}`, `carry_pose_deg={cfg.get('carry_pose_deg')}`",
        "",
        "## Inference Latency (ms)",
        "",
        "| Chunks | Min | Mean | P50 | P95 | Max |",
        "|---:|---:|---:|---:|---:|---:|",
        (
            f"| {lat.get('count', 0)} | {lat.get('min_ms', 0.0):.2f} | {lat.get('mean_ms', 0.0):.2f} | "
            f"{lat.get('p50_ms', 0.0):.2f} | {lat.get('p95_ms', 0.0):.2f} | {lat.get('max_ms', 0.0):.2f} |"
        ),
        "",
        "## Safety Summary",
        f"- **Total Chunks**: {safety.get('total_chunks', 0)}",
        f"- **Planned Steps**: {safety.get('total_planned_steps', 0)}",
        f"- **Executed Steps**: {safety.get('total_executed_steps', 0)}",
        f"- **Clamped Steps**: {safety.get('total_clamped_steps', 0)} (step-rate clamped: {safety.get('total_step_clamped_steps', 0)})",
        f"- **Joint-Limit Violations Clamped**: {safety.get('total_out_of_limits', 0)}",
        f"- **Max Raw Step (deg)**: {safety.get('max_raw_step_deg', 0.0):.2f}",
        "",
    ]

    if scoring.get("scored_trials", 0) > 0:
        rate_pct = scoring.get("success_rate", 0.0) * 100.0
        lines.extend(
            [
                "## Trial Scoring",
                f"- **Scored Trials**: {scoring['scored_trials']}",
                f"- **Successes**: {scoring['success_count']} ({rate_pct:.1f}%)",
                "",
            ]
        )

    lines.extend(
        [
            "## Per-Trial Summary",
            "",
            "| Trial | Chunks | Planned / Exec Steps | P50 / P95 / Max (ms) | Clamped | OOB | Max Raw Step (deg) | Policy Outcome | Score |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for t in trials:
        t_lat = t.get("latency_ms", {})
        t_score = t.get("score", {})
        score_str = str(t_score.get("label", "unscored"))
        if t_score.get("notes"):
            score_str += f" ({t_score['notes']})"
        outcome_str = t.get("policy_outcome") or ("error" if t.get("error") else "incomplete")
        lines.append(
            f"| {t['trial_index']} | {t['chunks_run']} | {t['planned_steps']} / {t['executed_steps']} | "
            f"{t_lat.get('p50_ms', 0.0):.1f} / {t_lat.get('p95_ms', 0.0):.1f} / {t_lat.get('max_ms', 0.0):.1f} | "
            f"{t['clamped_steps']} | {t['out_of_limits_count']} | {t['max_raw_step_deg']:.2f} | "
            f"{outcome_str} | {score_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_trial_reports(report: Dict[str, Any], out_dir: Path | str) -> Tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into ``out_dir`` and return both paths."""
    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "report.json"
    md_path = out_path / "report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_markdown_report(report), encoding="utf-8")
    return json_path, md_path


def run_live_trials(
    *,
    arm: Any,
    camera: Any,
    policy: Any,
    instruction: str,
    task: str = "pick",
    trials: int = 1,
    max_chunks: int = 6,
    exec_steps: int = 15,
    dt_s: float = 0.1,
    speed: int = 35,
    max_step_deg: float = 15.0,
    carry_pose_deg: Sequence[float] | None = None,
    joint_limits_deg: Sequence[Sequence[float] | Dict[str, Any]] | None = None,
    dry_run: bool = False,
    scorer: Callable[[int, Dict[str, Any]], Any] | None = None,
    out_dir: Path | str | None = None,
    config_dir: Path | str | None = None,
    metadata: Dict[str, Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.perf_counter,
    gripper_speed: int = 60,
    open_gripper_val: int = 95,
    return_to_carry_after: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run one or more closed-loop VLA trials with safety clamping, timing stats, and report generation."""
    norm_task = str(task).strip().lower()
    if norm_task not in TASKS:
        raise ValueError(f"Invalid task {task!r}; expected one of {', '.join(TASKS)}")
    if not str(instruction).strip():
        raise ValueError("instruction must be non-empty")
    if trials <= 0:
        raise ValueError(f"trials must be positive, got {trials}")
    if max_chunks <= 0:
        raise ValueError(f"max_chunks must be positive, got {max_chunks}")
    if exec_steps <= 0:
        raise ValueError(f"exec_steps must be positive, got {exec_steps}")
    if dt_s <= 0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    if not (1 <= int(speed) <= 100):
        raise ValueError(f"speed must be in 1..100, got {speed}")

    if carry_pose_deg is None or joint_limits_deg is None:
        robot_cfg = load_robot_safety_config(config_dir)
        resolved_carry = [float(a) for a in (carry_pose_deg if carry_pose_deg is not None else robot_cfg["carry_pose_deg"])]
        resolved_limits = _parse_joint_limits_list(
            joint_limits_deg if joint_limits_deg is not None else robot_cfg["joint_limits_deg"]
        )
    else:
        resolved_carry = [float(a) for a in carry_pose_deg]
        if len(resolved_carry) != 6 or not all(math.isfinite(a) for a in resolved_carry):
            raise ValueError(f"carry_pose_deg must have 6 finite values, got {carry_pose_deg!r}")
        resolved_limits = _parse_joint_limits_list(joint_limits_deg)

    phase = PICK if norm_task == "pick" else PLACE
    policy_info = policy.info() if hasattr(policy, "info") else {"policy": type(policy).__name__}

    all_latencies_ms: List[float] = []
    trial_records: List[Dict[str, Any]] = []

    for trial_idx in range(1, trials + 1):
        goal_id = f"trial-{trial_idx:03d}"
        if verbose:
            mode_tag = "DRY-RUN" if dry_run else "LIVE"
            print(
                f"[{mode_tag}] Trial {trial_idx}/{trials} ({norm_task}): {instruction!r}",
                flush=True,
            )

        policy.reset(goal_id, instruction)

        if not dry_run:
            _move_to_carry_pose(
                arm,
                resolved_carry,
                speed,
                open_gripper=True,
                open_gripper_val=open_gripper_val,
                gripper_speed=gripper_speed,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )

        chunk_logs: List[Dict[str, Any]] = []
        trial_latencies_ms: List[float] = []
        planned_steps_total = 0
        executed_steps_total = 0
        clamped_steps_total = 0
        step_clamped_steps_total = 0
        out_of_limits_total = 0
        trial_max_raw_step = 0.0
        policy_done = False
        policy_outcome = ""
        policy_reason = ""
        error_msg: Optional[str] = None
        interrupted = False

        try:
            for chunk_idx in range(1, max_chunks + 1):
                cur_deg, cur_grip = arm.read_state()
                images = _normalize_images(camera.snapshot())
                stamp_ns = time.time_ns()
                obs = {
                    "goal_id": goal_id,
                    "phase": phase,
                    "instruction": instruction,
                    "joints": [math.radians(a) for a in cur_deg],
                    "gripper": float(cur_grip),
                    "images": images,
                    "image_stamps_ns": {k: stamp_ns for k in images},
                }

                t0 = clock_fn()
                out = policy.infer(obs)
                infer_ms = max(0.0, (clock_fn() - t0) * 1000.0)
                trial_latencies_ms.append(infer_ms)
                all_latencies_ms.append(infer_ms)

                raw_positions = out.get("positions") or []
                raw_gripper = out.get("gripper") or []
                steps_to_run = min(exec_steps, len(raw_positions))
                target_positions = raw_positions[:steps_to_run]
                if len(raw_gripper) >= steps_to_run:
                    target_gripper = [float(g) for g in raw_gripper[:steps_to_run]]
                else:
                    target_gripper = [float(cur_grip)] * steps_to_run

                clamped_deg, clamp_stats = clamp_trajectory_deg(
                    cur_deg,
                    target_positions,
                    resolved_limits,
                    max_step_deg,
                )

                planned_steps_total += len(clamped_deg)
                clamped_steps_total += clamp_stats["clamped_steps"]
                step_clamped_steps_total += clamp_stats["step_clamped_steps"]
                out_of_limits_total += clamp_stats["out_of_limits_count"]
                trial_max_raw_step = max(trial_max_raw_step, clamp_stats["max_raw_step_deg"])

                chunk_executed = 0
                if not dry_run:
                    last_grip_cmd: Optional[int] = None
                    for deg_cmd, grip_01 in zip(clamped_deg, target_gripper):
                        step_t0 = clock_fn()
                        arm.send_angles(deg_cmd, int(speed))
                        grip_cmd = int(round(max(0.0, min(1.0, float(grip_01))) * 100.0))
                        if last_grip_cmd is None or abs(grip_cmd - last_grip_cmd) >= 2:
                            arm.set_gripper(grip_cmd, gripper_speed)
                            last_grip_cmd = grip_cmd
                        chunk_executed += 1
                        executed_steps_total += 1
                        remaining = dt_s - (clock_fn() - step_t0)
                        if remaining > 0.0:
                            sleep_fn(remaining)

                policy_done = bool(out.get("done", False))
                policy_outcome = str(out.get("outcome", ""))
                policy_reason = str(out.get("reason", ""))

                chunk_logs.append(
                    {
                        "chunk_index": chunk_idx,
                        "inference_ms": round(infer_ms, 3),
                        "planned_steps": len(clamped_deg),
                        "executed_steps": chunk_executed,
                        "start_joints_deg": [round(float(a), 3) for a in cur_deg],
                        "start_gripper": round(float(cur_grip), 4),
                        "end_cmd_deg": [round(float(a), 3) for a in clamped_deg[-1]] if clamped_deg else [],
                        "end_cmd_gripper": round(target_gripper[-1], 4) if target_gripper else None,
                        "clamped_steps": clamp_stats["clamped_steps"],
                        "step_clamped_steps": clamp_stats["step_clamped_steps"],
                        "out_of_limits_count": clamp_stats["out_of_limits_count"],
                        "max_raw_step_deg": round(clamp_stats["max_raw_step_deg"], 3),
                        "max_clamped_step_deg": round(clamp_stats["max_clamped_step_deg"], 3),
                        "done": policy_done,
                        "outcome": policy_outcome,
                        "reason": policy_reason,
                    }
                )

                if verbose:
                    print(
                        f"  chunk {chunk_idx}/{max_chunks}: infer={infer_ms:.1f} ms "
                        f"steps={len(clamped_deg)} (exec={chunk_executed}) "
                        f"clamped={clamp_stats['clamped_steps']} oob={clamp_stats['out_of_limits_count']} "
                        f"max_raw={clamp_stats['max_raw_step_deg']:.1f} deg "
                        f"done={policy_done} ({policy_outcome or policy_reason})",
                        flush=True,
                    )

                if policy_done:
                    break
        except KeyboardInterrupt:
            interrupted = True
            error_msg = "interrupted by user"
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            if verbose:
                print(f"  ERROR in trial {trial_idx}: {error_msg}", flush=True)

        if not dry_run and return_to_carry_after and not interrupted:
            _move_to_carry_pose(
                arm,
                resolved_carry,
                speed,
                open_gripper=False,
                open_gripper_val=open_gripper_val,
                gripper_speed=gripper_speed,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )

        trial_record: Dict[str, Any] = {
            "trial_index": trial_idx,
            "goal_id": goal_id,
            "instruction": instruction,
            "task": norm_task,
            "chunks_run": len(chunk_logs),
            "planned_steps": planned_steps_total,
            "executed_steps": executed_steps_total,
            "clamped_steps": clamped_steps_total,
            "step_clamped_steps": step_clamped_steps_total,
            "out_of_limits_count": out_of_limits_total,
            "max_raw_step_deg": round(trial_max_raw_step, 3),
            "policy_done": policy_done,
            "policy_outcome": policy_outcome,
            "policy_reason": policy_reason,
            "error": error_msg,
            "latency_ms": compute_latency_stats(trial_latencies_ms),
            "chunks": chunk_logs,
        }

        if scorer is not None and not interrupted:
            trial_record["score"] = _normalize_score(scorer(trial_idx, trial_record))
        else:
            trial_record["score"] = _normalize_score(None)

        trial_records.append(trial_record)
        if interrupted:
            break

    scored = [t["score"] for t in trial_records if t["score"]["success"] is not None]
    success_count = sum(1 for s in scored if s["success"] is True)
    scoring_summary = {
        "scored_trials": len(scored),
        "success_count": success_count,
        "success_rate": round(success_count / len(scored), 4) if scored else 0.0,
    }

    safety_summary = {
        "total_chunks": sum(t["chunks_run"] for t in trial_records),
        "total_planned_steps": sum(t["planned_steps"] for t in trial_records),
        "total_executed_steps": sum(t["executed_steps"] for t in trial_records),
        "total_clamped_steps": sum(t["clamped_steps"] for t in trial_records),
        "total_step_clamped_steps": sum(t["step_clamped_steps"] for t in trial_records),
        "total_out_of_limits": sum(t["out_of_limits_count"] for t in trial_records),
        "max_raw_step_deg": round(max((t["max_raw_step_deg"] for t in trial_records), default=0.0), 3),
    }

    config_block: Dict[str, Any] = {
        "instruction": instruction,
        "task": norm_task,
        "trials": trials,
        "max_chunks": max_chunks,
        "exec_steps": exec_steps,
        "dt_s": dt_s,
        "speed": int(speed),
        "max_step_deg": float(max_step_deg),
        "dry_run": bool(dry_run),
        "carry_pose_deg": resolved_carry,
        "joint_limits_deg": [[lo, hi] for lo, hi in resolved_limits],
    }
    if metadata:
        config_block.update(metadata)

    report: Dict[str, Any] = {
        "schema_version": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "policy_info": policy_info,
        "config": config_block,
        "latency_ms": compute_latency_stats(all_latencies_ms),
        "safety": safety_summary,
        "scoring": scoring_summary,
        "trials": trial_records,
    }

    if out_dir is not None:
        json_path, md_path = write_trial_reports(report, out_dir)
        report["report_files"] = {"json": str(json_path), "markdown": str(md_path)}

    return report


# --------------------------------------------------------------------------- CLI


def interactive_scorer(trial_idx: int, _trial_record: Dict[str, Any]) -> Dict[str, Any]:
    """Prompt the operator on stdin to score a completed live trial."""
    try:
        raw = input(f"Score trial {trial_idx} [s=success / f=fail / p=partial / enter=skip]: ").strip()
    except EOFError:
        return {"success": None, "label": "unscored", "notes": ""}
    parsed = _normalize_score(raw if raw else None)
    if raw:
        try:
            note = input("Optional note (enter to skip): ").strip()
        except EOFError:
            note = ""
        parsed["notes"] = note
    return parsed


def default_out_dir(mock: bool = False) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if mock:
        return Path(tempfile.mkdtemp(prefix=f"numbat-vla-live-test-{stamp}-"))
    return Path.home() / "recordings" / "vla-live-tests" / stamp


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="live_vla_test",
        description="Run live or dry-run VLA policy trials on Numbat with config/robot.yaml safety guards.",
    )
    ap.add_argument(
        "--variant",
        choices=VARIANTS,
        default="smolvla_1cam",
        help="Standard model variant under ~/numbat_models/vla/<variant> (overridden by --model-dir).",
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Explicit exported model bundle directory (auto-detects policy_type from export_meta.json).",
    )
    ap.add_argument(
        "--models-root",
        type=Path,
        default=None,
        help=f"Root directory for --variant lookup (default: {DEFAULT_ROBOT_MODELS_ROOT}).",
    )
    ap.add_argument(
        "--backend",
        choices=BACKENDS,
        default=None,
        help="Execution backend (default: onnx; defaults to mock when --mock is set).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run observations, inference, and safety clamping without sending any motor commands.",
    )
    ap.add_argument(
        "--mock",
        action="store_true",
        help="Run completely offline with synthetic camera images and mock arm state.",
    )
    ap.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Explicit language instruction (overrides --class).",
    )
    ap.add_argument(
        "--class",
        dest="class_name",
        type=str,
        default=None,
        help="Object class from config/objects.yaml (e.g. glue_stick, small_block, eraser, screwdriver).",
    )
    ap.add_argument(
        "--task",
        choices=TASKS,
        default="pick",
        help="Task type for --class instruction lookup and termination phase (default: pick).",
    )
    ap.add_argument("--trials", type=int, default=1, help="Number of trials to run (default: 1).")
    ap.add_argument("--max-chunks", type=int, default=6, help="Maximum policy chunks per trial (default: 6).")
    ap.add_argument(
        "--exec-steps",
        type=int,
        default=15,
        help="Steps to execute per chunk at 10 Hz before re-planning (default: 15).",
    )
    ap.add_argument("--dt", type=float, default=0.1, help="Control step period in seconds (default: 0.1 = 10 Hz).")
    ap.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Optional SmolVLA flow-matching denoising steps override (e.g. 5).",
    )
    ap.add_argument(
        "--max-step-deg",
        type=float,
        default=15.0,
        help="Maximum allowed per-step joint change in degrees (default: 15.0).",
    )
    ap.add_argument(
        "--speed",
        type=int,
        default=35,
        help="MyCobot 280 send_angles speed 1..100 (default: 35).",
    )
    ap.add_argument(
        "--precision",
        type=str,
        default=None,
        help="Optional TensorRT precision override (e.g. hybrid, fp32, fp16).",
    )
    ap.add_argument("--seed", type=int, default=None, help="Optional SmolVLA RNG seed.")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report output directory (default: ~/recordings/vla-live-tests/<timestamp>, or temp dir in --mock).",
    )
    ap.add_argument("--config-dir", type=Path, default=None, help="Override config/ directory.")
    ap.add_argument("--port", type=str, default=None, help="Override MyCobot serial port from config/robot.yaml.")
    ap.add_argument("--baud", type=int, default=None, help="Override MyCobot serial baud from config/robot.yaml.")
    ap.add_argument("--base-topic", type=str, default=DEFAULT_BASE_TOPIC, help="ROS 2 base camera RGB topic.")
    ap.add_argument("--wrist-topic", type=str, default=DEFAULT_WRIST_TOPIC, help="ROS 2 wrist camera RGB topic.")
    ap.add_argument("--cam-timeout-s", type=float, default=5.0, help="Seconds to wait for initial ROS camera frames.")
    ap.add_argument("--score", action="store_true", help="Prompt interactively to score each trial.")
    ap.add_argument("--no-return-carry", action="store_true", help="Do not return arm to carry pose after each trial.")
    ap.add_argument("--realtime", action="store_true", help="Sleep at 10 Hz even in --mock mode.")
    ap.add_argument("--quiet", action="store_true", help="Reduce console output.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    backend = args.backend if args.backend is not None else ("mock" if args.mock else "onnx")
    robot_cfg = load_robot_safety_config(args.config_dir)
    carry_pose_deg: List[float] = robot_cfg["carry_pose_deg"]
    joint_limits_deg: List[Tuple[float, float]] = robot_cfg["joint_limits_deg"]
    carry_pose_rad = np.radians(np.asarray(carry_pose_deg, dtype=np.float64)).tolist()

    class_name = args.class_name
    if args.instruction is None and class_name is None:
        if args.mock:
            classes = load_object_classes(args.config_dir)
            class_name = str(classes[0]["name"])
        else:
            ap.error("provide --instruction or --class")

    instruction = resolve_instruction(
        instruction=args.instruction,
        class_name=class_name,
        task=args.task,
        config_dir=args.config_dir,
    )

    model_dir: Optional[Path] = None
    if backend != "mock" or args.model_dir is not None:
        model_dir = resolve_model_dir(
            variant=args.variant,
            model_dir=args.model_dir,
            models_root=args.models_root,
        )

    default_mock_cams = ("wrist",) if args.variant == "smolvla_1cam" else ("base", "wrist")
    policy = load_vla_policy(
        model_dir,
        backend=backend,
        num_steps=args.num_steps,
        max_chunks=args.max_chunks,
        dt_s=args.dt,
        carry_pose_rad=carry_pose_rad,
        config_dir=args.config_dir,
        precision=args.precision,
        seed=args.seed,
        camera_keys=default_mock_cams,
        chunk_size=args.exec_steps,
    )
    req_cams = required_camera_keys(policy, variant=args.variant)

    out_dir = args.out.expanduser() if args.out is not None else default_out_dir(mock=args.mock)
    sleep_fn: Callable[[float], None] = (
        time.sleep if (not args.mock or args.realtime) else (lambda _s: None)
    )

    if args.mock:
        arm: Any = MockArmIO(carry_pose_deg)
        camera: Any = MockCamCache(camera_keys=req_cams)
    else:
        port = args.port or robot_cfg["serial_port"]
        baud = args.baud or robot_cfg["serial_baud"]
        arm = LiveArmIO(port=port, baud=baud)
        camera = LiveCamCache(
            required_cameras=req_cams,
            base_topic=args.base_topic,
            wrist_topic=args.wrist_topic,
            wait_timeout_s=args.cam_timeout_s,
        )

    def _sig_handler(*_a: Any) -> None:
        raise KeyboardInterrupt

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, _sig_handler)
    except ValueError:
        prev_sigterm = None

    try:
        report = run_live_trials(
            arm=arm,
            camera=camera,
            policy=policy,
            instruction=instruction,
            task=args.task,
            trials=args.trials,
            max_chunks=args.max_chunks,
            exec_steps=args.exec_steps,
            dt_s=args.dt,
            speed=args.speed,
            max_step_deg=args.max_step_deg,
            carry_pose_deg=carry_pose_deg,
            joint_limits_deg=joint_limits_deg,
            dry_run=args.dry_run,
            scorer=interactive_scorer if args.score else None,
            out_dir=out_dir,
            config_dir=args.config_dir,
            metadata={
                "backend": backend,
                "variant": args.variant if args.model_dir is None else None,
                "model_dir": str(model_dir) if model_dir is not None else "mock",
                "mock": bool(args.mock),
                "num_steps": args.num_steps,
            },
            sleep_fn=sleep_fn,
            return_to_carry_after=not args.no_return_carry,
            verbose=not args.quiet,
        )
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass
        camera.close()
        arm.close()

    if not args.quiet:
        lat = report["latency_ms"]
        safety = report["safety"]
        files = report.get("report_files", {})
        print(
            f"\nSummary: chunks={safety['total_chunks']} exec_steps={safety['total_executed_steps']} "
            f"clamped={safety['total_clamped_steps']} oob={safety['total_out_of_limits']} "
            f"max_raw_step={safety['max_raw_step_deg']:.2f} deg | "
            f"latency p50={lat['p50_ms']:.1f} ms p95={lat['p95_ms']:.1f} ms max={lat['max_ms']:.1f} ms",
            flush=True,
        )
        if files:
            print(f"Reports written: {files['json']} and {files['markdown']}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
