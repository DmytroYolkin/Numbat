#!/usr/bin/env python3
"""Single-sample YOLO detection and 3D map localization verification (#204, #46).

Verifies end-to-end object detection (``/detections``) and map-frame target memory
(``/targets``) for one placed specimen during lab calibration, optionally comparing
the estimated map position against tape-measured ground truth (``--true-xy``).

Examples:
  python3 tools/friday/test_localization_sample.py --class glue_stick --true-xy 3.20,-0.40
  python3 tools/friday/test_localization_sample.py --class cube --timeout 15
  python3 tools/friday/test_localization_sample.py --class eraser --true-xy 2.50,0.60 --mock
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ENV_CONFIG_DIR = "NUMBAT_CONFIG_DIR"

DEFAULT_DETECTIONS_TOPIC = "/detections"
DEFAULT_TARGETS_TOPIC = "/targets"
DEFAULT_POSE_TOPIC = "/amcl_pose"
DEFAULT_TOLERANCE_CM = 20.0
DEFAULT_TIMEOUT_S = 20.0

CONFIRMED_STATES = frozenset({"confirmed", "attempted", "unresolved"})

# Colloquial lab aliases applied only when the canonical class exists in config/objects.yaml
# and the alias is not already defined by objects.yaml itself (DEC-010).
_COLLOQUIAL_ALIASES: dict[str, str] = {
    "cube": "small_block",
    "cubes": "small_block",
    "wooden cube": "small_block",
    "wooden cubes": "small_block",
    "glue": "glue_stick",
}


# --------------------------------------------------------------------------- config & aliases (DEC-010)


@dataclass(frozen=True)
class ObjectCatalog:
    """Object classes and alias lookup loaded from config/objects.yaml."""

    classes: tuple[dict[str, Any], ...]
    canonical_names: tuple[str, ...]
    box_by_class: dict[str, int]
    alias_to_canonical: dict[str, str]


def default_objects_yaml(config_dir: Path | str | None = None) -> Path:
    """Locate config/objects.yaml from --config-dir, $NUMBAT_CONFIG_DIR, or repo config/."""
    if config_dir is not None and str(config_dir).strip():
        p = Path(config_dir).expanduser()
        return p if p.is_file() else p / "objects.yaml"
    env_dir = os.environ.get(ENV_CONFIG_DIR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / "objects.yaml"
    return REPO / "config" / "objects.yaml"


def _normalize_key(text: str) -> str:
    """Normalize a class name or alias into lowercase single-space form."""
    cleaned = re.sub(r"[-_]+", " ", text.strip().lower())
    return re.sub(r"\s+", " ", cleaned)


def _compact_key(text: str) -> str:
    """Remove all separators for compact alias lookup (e.g. gluestick)."""
    return _normalize_key(text).replace(" ", "")


def _parse_objects_yaml_minimal(text: str) -> list[dict[str, Any]]:
    """Pure-stdlib fallback parser for config/objects.yaml when PyYAML is unavailable."""
    classes: list[dict[str, Any]] = []
    in_classes = False
    current: dict[str, Any] | None = None
    field_indent: int | None = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not in_classes:
            if re.match(r"^classes\s*:\s*$", line):
                in_classes = True
            continue
        if not raw_line.startswith((" ", "\t", "-")):
            break

        item_match = re.match(r"^(\s*-\s+)(\w+)\s*:\s*(.*)$", line)
        if item_match:
            if current is not None:
                classes.append(current)
            current = {}
            field_indent = len(item_match.group(1))
            key, val = item_match.group(2), item_match.group(3).strip()
            current[key] = _parse_scalar_or_inline_list(val)
            continue

        if current is None or field_indent is None:
            continue
        leading = len(line) - len(line.lstrip(" "))
        if leading == field_indent:
            field_match = re.match(r"^\s*(\w+)\s*:\s*(.*)$", line)
            if field_match:
                key, val = field_match.group(1), field_match.group(2).strip()
                if val:
                    current[key] = _parse_scalar_or_inline_list(val)

    if current is not None:
        classes.append(current)
    if not classes:
        raise ValueError("No classes found in objects.yaml")
    return classes


def _parse_scalar_or_inline_list(val: str) -> Any:
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [part.strip().strip("'\"") for part in inner.split(",") if part.strip()]
    unquoted = val.strip("'\"")
    if re.fullmatch(r"-?\d+", unquoted):
        return int(unquoted)
    return unquoted


def _load_objects_entries(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"objects.yaml not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # noqa: PLC0415 — lazy optional dependency
    except ImportError:
        return _parse_objects_yaml_minimal(text)
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or not isinstance(data.get("classes"), list) or not data["classes"]:
        raise ValueError(f"Expected non-empty 'classes' list in {path}")
    return data["classes"]


def load_object_catalog(objects_yaml: Path | str | None = None) -> ObjectCatalog:
    """Load canonical classes, boxes, and normalized alias map from config/objects.yaml."""
    path = Path(objects_yaml).expanduser() if objects_yaml is not None else default_objects_yaml()
    entries = _load_objects_entries(path)

    canonical_names: list[str] = []
    box_by_class: dict[str, int] = {}
    alias_to_canonical: dict[str, str] = {}

    def register(alias: str, canonical: str, *, overwrite: bool = False) -> None:
        for key in (_normalize_key(alias), _compact_key(alias)):
            if not key:
                continue
            if overwrite or key not in alias_to_canonical:
                alias_to_canonical[key] = canonical

    # Pass 1: canonical names (highest priority).
    for entry in entries:
        name = str(entry["name"]).strip()
        if not name:
            continue
        canonical_names.append(name)
        if "box" in entry and isinstance(entry["box"], int):
            box_by_class[name] = entry["box"]
        register(name, name, overwrite=True)

    # Pass 2: explicit synonyms from objects.yaml.
    for entry in entries:
        name = str(entry["name"]).strip()
        for syn in entry.get("synonyms") or []:
            syn_str = str(syn).strip()
            if not syn_str:
                continue
            register(syn_str, name)
            norm = _normalize_key(syn_str)
            if norm.endswith("s") and len(norm) > 3:
                register(norm[:-1], name)

    # Pass 3: descriptors in notes (e.g. "wooden cubes" -> small_block) and guarded colloquial aliases.
    canonical_set = set(canonical_names)
    for entry in entries:
        name = str(entry["name"]).strip()
        notes = str(entry.get("notes") or "")
        if re.search(r"\bcubes?\b", notes, re.IGNORECASE):
            for term in ("cube", "cubes", "wooden cube", "wooden cubes"):
                register(term, name)

    for alias, target in _COLLOQUIAL_ALIASES.items():
        if target in canonical_set:
            register(alias, target)

    return ObjectCatalog(
        classes=tuple(entries),
        canonical_names=tuple(canonical_names),
        box_by_class=box_by_class,
        alias_to_canonical=alias_to_canonical,
    )


def normalize_class_name(
    raw: str,
    objects_yaml: Path | str | None = None,
    catalog: ObjectCatalog | None = None,
) -> str:
    """Resolve a user-supplied class name or alias to its canonical config/objects.yaml name."""
    if not raw or not raw.strip():
        raise ValueError("Object class must not be empty.")
    cat = catalog or load_object_catalog(objects_yaml)
    norm = _normalize_key(raw)
    compact = _compact_key(raw)
    resolved = cat.alias_to_canonical.get(norm) or cat.alias_to_canonical.get(compact)
    if resolved is not None:
        return resolved
    valid = ", ".join(cat.canonical_names)
    raise ValueError(f"Unknown object class {raw!r}. Valid classes from objects.yaml: {valid}")


# --------------------------------------------------------------------------- data structures & math


@dataclass(frozen=True)
class DetectionObservation:
    """Single YOLO detection from a DetectionArray message."""

    object_class: str
    score: float
    x_min: float = 0.0
    y_min: float = 0.0
    x_max: float = 0.0
    y_max: float = 0.0


@dataclass(frozen=True)
class DetectionFrame:
    """One received DetectionArray frame."""

    received_s: float
    stamp_s: float = 0.0
    model: str = ""
    inference_ms: float = float("nan")
    detections: tuple[DetectionObservation, ...] = ()


@dataclass(frozen=True)
class TargetRecord:
    """One remembered object from TargetArray."""

    id: int
    object_class: str
    state: str
    x: float
    y: float
    observations: int
    position_std_m: float | None = None
    size_mm: float | None = None
    attempts: int = 0
    last_seen_s: float = 0.0
    confidence: float | None = None
    frame_id: str = "map"

    @property
    def confirmed(self) -> bool:
        return self.state in CONFIRMED_STATES


@dataclass(frozen=True)
class RobotPose:
    """Latest robot pose in the map frame (from /amcl_pose or TF fallback)."""

    x: float
    y: float
    yaw_rad: float = 0.0
    cov_xx: float | None = None
    cov_yy: float | None = None
    cov_yaw: float | None = None
    source: str = "amcl_pose"
    received_s: float = 0.0


@dataclass
class ObservationCapture:
    """All data collected during one single-sample observation window."""

    frames: list[DetectionFrame]
    targets: list[TargetRecord]
    target_messages_received: int
    elapsed_s: float
    robot_pose: RobotPose | None = None


def parse_true_xy(text: str) -> tuple[float, float]:
    """Parse 'X,Y' map-frame ground-truth coordinates in metres."""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Expected --true-xy as 'X,Y' in metres (e.g. 3.20,-0.40), got {text!r}")
    try:
        x = float(parts[0])
        y = float(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid numeric coordinates in --true-xy {text!r}") from exc
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"--true-xy coordinates must be finite numbers, got {text!r}")
    return (x, y)


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """Convert quaternion (x, y, z, w) to planar yaw in radians."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _clean_finite(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def compute_accuracy(
    est_xy: tuple[float, float],
    true_xy: tuple[float, float],
    tolerance_cm: float,
) -> dict[str, Any]:
    """Compute signed component and Euclidean localization error in centimetres."""
    dx_cm = (float(est_xy[0]) - float(true_xy[0])) * 100.0
    dy_cm = (float(est_xy[1]) - float(true_xy[1])) * 100.0
    euclidean_error_cm = math.hypot(dx_cm, dy_cm)
    return {
        "true_x_m": round(float(true_xy[0]), 4),
        "true_y_m": round(float(true_xy[1]), 4),
        "dx_cm": round(dx_cm, 2),
        "dy_cm": round(dy_cm, 2),
        "euclidean_error_cm": round(euclidean_error_cm, 2),
        "tolerance_cm": round(float(tolerance_cm), 2),
        "within_tolerance": bool(euclidean_error_cm <= float(tolerance_cm) + 1e-9),
    }


def match_target(
    targets: list[TargetRecord],
    target_class: str,
    true_xy: tuple[float, float] | None = None,
) -> TargetRecord | None:
    """Select the target matching target_class.

    When true_xy is provided, picks the nearest target of that class in the map frame.
    Otherwise picks the confirmed target with the highest observation count (and confidence).
    """
    same_class = [t for t in targets if t.object_class == target_class]
    if not same_class:
        return None

    active = [t for t in same_class if t.state != "done"]
    pool = active if active else same_class

    if true_xy is not None:
        tx, ty = float(true_xy[0]), float(true_xy[1])
        return min(
            pool,
            key=lambda t: (
                math.hypot(t.x - tx, t.y - ty),
                0 if t.confirmed else 1,
                -int(t.observations),
                -(float(t.confidence) if t.confidence is not None and math.isfinite(t.confidence) else -1.0),
                int(t.id),
            ),
        )

    return max(
        pool,
        key=lambda t: (
            1 if t.confirmed else 0,
            int(t.observations),
            float(t.confidence) if t.confidence is not None and math.isfinite(t.confidence) else -1.0,
            -int(t.id),
        ),
    )


# --------------------------------------------------------------------------- evaluation & diagnostics


def evaluate_sample(
    capture: ObservationCapture,
    *,
    target_class: str,
    requested_class: str | None = None,
    box: int | None = None,
    true_xy: tuple[float, float] | None = None,
    tolerance_cm: float = DEFAULT_TOLERANCE_CM,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    detections_topic: str = DEFAULT_DETECTIONS_TOPIC,
    targets_topic: str = DEFAULT_TARGETS_TOPIC,
    pose_topic: str = DEFAULT_POSE_TOPIC,
    mode: str = "live",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Compute YOLO detection metrics, map localization metrics, accuracy, verdict, and diagnostics."""
    elapsed_s = max(0.0, float(capture.elapsed_s))
    frames = list(capture.frames)
    total_frames = len(frames)

    frames_with_target = 0
    target_scores: list[float] = []
    other_classes_detected: dict[str, int] = {}
    infer_times: list[float] = []
    active_model = ""

    for frame in frames:
        if frame.model:
            active_model = frame.model
        if math.isfinite(frame.inference_ms) and frame.inference_ms >= 0.0:
            infer_times.append(float(frame.inference_ms))
        hit_this_frame = False
        for det in frame.detections:
            if det.object_class == target_class:
                hit_this_frame = True
                if math.isfinite(det.score):
                    target_scores.append(float(det.score))
            else:
                other_classes_detected[det.object_class] = other_classes_detected.get(det.object_class, 0) + 1
        if hit_this_frame:
            frames_with_target += 1

    detection_rate_pct = (frames_with_target / total_frames * 100.0) if total_frames > 0 else 0.0

    if total_frames >= 2:
        span_s = frames[-1].received_s - frames[0].received_s
        if span_s > 1e-6:
            detection_fps = (total_frames - 1) / span_s
        elif elapsed_s > 1e-6:
            detection_fps = total_frames / elapsed_s
        else:
            detection_fps = 0.0
    elif total_frames == 1 and elapsed_s > 1e-6:
        detection_fps = 1.0 / elapsed_s
    else:
        detection_fps = 0.0

    scores_arr = np.asarray(target_scores, dtype=np.float64) if target_scores else None
    infer_arr = np.asarray(infer_times, dtype=np.float64) if infer_times else None

    yolo_stats: dict[str, Any] = {
        "total_frames": total_frames,
        "frames_with_target": frames_with_target,
        "target_detections_count": len(target_scores),
        "detection_rate_pct": round(detection_rate_pct, 2),
        "mean_confidence": round(float(np.mean(scores_arr)), 4) if scores_arr is not None else None,
        "max_confidence": round(float(np.max(scores_arr)), 4) if scores_arr is not None else None,
        "min_confidence": round(float(np.min(scores_arr)), 4) if scores_arr is not None else None,
        "detection_fps": round(float(detection_fps), 2),
        "model": active_model or None,
        "mean_inference_ms": round(float(np.mean(infer_arr)), 2) if infer_arr is not None else None,
        "other_classes_detected": dict(sorted(other_classes_detected.items())),
    }

    all_targets = list(capture.targets)
    same_class_targets = [t for t in all_targets if t.object_class == target_class]
    other_class_targets = [
        {
            "id": int(t.id),
            "object_class": t.object_class,
            "state": t.state,
            "x_m": round(float(t.x), 4),
            "y_m": round(float(t.y), 4),
            "obs_count": int(t.observations),
        }
        for t in all_targets
        if t.object_class != target_class
    ]

    matched = match_target(all_targets, target_class, true_xy=true_xy)
    pose = capture.robot_pose

    robot_pose_dict: dict[str, Any] | None = None
    if pose is not None:
        cov_xy_std_cm: float | None = None
        if (
            pose.cov_xx is not None
            and pose.cov_yy is not None
            and math.isfinite(pose.cov_xx)
            and math.isfinite(pose.cov_yy)
            and pose.cov_xx >= 0.0
            and pose.cov_yy >= 0.0
        ):
            cov_xy_std_cm = round(math.sqrt(pose.cov_xx + pose.cov_yy) * 100.0, 2)
        robot_pose_dict = {
            "x_m": round(float(pose.x), 4),
            "y_m": round(float(pose.y), 4),
            "yaw_deg": round(math.degrees(float(pose.yaw_rad)), 2),
            "source": pose.source,
            "cov_xy_std_cm": cov_xy_std_cm,
        }

    matched_dict: dict[str, Any] | None = None
    if matched is not None:
        std_m = _clean_finite(matched.position_std_m)
        size_mm = _clean_finite(matched.size_mm)
        dist_m = math.hypot(matched.x - pose.x, matched.y - pose.y) if pose is not None else None
        matched_dict = {
            "id": int(matched.id),
            "object_class": matched.object_class,
            "state": matched.state,
            "confirmed": bool(matched.confirmed),
            "x_m": round(float(matched.x), 4),
            "y_m": round(float(matched.y), 4),
            "obs_count": int(matched.observations),
            "position_std_m": round(std_m, 4) if std_m is not None else None,
            "position_std_cm": round(std_m * 100.0, 2) if std_m is not None else None,
            "size_mm": round(size_mm, 1) if size_mm is not None else None,
            "attempts": int(matched.attempts),
            "frame_id": matched.frame_id or "map",
            "distance_from_robot_m": round(float(dist_m), 3) if dist_m is not None else None,
        }

    accuracy: dict[str, Any] | None = None
    if true_xy is not None:
        if matched is not None:
            accuracy = compute_accuracy((matched.x, matched.y), true_xy, tolerance_cm)
        else:
            accuracy = {
                "true_x_m": round(float(true_xy[0]), 4),
                "true_y_m": round(float(true_xy[1]), 4),
                "dx_cm": None,
                "dy_cm": None,
                "euclidean_error_cm": None,
                "tolerance_cm": round(float(tolerance_cm), 2),
                "within_tolerance": False,
            }

    diagnostics: list[str] = []
    warnings: list[str] = []

    if total_frames == 0:
        diagnostics.append(
            f"0 YOLO DetectionArray frames received on {detections_topic} -> "
            "check yolo_seg node, weights/topic, /yolo_seg/set_paused state, and camera stream."
        )
    elif frames_with_target == 0:
        if other_classes_detected:
            seen_summary = ", ".join(f"{cls}={cnt}" for cls, cnt in sorted(other_classes_detected.items()))
            diagnostics.append(
                f"0 YOLO detections of '{target_class}' across {total_frames} frames "
                f"(saw other classes: {seen_summary}) -> check yolo_seg weights/conf_threshold, "
                "object visibility, or class misclassification."
            )
        else:
            diagnostics.append(
                f"0 YOLO detections of '{target_class}' across {total_frames} frames -> "
                f"check yolo_seg weights/topic ({detections_topic}), conf_threshold, lighting, and camera FOV."
            )

    if matched is None:
        if frames_with_target > 0:
            if capture.target_messages_received == 0:
                diagnostics.append(
                    f"YOLO detections seen ({frames_with_target} frames), but 0 TargetArray messages on "
                    f"{targets_topic} -> check that target_memory node is running."
                )
            else:
                diagnostics.append(
                    f"YOLO detections seen ({frames_with_target} frames), but 0 '{target_class}' targets on "
                    f"{targets_topic} -> check aligned depth (/camera/depth/image_raw, 0.3-3.0 m range), "
                    "camera_info sync, and TF (map->odom->base_link->camera_link)."
                )
        elif capture.target_messages_received == 0:
            diagnostics.append(
                f"0 TargetArray messages received on {targets_topic} -> check that target_memory node is running."
            )
    else:
        if not matched.confirmed:
            diagnostics.append(
                f"Matched target #{matched.id} is '{matched.state}' ({matched.observations} obs, not confirmed) -> "
                "hold robot steady for >=3 valid depth observations within confirm_window_s, "
                "or check detection FPS and depth drop rate."
            )
        if matched.state == "done":
            warnings.append(
                f"Matched target #{matched.id} is in 'done' state from a previous run -> "
                "call /target_memory/reset before testing."
            )
        if accuracy is not None and not accuracy["within_tolerance"]:
            err_cm = accuracy["euclidean_error_cm"]
            dx_cm = accuracy["dx_cm"]
            dy_cm = accuracy["dy_cm"]
            diagnostics.append(
                f"Localization error {err_cm:.1f} cm > {tolerance_cm:.1f} cm "
                f"(dx={dx_cm:+.1f} cm, dy={dy_cm:+.1f} cm) -> check AMCL pose ({pose_topic}), "
                "camera extrinsics (base_link->camera_link xyz/pitch), or tape measurement origin."
            )

    # Non-fatal advisory warnings.
    if pose is None:
        warnings.append(
            f"No robot pose received on {pose_topic} -> distance from robot unavailable "
            "(check AMCL localization / initial pose)."
        )
    if len(same_class_targets) > 1:
        warnings.append(
            f"{len(same_class_targets)} targets of class '{target_class}' exist in target_memory; "
            "matched nearest/best — call /target_memory/reset between isolated samples."
        )
    if matched_dict is not None:
        if matched_dict["position_std_cm"] is not None and matched_dict["position_std_cm"] > 8.0:
            warnings.append(
                f"High target position spread (std={matched_dict['position_std_cm']:.1f} cm) -> "
                "check depth noise, camera mount rigidity, or AMCL pose drift."
            )
        dist_m = matched_dict["distance_from_robot_m"]
        if dist_m is not None:
            if dist_m < 0.35:
                warnings.append(
                    f"Target is very close to robot ({dist_m:.2f} m; depth camera blind zone is < 0.30 m)."
                )
            elif dist_m > 2.50:
                warnings.append(
                    f"Target is far from robot ({dist_m:.2f} m; depth accuracy degrades near 3.0 m max range)."
                )

    passed = (
        frames_with_target >= 1
        and matched is not None
        and matched.confirmed
        and (accuracy["within_tolerance"] if accuracy is not None else True)
    )

    ts = timestamp_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema_version": 1,
        "timestamp_utc": ts,
        "mode": mode,
        "verdict": "PASS" if passed else "FAIL",
        "passed": bool(passed),
        "config": {
            "requested_class": requested_class if requested_class is not None else target_class,
            "target_class": target_class,
            "box": box,
            "true_xy_m": [round(float(true_xy[0]), 4), round(float(true_xy[1]), 4)] if true_xy is not None else None,
            "tolerance_cm": round(float(tolerance_cm), 2),
            "timeout_s": round(float(timeout_s), 2),
            "elapsed_s": round(elapsed_s, 2),
            "detections_topic": detections_topic,
            "targets_topic": targets_topic,
            "pose_topic": pose_topic,
        },
        "yolo": yolo_stats,
        "localization": {
            "target_messages_received": int(capture.target_messages_received),
            "total_targets_count": len(all_targets),
            "same_class_targets_count": len(same_class_targets),
            "matched_target": matched_dict,
            "other_class_targets": other_class_targets,
            "robot_pose": robot_pose_dict,
        },
        "accuracy": accuracy,
        "diagnostics": diagnostics,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- report rendering


def _fmt_opt(value: Any, fmt: str = "{}", suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{fmt.format(value)}{suffix}"


def render_markdown(report: dict[str, Any]) -> str:
    """Format a single-sample localization report as Markdown."""
    cfg = report["config"]
    yolo = report["yolo"]
    loc = report["localization"]
    matched = loc["matched_target"]
    pose = loc["robot_pose"]
    acc = report["accuracy"]

    class_desc = cfg["target_class"]
    if cfg["requested_class"] != cfg["target_class"]:
        class_desc = f"{cfg['target_class']} (from `{cfg['requested_class']}`)"
    if cfg["box"] is not None:
        class_desc = f"{class_desc} -> box {cfg['box']}"

    gt_xy = cfg["true_xy_m"]
    gt_str = f"({gt_xy[0]:.3f}, {gt_xy[1]:.3f})" if gt_xy else "not provided"

    lines = [
        "# Single-Sample Object Localization Check",
        "",
        f"**Verdict:** **{report['verdict']}**  ",
        f"**Timestamp (UTC):** `{report['timestamp_utc']}`  ",
        f"**Mode:** `{report['mode']}`",
        "",
        "## Test Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Target class | {class_desc} |",
        f"| Ground truth `(x, y)` (map, m) | {gt_str} |",
        f"| Tolerance | {cfg['tolerance_cm']:.1f} cm |",
        f"| Observation window | {cfg['elapsed_s']:.2f} s (timeout {cfg['timeout_s']:.1f} s) |",
        f"| Topics | `{cfg['detections_topic']}`, `{cfg['targets_topic']}`, `{cfg['pose_topic']}` |",
        "",
        "## YOLO Detection Statistics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total frames received | {yolo['total_frames']} |",
        f"| Frames with `{cfg['target_class']}` | {yolo['frames_with_target']} |",
        f"| Detection rate | {yolo['detection_rate_pct']:.1f} % |",
        f"| Mean / max confidence | {_fmt_opt(yolo['mean_confidence'], '{:.3f}')} / "
        f"{_fmt_opt(yolo['max_confidence'], '{:.3f}')} |",
        f"| Detection FPS | {yolo['detection_fps']:.2f} Hz |",
        f"| Model | {yolo['model'] or 'n/a'} |",
        f"| Mean inference latency | {_fmt_opt(yolo['mean_inference_ms'], '{:.1f}', ' ms')} |",
        "",
        "## Map Localization Statistics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| TargetArray messages received | {loc['target_messages_received']} |",
        f"| Targets in memory (total / class) | {loc['total_targets_count']} / {loc['same_class_targets_count']} |",
    ]

    if matched is not None:
        lines += [
            f"| Matched target ID | #{matched['id']} |",
            f"| State / confirmed | `{matched['state']}` ({'yes' if matched['confirmed'] else 'no'}) |",
            f"| Estimated `(x, y)` (map, m) | ({matched['x_m']:.3f}, {matched['y_m']:.3f}) |",
            f"| Observation count | {matched['obs_count']} |",
            f"| Position spread (std) | {_fmt_opt(matched['position_std_cm'], '{:.2f}', ' cm')} |",
            f"| Estimated size | {_fmt_opt(matched['size_mm'], '{:.1f}', ' mm')} |",
            f"| Distance from robot | {_fmt_opt(matched['distance_from_robot_m'], '{:.3f}', ' m')} |",
        ]
    else:
        lines.append("| Matched target | **none** |")

    if pose is not None:
        lines.append(
            f"| Robot pose (`{pose['source']}`) | ({pose['x_m']:.3f}, {pose['y_m']:.3f}) m, "
            f"yaw {pose['yaw_deg']:.1f} deg |"
        )
    else:
        lines.append("| Robot pose | n/a |")

    if acc is not None:
        lines += [
            "",
            "## Accuracy vs Ground Truth",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Ground truth `(x, y)` (m) | ({acc['true_x_m']:.3f}, {acc['true_y_m']:.3f}) |",
            f"| `dx` / `dy` | {_fmt_opt(acc['dx_cm'], '{:+.2f}', ' cm')} / "
            f"{_fmt_opt(acc['dy_cm'], '{:+.2f}', ' cm')} |",
            f"| Euclidean error | {_fmt_opt(acc['euclidean_error_cm'], '{:.2f}', ' cm')} |",
            f"| Pass threshold | <= {acc['tolerance_cm']:.1f} cm "
            f"({'PASS' if acc['within_tolerance'] else 'FAIL'}) |",
        ]

    if report["diagnostics"]:
        lines += ["", "## Diagnostics", ""]
        for item in report["diagnostics"]:
            lines.append(f"- {item}")

    if report["warnings"]:
        lines += ["", "## Warnings", ""]
        for item in report["warnings"]:
            lines.append(f"- {item}")

    lines.append("")
    return "\n".join(lines)


def format_stdout_summary(report: dict[str, Any]) -> str:
    """Format a concise terminal summary of the single-sample localization test."""
    cfg = report["config"]
    yolo = report["yolo"]
    loc = report["localization"]
    matched = loc["matched_target"]
    pose = loc["robot_pose"]
    acc = report["accuracy"]

    lines = [
        "=" * 68,
        f"LOCALIZATION SAMPLE TEST: {report['verdict']}  (class={cfg['target_class']}, mode={report['mode']})",
        "=" * 68,
        f"YOLO   : frames={yolo['total_frames']}  hits={yolo['frames_with_target']}  "
        f"rate={yolo['detection_rate_pct']:.1f}%  fps={yolo['detection_fps']:.2f} Hz  "
        f"conf(mean/max)={_fmt_opt(yolo['mean_confidence'], '{:.3f}')}/"
        f"{_fmt_opt(yolo['max_confidence'], '{:.3f}')}",
    ]
    if matched is not None:
        lines.append(
            f"TARGET : id=#{matched['id']}  state={matched['state']}  confirmed={matched['confirmed']}  "
            f"xy=({matched['x_m']:.3f}, {matched['y_m']:.3f}) m  obs={matched['obs_count']}  "
            f"std={_fmt_opt(matched['position_std_cm'], '{:.2f}', ' cm')}  "
            f"dist={_fmt_opt(matched['distance_from_robot_m'], '{:.2f}', ' m')}"
        )
    else:
        lines.append(
            f"TARGET : none matched for '{cfg['target_class']}' "
            f"(target_msgs={loc['target_messages_received']}, total_targets={loc['total_targets_count']})"
        )
    if pose is not None:
        lines.append(
            f"ROBOT  : xy=({pose['x_m']:.3f}, {pose['y_m']:.3f}) m  yaw={pose['yaw_deg']:.1f} deg  "
            f"source={pose['source']}"
        )
    if acc is not None:
        status = "PASS" if acc["within_tolerance"] else "FAIL"
        lines.append(
            f"ERROR  : dx={_fmt_opt(acc['dx_cm'], '{:+.1f}', ' cm')}  "
            f"dy={_fmt_opt(acc['dy_cm'], '{:+.1f}', ' cm')}  "
            f"euclid={_fmt_opt(acc['euclidean_error_cm'], '{:.1f}', ' cm')}  "
            f"(tol={acc['tolerance_cm']:.1f} cm -> {status})"
        )
    if report["diagnostics"]:
        lines.append("DIAGNOSTICS:")
        for item in report["diagnostics"]:
            lines.append(f"  - {item}")
    if report["warnings"]:
        lines.append("WARNINGS:")
        for item in report["warnings"]:
            lines.append(f"  - {item}")
    lines.append("=" * 68)
    return "\n".join(lines)


def write_reports(report: dict[str, Any], out_dir: Path | str) -> tuple[Path, Path]:
    """Write localization_sample.json and localization_sample.md into out_dir."""
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "localization_sample.json"
    md_path = out / "localization_sample.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


# --------------------------------------------------------------------------- mock & live collectors


def build_mock_capture(
    target_class: str,
    true_xy: tuple[float, float] | None,
    timeout_s: float,
    catalog: ObjectCatalog,
) -> ObservationCapture:
    """Generate a deterministic pure-Python single-sample capture without ROS."""
    if true_xy is not None:
        # Deterministic 3-4-5 cm offset: dx=+3.0 cm, dy=-4.0 cm -> 5.0 cm Euclidean error.
        est_x = float(true_xy[0]) + 0.03
        est_y = float(true_xy[1]) - 0.04
    else:
        est_x, est_y = 3.20, -0.40

    n_frames = 20
    dt_step = 0.1
    frames: list[DetectionFrame] = []
    # Deterministic scores on 18 of 20 frames (90% detection rate), misses on frames 6 and 14.
    miss_indices = {6, 14}
    for i in range(n_frames):
        t = round(i * dt_step, 3)
        dets: list[DetectionObservation] = []
        if i not in miss_indices:
            score = round(0.84 + 0.01 * (i % 9), 3)
            dets.append(
                DetectionObservation(
                    object_class=target_class,
                    score=score,
                    x_min=290.0,
                    y_min=210.0,
                    x_max=350.0,
                    y_max=275.0,
                )
            )
        frames.append(
            DetectionFrame(
                received_s=t,
                stamp_s=1000.0 + t,
                model="yolo11n-seg onnx (mock)",
                inference_ms=42.0,
                detections=tuple(dets),
            )
        )

    size_mm = 30.0 if target_class == "small_block" else 105.0
    targets = [
        TargetRecord(
            id=1,
            object_class=target_class,
            state="confirmed",
            x=est_x,
            y=est_y,
            observations=n_frames - len(miss_indices),
            position_std_m=0.015,
            size_mm=size_mm,
            attempts=0,
            last_seen_s=1000.0 + (n_frames - 1) * dt_step,
            frame_id="map",
        )
    ]

    # Include one distractor of another class from config/objects.yaml when available.
    distractor_class = next((c for c in catalog.canonical_names if c != target_class), None)
    if distractor_class is not None:
        targets.append(
            TargetRecord(
                id=2,
                object_class=distractor_class,
                state="confirmed",
                x=est_x + 0.85,
                y=est_y + 0.65,
                observations=9,
                position_std_m=0.022,
                size_mm=90.0,
                attempts=0,
                last_seen_s=1000.0 + (n_frames - 1) * dt_step,
                frame_id="map",
            )
        )

    robot_pose = RobotPose(
        x=est_x - 1.20,
        y=est_y,
        yaw_rad=0.0,
        cov_xx=0.0004,
        cov_yy=0.0004,
        cov_yaw=0.002,
        source="mock_amcl_pose",
        received_s=0.0,
    )

    elapsed_s = min(max(float(timeout_s), 0.1), n_frames * dt_step)
    return ObservationCapture(
        frames=frames,
        targets=targets,
        target_messages_received=5,
        elapsed_s=elapsed_s,
        robot_pose=robot_pose,
    )


def collect_live_ros(
    *,
    target_class: str,
    true_xy: tuple[float, float] | None,
    tolerance_cm: float,
    timeout_s: float,
    detections_topic: str,
    targets_topic: str,
    pose_topic: str,
) -> ObservationCapture:
    """Subscribe to live ROS 2 perception and localization topics for timeout_s seconds."""
    import rclpy  # noqa: PLC0415 — lazy ROS 2 import (SYS-03)
    from geometry_msgs.msg import PoseWithCovarianceStamped  # noqa: PLC0415
    from numbat_interfaces.msg import DetectionArray, TargetArray  # noqa: PLC0415
    from rclpy.node import Node  # noqa: PLC0415
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: PLC0415
    from rclpy.time import Time  # noqa: PLC0415

    sensor_qos = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
    )
    latched_qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )

    we_initialized = not rclpy.ok()
    if we_initialized:
        rclpy.init()

    node = Node("localization_sample_tester")
    t0 = time.monotonic()
    frames: list[DetectionFrame] = []
    latest_targets: list[TargetRecord] = []
    state: dict[str, Any] = {"target_msgs": 0, "pose": None}

    def on_detections(msg: DetectionArray) -> None:
        now = time.monotonic() - t0
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        dets = tuple(
            DetectionObservation(
                object_class=str(d.object_class),
                score=float(d.score),
                x_min=float(d.x_min),
                y_min=float(d.y_min),
                x_max=float(d.x_max),
                y_max=float(d.y_max),
            )
            for d in msg.detections
        )
        frames.append(
            DetectionFrame(
                received_s=now,
                stamp_s=stamp,
                model=str(msg.model),
                inference_ms=float(msg.inference_ms),
                detections=dets,
            )
        )

    def on_targets(msg: TargetArray) -> None:
        state["target_msgs"] += 1
        frame_default = str(msg.header.frame_id or "map")
        parsed: list[TargetRecord] = []
        for t in msg.targets:
            last_seen = float(t.last_seen.sec) + float(t.last_seen.nanosec) * 1e-9
            parsed.append(
                TargetRecord(
                    id=int(t.id),
                    object_class=str(t.object_class),
                    state=str(t.state),
                    x=float(t.pose.pose.position.x),
                    y=float(t.pose.pose.position.y),
                    observations=int(t.observations),
                    position_std_m=_clean_finite(float(t.position_std_m)),
                    size_mm=_clean_finite(float(t.size_mm)),
                    attempts=int(t.attempts),
                    last_seen_s=last_seen,
                    frame_id=str(t.pose.header.frame_id or frame_default),
                )
            )
        latest_targets[:] = parsed

    def on_pose(msg: PoseWithCovarianceStamped) -> None:
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        cov = list(msg.pose.covariance) if hasattr(msg.pose, "covariance") else []
        state["pose"] = RobotPose(
            x=float(pos.x),
            y=float(pos.y),
            yaw_rad=quaternion_to_yaw(float(ori.x), float(ori.y), float(ori.z), float(ori.w)),
            cov_xx=float(cov[0]) if len(cov) >= 36 else None,
            cov_yy=float(cov[7]) if len(cov) >= 36 else None,
            cov_yaw=float(cov[35]) if len(cov) >= 36 else None,
            source=pose_topic,
            received_s=time.monotonic() - t0,
        )

    node.create_subscription(DetectionArray, detections_topic, on_detections, sensor_qos)
    node.create_subscription(TargetArray, targets_topic, on_targets, latched_qos)
    node.create_subscription(PoseWithCovarianceStamped, pose_topic, on_pose, latched_qos)

    # Optional TF fallback for robot pose when AMCL pose has not been published.
    tf_buffer = None
    tf_listener = None
    try:
        from tf2_ros import Buffer, TransformListener  # noqa: PLC0415

        tf_buffer = Buffer()
        tf_listener = TransformListener(tf_buffer, node)
    except ImportError:
        pass

    print(
        f"[loc-test] observing class='{target_class}' for {timeout_s:.1f}s "
        f"(detections={detections_topic}, targets={targets_topic}, pose={pose_topic})",
        flush=True,
    )

    next_progress = t0 + 2.0
    deadline = t0 + float(timeout_s)
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            now_mono = time.monotonic()
            if now_mono >= next_progress:
                elapsed = now_mono - t0
                hits = sum(1 for f in frames if any(d.object_class == target_class for d in f.detections))
                matched = match_target(latest_targets, target_class, true_xy=true_xy)
                if matched is not None:
                    err_txt = ""
                    if true_xy is not None:
                        err_cm = math.hypot(matched.x - true_xy[0], matched.y - true_xy[1]) * 100.0
                        err_txt = f" err={err_cm:.1f}cm/{tolerance_cm:.0f}cm"
                    t_txt = f"matched=#{matched.id} {matched.state} ({matched.observations} obs){err_txt}"
                else:
                    t_txt = f"matched=none (targets={len(latest_targets)})"
                print(
                    f"[loc-test] {elapsed:4.1f}/{timeout_s:.1f}s  "
                    f"det_frames={len(frames)} (hits={hits})  {t_txt}",
                    flush=True,
                )
                next_progress = now_mono + 2.0
    except KeyboardInterrupt:
        print("[loc-test] interrupted early; computing report from collected data...", flush=True)
    finally:
        elapsed_s = time.monotonic() - t0
        if state["pose"] is None and tf_buffer is not None:
            for child in ("base_footprint", "base_link"):
                try:
                    tf = tf_buffer.lookup_transform("map", child, Time())
                    tr = tf.transform.translation
                    q = tf.transform.rotation
                    state["pose"] = RobotPose(
                        x=float(tr.x),
                        y=float(tr.y),
                        yaw_rad=quaternion_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w)),
                        source=f"tf:map->{child}",
                        received_s=elapsed_s,
                    )
                    break
                except Exception:
                    continue
        del tf_listener
        node.destroy_node()
        if we_initialized:
            rclpy.try_shutdown()

    return ObservationCapture(
        frames=frames,
        targets=latest_targets,
        target_messages_received=int(state["target_msgs"]),
        elapsed_s=elapsed_s,
        robot_pose=state["pose"],
    )


# --------------------------------------------------------------------------- CLI


def default_out_dir(now: dt.datetime | None = None) -> Path:
    stamp = (now or dt.datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
    return Path.home() / "friday-logs" / f"loc-test-{stamp}"


def _preprocess_argv(argv: list[str]) -> list[str]:
    """Allow negative X coordinates after --true-xy without requiring '=' (e.g. --true-xy -0.4,1.2)."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--true-xy" and i + 1 < len(argv) and argv[i + 1].startswith("-") and "," in argv[i + 1]:
            out.append(f"--true-xy={argv[i + 1]}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Single-sample YOLO + 3D map localization verification test (#204, #46).",
    )
    parser.add_argument(
        "--class",
        dest="object_class",
        required=True,
        help="Target object class or alias from config/objects.yaml (e.g. glue_stick, small_block, cube, eraser).",
    )
    parser.add_argument(
        "--true-xy",
        default=None,
        metavar="X,Y",
        help="Optional tape-measured map-frame ground truth in metres (e.g. 3.20,-0.40).",
    )
    parser.add_argument(
        "--tolerance-cm",
        type=float,
        default=DEFAULT_TOLERANCE_CM,
        help=f"Euclidean localization error pass threshold in cm (default: {DEFAULT_TOLERANCE_CM:.1f}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Observation window in seconds (default: {DEFAULT_TIMEOUT_S:.1f}).",
    )
    parser.add_argument(
        "--detections-topic",
        default=DEFAULT_DETECTIONS_TOPIC,
        help=f"YOLO DetectionArray topic (default: {DEFAULT_DETECTIONS_TOPIC}).",
    )
    parser.add_argument(
        "--targets-topic",
        default=DEFAULT_TARGETS_TOPIC,
        help=f"target_memory TargetArray topic (default: {DEFAULT_TARGETS_TOPIC}).",
    )
    parser.add_argument(
        "--pose-topic",
        default=DEFAULT_POSE_TOPIC,
        help=f"Robot pose PoseWithCovarianceStamped topic (default: {DEFAULT_POSE_TOPIC}).",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="DIR",
        help="Output report directory (default: ~/friday-logs/loc-test-<timestamp>).",
    )
    parser.add_argument(
        "--config-dir",
        default=None,
        metavar="DIR",
        help="Optional config directory containing objects.yaml (default: $NUMBAT_CONFIG_DIR or repo config/).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run a deterministic pure-Python single-sample check without ROS and write JSON + Markdown reports.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_preprocess_argv(raw_argv))

    if not math.isfinite(args.tolerance_cm) or args.tolerance_cm <= 0.0:
        print(f"error: --tolerance-cm must be a positive finite number, got {args.tolerance_cm}", file=sys.stderr)
        return 2
    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        print(f"error: --timeout must be a positive finite number, got {args.timeout}", file=sys.stderr)
        return 2

    try:
        objects_path = default_objects_yaml(args.config_dir)
        catalog = load_object_catalog(objects_path)
        target_class = normalize_class_name(args.object_class, catalog=catalog)
        true_xy = parse_true_xy(args.true_xy) if args.true_xy is not None else None
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.mock:
        capture = build_mock_capture(target_class, true_xy, args.timeout, catalog)
        mode = "mock"
    else:
        capture = collect_live_ros(
            target_class=target_class,
            true_xy=true_xy,
            tolerance_cm=args.tolerance_cm,
            timeout_s=args.timeout,
            detections_topic=args.detections_topic,
            targets_topic=args.targets_topic,
            pose_topic=args.pose_topic,
        )
        mode = "live"

    report = evaluate_sample(
        capture,
        target_class=target_class,
        requested_class=args.object_class,
        box=catalog.box_by_class.get(target_class),
        true_xy=true_xy,
        tolerance_cm=args.tolerance_cm,
        timeout_s=args.timeout,
        detections_topic=args.detections_topic,
        targets_topic=args.targets_topic,
        pose_topic=args.pose_topic,
        mode=mode,
    )

    out_dir = Path(args.out).expanduser() if args.out else default_out_dir()
    json_path, md_path = write_reports(report, out_dir)

    print(format_stdout_summary(report))
    print(f"Reports written:\n  JSON: {json_path}\n  MD  : {md_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
