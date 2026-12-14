#!/usr/bin/env python3
"""Dataset QA, kinesthetic shorthand resolution, provenance hashing, and synthetic fixture generation.

Reads canonical object, specimen, and robot specifications from config/*.yaml (DEC-010).
Requires neither ROS nor ML frameworks (SYS-03).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from typing import Any, Sequence

import numpy as np
from PIL import Image
import yaml

CLASS_ALIASES: dict[str, str] = {"cube": "small_block"}
CAMERAS: tuple[str, str] = ("base", "wrist")
JOINT_NAMES: list[str] = [f"joint{i + 1}" for i in range(6)]
ENV_CONFIG_DIR = "NUMBAT_CONFIG_DIR"


def default_config_dir() -> Path:
    """Resolve config directory from $NUMBAT_CONFIG_DIR or repository config/."""
    env = os.environ.get(ENV_CONFIG_DIR)
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "config"


def load_qa_configs(config_dir: Path | str | None = None) -> dict[str, Any]:
    """Load objects.yaml, specimens.yaml, and robot.yaml via PyYAML."""
    cfg_dir = Path(config_dir) if config_dir is not None else default_config_dir()
    objects_data = yaml.safe_load((cfg_dir / "objects.yaml").read_text(encoding="utf-8"))
    specimens_data = yaml.safe_load((cfg_dir / "specimens.yaml").read_text(encoding="utf-8"))
    robot_data = yaml.safe_load((cfg_dir / "robot.yaml").read_text(encoding="utf-8"))

    objects_by_name = {entry["name"]: entry for entry in objects_data["classes"]}
    specimens_list = list(specimens_data["specimens"])
    specimens_by_id = {entry["id"]: entry for entry in specimens_list}
    specimens_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in specimens_list:
        specimens_by_class[entry["class"]].append(entry)

    joint_limits_rad = []
    for lim in robot_data["arm"]["joint_limits_deg"]:
        min_deg = float(lim["min"])
        max_deg = float(lim["max"])
        joint_limits_rad.append({
            "joint": str(lim["joint"]),
            "min_deg": min_deg,
            "max_deg": max_deg,
            "min_rad": math.radians(min_deg),
            "max_rad": math.radians(max_deg),
        })

    carry_pose_deg = [float(v) for v in robot_data["arm"]["carry_pose_deg"]]
    return {
        "config_dir": cfg_dir,
        "objects": objects_data,
        "objects_by_name": objects_by_name,
        "specimens": specimens_list,
        "specimens_by_id": specimens_by_id,
        "specimens_by_class": dict(specimens_by_class),
        "robot": robot_data,
        "joint_limits_rad": joint_limits_rad,
        "carry_pose_deg": carry_pose_deg,
    }


def canonical_class_name(class_id: str | None) -> str:
    """Normalize a raw class name (e.g. 'cube' -> 'small_block')."""
    if not isinstance(class_id, str):
        return ""
    cleaned = class_id.strip()
    if not cleaned:
        return ""
    return CLASS_ALIASES.get(cleaned.lower(), cleaned)


def infer_task_type(metadata: dict[str, Any]) -> str:
    """Infer 'pick' or 'place' from episode metadata."""
    raw_task = metadata.get("task_type")
    if isinstance(raw_task, str) and raw_task.strip().lower() in ("pick", "place"):
        return raw_task.strip().lower()
    instruction = str(metadata.get("instruction", "")).strip().lower()
    if instruction.startswith(("put ", "place ")):
        return "place"
    return "pick"


def canonical_instruction(
    class_id: str | None,
    task_type: str = "pick",
    *,
    objects_by_name: dict[str, dict[str, Any]] | None = None,
    config_dir: Path | str | None = None,
    fallback: str | None = None,
) -> str | None:
    """Return canonical pick/place instruction from config/objects.yaml for a class or alias."""
    canon_cls = canonical_class_name(class_id)
    if objects_by_name is None:
        objects_by_name = load_qa_configs(config_dir)["objects_by_name"]
    obj = objects_by_name.get(canon_cls)
    if obj is None:
        return fallback
    key = "place_instruction" if str(task_type).strip().lower() == "place" else "pick_instruction"
    value = obj.get(key)
    return str(value) if value is not None else fallback


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _match_shorthand_specimens(label: str, class_specimens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Match a kinesthetic_rec.py shorthand label against specimens.yaml entries for one class."""
    if not label or not class_specimens:
        return []

    # 1. Exact colour match (e.g. purple/cyan/wood/green for small_block, green/purple/pink for eraser).
    colour_matches = [
        s for s in class_specimens
        if str(s.get("colour", "")).strip().lower() == label
    ]
    if colour_matches:
        return colour_matches

    # 2. Brand token or exact brand match (e.g. unbranded_big / unbranded_small for screwdriver).
    brand_matches = []
    for s in class_specimens:
        brand = str(s.get("brand", "")).strip().lower()
        tokens = [tok for tok in re.split(r"[^a-z0-9]+", brand) if tok]
        if brand == label or label in tokens:
            brand_matches.append(s)
    if brand_matches:
        return brand_matches

    # 3. Size shorthand ('big' / 'small') resolved dynamically from size_mm values in specimens.yaml.
    if label in ("big", "small"):
        preferred_dims = ("length", "longest_side", "diameter", "width", "width_max", "handle_length")
        all_dims = list(preferred_dims)
        for s in class_specimens:
            size_map = s.get("size_mm") or {}
            if isinstance(size_map, dict):
                for key in size_map:
                    if key not in all_dims:
                        all_dims.append(key)

        for dim in all_dims:
            vals: list[tuple[dict[str, Any], float]] = []
            for s in class_specimens:
                size_map = s.get("size_mm") or {}
                if isinstance(size_map, dict) and dim in size_map and _numeric(size_map[dim]):
                    vals.append((s, float(size_map[dim])))
            if len(vals) != len(class_specimens):
                continue
            unique_vals = sorted({v for _, v in vals})
            if len(unique_vals) < 2:
                continue
            lo, hi = unique_vals[0], unique_vals[-1]
            if len(unique_vals) == 2:
                target = hi if label == "big" else lo
                return [s for s, v in vals if v == target]
            midpoint = 0.5 * (lo + hi)
            if label == "big":
                return [s for s, v in vals if v >= midpoint]
            return [s for s, v in vals if v <= midpoint]

    return []


def resolve_specimen(
    class_id: str | None,
    specimen_id: str | None,
    *,
    specimens: list[dict[str, Any]] | None = None,
    config_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Resolve either a registry specimen ID or kinesthetic shorthand against config/specimens.yaml."""
    if specimens is None:
        specimens = load_qa_configs(config_dir)["specimens"]

    raw_cls = "" if class_id is None else str(class_id).strip()
    canon_cls = canonical_class_name(raw_cls)
    raw_spec = "" if specimen_id is None else str(specimen_id).strip()
    spec_lower = raw_spec.lower()

    matched: list[dict[str, Any]] = []
    match_kind = "unknown"

    # (a) Direct registry ID lookup.
    if raw_spec:
        exact = [s for s in specimens if s["id"] == raw_spec]
        if not exact:
            exact = [s for s in specimens if s["id"].lower() == spec_lower]
        if exact:
            matched = exact
            match_kind = "registry_id"
            if not canon_cls:
                canon_cls = str(exact[0]["class"])

    # (b) Shorthand label lookup against specimens of the canonical class.
    if not matched and canon_cls and spec_lower:
        class_specs = [s for s in specimens if s["class"] == canon_cls]
        shorthand_hits = _match_shorthand_specimens(spec_lower, class_specs)
        if shorthand_hits:
            matched = shorthand_hits
            match_kind = "shorthand"

    matched_ids = [str(s["id"]) for s in matched]
    matched_splits = sorted({str(s["split"]) for s in matched})
    matched_summary = [
        {
            "id": str(s["id"]),
            "class": str(s["class"]),
            "split": str(s["split"]),
            "colour": str(s.get("colour", "")),
            "brand": str(s.get("brand", "")),
        }
        for s in matched
    ]

    definite_test = bool(matched_splits) and all(sp == "test" for sp in matched_splits)
    ambiguous_with_test = ("test" in matched_splits) and any(sp != "test" for sp in matched_splits)

    warning: str | None = None
    if definite_test:
        warning = (
            f"Specimen {raw_spec!r} for {canon_cls or raw_cls!r} resolves exclusively to held-out "
            f"test specimen(s): {', '.join(matched_ids)}"
        )
    elif ambiguous_with_test:
        listed = ", ".join(f"{s['id']} [{s['split']}]" for s in matched_summary)
        warning = (
            f"Shorthand specimen {raw_spec!r} for {canon_cls or raw_cls!r} matches both train/val and "
            f"held-out test specimens ({listed}); check physical specimen tags to confirm no test leakage"
        )

    return {
        "raw_class_id": raw_cls,
        "canonical_class": canon_cls,
        "raw_specimen_id": raw_spec,
        "match_kind": match_kind,
        "matched_ids": matched_ids,
        "matched_splits": matched_splits,
        "matched_specimens": matched_summary,
        "definite_test_specimen": definite_test,
        "ambiguous_with_test": ambiguous_with_test,
        "warning": warning,
    }


def validate_raw_episode(path: Path, *, cameras: tuple[str, ...] = CAMERAS) -> dict[str, Any]:
    """Validate a raw episode directory structure and return its parsed episode.json."""
    ep_json_path = path / "episode.json"
    if not ep_json_path.is_file():
        raise ValueError("Missing episode.json")
    try:
        episode = json.loads(ep_json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unreadable episode.json: {exc}") from exc

    if not isinstance(episode, dict):
        raise ValueError("episode.json root must be an object")
    if episode.get("schema_version") != 1 or not episode.get("exportable"):
        raise ValueError("Unfinished, empty, dropped-frame or failed-motion episode")

    rows = episode.get("frames")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Episode has no frames")
    if len(rows) != episode.get("frames_recorded") or len(rows) != episode.get("scheduled_slots"):
        raise ValueError("Recording counters disagree")
    if episode.get("dropped_frames") or episode.get("motion_failures"):
        raise ValueError("Episode has drops or motion failures")

    fps = episode.get("fps")
    if not _numeric(fps) or float(fps) <= 0:
        raise ValueError("Invalid fps")
    joint_names = episode.get("joint_names")
    if not isinstance(joint_names, list) or len(joint_names) != 6:
        raise ValueError("Expected 6 joint_names")

    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Frame {i} is not an object")
        if row.get("frame_index") != i or abs(float(row.get("timestamp", -1.0)) - i / float(fps)) > 1e-6:
            raise ValueError("Episode is not a continuous fixed-rate sequence")
        for key in ("action", "observation.state"):
            if key not in row:
                raise ValueError(f"Missing {key} at frame {i}")
            values = np.asarray(row[key], dtype=np.float64)
            if values.shape != (7,) or not np.isfinite(values).all() or not 0.0 <= float(values[6]) <= 1.0:
                raise ValueError(f"Invalid {key} at frame {i}")
        for camera in cameras:
            filename = row.get(camera)
            if not isinstance(filename, str) or Path(filename).name != filename or not (path / filename).is_file():
                raise ValueError(f"Invalid image path for camera {camera!r} at frame {i}")

    return episode


def count_leading_idle_frames(
    frames: Sequence[dict[str, Any]],
    *,
    idle_rad_threshold: float = 0.005,
    idle_grip_threshold: float = 0.02,
) -> int:
    """Count consecutive leading frames where max(|dq|) < idle_rad_threshold and |dg| < idle_grip_threshold."""
    if len(frames) < 2:
        return 0
    idle = 0
    for i in range(len(frames) - 1):
        s0 = frames[i]["observation.state"]
        s1 = frames[i + 1]["observation.state"]
        dq = max(abs(float(s1[j]) - float(s0[j])) for j in range(6))
        dg = abs(float(s1[6]) - float(s0[6]))
        if dq < idle_rad_threshold and dg < idle_grip_threshold:
            idle += 1
        else:
            break
    return idle


def compute_dataset_sha256(
    episode_dirs: Sequence[Path],
    *,
    cameras: tuple[str, ...] = CAMERAS,
    episode_overrides: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Compute a deterministic SHA-256 over sorted episode names, episode JSON bytes, and image hashes."""
    hasher = hashlib.sha256(b"NUMBAT-DATASET-V1\0")
    sorted_cams = tuple(sorted(cameras))
    for ep_dir in sorted((Path(p) for p in episode_dirs), key=lambda p: p.name):
        hasher.update(b"EPISODE\0")
        hasher.update(ep_dir.name.encode("utf-8"))
        hasher.update(b"\0")

        if episode_overrides is not None and ep_dir.name in episode_overrides:
            episode = episode_overrides[ep_dir.name]
            payload_bytes = json.dumps(episode, sort_keys=True, separators=(",", ":")).encode("utf-8")
            hasher.update(f"TRANSFORMED_JSON:{len(payload_bytes)}\0".encode("utf-8"))
            hasher.update(payload_bytes)
        else:
            raw_bytes = (ep_dir / "episode.json").read_bytes()
            hasher.update(f"JSON:{len(raw_bytes)}\0".encode("utf-8"))
            hasher.update(raw_bytes)
            episode = json.loads(raw_bytes.decode("utf-8"))

        for row in episode["frames"]:
            for cam in sorted_cams:
                filename = row[cam]
                img_bytes = (ep_dir / filename).read_bytes()
                img_digest = hashlib.sha256(img_bytes).hexdigest()
                hasher.update(f"IMG:{cam}:{filename}:{len(img_bytes)}:{img_digest}\0".encode("utf-8"))
    return hasher.hexdigest()


def _sample_pair_indices(num_frames: int, max_pairs: int = 40) -> list[int]:
    """Select up to max_pairs evenly spaced consecutive pair start indices in [0, num_frames - 2]."""
    total_pairs = num_frames - 1
    if total_pairs <= 0:
        return []
    if total_pairs <= max_pairs:
        return list(range(total_pairs))
    return [round(k * (total_pairs - 1) / (max_pairs - 1)) for k in range(max_pairs)]


def _check_camera_freeze(
    ep_dir: Path,
    rows: list[dict[str, Any]],
    camera: str,
    *,
    freeze_mae_threshold: float,
    max_pairs: int = 40,
) -> dict[str, Any]:
    pair_indices = _sample_pair_indices(len(rows), max_pairs=max_pairs)
    if not pair_indices:
        return {
            "sampled_pairs": 0,
            "frozen_pairs": 0,
            "frozen_ratio": 0.0,
            "mean_mae": 0.0,
            "min_mae": 0.0,
        }

    maes: list[float] = []
    frozen = 0
    cached_idx: int | None = None
    cached_arr: np.ndarray | None = None

    def _load_rgb(frame_idx: int) -> np.ndarray:
        with Image.open(ep_dir / rows[frame_idx][camera]) as im:
            return np.asarray(im.convert("RGB"), dtype=np.int16)

    for i in pair_indices:
        if cached_idx == i and cached_arr is not None:
            arr_a = cached_arr
        else:
            arr_a = _load_rgb(i)
        arr_b = _load_rgb(i + 1)
        cached_idx = i + 1
        cached_arr = arr_b
        mae = float(np.abs(arr_b - arr_a).mean())
        maes.append(mae)
        if mae <= freeze_mae_threshold:
            frozen += 1

    return {
        "sampled_pairs": len(pair_indices),
        "frozen_pairs": frozen,
        "frozen_ratio": frozen / len(pair_indices),
        "mean_mae": float(sum(maes) / len(maes)),
        "min_mae": float(min(maes)),
    }


def _check_joint_limits(
    ep_name: str,
    rows: list[dict[str, Any]],
    joint_names: list[str],
    joint_limits_rad: list[dict[str, Any]],
    *,
    tol_rad: float = 1e-5,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    for field in ("observation.state", "action"):
        arr = np.asarray([r[field][:6] for r in rows], dtype=np.float64)
        for j, lim in enumerate(joint_limits_rad):
            col = arr[:, j]
            lo = lim["min_rad"]
            hi = lim["max_rad"]
            bad_mask = (col < lo - tol_rad) | (col > hi + tol_rad)
            if bool(bad_mask.any()):
                first_idx = int(np.argmax(bad_mask))
                violations.append({
                    "episode": ep_name,
                    "field": field,
                    "joint_index": j,
                    "joint_name": str(joint_names[j]) if j < len(joint_names) else lim["joint"],
                    "config_joint": lim["joint"],
                    "min_rad": round(float(col.min()), 6),
                    "max_rad": round(float(col.max()), 6),
                    "limit_min_rad": round(lo, 6),
                    "limit_max_rad": round(hi, 6),
                    "violation_frames": int(bad_mask.sum()),
                    "first_frame_index": first_idx,
                })
    return violations


def audit_raw_episodes(
    source: Path,
    config_dir: Path | None = None,
    *,
    freeze_mae_threshold: float = 0.5,
    max_frozen_ratio: float = 0.35,
    idle_rad_threshold: float = 0.005,
    idle_grip_threshold: float = 0.02,
) -> dict[str, Any]:
    """Audit raw episode-* directories for schema validity, leakage, freezes, joint limits, and motion."""
    source_path = Path(source)
    cfg = load_qa_configs(config_dir)
    ep_dirs = sorted(p for p in source_path.glob("episode-*") if p.is_dir()) if source_path.is_dir() else []

    invalid_episodes: list[dict[str, Any]] = []
    exportable_dirs: list[Path] = []
    counts_by_class_split_raw: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    counts_by_specimen_split_raw: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )

    instruction_mismatches: list[dict[str, Any]] = []
    leakage_issues: list[dict[str, Any]] = []
    camera_freeze_issues: list[dict[str, Any]] = []
    joint_limit_violations: list[dict[str, Any]] = []
    motion_per_episode: list[dict[str, Any]] = []
    episodes_with_leading_idle: list[dict[str, Any]] = []
    gripper_range_issues: list[dict[str, Any]] = []
    per_episode_summaries: list[dict[str, Any]] = []

    registry_id_splits: dict[str, set[str]] = defaultdict(set)
    registry_id_episodes: dict[str, list[str]] = defaultdict(list)

    for ep_dir in ep_dirs:
        try:
            episode = validate_raw_episode(ep_dir)
        except ValueError as exc:
            invalid_episodes.append({"episode": ep_dir.name, "reason": str(exc)})
            continue

        exportable_dirs.append(ep_dir)
        meta = episode.get("metadata") if isinstance(episode.get("metadata"), dict) else {}
        rows = episode["frames"]
        raw_class = str(meta.get("class_id", ""))
        canon_cls = canonical_class_name(raw_class) or raw_class or "unknown"
        split = str(meta.get("split") or "unspecified")
        specimen_id = str(meta.get("specimen_id", ""))
        task_type = infer_task_type(meta)
        raw_instruction = str(meta.get("instruction", ""))

        counts_by_class_split_raw[canon_cls][split] += 1
        counts_by_specimen_split_raw[canon_cls][specimen_id][split] += 1

        # Instruction canonicalization check.
        expected_instr = canonical_instruction(
            raw_class,
            task_type=task_type,
            objects_by_name=cfg["objects_by_name"],
            fallback=None,
        )
        if expected_instr is not None and raw_instruction != expected_instr:
            instruction_mismatches.append({
                "episode": ep_dir.name,
                "raw_class_id": raw_class,
                "canonical_class": canon_cls,
                "task_type": task_type,
                "raw_instruction": raw_instruction,
                "canonical_instruction": expected_instr,
            })

        # Specimen & split leakage checks.
        resolution = resolve_specimen(raw_class, specimen_id, specimens=cfg["specimens"])
        if resolution["definite_test_specimen"]:
            leakage_issues.append({
                "severity": "error",
                "kind": "definite_test_specimen",
                "episode": ep_dir.name,
                "split": split,
                "class_id": canon_cls,
                "specimen_id": specimen_id,
                "matched_ids": resolution["matched_ids"],
                "message": resolution["warning"],
            })
        elif resolution["ambiguous_with_test"]:
            leakage_issues.append({
                "severity": "warning",
                "kind": "ambiguous_test_shorthand",
                "episode": ep_dir.name,
                "split": split,
                "class_id": canon_cls,
                "specimen_id": specimen_id,
                "matched_ids": resolution["matched_ids"],
                "matched_specimens": resolution["matched_specimens"],
                "message": resolution["warning"],
            })

        if resolution["match_kind"] == "registry_id" or (
            resolution["match_kind"] == "shorthand"
            and len(resolution["matched_ids"]) == 1
            and not resolution["definite_test_specimen"]
        ):
            unique_reg_id = resolution["matched_ids"][0]
            registry_id_splits[unique_reg_id].add(split)
            registry_id_episodes[unique_reg_id].append(ep_dir.name)

        # Camera freeze checks.
        cam_stats: dict[str, dict[str, Any]] = {}
        for cam in CAMERAS:
            stats = _check_camera_freeze(
                ep_dir,
                rows,
                cam,
                freeze_mae_threshold=freeze_mae_threshold,
            )
            cam_stats[cam] = {
                "sampled_pairs": stats["sampled_pairs"],
                "frozen_pairs": stats["frozen_pairs"],
                "frozen_ratio": round(stats["frozen_ratio"], 4),
                "mean_mae": round(stats["mean_mae"], 4),
                "min_mae": round(stats["min_mae"], 4),
            }
            if stats["frozen_ratio"] > max_frozen_ratio:
                camera_freeze_issues.append({
                    "episode": ep_dir.name,
                    "camera": cam,
                    "frozen_ratio": round(stats["frozen_ratio"], 4),
                    "frozen_pairs": stats["frozen_pairs"],
                    "sampled_pairs": stats["sampled_pairs"],
                    "mean_mae": round(stats["mean_mae"], 4),
                    "freeze_mae_threshold": freeze_mae_threshold,
                    "max_frozen_ratio": max_frozen_ratio,
                })

        # Joint limit checks.
        ep_joint_violations = _check_joint_limits(
            ep_dir.name,
            rows,
            episode["joint_names"],
            cfg["joint_limits_rad"],
        )
        joint_limit_violations.extend(ep_joint_violations)

        # Motion & gripper checks.
        leading_idle = count_leading_idle_frames(
            rows,
            idle_rad_threshold=idle_rad_threshold,
            idle_grip_threshold=idle_grip_threshold,
        )
        grip_vals = [float(r["observation.state"][6]) for r in rows]
        grip_min = min(grip_vals)
        grip_max = max(grip_vals)
        never_closed = grip_min >= 0.5
        never_opened = grip_max <= 0.6

        motion_entry = {
            "episode": ep_dir.name,
            "frames": len(rows),
            "leading_idle_frames": leading_idle,
            "gripper_min": round(grip_min, 4),
            "gripper_max": round(grip_max, 4),
            "never_closed": never_closed,
            "never_opened": never_opened,
        }
        motion_per_episode.append(motion_entry)
        if leading_idle > 0:
            episodes_with_leading_idle.append({
                "episode": ep_dir.name,
                "leading_idle_frames": leading_idle,
                "frames": len(rows),
            })
        if never_closed or never_opened:
            reasons = []
            if never_closed:
                reasons.append(f"gripper never closed < 0.5 (min={grip_min:.3f})")
            if never_opened:
                reasons.append(f"gripper never opened > 0.6 (max={grip_max:.3f})")
            gripper_range_issues.append({
                "episode": ep_dir.name,
                "gripper_min": round(grip_min, 4),
                "gripper_max": round(grip_max, 4),
                "never_closed": never_closed,
                "never_opened": never_opened,
                "reasons": reasons,
            })

        per_episode_summaries.append({
            "episode": ep_dir.name,
            "frames": len(rows),
            "fps": episode["fps"],
            "raw_class_id": raw_class,
            "canonical_class": canon_cls,
            "specimen_id": specimen_id,
            "split": split,
            "task_type": task_type,
            "instruction": raw_instruction,
            "specimen_resolution": resolution,
            "camera_freeze": cam_stats,
            "leading_idle_frames": leading_idle,
            "gripper_min": round(grip_min, 4),
            "gripper_max": round(grip_max, 4),
        })

    # Cross-episode leakage check: same physical specimen ID in both train and val.
    for reg_id in sorted(registry_id_splits):
        seen_splits = registry_id_splits[reg_id]
        if "train" in seen_splits and "val" in seen_splits:
            eps = sorted(registry_id_episodes[reg_id])
            leakage_issues.append({
                "severity": "error",
                "kind": "train_val_specimen_overlap",
                "specimen_id": reg_id,
                "splits": sorted(seen_splits),
                "episodes": eps,
                "message": (
                    f"Registry specimen {reg_id!r} appears in both train and val splits "
                    f"({len(eps)} episodes: {', '.join(eps)})"
                ),
            })

    counts_by_class_split = {
        cls: dict(sorted(splits_map.items()))
        for cls, splits_map in sorted(counts_by_class_split_raw.items())
    }
    counts_by_specimen_split = {
        cls: {
            spec: dict(sorted(splits_map.items()))
            for spec, splits_map in sorted(spec_map.items())
        }
        for cls, spec_map in sorted(counts_by_specimen_split_raw.items())
    }

    dataset_sha256 = compute_dataset_sha256(exportable_dirs, cameras=CAMERAS)
    total_leading_idle = sum(e["leading_idle_frames"] for e in motion_per_episode)
    max_leading_idle = max((e["leading_idle_frames"] for e in motion_per_episode), default=0)

    return {
        "source": str(source_path),
        "config_dir": str(cfg["config_dir"]),
        "total_episodes": len(ep_dirs),
        "exportable_episodes": len(exportable_dirs),
        "invalid_episodes": invalid_episodes,
        "counts_by_class_split": counts_by_class_split,
        "counts_by_specimen_split": counts_by_specimen_split,
        "instruction_mismatches": instruction_mismatches,
        "leakage_issues": leakage_issues,
        "camera_freeze_issues": camera_freeze_issues,
        "joint_limit_violations": joint_limit_violations,
        "motion_checks": {
            "idle_rad_threshold": idle_rad_threshold,
            "idle_grip_threshold": idle_grip_threshold,
            "total_leading_idle_frames": total_leading_idle,
            "max_leading_idle_frames": max_leading_idle,
            "episodes_with_leading_idle": episodes_with_leading_idle,
            "gripper_range_issues": gripper_range_issues,
            "per_episode": motion_per_episode,
        },
        "dataset_sha256": dataset_sha256,
        "episodes": per_episode_summaries,
    }


def format_qa_markdown(report: dict[str, Any]) -> str:
    """Format an audit_raw_episodes() report as a concise Markdown summary."""
    leakage = report.get("leakage_issues", [])
    leakage_errors = [item for item in leakage if item.get("severity") == "error"]
    leakage_warnings = [item for item in leakage if item.get("severity") != "error"]
    motion = report.get("motion_checks", {})
    gripper_issues = motion.get("gripper_range_issues", [])
    idle_eps = motion.get("episodes_with_leading_idle", [])

    lines = [
        "# Dataset QA Report",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Source | `{report.get('source', '')}` |",
        f"| Total episodes | {report.get('total_episodes', 0)} |",
        f"| Exportable episodes | {report.get('exportable_episodes', 0)} |",
        f"| Invalid episodes | {len(report.get('invalid_episodes', []))} |",
        f"| Instruction mismatches | {len(report.get('instruction_mismatches', []))} |",
        f"| Leakage errors | {len(leakage_errors)} |",
        f"| Leakage warnings (ambiguous shorthand) | {len(leakage_warnings)} |",
        f"| Camera freeze issues | {len(report.get('camera_freeze_issues', []))} |",
        f"| Joint limit violations | {len(report.get('joint_limit_violations', []))} |",
        f"| Gripper range issues | {len(gripper_issues)} |",
        f"| Leading idle frames (total / max) | {motion.get('total_leading_idle_frames', 0)} / {motion.get('max_leading_idle_frames', 0)} |",
        f"| Dataset SHA-256 | `{report.get('dataset_sha256', '')}` |",
        "",
    ]

    # Counts by class & split.
    class_counts: dict[str, dict[str, int]] = report.get("counts_by_class_split", {})
    all_splits = sorted({sp for sp_map in class_counts.values() for sp in sp_map})
    if not all_splits:
        all_splits = ["train", "val"]

    lines.append("## Counts by Class and Split")
    lines.append("")
    header = ["Class", *all_splits, "Total"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] + ["---:" for _ in all_splits] + ["---:"]) + " |")
    if class_counts:
        grand_totals = {sp: 0 for sp in all_splits}
        for cls, sp_map in class_counts.items():
            row_vals = [sp_map.get(sp, 0) for sp in all_splits]
            for sp, val in zip(all_splits, row_vals):
                grand_totals[sp] += val
            lines.append(f"| `{cls}` | " + " | ".join(str(v) for v in row_vals) + f" | {sum(row_vals)} |")
        tot_vals = [grand_totals[sp] for sp in all_splits]
        lines.append("| **Total** | " + " | ".join(f"**{v}**" for v in tot_vals) + f" | **{sum(tot_vals)}** |")
    else:
        lines.append("| *(none)* | " + " | ".join("0" for _ in all_splits) + " | 0 |")
    lines.append("")

    # Counts by specimen & split.
    spec_counts: dict[str, dict[str, dict[str, int]]] = report.get("counts_by_specimen_split", {})
    lines.append("## Counts by Specimen and Split")
    lines.append("")
    spec_header = ["Class", "Specimen", *all_splits, "Total"]
    lines.append("| " + " | ".join(spec_header) + " |")
    lines.append("| " + " | ".join(["---", "---"] + ["---:" for _ in all_splits] + ["---:"]) + " |")
    if spec_counts:
        for cls, spec_map in spec_counts.items():
            for spec_id, sp_map in spec_map.items():
                row_vals = [sp_map.get(sp, 0) for sp in all_splits]
                lines.append(
                    f"| `{cls}` | `{spec_id}` | " + " | ".join(str(v) for v in row_vals) + f" | {sum(row_vals)} |"
                )
    else:
        lines.append("| *(none)* | *(none)* | " + " | ".join("0" for _ in all_splits) + " | 0 |")
    lines.append("")

    # Issue details.
    lines.append("## Findings")
    lines.append("")

    if report.get("invalid_episodes"):
        lines.append("### Invalid Episodes")
        for item in report["invalid_episodes"]:
            lines.append(f"- `{item['episode']}`: {item['reason']}")
        lines.append("")

    if leakage:
        lines.append("### Specimen Split / Leakage Issues")
        for item in leakage:
            sev = str(item.get("severity", "warning")).upper()
            ep_ref = f"`{item['episode']}` " if "episode" in item else ""
            lines.append(f"- **[{sev}]** {ep_ref}({item.get('kind', '')}): {item.get('message', '')}")
        lines.append("")

    if report.get("instruction_mismatches"):
        lines.append("### Instruction Mismatches")
        for item in report["instruction_mismatches"]:
            lines.append(
                f"- `{item['episode']}`: `{item['raw_instruction']}` -> `{item['canonical_instruction']}` "
                f"(class `{item['raw_class_id']}` -> `{item['canonical_class']}`)"
            )
        lines.append("")

    if report.get("camera_freeze_issues"):
        lines.append("### Camera Freeze Issues")
        for item in report["camera_freeze_issues"]:
            lines.append(
                f"- `{item['episode']}` ({item['camera']}): frozen ratio {item['frozen_ratio']:.2%} "
                f"({item['frozen_pairs']}/{item['sampled_pairs']} pairs, mean MAE={item['mean_mae']:.3f})"
            )
        lines.append("")

    if report.get("joint_limit_violations"):
        lines.append("### Joint Limit Violations")
        for item in report["joint_limit_violations"]:
            lines.append(
                f"- `{item['episode']}` {item['field']} {item['joint_name']}: "
                f"[{item['min_rad']:.4f}, {item['max_rad']:.4f}] rad outside "
                f"[{item['limit_min_rad']:.4f}, {item['limit_max_rad']:.4f}] rad "
                f"({item['violation_frames']} frames)"
            )
        lines.append("")

    if gripper_issues or idle_eps:
        lines.append("### Motion and Gripper Checks")
        for item in gripper_issues:
            lines.append(f"- `{item['episode']}`: {'; '.join(item['reasons'])}")
        for item in idle_eps:
            lines.append(
                f"- `{item['episode']}`: {item['leading_idle_frames']}/{item['frames']} leading idle frames"
            )
        lines.append("")

    if not any([
        report.get("invalid_episodes"),
        leakage,
        report.get("instruction_mismatches"),
        report.get("camera_freeze_issues"),
        report.get("joint_limit_violations"),
        gripper_issues,
        idle_eps,
    ]):
        lines.append("No QA issues detected.")
        lines.append("")

    return "\n".join(lines)


def _render_synthetic_frame(
    class_index: int,
    progress: float,
    gripper: float,
    view: str,
    width: int,
    height: int,
    episode_jitter: tuple[float, float],
) -> np.ndarray:
    """Render a distinct, smoothly animated synthetic RGB frame for a class and camera view."""
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    jx, jy = episode_jitter

    # Background workspace surface with smooth illumination drift across frames so cameras are never static.
    wave = 14.0 * np.sin(2.0 * math.pi * (xs + ys + 2.0 * progress))
    if view == "base":
        bg_r = 45.0 + 35.0 * ys + 12.0 * progress + 10.0 * xs + wave
        bg_g = 50.0 + 30.0 * ys + 8.0 * math.sin(progress * math.pi) + 0.8 * wave
        bg_b = 58.0 + 25.0 * (1.0 - xs) + 10.0 * progress - 0.6 * wave
    else:
        shift = 0.15 * math.sin(progress * math.pi)
        bg_r = 38.0 + 40.0 * np.clip(ys + shift, 0.0, 1.0) + 14.0 * progress + wave
        bg_g = 42.0 + 36.0 * np.clip(xs - shift, 0.0, 1.0) + 10.0 * (1.0 - gripper) + 0.8 * wave
        bg_b = 48.0 + 32.0 * ys + 12.0 * math.cos(progress * math.pi) - 0.6 * wave

    frame = np.stack([bg_r, bg_g, bg_b], axis=-1)

    # Approach (0..0.45), grasp (0.45..0.60), lift (0.60..1.0).
    if progress < 0.45:
        depth = progress / 0.45
        lifted = 0.0
    elif progress < 0.60:
        depth = 1.0
        lifted = 0.0
    else:
        lifted = (progress - 0.60) / 0.40
        depth = 1.0 - 0.85 * lifted

    if view == "base":
        obj_cx = 0.50 + jx * 0.12
        obj_cy = 0.72 + jy * 0.08 - 0.36 * lifted
        scale = 0.13 + 0.02 * depth
    else:
        obj_cx = 0.50 + jx * 0.12 * (1.0 - 0.7 * depth)
        obj_cy = 0.52 + jy * 0.10 * (1.0 - 0.7 * depth)
        scale = 0.10 + 0.16 * depth + 0.06 * lifted

    dx = xs - obj_cx
    dy = ys - obj_cy
    pattern = class_index % 4

    if pattern == 0:
        # Screwdriver: orange handle + silver shaft.
        handle = (np.abs(dx + 0.45 * scale) <= 0.65 * scale) & (np.abs(dy) <= 0.32 * scale)
        shaft = (dx > 0.15 * scale) & (dx <= 1.35 * scale) & (np.abs(dy) <= 0.12 * scale)
        frame[handle] = (235.0, 110.0, 25.0)
        frame[shaft] = (205.0, 210.0, 220.0)
    elif pattern == 1:
        # Eraser: green casing + dark slider stripe.
        body = (np.abs(dx) <= 0.95 * scale) & (np.abs(dy) <= 0.45 * scale)
        stripe = (np.abs(dx) <= 0.55 * scale) & (np.abs(dy) <= 0.16 * scale)
        frame[body] = (55.0, 195.0, 95.0)
        frame[stripe] = (35.0, 65.0, 45.0)
    elif pattern == 2:
        # Glue stick: yellow/blue banded cylinder.
        barrel = (np.abs(dx) <= 0.42 * scale) & (np.abs(dy) <= 1.05 * scale)
        band = barrel & (np.abs(dy) <= 0.35 * scale)
        cap = barrel & (dy < -0.55 * scale)
        frame[barrel] = (235.0, 215.0, 45.0)
        frame[band] = (35.0, 105.0, 225.0)
        frame[cap] = (240.0, 240.0, 245.0)
    else:
        # Small block / cube: cyan outer square + warm wood inner square.
        outer = (np.abs(dx) <= 0.70 * scale) & (np.abs(dy) <= 0.70 * scale)
        inner = (np.abs(dx) <= 0.36 * scale) & (np.abs(dy) <= 0.36 * scale)
        frame[outer] = (45.0, 195.0, 215.0)
        frame[inner] = (185.0, 135.0, 85.0)

    if view == "base":
        # Draw a moving robotic arm link descending from top-center to object height.
        arm_tip_y = 0.22 + 0.46 * depth
        arm_link = (np.abs(xs - obj_cx) <= 0.045) & (ys >= 0.05) & (ys <= arm_tip_y)
        grip_half = 0.03 + 0.07 * gripper
        left_finger = (np.abs(xs - (obj_cx - grip_half)) <= 0.018) & (ys >= arm_tip_y) & (ys <= arm_tip_y + 0.08)
        right_finger = (np.abs(xs - (obj_cx + grip_half)) <= 0.018) & (ys >= arm_tip_y) & (ys <= arm_tip_y + 0.08)
        frame[arm_link] = (225.0, 225.0, 230.0)
        frame[left_finger | right_finger] = (240.0, 65.0, 65.0)
    else:
        # Wrist view: gripper jaws moving inward along the bottom edge as gripper closes.
        jaw_offset = 0.10 + 0.26 * gripper
        left_jaw = (xs <= 0.50 - jaw_offset) & (ys >= 0.78)
        right_jaw = (xs >= 0.50 + jaw_offset) & (ys >= 0.78)
        frame[left_jaw | right_jaw] = (220.0, 70.0, 70.0)

    return np.clip(frame, 0.0, 255.0).astype(np.uint8)


def generate_synthetic_kinesthetic_dataset(
    raw_root: Path,
    *,
    episodes_per_class_train: int = 2,
    episodes_per_class_val: int = 1,
    frames_per_episode: int = 20,
    image_size: tuple[int, int] = (160, 120),
    seed: int = 0,
    include_cube_alias: bool = True,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate a split-clean synthetic kinesthetic dataset matching kinesthetic_rec.py schema."""
    if frames_per_episode < 4:
        raise ValueError("frames_per_episode must be at least 4")
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError("image_size dimensions must be positive")

    cfg = load_qa_configs(config_dir)
    raw_dir = Path(raw_root)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    fps = 10
    carry_deg = cfg["carry_pose_deg"]
    carry_rad = [math.radians(a) for a in carry_deg]
    limits_rad = cfg["joint_limits_rad"]

    class_entries = list(cfg["objects"]["classes"])
    created: list[dict[str, Any]] = []
    counts_by_class_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    ep_counter = 0

    for split, per_class in (("train", episodes_per_class_train), ("val", episodes_per_class_val)):
        if per_class <= 0:
            continue
        for class_idx, obj in enumerate(class_entries):
            canon_cls = str(obj["name"])
            split_specs = [s for s in cfg["specimens_by_class"].get(canon_cls, []) if s["split"] == split]
            if not split_specs:
                raise ValueError(f"No {split} specimens configured for class {canon_cls!r}")

            for k in range(per_class):
                specimen_id = str(split_specs[k % len(split_specs)]["id"])
                use_alias = include_cube_alias and canon_cls == "small_block"
                meta_class_id = "cube" if use_alias else canon_cls
                instruction = "pick up the cube" if use_alias else str(obj["pick_instruction"])

                ep_uuid = f"{rng.getrandbits(128):032x}"
                mm, ss = divmod(ep_counter, 60)
                hh, mm = divmod(mm, 60)
                ep_name = f"episode-20261212-{12 + (hh % 12):02d}{mm:02d}{ss:02d}-{ep_uuid[:8]}"
                ep_counter += 1

                # Target grasp pose safely inside joint limits from robot.yaml.
                grasp_deg = [
                    -22.0 + class_idx * 14.0 + rng.uniform(-5.0, 5.0),
                    -48.0 + rng.uniform(-6.0, 6.0),
                    -24.0 + rng.uniform(-6.0, 6.0),
                    -44.0 + rng.uniform(-6.0, 6.0),
                    6.0 + rng.uniform(-5.0, 5.0),
                    -90.0 + class_idx * 12.0 + rng.uniform(-8.0, 8.0),
                ]
                grasp_rad = [
                    max(lim["min_rad"] * 0.85, min(lim["max_rad"] * 0.85, math.radians(a)))
                    for a, lim in zip(grasp_deg, limits_rad)
                ]
                jitter = (rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0))

                # Build smooth trajectory: carry -> grasp (open) -> close gripper -> lift back to carry (closed).
                n = frames_per_episode
                states: list[list[float]] = []
                for i in range(n):
                    p = i / (n - 1)
                    if p < 0.45:
                        t = p / 0.45
                        u = 0.35 * t + 0.65 * 0.5 * (1.0 - math.cos(math.pi * t))
                        q = [c + u * (g - c) for c, g in zip(carry_rad, grasp_rad)]
                        grip = 0.95 - 0.05 * u
                    elif p < 0.60:
                        u = (p - 0.45) / 0.15
                        q = [g + 0.015 * math.sin(math.pi * u) for g in grasp_rad]
                        grip = 0.90 - 0.85 * u
                    else:
                        u = 0.5 * (1.0 - math.cos(math.pi * ((p - 0.60) / 0.40)))
                        q = [g + u * (c - g) for c, g in zip(carry_rad, grasp_rad)]
                        grip = 0.05
                    q_clamped = [
                        max(lim["min_rad"] * 0.95, min(lim["max_rad"] * 0.95, val))
                        for val, lim in zip(q, limits_rad)
                    ]
                    states.append(q_clamped + [max(0.0, min(1.0, grip))])

                ep_dir = raw_dir / ep_name
                ep_dir.mkdir(parents=True, exist_ok=True)
                rows: list[dict[str, Any]] = []
                for i, s7 in enumerate(states):
                    next_s7 = states[i + 1] if i + 1 < n else s7
                    p = i / (n - 1)
                    b_file = f"base_{i:06d}.jpg"
                    w_file = f"wrist_{i:06d}.jpg"
                    b_rgb = _render_synthetic_frame(class_idx, p, s7[6], "base", width, height, jitter)
                    w_rgb = _render_synthetic_frame(class_idx, p, s7[6], "wrist", width, height, jitter)
                    Image.fromarray(b_rgb, mode="RGB").save(ep_dir / b_file, format="JPEG", quality=92)
                    Image.fromarray(w_rgb, mode="RGB").save(ep_dir / w_file, format="JPEG", quality=92)
                    rows.append({
                        "frame_index": i,
                        "timestamp": round(i / fps, 6),
                        "observation.state": [round(v, 6) for v in s7],
                        "action": [round(v, 6) for v in next_s7],
                        "base": b_file,
                        "wrist": w_file,
                    })

                episode = {
                    "schema_version": 1,
                    "exportable": True,
                    "fps": fps,
                    "joint_names": list(JOINT_NAMES),
                    "units": {"positions": "rad", "gripper": "normalized_open_0_to_1"},
                    "frames_recorded": n,
                    "scheduled_slots": n,
                    "dropped_frames": 0,
                    "motion_failures": 0,
                    "metadata": {
                        "instruction": instruction,
                        "class_id": meta_class_id,
                        "box_id": f"box {obj['box']}",
                        "specimen_id": specimen_id,
                        "position_cell": "kinesthetic",
                        "session_id": "synthetic-smoke",
                        "distractor": False,
                        "episode_id": ep_uuid,
                        "split": split,
                        "task_type": "pick",
                        "collection_method": "kinesthetic_hybrid",
                        "synthetic": True,
                    },
                    "frames": rows,
                }
                (ep_dir / "episode.json").write_text(json.dumps(episode, indent=2) + "\n", encoding="utf-8")
                counts_by_class_split[canon_cls][split] += 1
                created.append({
                    "episode": ep_name,
                    "class_id": meta_class_id,
                    "canonical_class": canon_cls,
                    "specimen_id": specimen_id,
                    "split": split,
                    "frames": n,
                })

    return {
        "raw_root": str(raw_dir),
        "episodes_created": len(created),
        "frames_per_episode": frames_per_episode,
        "total_frames": len(created) * frames_per_episode,
        "image_size": [width, height],
        "seed": seed,
        "include_cube_alias": include_cube_alias,
        "counts_by_class_split": {
            cls: dict(sorted(sp_map.items()))
            for cls, sp_map in sorted(counts_by_class_split.items())
        },
        "episodes": created,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Raw demos directory containing episode-* folders")
    parser.add_argument("--config-dir", type=Path, default=None, help="Override config/ YAML directory")
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON QA report to this path")
    parser.add_argument("--out-md", type=Path, default=None, help="Write Markdown QA summary to this path")
    parser.add_argument(
        "--generate-synthetic",
        type=Path,
        default=None,
        help="Generate a synthetic kinesthetic raw dataset into this directory",
    )
    parser.add_argument("--episodes-per-class-train", type=int, default=2)
    parser.add_argument("--episodes-per-class-val", type=int, default=1)
    parser.add_argument("--frames-per-episode", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    if args.source is None and args.generate_synthetic is None:
        parser.error("Provide --source and/or --generate-synthetic")

    output_payload: dict[str, Any] = {}
    if args.generate_synthetic is not None:
        synth_summary = generate_synthetic_kinesthetic_dataset(
            args.generate_synthetic,
            episodes_per_class_train=args.episodes_per_class_train,
            episodes_per_class_val=args.episodes_per_class_val,
            frames_per_episode=args.frames_per_episode,
            seed=args.seed,
            config_dir=args.config_dir,
        )
        output_payload["synthetic"] = synth_summary

    audit_source = args.source if args.source is not None else args.generate_synthetic
    if audit_source is not None and (args.source is not None or args.out_json is not None or args.out_md is not None):
        report = audit_raw_episodes(audit_source, config_dir=args.config_dir)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(format_qa_markdown(report), encoding="utf-8")
        if args.generate_synthetic is None:
            print(json.dumps(report, indent=2))
            return 0
        output_payload["qa_report"] = report

    print(json.dumps(output_payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
