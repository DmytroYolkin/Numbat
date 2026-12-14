#!/usr/bin/env python3
"""Convert committed ROS staging episodes to LeRobot 0.7, outside ROS (SYS-03).

No upload, motion or remote service calls. Output must be a new directory.
"""
import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import uuid

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset

VALID_CAMERAS = ("base", "wrist")


def _import_qa_demos():
    if __package__:
        try:
            from . import qa_demos  # type: ignore[no-redef]
            return qa_demos
        except ImportError:
            pass
    try:
        import qa_demos  # type: ignore[no-redef]
        return qa_demos
    except ImportError:
        pass
    cached = sys.modules.get("numbat_recording_qa_demos")
    if cached is not None:
        return cached
    qa_path = Path(__file__).resolve().with_name("qa_demos.py")
    spec = importlib.util.spec_from_file_location("numbat_recording_qa_demos", qa_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load qa_demos module from {qa_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["numbat_recording_qa_demos"] = mod
    spec.loader.exec_module(mod)
    return mod


def _normalize_cameras(cameras):
    cams = tuple(cameras)
    if not cams or any(c not in VALID_CAMERAS for c in cams) or len(set(cams)) != len(cams):
        raise ValueError(f"cameras must be a non-empty subset of {VALID_CAMERAS}, got {cams!r}")
    return cams


def load_episode(path, cameras=VALID_CAMERAS):
    cameras = _normalize_cameras(cameras)
    episode = json.loads((path / "episode.json").read_text(encoding="utf-8"))
    if episode.get("schema_version") != 1 or not episode.get("exportable"):
        raise ValueError(f"{path}: unfinished, empty, dropped-frame or failed-motion episode")
    rows = episode["frames"]
    if len(rows) != episode["frames_recorded"] or len(rows) != episode["scheduled_slots"]:
        raise ValueError("Recording counters disagree")
    if episode["dropped_frames"] or episode["motion_failures"]:
        raise ValueError("Episode has drops or motion failures")
    for i, row in enumerate(rows):
        if row["frame_index"] != i or abs(row["timestamp"] - i / episode["fps"]) > 1e-6:
            raise ValueError("Episode is not a continuous fixed-rate sequence")
        for key in ("action", "observation.state"):
            values = np.asarray(row[key])
            if values.shape != (7,) or not np.isfinite(values).all() or not 0 <= values[6] <= 1:
                raise ValueError(f"Invalid {key}")
        for camera in cameras:
            filename = row[camera]
            if Path(filename).name != filename or not (path / filename).is_file():
                raise ValueError("Invalid image path")
    return episode


def export(
    source,
    output,
    repo_id="numbat/local-demonstrations",
    *,
    splits=None,
    cameras=VALID_CAMERAS,
    normalize_instructions=False,
    exclude_test_specimens=False,
    trim_idle_rad=None,
    config_dir=None,
):
    source, output = Path(source), Path(output)
    cameras = _normalize_cameras(cameras)
    if splits is not None:
        splits = tuple(str(s) for s in splits)
        if not splits:
            raise ValueError("splits must not be empty when specified")
    if trim_idle_rad is not None:
        trim_idle_rad = float(trim_idle_rad)
        if not np.isfinite(trim_idle_rad) or trim_idle_rad < 0.0:
            raise ValueError("trim_idle_rad must be finite and non-negative")
    if output.exists():
        raise ValueError("Output exists; refusing to overwrite or append")

    paths = sorted(p for p in source.glob("episode-*") if p.is_dir())
    if not paths:
        raise ValueError("No committed episodes")
    raw_episodes = [load_episode(p, cameras=cameras) for p in paths]

    qa_demos = _import_qa_demos()
    qa_cfg = qa_demos.load_qa_configs(config_dir)

    selected = []
    warnings = []
    excluded = []
    trimmed_frames_total = 0

    for path, raw_episode in zip(paths, raw_episodes):
        meta = dict(raw_episode.get("metadata") or {})
        if splits is not None and meta.get("split") not in splits:
            continue

        resolution = qa_demos.resolve_specimen(
            meta.get("class_id"),
            meta.get("specimen_id"),
            specimens=qa_cfg["specimens"],
        )
        if resolution["definite_test_specimen"]:
            reason = resolution["warning"] or f"Definite test specimen {meta.get('specimen_id')!r}"
            if exclude_test_specimens:
                excluded.append({
                    "episode": path.name,
                    "class_id": resolution["canonical_class"],
                    "specimen_id": meta.get("specimen_id"),
                    "matched_ids": resolution["matched_ids"],
                    "reason": reason,
                })
                warnings.append(f"Excluded {path.name}: {reason}")
                continue
            warnings.append(f"Included definite test specimen in {path.name}: {reason}")
        elif resolution["ambiguous_with_test"]:
            warnings.append(f"{path.name}: {resolution['warning']}")

        episode = dict(raw_episode)
        episode["metadata"] = meta
        modified = False

        if normalize_instructions:
            raw_cls = meta.get("class_id")
            canon_cls = qa_demos.canonical_class_name(raw_cls)
            task_type = qa_demos.infer_task_type(meta)
            canon_instr = qa_demos.canonical_instruction(
                raw_cls,
                task_type=task_type,
                objects_by_name=qa_cfg["objects_by_name"],
                fallback=meta.get("instruction"),
            )
            if canon_cls and canon_cls != raw_cls:
                meta.setdefault("raw_class_id", raw_cls)
                meta["class_id"] = canon_cls
                modified = True
            if canon_instr is not None and canon_instr != meta.get("instruction"):
                meta.setdefault("raw_instruction", meta.get("instruction"))
                meta["instruction"] = canon_instr
                modified = True

        if trim_idle_rad is not None:
            rows = episode["frames"]
            leading_idle = qa_demos.count_leading_idle_frames(rows, idle_rad_threshold=trim_idle_rad)
            trim_count = min(leading_idle, max(0, len(rows) - 2))
            if trim_count > 0:
                fps = episode["fps"]
                new_rows = []
                for new_i, old_row in enumerate(rows[trim_count:]):
                    new_row = dict(old_row)
                    new_row["frame_index"] = new_i
                    new_row["timestamp"] = round(new_i / fps, 6)
                    new_rows.append(new_row)
                episode["frames"] = new_rows
                episode["frames_recorded"] = len(new_rows)
                episode["scheduled_slots"] = len(new_rows)
                episode["trimmed_leading_frames"] = trim_count
                trimmed_frames_total += trim_count
                modified = True

        selected.append((path, episode, modified))

    if not selected:
        raise ValueError(
            f"No episodes matched filters (splits={splits!r}, exclude_test_specimens={exclude_test_specimens})"
        )

    first_path, first, _ = selected[0]
    features = {
        key: {"dtype": "float32", "shape": (7,), "names": [*first["joint_names"], "gripper"]}
        for key in ("observation.state", "action")
    }
    for camera in cameras:
        with Image.open(first_path / first["frames"][0][camera]) as im:
            features[f"observation.images.{camera}"] = {
                "dtype": "image",
                "shape": (im.height, im.width, 3),
                "names": ["height", "width", "channels"],
            }
    for _, e, _ in selected:
        if e["fps"] != first["fps"] or e["joint_names"] != first["joint_names"] or e["units"] != first["units"]:
            raise ValueError("Cannot mix rates, joint orders or units")

    episode_overrides = {p.name: ep for p, ep, mod in selected if mod}
    dataset_sha256 = qa_demos.compute_dataset_sha256(
        [p for p, _, _ in selected],
        cameras=cameras,
        episode_overrides=episode_overrides or None,
    )

    counts_by_class_raw = defaultdict(int)
    counts_by_specimen_raw = defaultdict(lambda: defaultdict(int))
    instructions_set = set()
    splits_present_set = set()
    for _, ep, _ in selected:
        meta = ep["metadata"]
        cls_key = str(meta.get("class_id", "unknown"))
        spec_key = str(meta.get("specimen_id", "unknown"))
        counts_by_class_raw[cls_key] += 1
        counts_by_specimen_raw[cls_key][spec_key] += 1
        instructions_set.add(str(meta.get("instruction", "")))
        splits_present_set.add(str(meta.get("split") or "unspecified"))

    manifest_splits = list(splits) if splits is not None else sorted(splits_present_set)
    manifest = {
        "dataset_sha256": dataset_sha256,
        "repo_id": repo_id,
        "cameras": list(cameras),
        "splits": manifest_splits,
        "split_filter": list(splits) if splits is not None else None,
        "normalize_instructions": bool(normalize_instructions),
        "exclude_test_specimens": bool(exclude_test_specimens),
        "trim_idle_rad": trim_idle_rad,
        "episodes": len(selected),
        "frames": sum(e["frames_recorded"] for _, e, _ in selected),
        "fps": first["fps"],
        "counts_by_class": dict(sorted(counts_by_class_raw.items())),
        "counts_by_specimen": {
            cls: dict(sorted(spec_map.items()))
            for cls, spec_map in sorted(counts_by_specimen_raw.items())
        },
        "instructions": sorted(instructions_set),
        "warnings": warnings,
        "excluded_episodes": excluded,
        "trimmed_frames_total": trimmed_frames_total,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name("." + output.name + "-" + uuid.uuid4().hex)
    dataset = None
    try:
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=staging,
            fps=first["fps"],
            robot_type="numbat_mycobot280",
            features=features,
            use_videos=False,
        )
        provenance = []
        for path, episode, _ in selected:
            for row in episode["frames"]:
                frame = {key: np.asarray(row[key], dtype=np.float32) for key in ("observation.state", "action")}
                frame["task"] = episode["metadata"]["instruction"]
                for camera in cameras:
                    with Image.open(path / row[camera]) as im:
                        rgb = np.asarray(im.convert("RGB"))
                    key = f"observation.images.{camera}"
                    if tuple(rgb.shape) != tuple(features[key]["shape"]):
                        raise ValueError("Camera dimensions changed")
                    frame[key] = rgb
                dataset.add_frame(frame)
            dataset.save_episode()
            # Retain exact metadata and original clocks per exported episode; training task is native LeRobot.
            provenance.append({"episode_index": len(provenance), "source_episode": path.name, **episode})
        dataset.finalize()
        dataset = None
        (staging / "numbat-episodes.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        (staging / "numbat-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    except Exception:
        # This is our unique staging directory, never a caller-provided dataset.
        if dataset is not None:
            try:
                dataset.finalize()
            except Exception:
                pass
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        "episodes": len(selected),
        "frames": sum(e["frames_recorded"] for _, e, _ in selected),
        "fps": first["fps"],
        "root": str(output),
        "repo_id": repo_id,
        "dataset_sha256": dataset_sha256,
        "cameras": list(cameras),
        "splits": manifest_splits,
        "trimmed_frames_total": trimmed_frames_total,
        "excluded_episodes": len(excluded),
    }


def export_train_val_splits(
    source,
    output_root,
    *,
    repo_id_prefix="numbat/local-demonstrations",
    cameras=VALID_CAMERAS,
    normalize_instructions=True,
    exclude_test_specimens=True,
    trim_idle_rad=None,
    config_dir=None,
):
    source, output_root = Path(source), Path(output_root)
    cameras = _normalize_cameras(cameras)
    qa_demos = _import_qa_demos()

    qa_report = qa_demos.audit_raw_episodes(source, config_dir=config_dir)
    qa_md = qa_demos.format_qa_markdown(qa_report)

    output_root.mkdir(parents=True, exist_ok=True)
    qa_json_path = output_root / "qa_report.json"
    qa_md_path = output_root / "qa_report.md"
    qa_json_path.write_text(json.dumps(qa_report, indent=2) + "\n", encoding="utf-8")
    qa_md_path.write_text(qa_md, encoding="utf-8")

    eligible_splits = []
    for split_name in ("train", "val"):
        has_eligible = any(
            ep["split"] == split_name
            and (not exclude_test_specimens or not ep["specimen_resolution"]["definite_test_specimen"])
            for ep in qa_report["episodes"]
        )
        if has_eligible:
            eligible_splits.append(split_name)

    if not eligible_splits:
        raise ValueError("No eligible train or val episodes found to export")

    exported_splits = {}
    for split_name in eligible_splits:
        exported_splits[split_name] = export(
            source,
            output_root / split_name,
            repo_id=f"{repo_id_prefix}-{split_name}",
            splits=(split_name,),
            cameras=cameras,
            normalize_instructions=normalize_instructions,
            exclude_test_specimens=exclude_test_specimens,
            trim_idle_rad=trim_idle_rad,
            config_dir=config_dir,
        )

    return {
        "source": str(source),
        "output_root": str(output_root),
        "repo_id_prefix": repo_id_prefix,
        "cameras": list(cameras),
        "normalize_instructions": bool(normalize_instructions),
        "exclude_test_specimens": bool(exclude_test_specimens),
        "trim_idle_rad": trim_idle_rad,
        "dataset_sha256": qa_report["dataset_sha256"],
        "qa_report_json": str(qa_json_path),
        "qa_report_md": str(qa_md_path),
        "splits": exported_splits,
    }


def _parse_cameras_arg(value):
    cams = tuple(part.strip() for part in str(value).split(",") if part.strip())
    return _normalize_cameras(cams)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="numbat/local-demonstrations")
    parser.add_argument("--split", choices=("all", "train", "val", "train_val"), default="all")
    parser.add_argument("--cameras", default="base,wrist", help="Comma-separated subset of base,wrist (e.g. wrist)")
    parser.add_argument("--normalize-instructions", action="store_true")
    parser.add_argument("--exclude-test-specimens", action="store_true")
    parser.add_argument("--trim-idle-rad", type=float, default=None)
    parser.add_argument("--config-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    cameras = _parse_cameras_arg(args.cameras)
    if args.split == "train_val":
        result = export_train_val_splits(
            args.source,
            args.output,
            repo_id_prefix=args.repo_id,
            cameras=cameras,
            normalize_instructions=args.normalize_instructions,
            exclude_test_specimens=args.exclude_test_specimens,
            trim_idle_rad=args.trim_idle_rad,
            config_dir=args.config_dir,
        )
    else:
        splits = None if args.split == "all" else (args.split,)
        result = export(
            args.source,
            args.output,
            args.repo_id,
            splits=splits,
            cameras=cameras,
            normalize_instructions=args.normalize_instructions,
            exclude_test_specimens=args.exclude_test_specimens,
            trim_idle_rad=args.trim_idle_rad,
            config_dir=args.config_dir,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
