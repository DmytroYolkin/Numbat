"""Reviewed COCO polygons to YOLO-seg with connected-component split isolation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil

from PIL import Image
import yaml

from numbat_config import load_file

SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = (0.625, 0.125, 0.25)  # #44: 1500/300/600 of 2400 frames


def write_json(path, data):
    Path(path).write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or out-of-root input: {relative}")
    return path


def load_catalog(path, names):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1 or not isinstance(data.get("specimens"), list):
        raise ValueError("Specimen catalog requires schema_version: 1 and specimens list")
    result = {}
    for row in data["specimens"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Specimen IDs must be nonempty strings")
        if row["id"] in result or row.get("class") not in names or row.get("split") not in (*SPLITS, None):
            raise ValueError(f"Duplicate specimen, unknown class or invalid split: {row}")
        result[row["id"]] = row
    return result


def split_frames(frames, catalog, seed="numbat-v1", ratios=DEFAULT_RATIOS, require_all=True):
    """Union on session, specimen OR identical RGB hash, including transitive links."""
    if len(ratios) != 3 or any(not math.isfinite(x) or x <= 0 for x in ratios) or not math.isclose(sum(ratios), 1):
        raise ValueError("Split ratios must be three positive values summing to one")
    if not frames:
        raise ValueError("No frames to split")
    parent = list(range(len(frames)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, frame in enumerate(frames):
        keys = [("session", frame["session_id"]), ("hash", frame["sha256"])]
        keys += [("specimen", specimen) for specimen in frame["specimen_ids"]]
        for key in keys:
            if key in owner:
                parent[find(i)] = find(owner[key])
            else:
                owner[key] = i
    groups = {}
    for i, frame in enumerate(frames):
        groups.setdefault(find(i), []).append(frame)
    targets = [len(frames) * ratio for ratio in ratios]
    counts = [0, 0, 0]
    assigned = {}
    ordered = sorted(groups.values(), key=lambda group: (-len(group), hashlib.sha256(
        (seed + "|" + "|".join(sorted(f["frame_id"] for f in group))).encode()).hexdigest()))
    for group in ordered:
        forced = {catalog[s]["split"] for f in group for s in f["specimen_ids"] if catalog[s].get("split")}
        if len(forced) > 1:
            raise ValueError("Connected session/specimens have conflicting fixed splits")
        idx = SPLITS.index(forced.pop()) if forced else min(range(3), key=lambda j: counts[j] / targets[j])
        counts[idx] += len(group)
        for frame in group:
            assigned[frame["frame_id"]] = SPLITS[idx]
    if require_all and any(count == 0 for count in counts):
        raise ValueError("Not enough independent groups for three splits; capture more sessions/specimens")
    return assigned


def polygon_line(class_index, points, width, height):
    if not isinstance(points, list) or len(points) < 6 or len(points) % 2:
        raise ValueError("Segmentation must be a polygon of at least three vertices")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in points):
        raise ValueError("Polygon coordinates must be finite numbers")
    xy = list(zip(points[::2], points[1::2]))
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in xy):
        raise ValueError("Polygon outside image bounds")
    area = abs(sum(x * v - u * y for (x, y), (u, v) in zip(xy, xy[1:] + xy[:1]))) / 2
    if area == 0:
        raise ValueError("Zero-area polygon")
    coords = [value for x, y in xy for value in (x / width, y / height)]
    return str(class_index) + " " + " ".join(f"{v:.8f}" for v in coords)


def export_dataset(manifest_path, coco_path, catalog_path, output, config_dir=None, require_all=True, seed="numbat-v1"):
    manifest_path, coco_path, output = Path(manifest_path), Path(coco_path), Path(output)
    if output.exists():
        raise ValueError("Output must be a new directory (no overwriting datasets)")
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    frames = manifest["frames"]
    if manifest.get("fixture_only") and require_all:
        raise ValueError("Smoke fixtures cannot be exported as a complete training dataset")
    classes = load_file("objects", config_dir)["classes"]
    names = {row["name"]: row["yolo_class_index"] for row in classes}
    catalog = load_catalog(catalog_path, names)
    by_name, ids = {}, set()
    for frame in frames:
        if not isinstance(frame.get("frame_id"), str) or not frame["frame_id"].replace("-", "").replace("_", "").isalnum():
            raise ValueError("frame_id must contain only letters, digits, underscores and hyphens")
        if frame["frame_id"] in ids:
            raise ValueError("Duplicate frame_id")
        ids.add(frame["frame_id"])
        if frame.get("reviewed") is not True or not isinstance(frame.get("reviewer"), str) or not frame["reviewer"].strip():
            raise ValueError("Every frame needs explicit annotation review and reviewer attribution")
        if not frame.get("session_id") or not frame.get("lighting") or not isinstance(frame.get("specimen_ids"), list):
            raise ValueError("Frame needs session_id, lighting and specimen_ids metadata")
        if any(s not in catalog for s in frame["specimen_ids"]):
            raise ValueError("Unknown specimen in frame metadata")
        image = safe_path(root, frame["color"])
        frame["source_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
        with Image.open(image) as actual:
            rgb = actual.convert("RGB")
            frame["sha256"] = hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
        key = image.name
        if key in by_name:
            raise ValueError("Image basenames must be unique for COCO matching")
        by_name[key] = frame
        if frame.get("depth"):
            with Image.open(safe_path(root, frame["depth"])) as depth:
                if depth.size != rgb.size or depth.mode not in ("I", "I;16", "I;16B", "I;16L"):
                    raise ValueError("Depth must be an aligned 16-bit millimetre PNG matching colour dimensions")
    coco = json.loads(coco_path.read_text())
    categories = {row["id"]: row["name"] for row in coco["categories"]}
    coco_images = {row["id"]: row for row in coco["images"]}
    if len(coco_images) != len(coco["images"]) or len(categories) != len(coco["categories"]):
        raise ValueError("Duplicate COCO image/category IDs")
    annotation_map = {key: [] for key in coco_images}
    for annotation in coco["annotations"]:
        if annotation["image_id"] not in annotation_map:
            raise ValueError("Annotation refers to unknown image")
        annotation_map[annotation["image_id"]].append(annotation)
    labels = {}
    for image_id, image in coco_images.items():
        key = Path(image["file_name"]).name
        if key not in by_name or key in labels:
            raise ValueError("COCO images must match manifest exactly once")
        frame = by_name[key]
        with Image.open(safe_path(root, frame["color"])) as actual:
            width, height = actual.size
        if (width, height) != (image["width"], image["height"]):
            raise ValueError("COCO and image dimensions differ")
        lines, annotated_specimens = [], set()
        for annotation in annotation_map[image_id]:
            name = categories.get(annotation["category_id"])
            if name not in names:
                raise ValueError("Annotation class is not configured")
            specimen = annotation.get("attributes", {}).get("specimen_id")
            if specimen not in frame["specimen_ids"] or catalog[specimen]["class"] != name:
                raise ValueError("Each instance needs its matching specimen_id attribute")
            segmentation = annotation.get("segmentation")
            if annotation.get("iscrowd", 0) or not isinstance(segmentation, list) or len(segmentation) != 1:
                raise ValueError("Export one polygon per instance; RLE, holes and multipart masks need manual review")
            if specimen in annotated_specimens:
                raise ValueError("A physical specimen may have only one instance per frame")
            annotated_specimens.add(specimen)
            lines.append(polygon_line(names[name], segmentation[0], width, height))
        if annotated_specimens != set(frame["specimen_ids"]):
            raise ValueError("Frame specimen list and reviewed annotations differ")
        labels[key] = lines
    if set(labels) != set(by_name):
        raise ValueError("Missing COCO images; unannotated is not automatically negative")
    assignment = split_frames(frames, catalog, seed=seed, require_all=require_all)
    output.mkdir(parents=True)
    for split in SPLITS:
        for kind in ("images", "labels", "depth"):
            (output / kind / split).mkdir(parents=True)
    for name, frame in by_name.items():
        split, stem = assignment[frame["frame_id"]], frame["frame_id"]
        image = safe_path(root, frame["color"])
        shutil.copyfile(image, output / "images" / split / (stem + image.suffix.lower()))
        (output / "labels" / split / f"{stem}.txt").write_bytes(("\n".join(labels[name]) + ("\n" if labels[name] else "")).encode())
        if frame.get("depth"):
            shutil.copyfile(safe_path(root, frame["depth"]), output / "depth" / split / f"{stem}.png")
    (output / "dataset.yaml").write_bytes(yaml.safe_dump({"train": "images/train", "val": "images/val", "test": "images/test",
        "names": {row["yolo_class_index"]: row["name"] for row in classes}}, sort_keys=False).encode())
    audit = {"seed": seed, "split_policy": "connected session OR specimen OR RGB hash", "complete_splits_required": require_all,
             "fixture_only": bool(manifest.get("fixture_only", False)),
             "target_ratios": dict(zip(SPLITS, DEFAULT_RATIOS)),
             "objects_sha256": hashlib.sha256(json.dumps(classes, sort_keys=True).encode()).hexdigest(),
             "annotations_sha256": hashlib.sha256(coco_path.read_bytes()).hexdigest(),
             "specimens_sha256": hashlib.sha256(Path(catalog_path).read_bytes()).hexdigest(),
             "frames": [{**frame, "split": assignment[frame["frame_id"]]} for frame in frames]}
    write_json(output / "audit.json", audit)
    return audit
