"""numbat-detection-eval: one command scores a model on held-out frames (PER-01, PER-04, PER-06).

    numbat-detection-eval --labels data/test/labels --preds runs/predict/labels --out eval/yolo11n \
        [--images data/test/images] [--conf 0.25] [--meta frames.csv] [--specimens instances.csv] \
        [--sizes sizes.csv --depth-dir data/test/depth --intrinsics fx,fy,cx,cy]

Class names, YOLO indices, pass marks and the small-block size limit come from config/ (DEC-010).
Writes per_class.csv, matches.csv, summary.json and report.md to --out; prints the PER-01 table.
Exit code 0 = every class passes PER-01, 1 = at least one fails, 2 = bad input.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from numbat_config import load_config

from . import evaluate as ev

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def _image_size(images: Path | None, stem: str, default: tuple[int, int]) -> tuple[int, int]:
    if images is not None:
        for ext in IMAGE_EXTS:
            p = images / f"{stem}{ext}"
            if p.is_file():
                with Image.open(p) as im:
                    return im.size
    return default


def _read_depth(depth_dir: Path, stem: str) -> np.ndarray | None:
    """<stem>.npy in metres, or <stem>.png as uint16 millimetres (Orbbec/RealSense convention)."""
    npy, png = depth_dir / f"{stem}.npy", depth_dir / f"{stem}.png"
    if npy.is_file():
        return np.load(npy).astype(float)
    if png.is_file():
        with Image.open(png) as im:
            return np.asarray(im, dtype=float) / 1000.0
    return None


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def size_limit_mm(cfg) -> tuple[int | None, float | None]:
    """(yolo index, limit) of the class sorted by measured size (objects.yaml size_mm.longest_side.max)."""
    for c in cfg.classes:
        side = c.get("size_mm", {}).get("longest_side", {})
        if isinstance(side, dict) and isinstance(side.get("max"), (int, float)):
            return c["yolo_class_index"], float(side["max"])
    return None, None


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config_dir)
    names = {c["yolo_class_index"]: c["name"] for c in cfg.classes}
    sel = cfg.models["perception"]["selection"]
    min_recall, min_precision = float(sel["min_recall"]), float(sel["min_precision"])
    default_size = tuple(int(v) for v in args.imgsz.lower().split("x"))

    frames = sorted({p.stem for p in args.labels.glob("*.txt")} | {p.stem for p in args.preds.glob("*.txt")})
    if args.frames:
        frames = sorted({r["frame"] for r in _read_csv(args.frames)})
    if not frames:
        print("No frames found", file=sys.stderr)
        return 2

    results, sizes = [], []
    size_cls, limit = size_limit_mm(cfg)
    true_sizes = {}
    if args.sizes:
        true_sizes = {(r["frame"], int(r["gt_index"])): float(r["true_mm"]) for r in _read_csv(args.sizes)}
    intr = [float(v) for v in args.intrinsics.split(",")] if args.intrinsics else None

    for stem in frames:
        gts = ev.read_instances(args.labels / f"{stem}.txt", prediction=False)
        preds = [p for p in ev.read_instances(args.preds / f"{stem}.txt", prediction=True) if p.score >= args.conf]
        unknown = {i.cls for i in gts + preds} - set(names)
        if unknown:
            raise ValueError(f"{stem}: class index {sorted(unknown)} not in config/objects.yaml")
        size = _image_size(args.images, stem, default_size)
        r = ev.match_frame(stem, gts, preds, size=size, iou_threshold=args.iou)
        results.append(r)
        if true_sizes and args.depth_dir and intr:
            depth = None
            for m in r.matches:
                key = (stem, m.gt_index)
                if m.cls != size_cls or key not in true_sizes:
                    continue
                measured = float("nan")
                if m.pred_index is not None:
                    depth = _read_depth(args.depth_dir, stem) if depth is None else depth
                    if depth is not None:
                        mask = ev.rasterize(preds[m.pred_index].polygon, depth.shape[1], depth.shape[0])
                        measured = ev.size_from_mask_depth(mask, depth, *intr)
                sizes.append({"frame": stem, "gt_index": m.gt_index, "true_mm": true_sizes[key], "measured_mm": measured})

    table = ev.class_table(results, names, min_recall=min_recall, min_precision=min_precision)
    optional = {c["name"] for c in cfg.classes if c.get("optional")}
    for row in table:  # an optional class (objects.yaml optional: true) absent from the test set is not judged
        if row["gt"] == 0 and row["fp"] == 0 and row["class"] in optional:
            row["pass"] = None
    empty = ev.empty_frame_stats(results)
    groups = {}
    if args.meta:
        for row in _read_csv(args.meta):
            for key, value in row.items():
                if key != "frame" and value != "":
                    groups.setdefault(key, {})[row["frame"]] = value
    group_rows = {k: ev.group_table(results, v, names) for k, v in groups.items()}
    spec_rows = []
    if args.specimens:
        spec_map = {(r["frame"], int(r["gt_index"])): r["specimen"] for r in _read_csv(args.specimens)}
        spec_rows = ev.specimen_table(results, spec_map, names)
    size_summary = ev.size_table(sizes, limit) if sizes else None

    args.out.mkdir(parents=True, exist_ok=True)
    ev.write_csv(args.out / "per_class.csv", table)
    ev.write_csv(args.out / "matches.csv", [m.__dict__ for r in results for m in r.matches])
    if spec_rows:
        ev.write_csv(args.out / "per_specimen.csv", spec_rows)
    for key, rows in group_rows.items():
        ev.write_csv(args.out / f"per_{key}.csv", rows)
    if sizes:
        ev.write_csv(args.out / "sizes.csv", sizes)
    judged = [r for r in table if r["pass"] is not None]
    all_pass = bool(judged) and all(r["pass"] for r in judged)
    summary = {"frames": len(results), "conf_threshold": args.conf, "iou_threshold": args.iou,
               "min_recall": min_recall, "min_precision": min_precision, "per01_pass": all_pass,
               "per_class": table, "empty_frames": empty, "size": size_summary}
    (args.out / "summary.json").write_text(json.dumps(_clean(summary), indent=2) + "\n", encoding="utf-8")

    md = [f"## Detection evaluation ({len(results)} frames, conf ≥ {args.conf}, box IoU ≥ {args.iou})", "",
          ev.per01_markdown(table, min_recall=min_recall, min_precision=min_precision), "",
          f"PER-01 overall: **{'PASS' if all_pass else 'FAIL'}**", "",
          f"Empty frames: {empty['empty_frames']}, false detections: {empty['false_detections']}, "
          f"frames with ≥ 1 false detection: {empty['frames_with_false_detection']}"]
    if size_summary and size_summary["n"]:
        md += ["", f"Size (< {limit:g} mm, PER-06): n = {size_summary['n']}, mean |error| = "
               f"{size_summary['mean_abs_error_mm']:.1f} mm, max = {size_summary['max_abs_error_mm']:.1f} mm, "
               f"classified correctly {size_summary['classified_correctly']}/{size_summary['n']}"]
    text = "\n".join(md) + "\n"
    (args.out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if all_pass else 1


def _clean(o):
    """JSON-safe copy: NaN/inf → null (strict JSON), numpy scalars → Python."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        o = o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="numbat-detection-eval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", type=Path, required=True, help="ground-truth YOLO-seg label dir")
    p.add_argument("--preds", type=Path, required=True, help="prediction dir (save_txt + save_conf)")
    p.add_argument("--out", type=Path, required=True, help="output dir")
    p.add_argument("--images", type=Path, help="image dir: mask IoU at the real image size")
    p.add_argument("--imgsz", default="640x400", help="WxH used when --images is not given (default: base camera 640x400)")
    p.add_argument("--frames", type=Path, help="CSV with a 'frame' column: evaluate exactly these frames "
                   "(needed so empty frames without a label or prediction file are counted)")
    p.add_argument("--conf", type=float, default=0.25, help="score threshold (operating point; default 0.25)")
    p.add_argument("--iou", type=float, default=ev.IOU_THRESHOLD, help="box IoU for a match (PER-01: 0.5)")
    p.add_argument("--meta", type=Path, help="CSV: frame + condition columns (e.g. lighting, floor, session)")
    p.add_argument("--specimens", type=Path, help="CSV: frame, gt_index, specimen")
    p.add_argument("--sizes", type=Path, help="CSV: frame, gt_index, true_mm (small blocks, PER-06)")
    p.add_argument("--depth-dir", type=Path, help="aligned depth per frame: <frame>.npy (m) or <frame>.png (uint16 mm)")
    p.add_argument("--intrinsics", help="fx,fy,cx,cy of the colour camera (pixels)")
    p.add_argument("--config-dir", type=Path, default=None, help="config dir (default: repo config/)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
