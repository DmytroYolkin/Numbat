#!/usr/bin/env python3
"""Apply review/edits.txt (format: review_sheets.py) and write the reviewed labels.

    python tools/capture43/apply_review.py robot-captures/label-43-batch1 --weights DIR

Outputs (all under the dataset folder, never in git):
- review/final.json: per frame the final polygons with their source (draft, changed, candidate, added);
- cvat/batch-N-reviewed-coco.json: the same, for CVAT (COCO 1.0), so people can check and correct them;
- yolo/: Ultralytics segmentation dataset (images/ and labels/ per split, dataset.yaml). The split is the
  session's split (DEC-019 specimen split; train, val and test sessions use disjoint specimens).
These labels are machine-reviewed, not the human review #44 requires (reviewed/reviewer stay unset).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))

CLS = {"s": "screwdriver", "e": "eraser", "g": "glue_stick", "b": "small_block"}
TOKEN = re.compile(r"^(?:(?P<ref>[0-9]+|[a-z]+)=(?P<to>[segbx])|\+(?P<add>[segb])\((?P<args>[0-9, ]+)\))$")


def parse_edits(path: Path) -> dict[int, list[dict]]:
    edits = {}
    if not path.exists():
        return edits
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        head, _, body = line.partition(":")
        n = int(head)
        toks = re.findall(r"\+[a-z]\([^)]*\)|\S+", body)
        for tok in toks:
            m = TOKEN.match(tok)
            if not m:
                raise SystemExit(f"edits.txt line {ln}: cannot read {tok!r}")
            if m["add"]:
                vals = [int(v) for v in m["args"].replace(" ", "").split(",")]
                if len(vals) not in (2, 4):
                    raise SystemExit(f"edits.txt line {ln}: {tok!r} needs (x,y) or (x1,y1,x2,y2)")
                edits.setdefault(n, []).append({"op": "add", "cls": CLS[m["add"]], "args": vals})
            else:
                edits.setdefault(n, []).append({"op": "set", "ref": m["ref"], "to": m["to"]})
    return edits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--config-dir", type=Path, default=Path("config"))
    args = ap.parse_args(argv)
    review = args.dataset / "review"
    frames = json.loads((review / "frames.json").read_text(encoding="utf-8"))
    edits = parse_edits(review / "edits.txt")
    manifest = {f["frame_id"]: f for f in json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))["frames"]}
    summary_in = json.loads((args.dataset / "summary.json").read_text(encoding="utf-8"))
    classes = yaml.safe_load((args.config_dir / "objects.yaml").read_text(encoding="utf-8"))["classes"]
    yolo_idx = {c["name"]: c["yolo_class_index"] for c in classes}

    sam = None
    final, stats = {}, {"draft_kept": 0, "class_changed": 0, "deleted": 0, "candidate_accepted": 0, "added": 0,
                        "frames_edited": len(edits)}
    for fr in frames:
        n = fr["n"]
        by_id = {c["id"]: c for c in fr["cands"]}
        out = {c["id"]: {"cls": c["cls"], "poly": c["poly"], "src": "draft"} for c in fr["cands"] if c["sel"]}
        adds = []
        for e in edits.get(n, []):
            if e["op"] == "add":
                adds.append(e)
                continue
            ref, to = e["ref"], e["to"]
            if ref not in by_id:
                raise SystemExit(f"frame {n}: no polygon or candidate {ref!r}")
            if to == "x":
                if ref not in out:
                    raise SystemExit(f"frame {n}: {ref!r} is not a kept polygon")
                del out[ref]
                stats["deleted"] += 1
            elif ref in out:
                out[ref] = {"cls": CLS[to], "poly": by_id[ref]["poly"], "src": "changed"}
                stats["class_changed"] += 1
            else:
                out[ref] = {"cls": CLS[to], "poly": by_id[ref]["poly"], "src": "candidate"}
                stats["candidate_accepted"] += 1
        if adds:
            if sam is None:
                from ultralytics import SAM
                from prelabel import polygon_from_mask
                sam = SAM(str(args.weights / "sam2.1_b.pt"))
            img = cv2.imread(str(args.dataset / fr["color"]))
            for k, e in enumerate(adds):
                a = e["args"]
                kw = {"points": [a], "labels": [1]} if len(a) == 2 else {"bboxes": [a]}
                res = sam.predict(img, verbose=False, **kw)[0]
                mask = res.masks.data[0].cpu().numpy() > 0.5
                poly, area = polygon_from_mask(mask)
                if poly is None:
                    raise SystemExit(f"frame {n}: SAM found nothing for {e}")
                if area > 12000:
                    raise SystemExit(f"frame {n}: SAM mask for {e} is {area} px (floor?); use a box")
                out[f"+{k}"] = {"cls": e["cls"], "poly": poly.reshape(-1).tolist(), "src": "added"}
                stats["added"] += 1
        stats["draft_kept"] += sum(1 for v in out.values() if v["src"] == "draft")
        final[fr["frame_id"]] = {"n": n, "color": fr["color"], "session": fr["session"], "objects": list(out.values())}
    (review / "final.json").write_text(json.dumps(final), encoding="utf-8")

    # CVAT COCO per batch
    batch_of = {s: b for b, info in summary_in["batches"].items() for s in info["sessions"]}
    cats = [{"id": i + 1, "name": c["name"], "supercategory": ""} for i, c in enumerate(classes)]
    cat_id = {c["name"]: c["id"] for c in cats}
    cocos = {}
    for fid, f in final.items():
        coco = cocos.setdefault(batch_of[f["session"]], {"images": [], "annotations": [], "categories": cats, "licenses": [],
                                                         "info": {"description": "#44 machine-reviewed labels; human review pending"}})
        img_id = len(coco["images"]) + 1
        coco["images"].append({"id": img_id, "file_name": Path(f["color"]).name, "width": 640, "height": 480})
        for o in f["objects"]:
            p = np.array(o["poly"], np.float32).reshape(-1, 2)
            x, y, w, h = cv2.boundingRect(p.astype(np.int32))
            coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": img_id,
                                        "category_id": cat_id[o["cls"]], "segmentation": [p.reshape(-1).tolist()],
                                        "area": float(cv2.contourArea(p)), "bbox": [x, y, w, h], "iscrowd": 0,
                                        "attributes": {"occluded": False}})
    for b, coco in cocos.items():
        (args.dataset / "cvat" / f"{b}-reviewed-coco.json").write_text(json.dumps(coco), encoding="utf-8")

    # YOLO segmentation dataset
    yolo = args.dataset / "yolo"
    if yolo.exists():
        shutil.rmtree(yolo)
    counts = {}
    for fid, f in final.items():
        split = manifest[fid]["split_hint"]
        for sub in ("images", "labels"):
            (yolo / sub / split).mkdir(parents=True, exist_ok=True)
        name = Path(f["color"]).name
        shutil.copy2(args.dataset / f["color"], yolo / "images" / split / name)
        lines = []
        for o in f["objects"]:
            p = np.array(o["poly"], np.float64).reshape(-1, 2) / [640.0, 480.0]
            lines.append(f"{yolo_idx[o['cls']]} " + " ".join(f"{v:.6f}" for v in np.clip(p, 0, 1).reshape(-1)))
            key = (split, o["cls"])
            counts[key] = counts.get(key, 0) + 1
        (yolo / "labels" / split / name.replace(".png", ".txt")).write_text("\n".join(lines), encoding="utf-8")
    names = {c["yolo_class_index"]: c["name"] for c in classes}
    (yolo / "dataset.yaml").write_text(
        "# #44 batch 1 (bright light, light floor). Labels: machine drafts reviewed by Claude, NOT human-reviewed.\n"
        + yaml.safe_dump({"path": str(yolo.resolve()).replace("\\", "/"), "train": "images/train", "val": "images/val",
                          "test": "images/test", "names": names}, sort_keys=False), encoding="utf-8")
    stats["instances"] = {f"{s}/{c}": v for (s, c), v in sorted(counts.items())}
    stats["images"] = {s: len(list((yolo / "images" / s).glob("*.png"))) for s in ("train", "val", "test")}
    (review / "apply-summary.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
