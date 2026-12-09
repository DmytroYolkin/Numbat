#!/usr/bin/env python3
"""Draft polygons (pre-labels) for the #44 CVAT batches. Drafts only: every polygon must be reviewed.

    python tools/capture43/prelabel.py robot-captures/label-43-batch1 --weights DIR [--limit N] [--overlays N]

Needs `pip install ultralytics` (+ its CLIP text encoder) and, in DIR, yolov8x-worldv2.pt and sam2.1_b.pt.
Writes OUTPUT/cvat/batch-N-prelabels-coco.json (CVAT: Upload annotations → COCO 1.0) and
OUTPUT/prelabel/overlays/*.jpg + OUTPUT/prelabel/summary.json.

Per frame:
1. Proposals: saturated or dark blobs on the floor (rows below FLOOR_FRAC, like qa_select.py) and
   YOLO-World boxes for the four class prompts (low threshold); overlapping boxes are merged.
2. Mask: SAM 2.1 with the padded proposal box; the largest connected part becomes one simple polygon.
3. Class: CLIP ViT-B/32 zero-shot on the masked crop against the 4 classes + background prompts.
   Background wins → dropped. specimen_id is filled only when the session holds one specimen of that class;
   otherwise it is left for the reviewer (CVAT then shows the first value: check it).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import clip
import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from ultralytics import SAM, YOLOWorld

FLOOR_FRAC = 0.40
MIN_AREA, MAX_AREA = 40, 10000          # px of the final mask (closest object in batch 1 ≈ 3,000 px)
MAX_W, MAX_H = 260, 150                 # px; larger masks were chairs, legs or boxes in the trial
CLASS_PROMPTS = {
    "screwdriver": ["a screwdriver", "an orange and black screwdriver lying on the floor"],
    "eraser": ["an eraser", "a rubber eraser lying on the floor"],
    "glue_stick": ["a glue stick", "a white glue stick tube with a coloured cap"],
    "small_block": ["a small wooden cube", "a small coloured toy block", "a small cube"],
}
BACKGROUND_PROMPTS = ["the floor", "a speckled floor tile", "a chair leg", "a table leg", "yellow and black tape on the floor",
                      "a cable", "a shoe", "a person", "a bag", "a radiator", "a wall", "a window", "a shadow",
                      "a piece of paper", "a box"]
WORLD_PROMPTS = {"screwdriver": "screwdriver", "eraser": "eraser", "glue stick": "glue_stick",
                 "small wooden cube": "small_block", "small coloured block": "small_block"}


def blob_boxes(img_rgb):
    h = img_rgb.shape[0]
    y0 = int(h * FLOOR_FRAC)
    hsv = cv2.cvtColor(img_rgb[y0:], cv2.COLOR_RGB2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    mask = (((s > 55) & (v > 50)) | (v < 70)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))     # join handle + shaft parts
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for k in range(1, n):
        x, y, w, hh, a = stats[k]
        if 30 <= a <= 30000 and w < 0.5 * img_rgb.shape[1]:
            out.append([x, y + y0, x + w, y + y0 + hh])
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def merge(boxes, thr=0.3):
    out = []
    for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        if all(iou(b, o) < thr for o in out):
            out.append(b)
    return out


def pad(box, w, h, frac=0.25, px=6):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * frac + px, (y2 - y1) * frac + px
    return [max(0, x1 - dx), max(0, y1 - dy), min(w - 1, x2 + dx), min(h - 1, y2 + dy)]


def polygon_from_mask(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        return None, 0
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    part = (labels == k).astype(np.uint8)
    contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
    if len(c) < 3:
        return None, 0
    return c, int(part.sum())


class Classifier:
    def __init__(self, device):
        self.model, self.pre = clip.load("ViT-B/32", device=device)
        self.device = device
        texts, self.owner = [], []
        for cls, ps in CLASS_PROMPTS.items():
            texts += [f"a photo of {p}" for p in ps]
            self.owner += [cls] * len(ps)
        texts += [f"a photo of {p}" for p in BACKGROUND_PROMPTS]
        self.owner += [None] * len(BACKGROUND_PROMPTS)
        with torch.no_grad():
            t = self.model.encode_text(clip.tokenize(texts).to(device)).float()
        self.text = t / t.norm(dim=-1, keepdim=True)

    def __call__(self, img_rgb, mask, box):
        x1, y1, x2, y2 = [int(v) for v in pad(box, img_rgb.shape[1], img_rgb.shape[0], 0.6, 10)]
        crop = img_rgb[y1:y2 + 1, x1:x2 + 1].copy()
        m = mask[y1:y2 + 1, x1:x2 + 1]
        crop[m == 0] = (crop[m == 0] * 0.35 + 255 * 0.65).astype(np.uint8)   # fade the surroundings
        side = max(crop.shape[:2])
        sq = np.full((side, side, 3), 235, np.uint8)
        sq[(side - crop.shape[0]) // 2:(side - crop.shape[0]) // 2 + crop.shape[0],
           (side - crop.shape[1]) // 2:(side - crop.shape[1]) // 2 + crop.shape[1]] = crop
        with torch.no_grad():
            f = self.model.encode_image(self.pre(Image.fromarray(sq)).unsqueeze(0).to(self.device)).float()
        f = f / f.norm(dim=-1, keepdim=True)
        p = (100.0 * f @ self.text.T).softmax(dim=-1)[0].cpu().numpy()
        scores = {}
        for cls, pi in zip(self.owner, p):
            scores[cls] = scores.get(cls, 0.0) + float(pi)
        best = max(scores, key=scores.get)
        return best, scores


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path, help="folder written by prepare_labelling.py")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--config-dir", type=Path, default=Path("config"))
    ap.add_argument("--limit", type=int, help="only the first N frames (tuning)")
    ap.add_argument("--overlays", type=int, default=40, help="random overlay images to write for review")
    ap.add_argument("--min-class-score", type=float, default=0.35)
    ap.add_argument("--candidates", type=Path, help="also write every SAM candidate (kept and rejected) to this JSON, "
                    "for review_sheets.py")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    summary_in = json.loads((args.dataset / "summary.json").read_text(encoding="utf-8"))
    objects = yaml.safe_load((args.config_dir / "objects.yaml").read_text(encoding="utf-8"))
    specimens = yaml.safe_load((args.config_dir / "specimens.yaml").read_text(encoding="utf-8"))["specimens"]
    cls_of = {s["id"]: s["class"] for s in specimens}
    categories = [{"id": i + 1, "name": c["name"], "supercategory": ""} for i, c in enumerate(objects["classes"])]
    cat_id = {c["name"]: c["id"] for c in categories}

    world = YOLOWorld(str(args.weights / "yolov8x-worldv2.pt"))
    world.set_classes(list(WORLD_PROMPTS))
    sam = SAM(str(args.weights / "sam2.1_b.pt"))
    classify = Classifier(device)

    frames = manifest["frames"][: args.limit] if args.limit else manifest["frames"]
    out_dir = args.dataset / "prelabel"
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    random.seed(44)
    overlay_ids = set(random.sample([f["frame_id"] for f in frames], min(args.overlays, len(frames))))
    per_frame, counts, cand_out = {}, {c: 0 for c in cat_id}, {}
    palette = {"screwdriver": (255, 80, 0), "eraser": (255, 0, 200), "glue_stick": (0, 120, 255), "small_block": (0, 200, 0)}

    for n, frame in enumerate(frames, 1):
        img_rgb = cv2.cvtColor(cv2.imread(str(args.dataset / frame["color"])), cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        boxes = blob_boxes(img_rgb)
        r = world.predict(img_rgb[:, :, ::-1].copy(), conf=0.02, imgsz=1280, verbose=False)[0]
        boxes += [[float(v) for v in b.xyxy[0].tolist()] for b in r.boxes]
        boxes = merge(boxes)
        anns, rejected = [], []
        if boxes:
            res = sam.predict(img_rgb[:, :, ::-1].copy(), bboxes=[pad(b, w, h) for b in boxes], verbose=False)[0]
            masks = res.masks.data.cpu().numpy() if res.masks is not None else []
            for box, mask in zip(boxes, masks):
                poly, area = polygon_from_mask(mask > 0.5)
                if poly is None or not MIN_AREA <= area <= MAX_AREA:
                    continue
                ys, xs = np.nonzero(mask > 0.5)
                if ys.mean() < h * FLOOR_FRAC * 0.9 or np.ptp(xs) > MAX_W or np.ptp(ys) > MAX_H:
                    continue
                cls, scores = classify(img_rgb, (mask > 0.5).astype(np.uint8), box)
                best_obj = max((c for c in scores if c), key=scores.get)
                if cls is None or scores[cls] < args.min_class_score:
                    rejected.append({"cls": best_obj, "poly": poly, "area": area, "score": round(scores[best_obj], 3)})
                    continue
                anns.append({"cls": cls, "poly": poly, "area": area, "score": round(scores[cls], 3)})
        # drop near-duplicates (same object found twice): keep the larger mask
        kept = []
        for a in sorted(anns, key=lambda a: -a["area"]):
            bb = cv2.boundingRect(a["poly"])
            box = [bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3]]
            if all(iou(box, k["box"]) < 0.5 for k in kept):
                a["box"] = box
                kept.append(a)
        session_specs = [s for s in frame["specimen_ids"]]
        for a in kept:
            same = [s for s in session_specs if cls_of.get(s) == a["cls"]]
            a["specimen_id"] = same[0] if len(same) == 1 else None
            counts[a["cls"]] += 1
        per_frame[frame["frame_id"]] = (frame, kept)
        if args.candidates:
            others = []
            for a in sorted(rejected, key=lambda a: -a["area"]):
                bb = cv2.boundingRect(a["poly"])
                box = [bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3]]
                if all(iou(box, k["box"]) < 0.5 for k in kept + others):
                    a["box"] = box
                    others.append(a)
            cand_out[frame["frame_id"]] = [
                {"cls": a["cls"], "score": a["score"], "sel": sel, "poly": a["poly"].reshape(-1).tolist()}
                for sel, group in ((True, kept), (False, others)) for a in group]
        if frame["frame_id"] in overlay_ids:
            vis = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            for a in kept:
                col = palette[a["cls"]][::-1]
                cv2.polylines(vis, [a["poly"].reshape(-1, 1, 2)], True, col, 2)
                cv2.putText(vis, f"{a['cls']} {a['score']:.2f}", (a["box"][0], max(10, a["box"][1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
            cv2.imwrite(str(out_dir / "overlays" / f"{frame['frame_id']}.jpg"), vis)
        if n % 50 == 0:
            print(f"{n}/{len(frames)} frames", flush=True)

    # one COCO file per CVAT batch
    batch_of = {s: b for b, info in summary_in["batches"].items() for s in info["sessions"]}
    files = {}
    for fid, (frame, kept) in per_frame.items():
        b = batch_of[frame["session_id"]]
        coco = files.setdefault(b, {"images": [], "annotations": [], "categories": categories,
                                    "info": {"description": "#44 draft pre-labels (YOLO-World + SAM 2.1 + CLIP); review all"},
                                    "licenses": []})
        img_id = len(coco["images"]) + 1
        coco["images"].append({"id": img_id, "file_name": Path(frame["color"]).name, "width": 640, "height": 480})
        for a in kept:
            x, y, bw, bh = cv2.boundingRect(a["poly"])
            attrs = {"occluded": False}
            if a["specimen_id"]:
                attrs["specimen_id"] = a["specimen_id"]
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1, "image_id": img_id, "category_id": cat_id[a["cls"]],
                "segmentation": [[float(v) for v in a["poly"].reshape(-1)]], "area": float(a["area"]),
                "bbox": [float(x), float(y), float(bw), float(bh)], "iscrowd": 0, "attributes": attrs})
    if args.candidates:
        args.candidates.write_text(json.dumps(cand_out), encoding="utf-8")
    for b, coco in files.items():
        (args.dataset / "cvat" / f"{b}-prelabels-coco.json").write_text(json.dumps(coco), encoding="utf-8")
    n_ann = sum(len(k) for _, k in per_frame.values())
    empty = sum(1 for _, k in per_frame.values() if not k)
    no_spec = sum(1 for _, k in per_frame.values() for a in k if a["specimen_id"] is None)
    summary = {"frames": len(per_frame), "polygons": n_ann, "per_class": counts, "frames_without_polygons": empty,
               "polygons_without_specimen_id": no_spec,
               "per_batch": {b: {"images": len(c["images"]), "polygons": len(c["annotations"])} for b, c in files.items()}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
