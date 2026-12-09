#!/usr/bin/env python3
"""Drop draft polygons that stand higher above the floor than any specimen (second pass after prelabel.py).

    python tools/capture43/depth_filter.py robot-captures/label-43-batch1 [--max-height-m 0.14]

Depth in the #43 bags is registered to colour (DaBai `depth_registration:=true`), so a polygon's pixels
have depth. Per frame the floor plane is fitted by RANSAC to the valid depth in the lower image; per polygon
the height of its (eroded) pixels above that plane is measured. A polygon is dropped when its 90th-percentile
height exceeds --max-height-m (tallest specimen: glue stick upright, 114 mm). Polygons with too little valid
depth, and frames where no floor plane is found, are kept unchanged (unknown is not evidence).

Reads cvat/batch-N-prelabels-coco.json, keeps the input as batch-N-prelabels-coco.raw.json (first run only),
writes the filtered file back, plus prelabel/depth/summary.json and prelabel/depth/dropped/*.jpg.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# DaBai DC1 colour intrinsics from /capture/color/camera_info (same in all 17 #43 sessions); depth is registered.
FX = FY = 487.15
CX, CY = 314.06, 217.84


def backproject(depth_mm, mask=None):
    v, u = np.nonzero((depth_mm > 0) if mask is None else (mask & (depth_mm > 0)))
    z = depth_mm[v, u].astype(np.float64) / 1000.0
    return np.stack([(u - CX) * z / FX, (v - CY) * z / FY, z], axis=1), v


def fit_floor(depth_mm, rng, iters=300, thr=0.015, n_sample=20000):
    """Plane n·p + d = 0 with n pointing up (towards the camera), or None."""
    h = depth_mm.shape[0]
    rows = np.zeros_like(depth_mm, dtype=bool)
    rows[int(h * 0.5):] = True
    pts, _ = backproject(depth_mm, rows & (depth_mm < 4000))
    if len(pts) < 500:
        return None
    if len(pts) > n_sample:
        pts = pts[rng.choice(len(pts), n_sample, replace=False)]
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n[1] > 0:          # optical frame: y points down; floor normal must point up (-y)
            n = -n
        if -n[1] < 0.7:       # floor seen from a camera roughly level with it
            continue
        d = -n @ a
        inl = np.abs(pts @ n + d) < thr
        if inl.sum() > best_n:
            best, best_n = (n, d, inl), int(inl.sum())
    if best is None or best_n < 0.3 * len(pts):
        return None
    n, d, inl = best
    q = pts[inl]                                # refine by least squares on the inliers
    centroid = q.mean(axis=0)
    _, _, vt = np.linalg.svd(q - centroid)
    n = vt[2] if vt[2][1] < 0 else -vt[2]
    return n, -n @ centroid, best_n / len(pts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--max-height-m", type=float, default=0.14)
    ap.add_argument("--min-valid-px", type=int, default=15)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(44)
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    by_name = {Path(f["color"]).name: f for f in manifest["frames"]}
    out = args.dataset / "prelabel" / "depth"
    (out / "dropped").mkdir(parents=True, exist_ok=True)
    stats = {"polygons": 0, "dropped": 0, "kept_no_depth": 0, "frames_no_floor": 0, "frames": 0,
             "dropped_per_class": {}, "batches": {}}
    for coco_path in sorted((args.dataset / "cvat").glob("batch-*-prelabels-coco.json")):
        raw = coco_path.with_name(coco_path.name.replace(".json", ".raw.json"))
        if not raw.exists():
            raw.write_text(coco_path.read_text(encoding="utf-8"), encoding="utf-8")
        coco = json.loads(raw.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in coco["categories"]}
        anns_by_img = {}
        for a in coco["annotations"]:
            anns_by_img.setdefault(a["image_id"], []).append(a)
        kept_anns = []
        for img in coco["images"]:
            frame = by_name[img["file_name"]]
            depth = cv2.imread(str(args.dataset / frame["depth"]), cv2.IMREAD_UNCHANGED)
            anns = anns_by_img.get(img["id"], [])
            stats["frames"] += 1
            stats["polygons"] += len(anns)
            floor = fit_floor(depth, rng)
            if floor is None:
                stats["frames_no_floor"] += 1
                kept_anns += anns
                continue
            n, d, _ = floor
            dropped = []
            for a in anns:
                poly = np.array(a["segmentation"][0], np.float32).reshape(-1, 2).round().astype(np.int32)
                m = np.zeros(depth.shape, np.uint8)
                cv2.fillPoly(m, [poly], 1)
                m = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)
                pts, _ = backproject(depth, m)
                if len(pts) < args.min_valid_px:
                    stats["kept_no_depth"] += 1
                    a["attributes"]["depth_height_m"] = None
                    kept_anns.append(a)
                    continue
                height = pts @ n + d
                p90 = float(np.percentile(height, 90))
                a["attributes"]["depth_height_m"] = round(p90, 3)
                if p90 > args.max_height_m:
                    dropped.append((a, p90))
                else:
                    kept_anns.append(a)
            for a, _ in dropped:
                name = cats[a["category_id"]]
                stats["dropped_per_class"][name] = stats["dropped_per_class"].get(name, 0) + 1
            stats["dropped"] += len(dropped)
            if dropped:
                vis = cv2.imread(str(args.dataset / frame["color"]))
                for a in anns:
                    poly = np.array(a["segmentation"][0], np.float32).reshape(-1, 1, 2).round().astype(np.int32)
                    gone = any(a is x for x, _ in dropped)
                    cv2.polylines(vis, [poly], True, (0, 0, 255) if gone else (0, 200, 0), 2)
                    h = a["attributes"].get("depth_height_m")
                    x, y = poly[:, 0, 0].min(), poly[:, 0, 1].min()
                    cv2.putText(vis, f"{cats[a['category_id']]} {'?' if h is None else f'{h:.2f} m'}", (int(x), int(max(10, y - 4))),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255) if gone else (0, 150, 0), 1)
                cv2.imwrite(str(out / "dropped" / img["file_name"].replace(".png", ".jpg")), vis)
        for a in kept_anns:   # CVAT only knows the label's own attributes
            a["attributes"].pop("depth_height_m", None)
        coco["annotations"] = [dict(a, id=i + 1) for i, a in enumerate(kept_anns)]
        coco_path.write_text(json.dumps(coco), encoding="utf-8")
        stats["batches"][coco_path.name] = {"images": len(coco["images"]), "polygons_kept": len(kept_anns)}
    (out / "summary.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
