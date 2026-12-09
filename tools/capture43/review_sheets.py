#!/usr/bin/env python3
"""Numbered review sheets for the #44 draft labels, and the edit format that fixes them (apply_review.py).

    python tools/capture43/review_sheets.py robot-captures/label-43-batch1

Reads review/candidates.json (prelabel.py --candidates). Per frame it measures every candidate's height above
the depth floor plane (depth_filter.py); a kept polygon higher than 0.14 m is turned into a rejected candidate.
Writes review/frames.json (frame order, candidates with heights) and review/sheets/sheet-NNN.jpg:
8 frames per sheet, each tile = rows CROP_Y0..479 of the frame, titled with the frame number.

On a tile:  kept polygon  = class colour, label "3s" (number 3, class s)
            rejected cand = thin grey, label "b.e" (letter b, CLIP's best class e)
Class letters: s screwdriver, e eraser, g glue_stick, b small_block.  Ticks every 50 px (frame coordinates).

Edit file (review/edits.txt), one line per frame that needs a change; frames not listed are accepted as shown:
    123: 2=g 4=x b=e +e(412,330) +s(100,400,180,425)
  n=c   change kept polygon n to class c      n=x  delete kept polygon n
  a=c   accept rejected candidate a as class c
  +c(x,y)            add an object of class c: SAM mask from a point (frame pixels)
  +c(x1,y1,x2,y2)    add an object of class c: SAM mask from a box (frame pixels)
"""
from __future__ import annotations

import argparse
import json
import string
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from depth_filter import backproject, fit_floor  # noqa: E402

CROP_Y0 = 140
MAX_HEIGHT_M = 0.14
LETTER = {"screwdriver": "s", "eraser": "e", "glue_stick": "g", "small_block": "b"}
COLOUR = {"screwdriver": (0, 90, 255), "eraser": (200, 0, 255), "glue_stick": (255, 120, 0), "small_block": (0, 190, 0)}


def heights(depth, polys, rng):
    floor = fit_floor(depth, rng, iters=150, n_sample=5000)
    out = []
    for p in polys:
        if floor is None:
            out.append(None)
            continue
        m = np.zeros(depth.shape, np.uint8)
        cv2.fillPoly(m, [p], 1)
        m = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)
        pts, _ = backproject(depth, m)
        out.append(None if len(pts) < 15 else round(float(np.percentile(pts @ floor[0] + floor[1], 90)), 3))
    return out


def label(img, text, org, colour, scale=0.5):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(max(th + 2, org[1]))
    cv2.rectangle(img, (x - 1, y - th - 2), (x + tw + 1, y + 2), (255, 255, 255), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def tile(img, idx, cands):
    vis = img.copy()
    cands = [c for c in cands if c.get("why") != "high"]   # above any specimen: not drawn, cannot be accepted
    for c in cands:
        p = np.array(c["poly"], np.int32).reshape(-1, 1, 2)
        if c["sel"]:
            cv2.polylines(vis, [p], True, COLOUR[c["cls"]], 2, cv2.LINE_AA)
        else:
            cv2.polylines(vis, [p], True, (150, 150, 150), 1, cv2.LINE_AA)
    for c in cands:
        p = np.array(c["poly"], np.int32).reshape(-1, 2)
        x, y = p[:, 0].min(), p[:, 1].min() - 3
        if c["sel"]:
            label(vis, f"{c['id']}{LETTER[c['cls']]}", (x, y), COLOUR[c["cls"]])
        else:
            label(vis, f"{c['id']}.{LETTER[c['cls']]}", (x, y), (110, 110, 110), 0.42)
    vis = vis[CROP_Y0:]
    for x in range(0, 640, 50):
        cv2.line(vis, (x, 0), (x, 6 if x % 100 else 12), (0, 0, 0), 1)
        if x % 100 == 0 and x:
            cv2.putText(vis, str(x), (x + 2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    for y in range(150, 480, 50):
        cv2.line(vis, (0, y - CROP_Y0), (6 if y % 100 else 12, y - CROP_Y0), (0, 0, 0), 1)
        if y % 100 == 0:
            cv2.putText(vis, str(y), (14, y - CROP_Y0 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    cv2.rectangle(vis, (560, 0), (639, 26), (0, 0, 0), -1)
    cv2.putText(vis, f"#{idx}", (566, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.rectangle(vis, (0, 0), (639, vis.shape[0] - 1), (0, 0, 0), 2)
    return vis


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--per-sheet", type=int, default=8)
    ap.add_argument("--only", type=str, help="comma-separated frame numbers to (re)draw as one sheet each")
    args = ap.parse_args(argv)
    review = args.dataset / "review"
    frames_path = review / "frames.json"
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))["frames"]
    if frames_path.exists():
        frames = json.loads(frames_path.read_text(encoding="utf-8"))
    else:
        cands = json.loads((review / "candidates.json").read_text(encoding="utf-8"))
        rng = np.random.default_rng(44)
        frames = []
        for i, f in enumerate(manifest):
            cs = cands.get(f["frame_id"], [])
            depth = cv2.imread(str(args.dataset / f["depth"]), cv2.IMREAD_UNCHANGED)
            hs = heights(depth, [np.array(c["poly"], np.int32).reshape(-1, 2) for c in cs], rng)
            kept, rej = [], []
            for c, h in zip(cs, hs):
                c["h"] = h
                if c["sel"] and h is not None and h > MAX_HEIGHT_M:
                    c["sel"], c["why"] = False, "high"
                (kept if c["sel"] else rej).append(c)
            for n, c in enumerate(kept, 1):
                c["id"] = str(n)
            for n, c in enumerate(rej):
                c["id"] = string.ascii_lowercase[n % 26] * (1 + n // 26)
            frames.append({"n": i, "frame_id": f["frame_id"], "color": f["color"], "depth": f["depth"],
                           "session": f["session_id"], "cands": kept + rej})
        frames_path.write_text(json.dumps(frames), encoding="utf-8")
    out = review / "sheets"
    out.mkdir(exist_ok=True)
    groups = ([[int(v)] for v in args.only.split(",")] if args.only else
              [list(range(i, min(i + args.per_sheet, len(frames)))) for i in range(0, len(frames), args.per_sheet)])
    for g in groups:
        tiles = [tile(cv2.imread(str(args.dataset / frames[i]["color"])), i, frames[i]["cands"]) for i in g]
        while len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)])
        name = f"frame-{g[0]:03d}.jpg" if args.only else f"sheet-{g[0] // args.per_sheet:03d}.jpg"
        cv2.imwrite(str(out / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{len(frames)} frames, {len(groups)} sheets in {out}")


if __name__ == "__main__":
    main()
