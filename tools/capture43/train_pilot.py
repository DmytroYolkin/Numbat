#!/usr/bin/env python3
"""Pilot YOLO-seg training and test-split scoring on a reviewed #44 batch (apply_review.py output).

    python tools/capture43/train_pilot.py robot-captures/label-43-batch1 --weights DIR/yolo11n-seg.pt [--epochs 100]
    python tools/capture43/train_pilot.py robot-captures/label-43-batch1 --eval-only

Trains on DATASET/yolo/dataset.yaml into DATASET/runs/<name>/ (never in git) and writes traininfo.json
(GPU, wall time, peak VRAM). Then scores best.pt on the test split twice:
- Ultralytics val (box and mask mAP);
- numbat-detection-eval (#42, PER-01 recall/precision with Wilson 95 % CI, mask IoU) on conf >= 0.25
  predictions, with a per-session breakdown (frame stem = <session>_<stamp>).
Needs `pip install ultralytics -e config -e bench -e perception/detection_eval`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def train(ds: Path, run: Path, weights: Path, epochs: int, batch: int) -> None:
    import torch
    from ultralytics import YOLO

    t0 = time.time()
    YOLO(str(weights)).train(data=str(ds / "yolo/dataset.yaml"), epochs=epochs, imgsz=640, batch=batch, patience=30,
                             device=0, project=str(run.parent), name=run.name, exist_ok=True, workers=4, seed=0)
    info = {"gpu": torch.cuda.get_device_name(0), "train_s": round(time.time() - t0),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "epochs": epochs, "batch": batch,
            "base_weights": weights.name}
    (run / "traininfo.json").write_text(json.dumps(info, indent=1))
    print("TRAININFO", json.dumps(info))


def evaluate(ds: Path, run: Path, conf: float) -> int:
    from ultralytics import YOLO

    model = YOLO(str(run / "weights/best.pt"))
    r = model.val(data=str(ds / "yolo/dataset.yaml"), split="test", imgsz=640, device=0, project=str(run),
                  name="val-test", exist_ok=True)
    ul = {"box_mAP50": r.box.map50, "box_mAP50-95": r.box.map, "mask_mAP50": r.seg.map50, "mask_mAP50-95": r.seg.map}
    (run / "ultralytics-test.json").write_text(json.dumps({k: round(float(v), 4) for k, v in ul.items()}, indent=1))

    images = sorted(p for p in (ds / "yolo/images/test").iterdir() if p.is_file())
    shutil.rmtree(run / "pred-test", ignore_errors=True)
    for _ in model.predict(source=str(ds / "yolo/images/test"), imgsz=640, conf=conf, device=0, save_txt=True,
                           save_conf=True, project=str(run), name="pred-test", exist_ok=True, stream=True, verbose=False):
        pass
    (run / "test-frames.csv").write_text("frame\n" + "".join(p.stem + "\n" for p in images))
    (run / "test-meta.csv").write_text("frame,session\n" + "".join(f"{p.stem},{p.stem.rsplit('_', 1)[0]}\n" for p in images))
    return subprocess.call([sys.executable, "-m", "numbat_detection_eval", "--labels", str(ds / "yolo/labels/test"),
                            "--preds", str(run / "pred-test/labels"), "--images", str(ds / "yolo/images/test"),
                            "--frames", str(run / "test-frames.csv"), "--meta", str(run / "test-meta.csv"),
                            "--out", str(run / "eval-test"), "--conf", str(conf)], cwd=REPO)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--weights", type=Path, help="pretrained YOLO-seg .pt (e.g. yolo11n-seg.pt)")
    ap.add_argument("--name", default="yolo11n-seg-b1")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args(argv)
    run = a.dataset.resolve() / "runs" / a.name
    if not a.eval_only:
        if not a.weights:
            ap.error("--weights is required unless --eval-only")
        train(a.dataset.resolve(), run, a.weights, a.epochs, a.batch)
    rc = evaluate(a.dataset.resolve(), run, a.conf)
    print("PER-01 eval exit code:", rc, "(0 pass, 1 a class fails)")
    return rc


if __name__ == "__main__":  # the guard is required on Windows (dataloader workers re-import this file)
    sys.exit(main())
