"""Score a YOLO-seg model's predictions on held-out frames against the PER pass marks.

Inputs (one file per frame, same stem):
  labels/<frame>.txt   ground truth, YOLO-seg:  ``cls x1 y1 x2 y2 ...`` (normalised 0..1)
  preds/<frame>.txt    predictions, Ultralytics ``save_txt=True, save_conf=True``:
                       ``cls x1 y1 ... conf`` (odd number of values after cls)
A frame with an empty or missing label file is an *empty frame* (no object on the floor).

Metrics (context/01 §8.1, §13 PER-01, PER-04, PER-06):
  - per class: recall and precision at box IoU >= 0.5, each with a Wilson 95 % interval;
  - mean mask IoU of the matched pairs;
  - false detections on empty frames (frame-level; PER-04 itself counts *confirmed* targets,
    which needs target_memory's multi-frame confirmation, #28);
  - small blocks: size error from mask + depth vs the measured size (optional inputs);
  - breakdown per specimen (recall) and per condition (recall and precision).

Matching: per frame and class, predictions are taken by descending score; each one matches the
unmatched ground-truth instance of the same class with the highest box IoU if that IoU >= the
threshold (VOC/COCO greedy rule). Unmatched predictions are false positives.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from numbat_bench.stats import wilson_ci

IOU_THRESHOLD = 0.5  # PER-01: box IoU >= 0.5


@dataclass(frozen=True)
class Instance:
    """One ground-truth or predicted object; polygon in normalised image coordinates."""

    cls: int
    polygon: tuple[tuple[float, float], ...]
    score: float = 1.0

    @property
    def box(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass
class Match:
    frame: str
    cls: int
    gt_index: int | None      # None = false positive
    pred_index: int | None    # None = missed ground truth
    box_iou: float = float("nan")
    mask_iou: float = float("nan")
    score: float = float("nan")


@dataclass
class FrameResult:
    frame: str
    n_gt: int
    matches: list[Match] = field(default_factory=list)


# ---------------------------------------------------------------- parsing

def parse_line(line: str, *, prediction: bool) -> Instance | None:
    """One YOLO-seg line → Instance. Blank lines give None; malformed lines raise ValueError."""
    parts = line.split()
    if not parts:
        return None
    try:
        cls = int(parts[0])
        values = [float(v) for v in parts[1:]]
    except ValueError as exc:
        raise ValueError(f"Not a YOLO-seg line: {line!r}") from exc
    score = 1.0
    if len(values) % 2 == 1:
        if not prediction:
            raise ValueError(f"Ground-truth line has an odd number of coordinates: {line!r}")
        score = values.pop()
    elif prediction:
        raise ValueError(f"Prediction line has no confidence (export with save_conf=True): {line!r}")
    if len(values) < 6:
        raise ValueError(f"Polygon needs at least 3 points: {line!r}")
    if cls < 0 or not all(math.isfinite(v) for v in values) or not 0.0 <= score <= 1.0:
        raise ValueError(f"Invalid class, coordinate or score: {line!r}")
    points = tuple((values[i], values[i + 1]) for i in range(0, len(values), 2))
    return Instance(cls, points, score)


def read_instances(path: Path, *, prediction: bool) -> list[Instance]:
    if not path.is_file():
        return []
    result = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            inst = parse_line(line, prediction=prediction)
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: {exc}") from None
        if inst is not None:
            result.append(inst)
    return result


# ---------------------------------------------------------------- geometry

def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def rasterize(polygon: Iterable[tuple[float, float]], width: int, height: int) -> np.ndarray:
    """Normalised polygon → boolean mask of size height × width."""
    img = Image.new("1", (width, height), 0)
    ImageDraw.Draw(img).polygon([(x * width, y * height) for x, y in polygon], fill=1, outline=1)
    return np.asarray(img, dtype=bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


# ---------------------------------------------------------------- matching

def match_frame(frame: str, gts: list[Instance], preds: list[Instance], *, size: tuple[int, int],
                iou_threshold: float = IOU_THRESHOLD) -> FrameResult:
    """Greedy per-class matching of one frame (see module docstring)."""
    result = FrameResult(frame, len(gts))
    width, height = size
    masks: dict[tuple[str, int], np.ndarray] = {}

    def mask(kind: str, i: int, inst: Instance) -> np.ndarray:
        if (kind, i) not in masks:
            masks[(kind, i)] = rasterize(inst.polygon, width, height)
        return masks[(kind, i)]

    for cls in sorted({g.cls for g in gts} | {p.cls for p in preds}):
        gt_idx = [i for i, g in enumerate(gts) if g.cls == cls]
        pred_idx = sorted((i for i, p in enumerate(preds) if p.cls == cls), key=lambda i: -preds[i].score)
        free = set(gt_idx)
        for pi in pred_idx:
            best, best_iou = None, iou_threshold
            for gi in sorted(free):
                iou = box_iou(preds[pi].box, gts[gi].box)
                if iou >= best_iou and (best is None or iou > best_iou):
                    best, best_iou = gi, iou
            if best is None:
                result.matches.append(Match(frame, cls, None, pi, score=preds[pi].score))
                continue
            free.discard(best)
            m_iou = mask_iou(mask("gt", best, gts[best]), mask("pred", pi, preds[pi]))
            result.matches.append(Match(frame, cls, best, pi, best_iou, m_iou, preds[pi].score))
        for gi in sorted(free):
            result.matches.append(Match(frame, cls, gi, None))
    return result


# ---------------------------------------------------------------- size from mask + depth (PER-06)

def size_from_mask_depth(mask: np.ndarray, depth_m: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> float:
    """Longest side (mm) of an object from its mask pixels back-projected with aligned depth.

    Mask pixels are back-projected with the pinhole intrinsics; the longest side is the extent of
    the 3D points along their first principal axis, plus one pixel footprint at the median depth.
    Pixels without depth (0 or NaN) are ignored. Returns NaN if fewer than 3 valid pixels.
    """
    ys, xs = np.nonzero(mask)
    z = depth_m[ys, xs].astype(float)
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 3:
        return float("nan")
    xs, ys, z = xs[ok], ys[ok], z[ok]
    pts = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    centred = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    proj = centred @ vt[0]
    # +1 pixel footprint so a mask of n pixels spans n pixel widths, not n-1
    pixel_m = float(np.median(z)) / ((fx + fy) / 2)
    return float((proj.max() - proj.min() + pixel_m) * 1000.0)


# ---------------------------------------------------------------- aggregation

def _rate(num: int, den: int) -> tuple[float, float, float]:
    if den == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = wilson_ci(num, den)
    return num / den, lo, hi


def class_table(results: list[FrameResult], names: dict[int, str], *, min_recall: float, min_precision: float) -> list[dict]:
    """One row per class: TP/FP/FN, recall, precision (Wilson 95 %), mean mask IoU, pass."""
    counts = {c: {"tp": 0, "fp": 0, "fn": 0, "mask_ious": []} for c in names}
    for r in results:
        for m in r.matches:
            row = counts.setdefault(m.cls, {"tp": 0, "fp": 0, "fn": 0, "mask_ious": []})
            if m.gt_index is not None and m.pred_index is not None:
                row["tp"] += 1
                row["mask_ious"].append(m.mask_iou)
            elif m.pred_index is not None:
                row["fp"] += 1
            else:
                row["fn"] += 1
    table = []
    for c in sorted(counts):
        tp, fp, fn = counts[c]["tp"], counts[c]["fp"], counts[c]["fn"]
        recall, r_lo, r_hi = _rate(tp, tp + fn)
        precision, p_lo, p_hi = _rate(tp, tp + fp)
        ious = counts[c]["mask_ious"]
        passed = (tp + fn > 0 and tp + fp > 0 and recall >= min_recall and precision >= min_precision)
        table.append({"class_index": c, "class": names.get(c, f"class_{c}"), "gt": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                      "recall": recall, "recall_ci95_low": r_lo, "recall_ci95_high": r_hi,
                      "precision": precision, "precision_ci95_low": p_lo, "precision_ci95_high": p_hi,
                      "mask_iou_mean": float(np.mean(ious)) if ious else float("nan"), "pass": passed})
    return table


def empty_frame_stats(results: list[FrameResult]) -> dict:
    """False detections on frames without any ground truth (frame-level view of PER-04)."""
    empty = [r for r in results if r.n_gt == 0]
    fps = [sum(1 for m in r.matches if m.pred_index is not None) for r in empty]
    frames_with_fp = sum(1 for n in fps if n > 0)
    rate, lo, hi = _rate(frames_with_fp, len(empty))
    return {"empty_frames": len(empty), "false_detections": int(sum(fps)), "frames_with_false_detection": frames_with_fp,
            "frame_fp_rate": rate, "frame_fp_rate_ci95_low": lo, "frame_fp_rate_ci95_high": hi}


def group_table(results: list[FrameResult], frame_groups: dict[str, str], names: dict[int, str]) -> list[dict]:
    """Recall and precision per (group value, class), e.g. per lighting level or per session."""
    acc: dict[tuple[str, int], dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for r in results:
        g = frame_groups.get(r.frame)
        if g is None:
            continue
        for m in r.matches:
            key = "tp" if (m.gt_index is not None and m.pred_index is not None) else ("fp" if m.pred_index is not None else "fn")
            acc[(g, m.cls)][key] += 1
    rows = []
    for (g, c), v in sorted(acc.items()):
        recall, r_lo, r_hi = _rate(v["tp"], v["tp"] + v["fn"])
        precision, p_lo, p_hi = _rate(v["tp"], v["tp"] + v["fp"])
        rows.append({"group": g, "class": names.get(c, f"class_{c}"), **v, "recall": recall, "recall_ci95_low": r_lo,
                     "recall_ci95_high": r_hi, "precision": precision, "precision_ci95_low": p_lo,
                     "precision_ci95_high": p_hi})
    return rows


def specimen_table(results: list[FrameResult], specimens: dict[tuple[str, int], str], names: dict[int, str]) -> list[dict]:
    """Recall per specimen: specimens maps (frame, gt_index) → specimen ID. FPs have no specimen."""
    acc: dict[tuple[str, int], list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        for m in r.matches:
            if m.gt_index is None:
                continue
            spec = specimens.get((r.frame, m.gt_index))
            if spec is None:
                continue
            acc[(spec, m.cls)][0 if m.pred_index is not None else 1] += 1
    rows = []
    for (spec, c), (tp, fn) in sorted(acc.items()):
        recall, lo, hi = _rate(tp, tp + fn)
        rows.append({"specimen": spec, "class": names.get(c, f"class_{c}"), "tp": tp, "fn": fn, "recall": recall,
                     "recall_ci95_low": lo, "recall_ci95_high": hi})
    return rows


def size_table(rows: list[dict], limit_mm: float) -> dict:
    """rows: {true_mm, measured_mm}. Abs error stats and < limit classification accuracy (PER-06)."""
    valid = [r for r in rows if math.isfinite(r["measured_mm"]) and math.isfinite(r["true_mm"])]
    if not valid:
        return {"n": 0, "limit_mm": limit_mm}
    err = np.array([r["measured_mm"] - r["true_mm"] for r in valid])
    correct = sum(1 for r in valid if (r["measured_mm"] < limit_mm) == (r["true_mm"] < limit_mm))
    rate, lo, hi = _rate(correct, len(valid))
    return {"n": len(valid), "limit_mm": limit_mm, "mean_abs_error_mm": float(np.mean(np.abs(err))),
            "max_abs_error_mm": float(np.max(np.abs(err))), "bias_mm": float(np.mean(err)),
            "classified_correctly": correct, "classification_rate": rate,
            "classification_ci95_low": lo, "classification_ci95_high": hi, "unmeasured": len(rows) - len(valid)}


# ---------------------------------------------------------------- formatting

def _pct(x: float) -> str:
    return "n/a" if not math.isfinite(x) else f"{x:.1%}"


def per01_markdown(table: list[dict], *, min_recall: float, min_precision: float) -> str:
    """Per-class table in PER-01 format (recall ≥ min_recall and precision ≥ min_precision for every class)."""
    lines = [f"| Class | GT | TP | FP | FN | Recall (≥ {min_recall:.0%}) | Wilson 95 % | "
             f"Precision (≥ {min_precision:.0%}) | Wilson 95 % | Mask IoU | Pass |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table:
        miou = "n/a" if not math.isfinite(r["mask_iou_mean"]) else f"{r['mask_iou_mean']:.3f}"
        verdict = "n/a (optional, not in test set)" if r["pass"] is None else ("PASS" if r["pass"] else "FAIL")
        lines.append(f"| {r['class']} | {r['gt']} | {r['tp']} | {r['fp']} | {r['fn']} | {_pct(r['recall'])} | "
                     f"[{_pct(r['recall_ci95_low'])}, {_pct(r['recall_ci95_high'])}] | {_pct(r['precision'])} | "
                     f"[{_pct(r['precision_ci95_low'])}, {_pct(r['precision_ci95_high'])}] | {miou} | {verdict} |")
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
