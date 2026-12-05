"""Detection evaluation on a hand-labelled fixture with known scores (#42).

Fixture (tests/fixture, image 100 x 100, conf 0.25), worked out by hand:
  f1  screwdriver exact match (TP, mask IoU 1); eraser shifted 0.05 → box IoU 0.6 (TP)
  f2  screwdriver prediction offset → box IoU 0.143 < 0.5 (FP + FN); glue stick with no GT (FP)
  f3  glue stick exact (TP) + duplicate box (FP); eraser at score 0.1 < conf (ignored)
  f4  empty floor, one false eraser (FP);  f5 empty floor, no files at all
Expected per class:
  screwdriver  TP 1 FP 1 FN 1 → recall 1/2, precision 1/2
  eraser       TP 1 FP 1 FN 0 → recall 1/1, precision 1/2
  glue_stick   TP 1 FP 2 FN 0 → recall 1/1, precision 1/3
  small_block  no GT, no predictions → n/a (optional class, not judged)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from numbat_detection_eval import evaluate as ev
from numbat_detection_eval.__main__ import main

FIXTURE = Path(__file__).parent / "fixture"
CONFIG = Path(__file__).resolve().parents[3] / "config"


def run_fixture(tmp_path, *extra):
    out = tmp_path / "out"
    code = main(["--labels", str(FIXTURE / "labels"), "--preds", str(FIXTURE / "preds"), "--out", str(out),
                 "--imgsz", "100x100", "--frames", str(FIXTURE / "frames.csv"), "--meta", str(FIXTURE / "frames.csv"),
                 "--specimens", str(FIXTURE / "specimens.csv"), "--config-dir", str(CONFIG), *extra])
    return code, out


def test_fixture_known_scores(tmp_path):
    code, out = run_fixture(tmp_path)
    assert code == 1  # PER-01 fails on the fixture
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = {r["class"]: r for r in summary["per_class"]}
    assert (rows["screwdriver"]["tp"], rows["screwdriver"]["fp"], rows["screwdriver"]["fn"]) == (1, 1, 1)
    assert (rows["eraser"]["tp"], rows["eraser"]["fp"], rows["eraser"]["fn"]) == (1, 1, 0)
    assert (rows["glue_stick"]["tp"], rows["glue_stick"]["fp"], rows["glue_stick"]["fn"]) == (1, 2, 0)
    assert rows["screwdriver"]["recall"] == pytest.approx(0.5)
    assert rows["screwdriver"]["precision"] == pytest.approx(0.5)
    assert rows["eraser"]["recall"] == pytest.approx(1.0)
    assert rows["glue_stick"]["precision"] == pytest.approx(1 / 3)
    assert rows["small_block"]["gt"] == 0 and rows["small_block"]["recall"] is None
    assert rows["small_block"]["pass"] is None  # optional class absent from the test set: not judged
    assert rows["screwdriver"]["mask_iou_mean"] == pytest.approx(1.0, abs=0.02)
    assert rows["eraser"]["mask_iou_mean"] == pytest.approx(0.6, abs=0.05)
    # Wilson interval for 1/2 at 95 %
    assert rows["screwdriver"]["recall_ci95_low"] == pytest.approx(0.0945, abs=1e-3)
    assert rows["screwdriver"]["recall_ci95_high"] == pytest.approx(0.9055, abs=1e-3)
    empty = summary["empty_frames"]
    assert (empty["empty_frames"], empty["false_detections"], empty["frames_with_false_detection"]) == (2, 1, 1)
    assert summary["frames"] == 5


def test_markdown_per01_format(tmp_path):
    _, out = run_fixture(tmp_path)
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "| Class | GT | TP | FP | FN | Recall (≥ 90%) |" in md
    assert "| screwdriver | 2 | 1 | 1 | 1 | 50.0% |" in md
    assert "PER-01 overall: **FAIL**" in md


def test_breakdowns(tmp_path):
    _, out = run_fixture(tmp_path)
    spec = (out / "per_specimen.csv").read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("SD-1,screwdriver,1,0,1.0") for line in spec)
    assert any(line.startswith("SD-2,screwdriver,0,1,0.0") for line in spec)
    light = (out / "per_lighting.csv").read_text(encoding="utf-8").splitlines()
    # dim: f2 (screwdriver FP+FN, glue FP) and f4 (eraser FP)
    assert any(line.startswith("dim,screwdriver,0,1,1,0.0,") for line in light)
    assert any(line.startswith("bright,glue_stick,1,1,0,1.0,") for line in light)


def test_all_pass_exit_zero(tmp_path):
    labels, preds = tmp_path / "l", tmp_path / "p"
    labels.mkdir(), preds.mkdir()
    for i in range(4):
        sq = "0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3"
        (labels / f"a{i}.txt").write_text(f"{i} {sq}\n")
        (preds / f"a{i}.txt").write_text(f"{i} {sq} 0.9\n")
    code = main(["--labels", str(labels), "--preds", str(preds), "--out", str(tmp_path / "o"), "--config-dir", str(CONFIG)])
    assert code == 0


def test_greedy_matching_highest_score_first():
    gt = [ev.Instance(0, ((0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)))]
    low = ev.Instance(0, ((0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)), 0.3)
    high = ev.Instance(0, ((0.12, 0.1), (0.32, 0.1), (0.32, 0.3), (0.12, 0.3)), 0.9)
    r = ev.match_frame("x", gt, [low, high], size=(100, 100))
    tp = [m for m in r.matches if m.gt_index is not None and m.pred_index is not None]
    assert len(tp) == 1 and tp[0].pred_index == 1  # higher score wins even with lower IoU


def test_class_must_match():
    sq = ((0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3))
    r = ev.match_frame("x", [ev.Instance(0, sq)], [ev.Instance(1, sq, 0.9)], size=(100, 100))
    kinds = sorted((m.cls, m.gt_index is None, m.pred_index is None) for m in r.matches)
    assert kinds == [(0, False, True), (1, True, False)]


@pytest.mark.parametrize("line,prediction", [("0 0.1 0.1 0.2 0.2", False), ("0 0.1 0.1 0.2 0.2 0.3 0.3", True),
                                              ("x 0.1 0.1 0.2 0.2 0.3 0.3", False), ("0 0.1 0.1 0.2 0.2 0.3 0.3 1.5", True)])
def test_malformed_lines_rejected(line, prediction):
    with pytest.raises(ValueError):
        ev.parse_line(line, prediction=prediction)


def test_box_iou_values():
    assert ev.box_iou((0, 0, 2, 2), (1, 1, 3, 3)) == pytest.approx(1 / 7)
    assert ev.box_iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0


def test_size_from_mask_depth_flat_block():
    # 20 x 10 px block at 1 m with fx = fy = 500 px → 40 mm x 20 mm
    depth = np.full((100, 100), 1.0)
    mask = np.zeros((100, 100), bool)
    mask[40:50, 30:50] = True
    size = ev.size_from_mask_depth(mask, depth, 500, 500, 50, 50)
    assert size == pytest.approx(40.0, abs=0.5)


def test_size_ignores_missing_depth():
    depth = np.zeros((10, 10))
    mask = np.ones((10, 10), bool)
    assert math.isnan(ev.size_from_mask_depth(mask, depth, 500, 500, 5, 5))


def test_size_table_classification():
    rows = [{"true_mm": 30, "measured_mm": 33}, {"true_mm": 38, "measured_mm": 41}, {"true_mm": 60, "measured_mm": 58},
            {"true_mm": 25, "measured_mm": float("nan")}]
    s = ev.size_table(rows, 40)
    assert s["n"] == 3 and s["unmeasured"] == 1
    assert s["classified_correctly"] == 2
    assert s["mean_abs_error_mm"] == pytest.approx((3 + 3 + 2) / 3)


def test_size_end_to_end(tmp_path):
    """Small block (class 3) predicted mask + depth → size row in the output."""
    labels, preds, depth_dir = tmp_path / "l", tmp_path / "p", tmp_path / "d"
    for d in (labels, preds, depth_dir):
        d.mkdir()
    poly = "0.3 0.4 0.5 0.4 0.5 0.5 0.3 0.5"  # 20 x 10 px at 100 x 100
    (labels / "b.txt").write_text(f"3 {poly}\n")
    (preds / "b.txt").write_text(f"3 {poly} 0.9\n")
    np.save(depth_dir / "b.npy", np.full((100, 100), 1.0))
    (tmp_path / "sizes.csv").write_text("frame,gt_index,true_mm\nb,0,40\n")
    out = tmp_path / "o"
    main(["--labels", str(labels), "--preds", str(preds), "--out", str(out), "--imgsz", "100x100",
          "--sizes", str(tmp_path / "sizes.csv"), "--depth-dir", str(depth_dir), "--intrinsics", "500,500,50,50",
          "--config-dir", str(CONFIG)])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["size"]["n"] == 1
    assert summary["size"]["mean_abs_error_mm"] < 3.0  # polygon rasterisation adds ≤ 1 px per side


def test_unknown_class_is_input_error(tmp_path):
    labels, preds = tmp_path / "l", tmp_path / "p"
    labels.mkdir(), preds.mkdir()
    (labels / "a.txt").write_text("9 0.1 0.1 0.3 0.1 0.3 0.3\n")
    assert main(["--labels", str(labels), "--preds", str(preds), "--out", str(tmp_path / "o"), "--config-dir", str(CONFIG)]) == 2


def test_missing_mandatory_class_fails(tmp_path):
    """A main class without any ground truth cannot pass PER-01 (only optional classes are skipped)."""
    labels, preds = tmp_path / "l", tmp_path / "p"
    labels.mkdir(), preds.mkdir()
    sq = "0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3"
    for i in (0, 1):  # glue_stick (2) missing
        (labels / f"a{i}.txt").write_text(f"{i} {sq}\n")
        (preds / f"a{i}.txt").write_text(f"{i} {sq} 0.9\n")
    out = tmp_path / "o"
    assert main(["--labels", str(labels), "--preds", str(preds), "--out", str(out), "--config-dir", str(CONFIG)]) == 1
    rows = {r["class"]: r for r in json.loads((out / "summary.json").read_text(encoding="utf-8"))["per_class"]}
    assert rows["glue_stick"]["pass"] is False and rows["small_block"]["pass"] is None
