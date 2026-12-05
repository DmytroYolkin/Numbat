# numbat-detection-eval (#42)

One command scores any YOLO-seg model on held-out frames against the PER pass marks
(context/01 §8.1, §9.2; PER-01, PER-04, PER-06). Offline: no ROS, no GPU.

```bash
pip install -e config -e bench -e perception/detection_eval
# predictions from Ultralytics: model.predict(source=..., save_txt=True, save_conf=True)
numbat-detection-eval --labels data/test/labels --preds runs/segment/predict/labels \
    --images data/test/images --frames data/test/frames.csv --out eval/yolo11n-fp16 \
    [--conf 0.25] [--meta frames.csv] [--specimens instances.csv] \
    [--sizes sizes.csv --depth-dir data/test/depth --intrinsics fx,fy,cx,cy]
```

| Input | Format |
|---|---|
| `--labels` | YOLO-seg ground truth, one `<frame>.txt` per frame (`cls x1 y1 x2 y2 …`, normalised). Empty / missing file = empty floor |
| `--preds` | Ultralytics `save_txt` + `save_conf` (`cls x1 y1 … conf`) |
| `--frames` | CSV with a `frame` column: the exact test set, so empty frames without any file still count |
| `--meta` | CSV `frame,<condition>,…` (e.g. `lighting`, `floor`, `session`) → `per_<condition>.csv` |
| `--specimens` | CSV `frame,gt_index,specimen` (gt_index = line number in the label file, from 0) → `per_specimen.csv` |
| `--sizes` + `--depth-dir` + `--intrinsics` | CSV `frame,gt_index,true_mm`; depth `<frame>.npy` (m) or `<frame>.png` (uint16 mm), aligned to colour → `sizes.csv` |

Class names, YOLO indices, `min_recall` / `min_precision` and the small-block size limit come from
`config/` (DEC-010). Outputs in `--out`: `report.md` (PER-01 table), `summary.json`, `per_class.csv`,
`matches.csv` and the breakdown CSVs. Exit code: 0 = PER-01 passes for every judged class,
1 = at least one class fails, 2 = bad input.

**Rules.** A prediction matches the unmatched ground truth of the same class with the highest box
IoU ≥ 0.5, taking predictions by descending score. Recall and precision carry a Wilson 95 % interval
(`numbat_bench.stats.wilson_ci`). An optional class (`optional: true` in `objects.yaml`) that is absent
from the test set is reported as n/a and not judged; a main class without ground truth fails.
False detections on empty frames are frame-level; PER-04 counts *confirmed* targets, which needs
target_memory's multi-frame confirmation (#28).
