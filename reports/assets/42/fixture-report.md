## Detection evaluation (5 frames, conf ≥ 0.25, box IoU ≥ 0.5)

| Class | GT | TP | FP | FN | Recall (≥ 90%) | Wilson 95 % | Precision (≥ 95%) | Wilson 95 % | Mask IoU | Pass |
|---|---|---|---|---|---|---|---|---|---|---|
| screwdriver | 2 | 1 | 1 | 1 | 50.0% | [9.5%, 90.5%] | 50.0% | [9.5%, 90.5%] | 1.000 | FAIL |
| eraser | 1 | 1 | 1 | 0 | 100.0% | [20.7%, 100.0%] | 50.0% | [9.5%, 90.5%] | 0.615 | FAIL |
| glue_stick | 1 | 1 | 2 | 0 | 100.0% | [20.7%, 100.0%] | 33.3% | [6.1%, 79.2%] | 1.000 | FAIL |
| small_block | 0 | 0 | 0 | 0 | n/a | [n/a, n/a] | n/a | [n/a, n/a] | n/a | n/a (optional, not in test set) |

PER-01 overall: **FAIL**

Empty frames: 2, false detections: 1, frames with ≥ 1 false detection: 1
