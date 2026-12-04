# #39 — Build labeling pipeline + capture protocol

| Field | Value |
|---|---|
| Issue | #39 |
| PR | Linked from issue #39 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-04 |
| Status | interim — team protocol review and SAM annotation exercise pending |

## Report

**Goal / acceptance:** DEL-06 / PER-01: bag-to-frame extraction, reviewed YOLO-seg export,
specimen/session isolation, robot-free public-image/mock-bag trials and team-reviewed protocol.
**Result:** Partial: functional extraction/export and leakage tests pass; public-image
negative smoke export performed. No team review, hosted SAM session or physical dataset
collection is claimed. Real specimen registry remains pending #13.

### What we did
- Added raw rosbag2 RGB/aligned-depth extraction using header stamps at >=1 s spacing,
  metadata preservation, padded/endian-aware image conversion and bounded unmatched-pair storage.
- Added reviewed CVAT COCO polygon import with config-driven classes, matching specimen
  attributes, geometry/dimension checks and explicit negative-scene review.
- Joined shared specimens, sessions and decoded RGB hashes into transitive groups;
  assign whole groups to one split and reject conflicting reservations.
- Added a proposed 2400-frame capture protocol and a documented SAM-assisted CVAT workflow.
- Smoke fixtures are explicitly separate from training readiness; real registry entries
  and reviewer identities are not fabricated.

### Trials
| # | Setup / change | Result | Observation |
|---|---|---|---|
| 1 | First Jazzy Python suite | 113 passed, 1 failed | Synthetic bag writer needed TopicMetadata.id in the installed Jazzy API. |
| 2 | Corrected TopicMetadata; full suite | 114 passed (42 config, 28 bench, 16 perception, 28 tools) | Actual sqlite3 bag created/read; five pairs -> three 1 s-separated frames -> YOLO negative fixture. |
| 3 | LVIS v1 validation image 139 (COCO-hosted), visually inspected negative fixture | One 640x426 RGB image, zero target labels exported | No target instances or semantic model performance claimed; no public image committed. |
| 4 | Positive synthetic polygon fixtures | Six reviewed mock instances exported; all train/val/test present | Tests prove no specimen, session or identical RGB hash crosses splits; transitive links and fixed-split conflicts covered. |
| 5 | Final fixture-only guard and audit hash checks | 115 passed (42 config, 28 bench, 17 perception, 28 tools) | Smoke fixtures cannot be exported as a complete training dataset. |
| 6 | Official LVIS validation metadata lookup | Image ID 139 confirmed in LVIS v1 validation | Dataset membership and original image record preserved in provenance evidence; metadata bundle stays outside git. |
| 7 | #44 split-target correction and regression run | 116 passed: 42 config, 28 bench, 18 perception, 28 tools | Default 62.5/12.5/25 verified; public negative smoke rerun records updated audit ratios. |

### Errors and fixes
- Completion audit found the initial proposed capture allocation/default split did not
  match #44. Corrected protocol v0.2 and exporter to 1500/300/600 (62.5/12.5/25),
  with three/one/two specimens per class reserved for train/val/test. Added a split-ratio
  regression test; group isolation still takes priority over exact frame quotas.
- Fixed the mock writer to provide Jazzy's required numeric topic ID.
- Unsupported RLE/multipart/crowd/hole representations fail with an explanation,
  rather than becoming bounding boxes or merged incorrect polygons.
- Unreviewed/missing annotations, unknown specimens, wrong geometry and too few independent
  capture groups fail before dataset output is created.

### Decisions
| Decision | Alternative | Reason | DEC-ID |
|---|---|---|---|
| Exact stamp pairing of already aligned raw images | Pair arbitrary nearby frames or infer alignment | Preserve geometric correspondence; alignment must be confirmed by operator | No runtime spec change |
| Connected components over session/specimen/RGB | Random frame split | Prevent direct and transitive identity leakage | No runtime spec change |
| COCO one-polygon instances as tool boundary | Run a hosted annotation service or silently convert RLE | Reviewable, dependency-light interchange; complex masks require correction | No runtime spec change |
| External catalog input compatible with proposed specimen fields | Invent real specimens or edit #13's absent config | Real registry is owned by #13 | No configuration change |

### Adjustments
- No object specifications, robot parameters or trained model selection changed.
- Protocol is a proposal awaiting team review, including SAM availability and final registry schema.
- Full context requirements must be rechecked after #2 is published.

### Evidence
- [Pipeline and commands](../perception/README.md), [capture protocol](../docs/capture-protocol.md)
- [Dataset/leakage tests](../perception/tests/test_dataset.py), [real mock-bag trial](../perception/tests/test_bags.py)
- [Public negative export audit](assets/39/public-smoke-audit.json)
- [Official LVIS membership/provenance](assets/39/lvis-image139-provenance.json)
- [Synthetic positive YOLO label](assets/39/sample-positive-yolo.txt), [dataset YAML](assets/39/sample-dataset.yaml)
- Measurement setup: laptop CPU / ROS Jazzy Ubuntu 24.04 container, Python 3.12,
  NumPy 1.26.4 and PIL. No robot, GPU model timing, power-mode or JetPack trial occurred.
- Public source: https://s3.amazonaws.com/images.cocodataset.org/val2017/000000000139.jpg;
  source and decoded-pixel hashes are in the audit. Public data stays outside git.

### Report-ready summary
The offline pipeline preserves colour/depth capture metadata, imports reviewed instance
polygons and produces YOLO-seg files with auditable leakage-safe splits. Synthetic positive
fixtures, an actual mock rosbag and a public negative image exercise the conversion paths.
The 2400-frame capture protocol is proposed but not team-approved. SAM annotation review
and real specimen registration remain external steps before collection or training.

### Follow-ups
- Team reviews/signs the protocol, records reviewers/date and tries SAM-assisted annotation.
- #12/#13: freeze object/specimen definitions and reconcile the catalog input contract.
- #43: collect real data, check overlays/coverage and reserve the final test set.
