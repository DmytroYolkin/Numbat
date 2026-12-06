# Numbat capture protocol v0.2 (#39)

No physical collection is claimed. This robot-free protocol supports PER-01 / DEL-06;
object/box specifications are frozen in #12 (#104), and real specimens will be
identified through #13.

## Before the session

- Use canonical classes and YOLO indices from `config/objects.yaml`. Record six
  distinct brands/colours/specimens for each required class; optional blocks are a
  separate extension and must not reduce the required-class coverage.
- Reserve three specimens/class for training, one for validation and two for test.
  Thus nine/three/six physical specimens are disjoint across the three splits.
  Keep the final test specimen set hidden from model/threshold tuning.
- Assign unique session IDs; never put specimens reserved for different splits in
  the same session, even in different frames. Shared sessions/specimens connect all
  affected frames and cannot be separated by the exporter. Reserve background and
  look-alike sessions as well. Use independent room/session captures per split.
- Verify RGB-to-depth alignment on physical edges; record camera calibration,
  optical frames, topic names, camera mounting, exposure settings and bag metadata.
  Save raw captures and calibration externally. Do not equate equal image sizes with alignment.

## Planned coverage and frame budget

| Component | Allocation | Total frames | Train / val / test target |
|---|---|---:|---|
| Core required objects | 18 specimens × 3 lighting levels × 2 floors × 4 rotations; 5 retained frames/condition for train, 3 for val/test | 1728 | 1080 / 216 / 432 |
| Empty floor and confusers/clutter | Independent sessions covering markers, caps, bottles, shadows and allowed overlap | 432 | 270 / 54 / 108 |
| Held-out demo-room conditions | Independent demo-room sessions with each split's reserved specimens | 240 | 150 / 30 / 60 |
| **Total** | Planning target; reject unusable frames and recapture to replace them | **2400** | **1500 / 300 / 600** |

Demo-room images are 10% of the total. These are capture targets, not claims about
data already recorded. Fixed specimen/session reservations take priority over exact
ratios; the exporter targets 62.5/12.5/25, matching #44, while fixed split
reservations and leakage prevention take priority. Core arithmetic is
9 train specimens × 24 conditions × 5 frames = 1080,
3 val specimens × 24 × 3 = 216, and 6 test specimens × 24 × 3 = 432. Never duplicate frames to reach a target count.

Lighting: diffuse bright, dim, and strong directional/backlit. Record actual measured
lux if available; otherwise use the descriptive level without inventing lux values.
Floors: representative light and dark/textured surfaces the team can actually access.
Rotations: approximately 0/90/180/270 degrees relative to the camera. Add translations,
camera viewpoints and floor marks within each condition rather than near-duplicate frames.
Include self-cast and external shadows. Retain frames at least 1 s apart by capture
timestamp, with pose/placement diversity; spacing alone does not ensure independence.

Use the configured maximum overlap (currently 25%); mark overlap category and the
measurement method in session notes. Include isolated instances, pairs and mixed
classes within one reserved split, with each specimen ID annotated. Empty-floor
frames have no specimen IDs and a reviewed empty annotation list. Confusers remain
background unless explicitly added to the object specification; do not relabel bottles
or markers as a target. Review false-looking objects at the same scale as targets.

## Record, extract and annotate

1. Record raw colour and aligned depth (`sensor_msgs/Image`), CameraInfo and calibration
   externally. Keep original stamps; do not restamp recorded frames for dataset creation.
   Once PR #122 is merged, prefer `tools/record_frames.sh` for rate-limited (<= 1 Hz)
   colour + depth + `CameraInfo` triple capture and replay with
   `--remap /capture/...:=/camera/...` (see `docs/lab-runbook.md` §6 and
   `ros2_ws/src/numbat_capture/README.md`).
2. Extract with the documented `numbat-dataset extract` command; inspect paired depth,
   dropped-pair count and spacing. Reject blur, invalid alignment, saturation and
   mislabeled specimen/session metadata. Capture again if a condition is underrepresented.
3. Create a CVAT task using canonical config labels and a `specimen_id` text attribute.
   Generate SAM-assisted instance proposals if the team has configured SAM; manually
   inspect/correct every boundary, occlusion and class. Do not accept proposals solely
   because the model generated them. Export COCO polygons, one contour per instance.
4. Review the matching manifest; record reviewer, specimen IDs, session and lighting.
   Review negatives explicitly. RLE/holes/multipart cases must be corrected or excluded
   with the reason recorded; the converter refuses them.
5. Export once review is complete. Inspect representative images with polygon overlays,
   empty label files, depth correspondence, class counts and `audit.json`. Check there
   are three nonempty splits and no shared session/specimen/decoded-RGB hash.
6. Freeze the raw manifest, specimen registry, annotations, audit and data hashes with
   external artifact locations. Link them in the report. Keep images/bags outside git.

## Team review gate

Before collection/training, the team must verify and record: object/specimen readiness,
floor/demo-room access, feasible light levels, split reservations, calibration evidence,
SAM/tool availability, overlap definition, annotation workload, test-set protection and
2400-frame coverage.

- **2026-12-04 (`MaksymChekhun`, PR #101):** Reviewed labeling pipeline, leakage tests,
  and capture protocol; requested aligning split targets to 3 train / 1 val / 2 test
  (1500 / 300 / 600, #13 / #44) and clearing the pending gate note. Split targets were
  aligned in `f41750e` (v0.2).
- **2026-12-05 (`DmytroYolkin`, Issue #39):** Requested pointing frame capture to
  `tools/record_frames.sh` once PR #122 is merged.

Sources: [CVAT COCO polygons and attributes](https://docs.cvat.ai/docs/manual/advanced/formats/format-coco/)
and [YOLO segmentation labels](https://docs.ultralytics.com/datasets/segment).

Version note: v0.2 corrects the earlier proposed split to the explicit #44 requirement (1500/300/600); no physical data or specimen reservations have been changed.
