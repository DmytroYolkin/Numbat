# Offline capture and labeling pipeline (#39)

Install from the repo root: `pip install -e config -e perception`.
`docker compose run --rm pytest` automatically installs/tests this package, including
the real rosbag2 synthetic capture test when ROS is available.

## Capture -> review -> export

1. Follow [capture-protocol.md](../docs/capture-protocol.md). Record raw RGB and
   **already aligned** depth topics with matching capture stamps and optical frames.
   This utility cannot calibrate or align depth; matching dimensions alone do not
   establish physical alignment. Preserve the raw bag and calibration separately.
2. In a ROS Jazzy shell with this package installed:

   ```bash
   numbat-dataset extract /path/to/bag /path/to/new-frames --session room01_train_a \
     --lighting diffuse --specimen eraser-01 --depth-is-aligned
   ```

   Extraction uses exact **header capture timestamps**, at least 1 s apart, handles
   padded RGB/BGR and endian-aware 16UC1 or 32FC1 depth (metres -> uint16 millimetres),
   and reports dropped unpaired stamps. It keeps at most 100 incomplete timestamp pairs.
   Other encodings and compressed topics need explicit conversion before use.
   Run separate extraction folders for distinct sessions; combine their manifests
   under a common dataset root with relative image/depth paths before exporting.
   Static specimen IDs are initial session metadata; correct per-frame presence during review.
3. Create a CVAT task with the canonical labels from `config/objects.yaml`; upload the
   extracted RGB files preserving basenames. Use CVAT's SAM-assisted interactive
   segmentation if configured, inspect each instance boundary, and correct masks.
   Add a text `specimen_id` attribute matching the physical specimen registry to each
   polygon. Review negatives too; missing annotations must never silently become negatives.
4. Export **COCO 1.0 instance polygons** from CVAT. The supported interchange is one
   simple polygon per instance. RLE, holes, crowds and disconnected/multipart masks
   are rejected, not silently approximated. Convert/correct them in the annotation tool.
   SAM hosting and annotation GUI setup are team-operated steps, not run by this package.
5. In `manifest.json`, confirm each frame's specimen IDs and set `reviewed: true` and
   `reviewer` only after review. Provide the physical registry at `config/specimens.yaml`
   once #13 supplies it, or use `--specimens /path/to/registry.yaml`:

   ```yaml
   schema_version: 1
   specimens:
     - id: eraser-01
       class: eraser
       split: train  # optional train/val/test reservation
   ```

   This is a pipeline input contract, not an approved replacement for #13's registry
   schema. Mock catalogs stay in tests; no real specimen facts are invented.
6. Export to a new folder:

   ```bash
   numbat-dataset export /data/manifest.json /data/instances_default.json /data/yolo \
     --specimens /path/to/specimens.yaml
   ```

   The exporter validates configured classes/indices, specimen identity, dimensions,
   review status and polygon coordinates before writing. It writes images, labels,
   aligned depth, `dataset.yaml` and an auditable split manifest. Class indices come
   only from `config/objects.yaml`. One YOLO segmentation row is
   `class x1 y1 x2 y2 ...`, normalized by image width/height.

## Leakage prevention

All frames sharing **any session, physical specimen or identical decoded RGB pixels**
are joined into connected components, including transitive links. Components go to
only one split. Conflicting fixed specimen splits are rejected. Default target weights
are 62.5/12.5/25, matching #44's 1500/300/600 target; group isolation takes priority, so achieved ratios may differ. Assignment
is deterministic for the same data/seed, with larger groups placed first.

At least one independent group per train/val/test split is required. Capture more
independent sessions/specimens if the graph is too connected. Never split frames at
random to meet ratios. `--allow-incomplete-splits` exists for smoke fixtures only;
its audit explicitly records incomplete-split permission and is not training readiness.

## Robot-free evidence

`tests/test_bags.py` writes an actual sqlite3 rosbag with five paired raw captures,
extracts three 1 s-separated frames, and exports the reviewed empty-scene fixture.
`tests/test_dataset.py` exercises synthetic positive polygons, all three splits,
transitive identity links, duplicate pixels, negatives and malformed/review-missing data.

For a public-image smoke test, separately download LVIS v1 validation image 139 (COCO-hosted) from the
[official image bucket](https://s3.amazonaws.com/images.cocodataset.org/val2017/000000000139.jpg), then:

```bash
python perception/examples/public_negative_smoke.py /tmp/000000000139.jpg /tmp/new-public-smoke
```

This is a visually inspected negative scene fixture, not a labeled target-class
training example or an evaluation of SAM. Images/data outputs stay outside git;
preserve source attribution and check image-specific license metadata before reuse.

Sources: [CVAT COCO export](https://docs.cvat.ai/docs/manual/advanced/formats/format-coco/),
[Ultralytics segmentation format](https://docs.ultralytics.com/datasets/segment).

Dataset membership was checked against the official LVIS v1 validation metadata; see [provenance evidence](../reports/assets/39/lvis-image139-provenance.json). The supplied annotation is still only a negative smoke fixture.
