#!/usr/bin/env python3
"""Turn the #43 capture sessions into one labelling set for #44 (CVAT upload + merged manifest).

Run in the numbat-dev:jazzy container (needs rosbag2) with `pip install -e config -e perception`:

    python3 tools/capture43/prepare_labelling.py robot-captures/yolo-bulk-43 robot-captures/label-43-batch1

For every session folder (with session.yaml and qa/exclude.json) it:
1. runs `numbat-dataset extract` with the capture topics and the 20 ms pairing tolerance (#148);
2. drops the frames listed in qa/exclude.json (same QA decisions as the #43 report), deleting their PNGs;
3. checks the extracted pair count equals the QA total, so the exclusions line up.

Then it writes, under OUTPUT:
- manifest.json: all kept frames, paths relative to OUTPUT, specimen_ids = the session's specimen list
  (an initial value: reviewers correct it per frame, see perception/README.md step 5);
- cvat/labels.json: CVAT label constructor (classes from config/objects.yaml, `specimen_id` select attribute
  limited to that class's registered specimens);
- cvat/batch-N/ and cvat/batch-N.zip: the colour images, whole sessions per batch, about equal sizes;
- summary.json: counts per session, split and batch.
Raw bags are never changed. OUTPUT must not exist yet.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import yaml

TOLERANCE_NS = 20_000_000  # same 20 ms as the pairing tolerance and qa_select


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def extract_session(session: Path, out: Path, meta: dict) -> list[dict]:
    cmd = ["numbat-dataset", "extract", str(session / "bag"), str(out), "--session", session.name,
           "--lighting", str(meta["lighting"]), "--depth-is-aligned",
           "--color-topic", "/capture/color/image_raw", "--depth-topic", "/capture/depth/image_raw",
           "--max-pair-skew-ms", "20"]
    for specimen in meta["specimens"]:
        cmd += ["--specimen", specimen]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))["frames"]


def apply_exclusions(frames: list[dict], exclude: dict, out: Path) -> tuple[list[dict], dict]:
    excluded = {}
    for pair in exclude["pairs"]:
        if pair.get("kept_as_background"):
            continue
        excluded[round(pair["stamp"] * 1e9)] = pair["reasons"]
    kept, reasons, matched = [], {}, set()
    for frame in frames:
        hit = next((s for s in excluded if abs(s - frame["stamp_ns"]) <= TOLERANCE_NS), None)
        if hit is None:
            kept.append(frame)
            continue
        matched.add(hit)
        for reason in excluded[hit]:
            reasons[reason] = reasons.get(reason, 0) + 1
        for key in ("color", "depth"):
            (out / frame[key]).unlink()
    missing = set(excluded) - matched
    if missing:
        raise SystemExit(f"{out.name}: {len(missing)} excluded stamps have no extracted frame; pairing differs from QA")
    return kept, reasons


def make_batches(sessions: list[tuple[str, int]], n: int) -> list[list[str]]:
    batches = [[] for _ in range(n)]
    sizes = [0] * n
    for name, count in sorted(sessions, key=lambda s: -s[1]):
        i = sizes.index(min(sizes))
        batches[i].append(name)
        sizes[i] += count
    return [sorted(b) for b in batches]


def cvat_labels(config_dir: Path) -> list[dict]:
    objects = load_yaml(config_dir / "objects.yaml")
    specimens = load_yaml(config_dir / "specimens.yaml")["specimens"]
    labels = []
    for cls in objects["classes"]:
        ids = [s["id"] for s in specimens if s["class"] == cls["name"]]
        labels.append({"name": cls["name"], "type": "polygon",
                       "attributes": [{"name": "specimen_id", "input_type": "select", "mutable": False,
                                       "values": ids, "default_value": ids[0]}]})
    return labels


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captures", type=Path, help="folder with the #43 session folders")
    ap.add_argument("output", type=Path, help="new folder for the labelling set")
    ap.add_argument("--config-dir", type=Path, default=Path("config"))
    ap.add_argument("--batches", type=int, default=3, help="CVAT batches (one per team member)")
    args = ap.parse_args(argv)
    if args.output.exists():
        ap.error(f"{args.output} exists; choose a new folder")
    sessions = sorted(p for p in args.captures.iterdir() if (p / "session.yaml").is_file())
    if not sessions:
        ap.error(f"no session folders in {args.captures}")

    all_frames, summary = [], {"sessions": {}, "splits": {}, "batches": {}}
    for session in sessions:
        meta = load_yaml(session / "session.yaml")
        exclude = json.loads((session / "qa/exclude.json").read_text(encoding="utf-8"))
        out = args.output / session.name
        frames = extract_session(session, out, meta)
        if len(frames) != exclude["total"]:
            raise SystemExit(f"{session.name}: extracted {len(frames)} pairs, QA saw {exclude['total']}")
        kept, reasons = apply_exclusions(frames, exclude, out)
        if len(kept) != exclude["kept"]:
            raise SystemExit(f"{session.name}: kept {len(kept)}, QA kept {exclude['kept']}")
        (out / "manifest.json").unlink()   # the merged manifest is the only one
        for frame in kept:
            frame["color"] = f"{session.name}/{frame['color']}"
            frame["depth"] = f"{session.name}/{frame['depth']}"
            frame["split_hint"] = meta["split"]   # from DEC-019 specimen split; the exporter decides
        all_frames += kept
        summary["sessions"][session.name] = {"split": meta["split"], "extracted": len(frames), "kept": len(kept),
                                             "excluded": reasons, "specimens": meta["specimens"]}
        summary["splits"][meta["split"]] = summary["splits"].get(meta["split"], 0) + len(kept)
        print(f"{session.name}: {len(kept)} kept of {len(frames)}", flush=True)

    manifest = {"schema_version": 1, "source": "#43 batch 1 (bright light, light floor)",
                "frames": all_frames}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    cvat = args.output / "cvat"
    cvat.mkdir()
    (cvat / "labels.json").write_text(json.dumps(cvat_labels(args.config_dir), indent=1), encoding="utf-8")
    counts = [(name, info["kept"]) for name, info in summary["sessions"].items()]
    for i, names in enumerate(make_batches(counts, args.batches), 1):
        folder = cvat / f"batch-{i}"
        folder.mkdir()
        files = [args.output / f["color"] for f in all_frames if f["session_id"] in names]
        with zipfile.ZipFile(cvat / f"batch-{i}.zip", "w", zipfile.ZIP_STORED) as zf:
            for src in files:
                shutil.copy2(src, folder / src.name)
                zf.write(src, src.name)
        summary["batches"][f"batch-{i}"] = {"frames": len(files), "sessions": names}
    summary["total_kept"] = len(all_frames)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("total_kept", "splits")}),
          {k: v["frames"] for k, v in summary["batches"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
