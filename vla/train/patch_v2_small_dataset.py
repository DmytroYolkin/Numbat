#!/usr/bin/env python3
"""Fix 70 mislabeled episodes in front-merged-192, apply firm-clamp gripper targets, and assign stratified train/val split.

Audited visually on 2026-12-16 against datasets/front-20261215-raw:
  - episode-20261215-125502-da2fa187 (#0): visually small screwdriver (recorded as specimen 'big').
  - episode-20261215-133924-* .. 20261215-141459-* (69 screened episodes): visually ALL small glue sticks
    (recorder UI reverted to 'big | pick up the screwdriver' at 13:39:24).
  - Recorded action[6] stored stalled finger feedback (0.33 small screwdriver / 0.45 glue stick) rather than
    clamping command. Remapping action[6] < 0.60 -> 0.05 (leaving observation.state[6] untouched) commands firm
    closure on thin objects while numbat_arm_driver/core.py detects physical stall cleanly.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

GRIPPER_CLOSE_THRESH = 0.60
GRIPPER_CLAMP_TARGET = 0.05
VAL_RATIO = 0.15
SPLIT_SEED = 42


def patch_demos_dir(demos_raw: Path, manifest_out: Path | None = None) -> dict:
    demos_raw = Path(demos_raw)
    ep_dirs = sorted(p for p in demos_raw.glob("episode-*") if p.is_dir())
    if not ep_dirs:
        raise FileNotFoundError(f"No episode-* directories in {demos_raw}")

    relabelled_glue = 0
    relabelled_sd_spec = 0
    remapped_frames = 0
    total_frames = 0
    records = []

    for ep_dir in ep_dirs:
        ep_file = ep_dir / "episode.json"
        ep = json.loads(ep_file.read_text(encoding="utf-8"))
        md = dict(ep.get("metadata") or {})
        name = ep_dir.name

        is_front_1215 = name.startswith("episode-20261215-")
        origin = "front_171_20261215" if is_front_1215 else "direct_21_zip"

        # 1. Visual-audit label fixes
        if name == "episode-20261215-125502-da2fa187":
            md["class_id"] = "screwdriver"
            md["specimen_id"] = "small"
            md["instruction"] = "pick up the screwdriver"
            md["box_id"] = 1
            relabelled_sd_spec += 1
        elif is_front_1215 and name >= "episode-20261215-133900":
            if md.get("class_id") != "glue_stick" or md.get("instruction") != "pick up the glue stick":
                relabelled_glue += 1
            md["class_id"] = "glue_stick"
            md["specimen_id"] = "small"
            md["instruction"] = "pick up the glue stick"
            md["box_id"] = 3
        else:
            # Ensure canonical instruction & box_id
            cls_id = str(md.get("class_id", ""))
            if cls_id == "screwdriver":
                md["instruction"] = "pick up the screwdriver"
                md["specimen_id"] = "small"
                md["box_id"] = 1
            elif cls_id == "glue_stick":
                md["instruction"] = "pick up the glue stick"
                md["specimen_id"] = "small"
                md["box_id"] = 3

        # 2. Firm-clamp gripper target remapping (action[6] ONLY; observation.state[6] untouched)
        frames = ep.get("frames") or []
        ep_remapped = 0
        min_act_before = 1.0
        min_act_after = 1.0
        for row in frames:
            total_frames += 1
            a = row["action"]
            g = float(a[6])
            if g < min_act_before:
                min_act_before = g
            if g < GRIPPER_CLOSE_THRESH:
                a[6] = GRIPPER_CLAMP_TARGET
                remapped_frames += 1
                ep_remapped += 1
            if float(a[6]) < min_act_after:
                min_act_after = float(a[6])

        ep["metadata"] = md
        records.append({
            "ep_dir": ep_dir,
            "ep_file": ep_file,
            "ep": ep,
            "name": name,
            "origin": origin,
            "class_id": str(md["class_id"]),
            "specimen_id": str(md["specimen_id"]),
            "frames": len(frames),
            "remapped_frames": ep_remapped,
            "min_act_before": round(min_act_before, 4),
            "min_act_after": round(min_act_after, 4),
        })

    # 3. Deterministic stratified train / val split across (origin, class_id)
    rng = random.Random(SPLIT_SEED)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        buckets[(rec["origin"], rec["class_id"])].append(rec)

    val_names: set[str] = set()
    for key in sorted(buckets.keys()):
        group = list(buckets[key])
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * VAL_RATIO)))
        for item in group[:n_val]:
            val_names.add(item["name"])

    counts = Counter()
    manifest_eps = []
    for idx, rec in enumerate(records):
        split = "val" if rec["name"] in val_names else "train"
        rec["ep"]["metadata"]["split"] = split
        rec["ep_file"].write_text(json.dumps(rec["ep"], indent=2) + "\n", encoding="utf-8")
        counts[(split, rec["class_id"], rec["specimen_id"])] += 1
        manifest_eps.append({
            "episode_index": idx,
            "name": rec["name"],
            "origin": rec["origin"],
            "split": split,
            "class_id": rec["class_id"],
            "specimen_id": rec["specimen_id"],
            "frames": rec["frames"],
            "gripper_remapped_frames": rec["remapped_frames"],
            "min_act_before": rec["min_act_before"],
            "min_act_after": rec["min_act_after"],
        })

    summary = {
        "dataset_version": "v2-clean-small-182",
        "cameras": ["wrist"],
        "split_seed": SPLIT_SEED,
        "val_ratio": VAL_RATIO,
        "gripper_close_threshold": GRIPPER_CLOSE_THRESH,
        "gripper_clamp_target": GRIPPER_CLAMP_TARGET,
        "total_episodes": len(records),
        "total_frames": total_frames,
        "relabelled_glue_stick_episodes": relabelled_glue,
        "relabelled_screwdriver_specimen_episodes": relabelled_sd_spec,
        "gripper_remapped_frames": remapped_frames,
        "counts": [
            {"split": s, "class_id": c, "specimen_id": sp, "count": n}
            for (s, c, sp), n in sorted(counts.items())
        ],
        "episodes": manifest_eps,
    }
    if manifest_out is not None:
        manifest_out = Path(manifest_out)
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demos-raw", required=True, type=Path)
    ap.add_argument("--manifest-out", default=None, type=Path)
    args = ap.parse_args()
    summary = patch_demos_dir(args.demos_raw, args.manifest_out)
    print(
        f"Patched {summary['total_episodes']} episodes ({summary['total_frames']} frames): "
        f"relabelled_glue={summary['relabelled_glue_stick_episodes']}, "
        f"relabelled_sd_spec={summary['relabelled_screwdriver_specimen_episodes']}, "
        f"gripper_remapped_frames={summary['gripper_remapped_frames']}"
    )
    for row in summary["counts"]:
        print(" ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
