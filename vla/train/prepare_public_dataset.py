#!/usr/bin/env python3
"""Download a public LeRobot dataset at a pinned commit and make it loadable by LeRobot 0.7 (#16).

    uv run --project vla/env/train python vla/train/prepare_public_dataset.py --out datasets/mycobot280-pick-place

Problems of `isYes/mycobot280-pick-place` (context/01 §9.3 dry-run set) fixed here:
  * no `v3.0` version tag on the Hub, so LeRobot refuses to download it → we download the pinned
    commit ourselves and train with `--dataset.root`;
  * `action` / `observation.state` hold 7 values per frame (myCobot 280: 6 joints + gripper), but
    `meta/info.json` declares 6 and `meta/stats.json` covers only the first 6 → the declared shape,
    names and global stats are rewritten for 7 values (stats recomputed from all frames);
  * the `index` column restarts at 0 in every episode (it equals `frame_index`), but LeRobot needs the
    global row index (it fetches the 50-step action chunk through it; with the per-episode index every
    episode would get episode 0's actions) → index = episode's `dataset_from_index` + `frame_index`,
    checked against `meta/episodes`;
  * `timestamp` deviates from `frame_index / fps` by up to 0.31 s, while the video holds exactly one
    frame per row at a constant 30 fps; LeRobot decodes the frame at the timestamp, so lookups miss
    → timestamp = frame_index / fps (the video frame of that row);
  * vector columns are variable-length lists (`list<float>`) and scalars float64, while LeRobot 0.7
    needs the declared fixed types (float32 [n]) → columns are cast. Values are unchanged (checked).
Every change is printed. The data stays a dry-run set (#16): never used for the final model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import get_feature_stats

DATASET = "isYes/mycobot280-pick-place"
REVISION = "67eafbf0ccbf63ed5a8903e420bb1cd15552bd78"  # 2026-05-05, 15 episodes, 7944 frames

# Names for the 7-value vectors. Assumed: 6 arm joints + gripper (the 7th column moves like a gripper,
# range -0.7 … 0). In this set only joints 1-2 and the gripper move; joints 3-6 stay 0.
REPAIRED_NAMES = {7: [f"joint{i}.pos" for i in range(1, 7)] + ["gripper.pos"]}

ARROW_TYPES = {"float32": pa.float32(), "float64": pa.float64(), "int64": pa.int64(), "bool": pa.bool_()}


def arrow_type(feature: dict) -> pa.DataType | None:
    """Arrow type of a non-video feature as declared in meta/info.json."""
    base = ARROW_TYPES.get(feature["dtype"])
    if base is None:  # video / image / string: not stored as numbers in the data files
        return None
    shape = feature.get("shape") or [1]
    if list(shape) == [1] and feature.get("names") is None:
        return base
    if len(shape) != 1:
        raise ValueError(f"unsupported shape {shape}")
    return pa.list_(base, shape[0])


def fix_table(table: pa.Table, features: dict) -> tuple[pa.Table, list[str]]:
    """Cast every declared column to its declared type; return the table and the changed columns."""
    changed = []
    for name, feature in features.items():
        target = arrow_type(feature)
        if target is None or name not in table.column_names:
            continue
        column = table.column(name)
        if column.type == target:
            continue
        cast = column.cast(target)
        before = np.asarray(column.to_pylist(), dtype=np.float64)
        after = np.asarray(cast.to_pylist(), dtype=np.float64)
        tol = 1e-6 * max(1.0, float(np.abs(before).max()))  # float64 → float32 rounding only
        if before.shape != after.shape or not np.allclose(before, after, rtol=1e-6, atol=tol):
            raise ValueError(f"casting {name} to {target} changed values")
        table = table.set_column(table.column_names.index(name), name, cast)
        changed.append(f"{name}: {column.type} -> {target}")
    return table, changed


def vector_lengths(table: pa.Table, features: dict) -> dict[str, int]:
    """Actual per-frame length of each declared float vector column (must be the same in every row)."""
    out = {}
    for name, feature in features.items():
        t = arrow_type(feature)
        if t is None or not pa.types.is_fixed_size_list(t) or name not in table.column_names:
            continue
        column = table.column(name)
        if pa.types.is_fixed_size_list(column.type):
            out[name] = column.type.list_size
            continue
        lengths = set(pc.list_value_length(column).to_pylist())
        if len(lengths) != 1:
            raise ValueError(f"{name}: rows have different lengths {sorted(lengths)}")
        out[name] = lengths.pop()
    return out


def repair_metadata(out: Path, tables: list[pa.Table]) -> list[str]:
    """Make info.json shapes/names and stats.json match the real vector lengths."""
    info_path, stats_path = out / "meta" / "info.json", out / "meta" / "stats.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    actual = vector_lengths(tables[0], info["features"])
    log = []
    for name, length in actual.items():
        feature = info["features"][name]
        if feature["shape"] == [length]:
            continue
        if length not in REPAIRED_NAMES:
            raise ValueError(f"{name}: {length} values per frame, {feature['shape']} declared; no names known")
        log.append(f"meta/info.json: {name} shape {feature['shape']} -> [{length}], names -> {REPAIRED_NAMES[length]}")
        feature["shape"], feature["names"] = [length], REPAIRED_NAMES[length]
        values = np.concatenate([np.asarray(t.column(name).to_pylist(), dtype=np.float64) for t in tables])
        new = get_feature_stats(values, axis=0, keepdims=False)
        stats[name] = {k: np.asarray(v).tolist() for k, v in new.items()}
        log.append(f"meta/stats.json: {name} recomputed from {len(values)} frames ({', '.join(stats[name])})")
    if log:
        info_path.write_text(json.dumps(info, indent=4) + "\n", encoding="utf-8")
        stats_path.write_text(json.dumps(stats, indent=4) + "\n", encoding="utf-8")
    return log


def fix_global_index(table: pa.Table, episodes: pa.Table) -> tuple[pa.Table, list[str]]:
    """Rewrite `index` as the global frame index if it is not already 0..N-1 in row order."""
    index = np.asarray(table.column("index").to_pylist(), dtype=np.int64)
    first = int(index[0]) if len(index) else 0
    if np.array_equal(index, np.arange(first, first + len(index))):
        return table, []
    starts = dict(zip(episodes.column("episode_index").to_pylist(), episodes.column("dataset_from_index").to_pylist()))
    ends = dict(zip(episodes.column("episode_index").to_pylist(), episodes.column("dataset_to_index").to_pylist()))
    episode = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
    frame = np.asarray(table.column("frame_index").to_pylist(), dtype=np.int64)
    new = np.array([starts[e] for e in episode], dtype=np.int64) + frame
    for e in np.unique(episode):  # every episode must fill exactly its declared range
        rows = new[episode == e]
        if not np.array_equal(np.sort(rows), np.arange(starts[e], ends[e])):
            raise ValueError(f"episode {e}: frames do not fill [{starts[e]}, {ends[e]})")
    table = table.set_column(table.column_names.index("index"), "index", pa.array(new, pa.int64()))
    return table, [f"index: per-episode (max {index.max()}) -> global 0..{new.max()} from meta/episodes"]


def fix_timestamps(table: pa.Table, fps: int, tolerance_s: float = 1e-4) -> tuple[pa.Table, list[str]]:
    """Set timestamp = frame_index / fps when the stored value is further away than LeRobot's tolerance."""
    stored = np.asarray(table.column("timestamp").to_pylist(), dtype=np.float64)
    exact = np.asarray(table.column("frame_index").to_pylist(), dtype=np.float64) / fps
    worst = float(np.abs(stored - exact).max()) if len(stored) else 0.0
    if worst < tolerance_s:
        return table, []
    column = pa.array(exact, table.schema.field("timestamp").type)
    table = table.set_column(table.column_names.index("timestamp"), "timestamp", column)
    return table, [f"timestamp: was up to {worst:.3f} s from frame_index/{fps} -> frame_index/{fps}"]


def prepare(out: Path, repo: str = DATASET, revision: str = REVISION) -> list[str]:
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=out)
    paths = sorted((out / "data").rglob("*.parquet"))
    tables = [pq.read_table(p) for p in paths]
    log = repair_metadata(out, tables)
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    features = info["features"]
    episodes = pa.concat_tables(pq.read_table(p) for p in sorted((out / "meta" / "episodes").rglob("*.parquet")))
    for path, table in zip(paths, tables):
        table, reindexed = fix_global_index(table, episodes)
        table, retimed = fix_timestamps(table, info["fps"])
        table, changed = fix_table(table, features)
        changed = reindexed + retimed + changed
        if changed:
            pq.write_table(table, path)
            log += [f"{path.relative_to(out).as_posix()}: {c}" for c in changed]
    return log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="dataset folder (use it as --dataset.root)")
    parser.add_argument("--repo", default=DATASET)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args(argv)
    for line in prepare(args.out, args.repo, args.revision) or ["no column needed a cast"]:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
