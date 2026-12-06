#!/usr/bin/env python3
"""Convert committed ROS staging episodes to LeRobot 0.7, outside ROS (SYS-03).

No upload, motion or remote service calls. Output must be a new directory.
"""
import argparse
import json
from pathlib import Path
import shutil
import uuid

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def load_episode(path):
    episode = json.loads((path / "episode.json").read_text(encoding="utf-8"))
    if episode.get("schema_version") != 1 or not episode.get("exportable"):
        raise ValueError(f"{path}: unfinished, empty, dropped-frame or failed-motion episode")
    rows = episode["frames"]
    if len(rows) != episode["frames_recorded"] or len(rows) != episode["scheduled_slots"]:
        raise ValueError("Recording counters disagree")
    if episode["dropped_frames"] or episode["motion_failures"]:
        raise ValueError("Episode has drops or motion failures")
    for i, row in enumerate(rows):
        if row["frame_index"] != i or abs(row["timestamp"] - i / episode["fps"]) > 1e-6:
            raise ValueError("Episode is not a continuous fixed-rate sequence")
        for key in ("action", "observation.state"):
            values = np.asarray(row[key])
            if values.shape != (7,) or not np.isfinite(values).all() or not 0 <= values[6] <= 1:
                raise ValueError(f"Invalid {key}")
        for camera in ("base", "wrist"):
            filename = row[camera]
            if Path(filename).name != filename or not (path / filename).is_file():
                raise ValueError("Invalid image path")
    return episode


def export(source, output, repo_id="numbat/local-demonstrations"):
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError("Output exists; refusing to overwrite or append")
    paths = sorted(p for p in source.glob("episode-*") if p.is_dir())
    if not paths:
        raise ValueError("No committed episodes")
    episodes = [load_episode(p) for p in paths]
    first = episodes[0]
    features = {key: {"dtype": "float32", "shape": (7,), "names": [*first["joint_names"], "gripper"]}
                for key in ("observation.state", "action")}
    for camera in ("base", "wrist"):
        with Image.open(paths[0] / first["frames"][0][camera]) as im:
            features[f"observation.images.{camera}"] = {
                "dtype": "image", "shape": (im.height, im.width, 3), "names": ["height", "width", "channels"]}
    for e in episodes:
        if e["fps"] != first["fps"] or e["joint_names"] != first["joint_names"] or e["units"] != first["units"]:
            raise ValueError("Cannot mix rates, joint orders or units")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name("." + output.name + "-" + uuid.uuid4().hex)
    dataset = None
    try:
        dataset = LeRobotDataset.create(repo_id=repo_id, root=staging, fps=first["fps"],
            robot_type="numbat_mycobot280", features=features, use_videos=False)
        provenance = []
        for path, episode in zip(paths, episodes):
            for row in episode["frames"]:
                frame = {key: np.asarray(row[key], dtype=np.float32) for key in ("observation.state", "action")}
                frame["task"] = episode["metadata"]["instruction"]
                for camera in ("base", "wrist"):
                    with Image.open(path / row[camera]) as im:
                        rgb = np.asarray(im.convert("RGB"))
                    key = f"observation.images.{camera}"
                    if tuple(rgb.shape) != tuple(features[key]["shape"]):
                        raise ValueError("Camera dimensions changed")
                    frame[key] = rgb
                dataset.add_frame(frame)
            dataset.save_episode()
            # Retain exact metadata and original clocks per exported episode; training task is native LeRobot.
            provenance.append({"episode_index": len(provenance), "source_episode": path.name, **episode})
        dataset.finalize()
        dataset = None
        (staging / "numbat-episodes.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    except Exception:
        # This is our unique staging directory, never a caller-provided dataset.
        if dataset is not None:
            try:
                dataset.finalize()
            except Exception:
                pass
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"episodes": len(episodes), "frames": sum(e["frames_recorded"] for e in episodes),
            "fps": first["fps"], "root": str(output), "repo_id": repo_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="numbat/local-demonstrations")
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.output, args.repo_id), indent=2))


if __name__ == "__main__":
    main()
