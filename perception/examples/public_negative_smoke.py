"""Run a public-image negative-fixture export without claiming a training annotation.

Usage: python perception/examples/public_negative_smoke.py IMAGE NEW_WORKDIR
The image is downloaded separately from the official COCO image bucket.
"""
import argparse
from pathlib import Path
import shutil

from PIL import Image
import yaml

from numbat_perception.dataset import export_dataset, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("workdir", type=Path)
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=False)
    image = args.workdir / args.image.name
    shutil.copyfile(args.image, image)
    with Image.open(image) as actual:
        width, height = actual.size
    source = "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000000139.jpg"
    write_json(args.workdir / "manifest.json", {"fixture_only": True, "source_url": source, "frames": [{
        "frame_id": "public_139", "color": image.name, "session_id": "public-coco-139", "specimen_ids": [],
        "lighting": "public indoor image", "reviewed": True,
        "reviewer": "Codex visual inspection: negative smoke fixture, no training approval",
        "source_url": source}]})
    write_json(args.workdir / "coco.json", {"images": [{"id": 139, "file_name": image.name,
        "width": width, "height": height}], "categories": [], "annotations": []})
    (args.workdir / "specimens.yaml").write_bytes(yaml.safe_dump({"schema_version": 1, "specimens": []}).encode())
    audit = export_dataset(args.workdir / "manifest.json", args.workdir / "coco.json", args.workdir / "specimens.yaml",
                           args.workdir / "export", require_all=False)
    print(f"Public negative fixture exported: {len(audit['frames'])} image; zero target instances; not training-ready")


if __name__ == "__main__":
    main()
