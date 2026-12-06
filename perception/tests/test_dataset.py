import json
from pathlib import Path

from PIL import Image
import pytest
import yaml

from numbat_perception.dataset import export_dataset, polygon_line, split_frames, write_json

ROOT = Path(__file__).resolve().parents[2]


def fixture(tmp_path, count=6):
    frames, images, annotations, specimens = [], [], [], []
    for i in range(count):
        name, specimen = f"image_{i}.png", f"mock_eraser_{i}"
        Image.new("RGB", (20, 10), (i * 20, 60, 80)).save(tmp_path / name)
        specimens.append({"id": specimen, "class": "eraser"})
        frames.append({"frame_id": f"frame_{i}", "session_id": f"session_{i}", "specimen_ids": [specimen],
                       "lighting": "mock diffuse", "color": name, "reviewed": True, "reviewer": "automated geometry fixture"})
        images.append({"id": i, "file_name": name, "width": 20, "height": 10})
        annotations.append({"id": i, "image_id": i, "category_id": 7,
                            "segmentation": [[2, 2, 12, 2, 12, 8, 2, 8]], "attributes": {"specimen_id": specimen}})
    write_json(tmp_path / "manifest.json", {"frames": frames})
    write_json(tmp_path / "coco.json", {"images": images, "categories": [{"id": 7, "name": "eraser"}], "annotations": annotations})
    (tmp_path / "specimens.yaml").write_text(yaml.safe_dump({"schema_version": 1, "specimens": specimens}))
    return frames, specimens


def export(tmp_path, name="output", **kwargs):
    return export_dataset(tmp_path / "manifest.json", tmp_path / "coco.json", tmp_path / "specimens.yaml",
                          tmp_path / name, ROOT / "config", **kwargs)


def test_export_and_no_specimen_session_or_rgb_in_two_splits(tmp_path):
    fixture(tmp_path)
    audit = export(tmp_path)
    for field in ("session_id", "sha256"):
        owners = {}
        for frame in audit["frames"]:
            assert owners.setdefault(frame[field], frame["split"]) == frame["split"]
    owners = {}
    for frame in audit["frames"]:
        for specimen in frame["specimen_ids"]:
            assert owners.setdefault(specimen, frame["split"]) == frame["split"]
    assert {f["split"] for f in audit["frames"]} == {"train", "val", "test"}
    labels = list((tmp_path / "output/labels").glob("*/*.txt"))
    assert len(labels) == 6
    assert all(p.read_text().startswith("1 0.10000000 0.20000000") for p in labels)
    assert audit == export(tmp_path, name="repeat")


def test_transitive_grouping_and_fixed_split_conflict():
    frames = [{"frame_id": str(i), "session_id": session, "specimen_ids": specimens, "sha256": str(i)}
              for i, (session, specimens) in enumerate([("a", ["x"]), ("b", ["x", "y"]), ("c", ["y"])])]
    catalog = {"x": {"split": "train"}, "y": {"split": "test"}}
    with pytest.raises(ValueError, match="conflicting"):
        split_frames(frames, catalog, require_all=False)
    assigned = split_frames(frames, {"x": {}, "y": {}}, require_all=False)
    assert len(set(assigned.values())) == 1
    with pytest.raises(ValueError, match="independent groups"):
        split_frames(frames, {"x": {}, "y": {}})


@pytest.mark.parametrize("mutation", ["unreviewed", "unknown_specimen", "rle", "multipart", "missing_image", "missing_instance", "out_of_bounds"])
def test_bad_or_unreviewed_data_fails_before_output(tmp_path, mutation):
    fixture(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    coco = json.loads((tmp_path / "coco.json").read_text())
    if mutation == "unreviewed":
        manifest["frames"][0]["reviewed"] = False
    elif mutation == "unknown_specimen":
        manifest["frames"][0]["specimen_ids"] = ["not-in-catalog"]
    elif mutation == "rle":
        coco["annotations"][0]["segmentation"] = {"counts": "unsupported", "size": [10, 20]}
    elif mutation == "multipart":
        coco["annotations"][0]["segmentation"] *= 2
    elif mutation == "missing_image":
        coco["images"].pop()
        coco["annotations"].pop()
    elif mutation == "missing_instance":
        coco["annotations"].pop()
    else:
        coco["annotations"][0]["segmentation"][0][0] = 100
    write_json(tmp_path / "manifest.json", manifest)
    write_json(tmp_path / "coco.json", coco)
    with pytest.raises(ValueError):
        export(tmp_path)
    assert not (tmp_path / "output").exists()


def test_duplicate_pixels_unify_groups_and_negative_frame(tmp_path):
    frames, _ = fixture(tmp_path)
    # Different encoded files with identical pixels must not leak.
    Image.open(tmp_path / frames[0]["color"]).save(tmp_path / frames[1]["color"])
    coco = json.loads((tmp_path / "coco.json").read_text())
    frames[-1]["specimen_ids"] = []
    coco["annotations"].pop()
    write_json(tmp_path / "manifest.json", {"frames": frames})
    write_json(tmp_path / "coco.json", coco)
    audit = export(tmp_path)
    assert audit["frames"][0]["split"] == audit["frames"][1]["split"]
    negative = audit["frames"][-1]
    assert (tmp_path / "output/labels" / negative["split"] / f"{negative['frame_id']}.txt").read_text() == ""


@pytest.mark.parametrize("points", [[0, 0, 1, 1], [0, 0, 1, 1, 2, 2], [0, 0, 1, 0, float("nan"), 1]])
def test_invalid_polygons(points):
    with pytest.raises(ValueError):
        polygon_line(0, points, 20, 10)


def test_fixture_cannot_be_mistaken_for_training_export(tmp_path):
    fixture(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["fixture_only"] = True
    write_json(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Smoke fixtures"):
        export(tmp_path)
    assert export(tmp_path, require_all=False)["fixture_only"] is True


def test_default_split_matches_issue_44_target():
    frames = [{"frame_id": str(i), "session_id": str(i), "specimen_ids": [], "sha256": str(i)}
              for i in range(40)]
    assigned = split_frames(frames, {})
    assert {name: list(assigned.values()).count(name) for name in ("train", "val", "test")} == {
        "train": 25, "val": 5, "test": 10}
