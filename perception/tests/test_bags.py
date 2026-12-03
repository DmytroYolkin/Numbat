from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from numbat_perception.bags import extract_bag, image_array


def test_padding_bgr_and_big_endian_depth():
    msg = SimpleNamespace(encoding="bgr8", width=1, height=1, step=4, is_bigendian=0, data=bytes([1, 2, 3, 0]))
    assert image_array(msg).tolist() == [[[3, 2, 1]]]
    msg = SimpleNamespace(encoding="16UC1", width=1, height=1, step=2, is_bigendian=1, data=bytes([3, 232]))
    assert image_array(msg).tolist() == [[1000]]


def test_float_depth_and_invalid_data():
    msg = SimpleNamespace(encoding="32FC1", width=2, height=1, step=8, is_bigendian=0,
                          data=np.array([1.2, np.nan], dtype="<f4").tobytes())
    assert image_array(msg).tolist() == [[1200, 0]]
    msg.step = 4
    with pytest.raises(ValueError):
        image_array(msg)


def make_mock_bag(path):
    rosbag = pytest.importorskip("rosbag2_py")
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Image
    writer = rosbag.SequentialWriter()
    writer.open(rosbag.StorageOptions(uri=str(path), storage_id="sqlite3"), rosbag.ConverterOptions("cdr", "cdr"))
    topics = ("/camera/color/image_raw", "/camera/depth/image_raw")
    for topic_id, topic in enumerate(topics):
        writer.create_topic(rosbag.TopicMetadata(id=topic_id, name=topic, type="sensor_msgs/msg/Image", serialization_format="cdr"))
    for i in range(5):
        stamp = 1_000_000_000 + i * 500_000_000
        for topic, enc, data, step in [(topics[0], "rgb8", bytes([i, 20, 30] * 8), 12),
                                        (topics[1], "16UC1", np.full((2, 4), 1200, dtype="<u2").tobytes(), 8)]:
            msg = Image(width=4, height=2, encoding=enc, step=step, data=data)
            msg.header.frame_id = "aligned_color_optical_frame"
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
            writer.write(topic, serialize_message(msg), stamp)
    del writer


def test_real_rosbag_extraction(tmp_path):
    make_mock_bag(tmp_path / "mockbag")
    result = extract_bag(tmp_path / "mockbag", tmp_path / "frames", session_id="mock", specimen_ids=[],
                         lighting="synthetic", depth_is_aligned=True)
    assert len(result["frames"]) == 3
    assert [f["stamp_ns"] for f in result["frames"]] == [1_000_000_000, 2_000_000_000, 3_000_000_000]
    assert all(not f["reviewed"] for f in result["frames"])
    assert result["unpaired_stamps_dropped"] == 0
    assert len(list((tmp_path / "frames/depth").glob("*.png"))) == 3
    # Finish the same mock-bag fixture through COCO -> YOLO export. It is an
    # automated empty-scene fixture, not a human-reviewed training capture.
    import yaml
    from numbat_perception.dataset import export_dataset, write_json
    for frame in result["frames"]:
        frame.update(reviewed=True, reviewer="automated empty mock-bag fixture")
    write_json(tmp_path / "frames/manifest.json", result)
    write_json(tmp_path / "coco.json", {"images": [
        {"id": i, "file_name": Path(f["color"]).name, "width": 4, "height": 2}
        for i, f in enumerate(result["frames"])], "categories": [], "annotations": []})
    (tmp_path / "specimens.yaml").write_text(yaml.safe_dump({"schema_version": 1, "specimens": []}))
    audit = export_dataset(tmp_path / "frames/manifest.json", tmp_path / "coco.json", tmp_path / "specimens.yaml",
                           tmp_path / "export", Path(__file__).resolve().parents[2] / "config", require_all=False)
    assert len(audit["frames"]) == 3
    assert len(list((tmp_path / "export/images/train").glob("*.png"))) == 3
