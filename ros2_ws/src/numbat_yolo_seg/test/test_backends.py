"""Unit tests for numbat_yolo_seg.backends (pure Python + NumPy)."""
import numpy as np
import pytest

from numbat_yolo_seg.backends import MockDetector, _decode_onnx_seg, create_backend, crop_mask


def test_mock_detector_finds_dark_foreground():
    img = np.full((120, 160, 3), 170, dtype=np.uint8)
    img[30:70, 40:100] = 40
    det = MockDetector(class_names=["screwdriver", "eraser"])
    out = det.infer(img, conf_threshold=0.25)
    assert len(out) == 1
    d = out[0]
    assert d.object_class == "screwdriver"
    assert d.score >= 0.9
    assert (d.x_min, d.y_min, d.x_max, d.y_max) == (40.0, 30.0, 100.0, 70.0)
    assert d.mask.shape == (40, 60)
    assert d.mask.dtype == np.uint8
    assert np.all(d.mask == 255)


def test_mock_detector_empty_floor():
    img = np.full((120, 160, 3), 170, dtype=np.uint8)
    det = MockDetector(class_names=["screwdriver"])
    assert det.infer(img, conf_threshold=0.25) == []


def test_mock_detector_unload_tracks_state():
    det = MockDetector(class_names=["screwdriver"])
    assert det.loaded is True
    det.unload()
    assert det.loaded is False
    assert det.unload_calls == 1


def test_crop_mask_dimensions_match_floor_ceil():
    full = np.zeros((100, 100), dtype=np.uint8)
    full[10:22, 20:35] = 1
    cropped = crop_mask(full, 20.2, 10.4, 34.8, 21.6)
    assert cropped.shape == (12, 15)
    assert cropped.dtype == np.uint8
    assert np.all(cropped == 255)


def test_create_backend_validation():
    with pytest.raises(ValueError, match="unsupported yolo_seg backend"):
        create_backend("invalid", class_names=["screwdriver"], class_by_index={0: "screwdriver"},
                       model_name="yolo11n-seg", weights_path="")
    with pytest.raises(ValueError, match="weights_path"):
        create_backend("tensorrt", class_names=["screwdriver"], class_by_index={0: "screwdriver"},
                       model_name="yolo11n-seg", weights_path="")


def test_decode_onnx_seg_synthetic_tensors():
    # 1 candidate box at center (320, 320), size (120, 80) in 640x640 letterboxed 640x480 image
    nm, mh, mw = 4, 160, 160
    nc = 2
    preds = np.zeros((1, 4 + nc + nm, 1), dtype=np.float32)
    preds[0, 0, 0] = 320.0
    preds[0, 1, 0] = 320.0
    preds[0, 2, 0] = 120.0
    preds[0, 3, 0] = 80.0
    preds[0, 4, 0] = 0.90  # class 0
    preds[0, 5, 0] = 0.05  # class 1
    preds[0, 6:, 0] = 2.0
    proto = np.ones((1, nm, mh, mw), dtype=np.float32)

    dets = _decode_onnx_seg(
        [preds, proto],
        conf_threshold=0.5,
        class_by_index={0: "screwdriver", 1: "eraser"},
        orig_wh=(640, 480),
        pad=(1.0, 0, 80),
        input_px=640,
    )
    assert len(dets) == 1
    assert dets[0].object_class == "screwdriver"
    assert dets[0].score == pytest.approx(0.90, abs=1e-4)
    assert dets[0].mask.dtype == np.uint8
    assert dets[0].mask.max() == 255


def test_decode_onnx_seg_rectangular_480x640():
    """Verify native 480x640 rectangular ONNX decoding (no letterbox padding)."""
    nm, mh, mw = 4, 120, 160
    nc = 2
    preds = np.zeros((1, 4 + nc + nm, 1), dtype=np.float32)
    preds[0, 0, 0] = 320.0
    preds[0, 1, 0] = 240.0
    preds[0, 2, 0] = 100.0
    preds[0, 3, 0] = 60.0
    preds[0, 4, 0] = 0.05
    preds[0, 5, 0] = 0.88
    preds[0, 6:, 0] = 2.0
    proto = np.ones((1, nm, mh, mw), dtype=np.float32)

    dets = _decode_onnx_seg(
        [preds, proto],
        conf_threshold=0.5,
        class_by_index={0: "screwdriver", 1: "eraser"},
        orig_wh=(640, 480),
        pad=(1.0, 0, 0),
        input_px=(480, 640),
    )
    assert len(dets) == 1
    assert dets[0].object_class == "eraser"
    assert (dets[0].x_min, dets[0].y_min, dets[0].x_max, dets[0].y_max) == pytest.approx((270.0, 210.0, 370.0, 270.0))
    assert dets[0].mask.shape == (60, 100)
