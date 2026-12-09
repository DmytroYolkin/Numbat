"""CPU-only unit tests for #40 dry-run training, ONNX diffing, TRT command, and bench plug-in."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from numbat_perception.train_export import build_trt_command, compare_outputs, list_candidates
from numbat_perception.yolo_bench import YoloOnnxPlugin

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"


def test_list_candidates_reads_config():
    cands = list_candidates(REPO_CONFIG)
    names = [c["name"] for c in cands]
    assert "yolo11n-seg" in names
    assert "yolo26n-seg" in names
    by_name = {c["name"]: c for c in cands}
    assert by_name["yolo11n-seg"]["weights"] == "yolo11n-seg.pt"
    assert by_name["yolo26n-seg"]["weights"] == "yolo26n-seg.pt"
    assert by_name["yolo11n-seg"]["input_px"] == 640


def test_compare_outputs_identical_and_perturbed():
    a = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
    same = compare_outputs([a], [a.copy()])
    assert len(same) == 1
    assert same[0]["shape"] == [1, 2, 2]
    assert same[0]["max_abs_diff"] == 0.0
    assert same[0]["mean_abs_diff"] == 0.0
    assert same[0]["cosine_similarity"] == pytest.approx(1.0)

    b = a + np.array([[[0.0, 0.5], [0.0, 0.0]]], dtype=np.float32)
    diff = compare_outputs([a], [b])
    assert diff[0]["max_abs_diff"] == pytest.approx(0.5)
    assert diff[0]["mean_abs_diff"] == pytest.approx(0.125)
    assert 0.9 < diff[0]["cosine_similarity"] < 1.0


def test_build_trt_command_fp16():
    cmd = build_trt_command(Path("a/b.onnx"), Path("a/b_fp16.engine"), fp16=True, workspace_mib=1024)
    assert cmd[0] == "trtexec"
    assert "--onnx=a/b.onnx" in cmd or "--onnx=a\\b.onnx" in cmd
    assert "--saveEngine=a/b_fp16.engine" in cmd or "--saveEngine=a\\b_fp16.engine" in cmd
    assert "--fp16" in cmd
    assert "--memPoolSize=workspace:1024M" in cmd


def test_yolo_bench_plugin_preprocess_and_postprocess():
    plugin_emb = YoloOnnxPlugin(weights="dummy.onnx", model_name="yolo11n-seg", imgsz=640, norm_embedded=True)
    raw = plugin_emb.sample_input(0)
    assert raw.shape == (480, 640, 3) and raw.dtype == np.uint8

    x_emb = plugin_emb.preprocess(raw)
    assert x_emb.shape == (1, 3, 640, 640) and x_emb.dtype == np.float32
    assert x_emb.max() > 1.0  # [0, 255] preserved for in-graph Div(255)

    plugin_ext = YoloOnnxPlugin(weights="dummy.onnx", model_name="yolo11n-seg", imgsz=640, norm_embedded="false")
    x_ext = plugin_ext.preprocess(raw)
    assert 0.0 <= x_ext.min() and x_ext.max() <= 1.0

    # YOLO11 output layout: [1, 4+nc+nm, N] -> [1, 40, 100] with 4 classes + 32 masks
    det11 = np.zeros((1, 40, 100), dtype=np.float32)
    det11[0, 4, 0] = 0.90
    det11[0, 5, 1] = 0.80
    proto = np.zeros((1, 32, 160, 160), dtype=np.float32)
    res11 = plugin_emb.postprocess([det11, proto])
    assert res11["num_dets"] == 2

    # YOLO26 end-to-end output layout: [1, N, 6+nm] -> [1, 300, 38]
    det26 = np.zeros((1, 300, 38), dtype=np.float32)
    det26[0, 0, 4] = 0.92
    det26[0, 1, 4] = 0.40
    det26[0, 2, 4] = 0.10
    res26 = plugin_emb.postprocess([det26, proto])
    assert res26["num_dets"] == 2
