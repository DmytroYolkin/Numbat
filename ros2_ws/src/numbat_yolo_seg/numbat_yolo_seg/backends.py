"""Detector backends for yolo_seg (#41, PER-02, SYS-01).

Backends are loaded lazily so the ROS package has zero ML runtime dependencies
at import time (SYS-03):
  - mock:      deterministic foreground detector on synthetic/replayed images (CI, laptop).
  - onnx:      ONNX Runtime inference (laptop / CPU / CUDA).
  - pytorch:   Ultralytics .pt inference (laptop / dev).
  - tensorrt:  TensorRT FP16 engine (.engine via Ultralytics or tensorrt runtime, Jetson).
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import math
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class RawDetection:
    """Single instance detection in pixel coordinates of the source RGB image."""

    object_class: str
    score: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    mask: np.ndarray  # uint8 (H_box, W_box), 255 = object pixel, 0 = background


class DetectorBackend(Protocol):
    """Protocol implemented by all yolo_seg inference backends."""

    @property
    def model_label(self) -> str: ...

    def infer(self, rgb: np.ndarray, conf_threshold: float) -> list[RawDetection]: ...

    def unload(self) -> None: ...


def crop_mask(full_mask: np.ndarray, x_min: float, y_min: float, x_max: float, y_max: float) -> np.ndarray:
    """Crop a binary/boolean full-image mask to the integer box bounds as mono8 (0/255)."""
    h, w = full_mask.shape[:2]
    x0 = max(0, min(w - 1, int(math.floor(x_min))))
    y0 = max(0, min(h - 1, int(math.floor(y_min))))
    x1 = max(x0 + 1, min(w, int(math.ceil(x_max))))
    y1 = max(y0 + 1, min(h, int(math.ceil(y_max))))
    cropped = full_mask[y0:y1, x0:x1]
    return np.where(cropped > 0, np.uint8(255), np.uint8(0))


class MockDetector:
    """Robot-free detector for CI and replay tests.

    Detects dark foreground regions (mean intensity < threshold) such as the moving
    bar in ``numbat_mock.camera_replay.synthetic_frames`` and maps them to a valid
    class name from ``config/objects.yaml``.
    """

    def __init__(self, class_names: list[str], model_name: str = "yolo11n-seg",
                 intensity_threshold: float = 100.0, min_area_px: int = 25) -> None:
        if not class_names:
            raise ValueError("class_names must not be empty")
        self._class_names = list(class_names)
        self._model_name = model_name
        self._threshold = float(intensity_threshold)
        self._min_area = int(min_area_px)
        self.loaded = True
        self.unload_calls = 0

    @property
    def model_label(self) -> str:
        return f"{self._model_name} mock"

    def infer(self, rgb: np.ndarray, conf_threshold: float) -> list[RawDetection]:
        self.loaded = True
        fg = rgb.mean(axis=2) < self._threshold
        if int(fg.sum()) < self._min_area:
            return []
        ys, xs = np.nonzero(fg)
        x_min, x_max = float(xs.min()), float(xs.max() + 1)
        y_min, y_max = float(ys.min()), float(ys.max() + 1)
        score = 0.95
        if score < conf_threshold:
            return []
        mask = crop_mask(fg, x_min, y_min, x_max, y_max)
        return [RawDetection(
            object_class=self._class_names[0],
            score=score,
            x_min=x_min,
            y_min=y_min,
            x_max=x_max,
            y_max=y_max,
            mask=mask,
        )]

    def unload(self) -> None:
        self.loaded = False
        self.unload_calls += 1


class UltralyticsDetector:
    """Lazy wrapper around Ultralytics YOLO (.pt or TensorRT .engine)."""

    def __init__(self, weights_path: str, class_by_index: dict[int, str],
                 model_name: str, precision: str, input_px: int = 640, agnostic_nms: bool = True) -> None:
        if not weights_path:
            raise ValueError("weights_path must be set for pytorch/tensorrt backend")
        self._weights_path = weights_path
        self._class_by_index = dict(class_by_index)
        self._model_name = model_name
        self._precision = precision
        self._input_px = int(input_px)
        self._agnostic_nms = bool(agnostic_nms)
        self._model = None

    @property
    def model_label(self) -> str:
        return f"{self._model_name} {self._precision}"

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO  # noqa: PLC0415 — lazy optional ML import

            self._model = YOLO(self._weights_path, task="segment")
        return self._model

    def infer(self, rgb: np.ndarray, conf_threshold: float) -> list[RawDetection]:
        model = self._load()
        results = model.predict(
            source=rgb, imgsz=self._input_px, conf=conf_threshold,
            agnostic_nms=self._agnostic_nms, verbose=False,
        )
        if not results:
            return []
        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        h, w = rgb.shape[:2]
        masks_data = res.masks.data.cpu().numpy() if res.masks is not None else None
        out: list[RawDetection] = []
        for idx, box in enumerate(res.boxes):
            cls_id = int(box.cls.item())
            cls_name = self._class_by_index.get(cls_id)
            if cls_name is None:
                continue
            x_min, y_min, x_max, y_max = [float(v) for v in box.xyxy[0].tolist()]
            score = float(box.conf.item())
            if masks_data is not None and idx < len(masks_data):
                m = masks_data[idx]
                if m.shape != (h, w):
                    import cv2  # noqa: PLC0415

                    m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                cropped = crop_mask(m > 0.5, x_min, y_min, x_max, y_max)
            else:
                x0, y0 = max(0, int(math.floor(x_min))), max(0, int(math.floor(y_min)))
                x1, y1 = min(w, int(math.ceil(x_max))), min(h, int(math.ceil(y_max)))
                cropped = np.full((max(1, y1 - y0), max(1, x1 - x0)), 255, dtype=np.uint8)
            out.append(RawDetection(cls_name, score, x_min, y_min, x_max, y_max, cropped))
        return out

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            gc.collect()
            try:
                import torch  # noqa: PLC0415

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


class OnnxDetector:
    """Lazy ONNX Runtime YOLO-seg detector (expects NCHW float32 input in [0, 1]).

    Automatically adapts to fixed rectangular ONNX input shapes such as ``(1, 3, 480, 640)``
    as well as standard square ``(1, 3, 640, 640)`` models.
    """

    def __init__(self, weights_path: str, class_by_index: dict[int, str],
                 model_name: str, input_px: int = 640) -> None:
        if not weights_path:
            raise ValueError("weights_path must be set for onnx backend")
        self._weights_path = weights_path
        self._class_by_index = dict(class_by_index)
        self._model_name = model_name
        self._input_px = int(input_px)
        self._input_hw: tuple[int, int] = (self._input_px, self._input_px)
        self._session = None

    @property
    def model_label(self) -> str:
        return f"{self._model_name} onnx"

    def _load(self):
        if self._session is None:
            import os  # noqa: PLC0415
            import onnxruntime as ort  # noqa: PLC0415 — lazy optional ML import

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Cap CPU threads so YOLO never starves Nav2 / AMCL / web_teleop on Jetson Orin Nano
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 4))
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                         if p in ort.get_available_providers()]
            self._session = ort.InferenceSession(
                self._weights_path, sess_options=opts, providers=providers or ["CPUExecutionProvider"]
            )
            shape = self._session.get_inputs()[0].shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int) and shape[2] > 0 and shape[3] > 0:
                self._input_hw = (int(shape[2]), int(shape[3]))
            else:
                self._input_hw = (self._input_px, self._input_px)
        return self._session

    def infer(self, rgb: np.ndarray, conf_threshold: float) -> list[RawDetection]:
        import cv2  # noqa: PLC0415

        sess = self._load()
        h, w = rgb.shape[:2]
        in_h, in_w = self._input_hw
        scale = min(in_w / w, in_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = rgb if (nw == w and nh == h) else cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (in_w - nw) // 2, (in_h - nh) // 2
        if dw == 0 and dh == 0 and nw == in_w and nh == in_h:
            canvas = resized
        else:
            canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
            canvas[dh:dh + nh, dw:dw + nw] = resized
        blob = np.transpose(canvas.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
        input_name = sess.get_inputs()[0].name
        outputs = sess.run(None, {input_name: blob})
        return _decode_onnx_seg(outputs, conf_threshold, self._class_by_index,
                                (w, h), (scale, dw, dh), self._input_hw)

    def unload(self) -> None:
        if self._session is not None:
            self._session = None
            gc.collect()


def _decode_onnx_seg(outputs: list[np.ndarray], conf_threshold: float,
                     class_by_index: dict[int, str], orig_wh: tuple[int, int],
                     pad: tuple[float, int, int], input_px: int | tuple[int, int]) -> list[RawDetection]:
    """Decode Ultralytics-style YOLO-seg ONNX outputs: det [1, 4+nc+nm, N], proto [1, nm, mh, mw]."""
    import cv2  # noqa: PLC0415

    if len(outputs) < 2:
        return []
    in_h, in_w = (int(input_px), int(input_px)) if isinstance(input_px, int) else (int(input_px[0]), int(input_px[1]))
    preds = outputs[0][0].T  # (N, 4 + nc + nm)
    proto = outputs[1][0]    # (nm, mh, mw)
    nm = proto.shape[0]
    nc = preds.shape[1] - 4 - nm
    if nc <= 0:
        return []
    boxes_xywh = preds[:, :4]
    scores_all = preds[:, 4:4 + nc]
    cls_ids = np.argmax(scores_all, axis=1)
    scores = scores_all[np.arange(len(preds)), cls_ids]
    keep = scores >= conf_threshold
    if not np.any(keep):
        return []
    boxes_xywh, scores, cls_ids, coeffs = boxes_xywh[keep], scores[keep], cls_ids[keep], preds[keep, 4 + nc:]
    xyxy = np.empty_like(boxes_xywh)
    xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
    xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
    xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5
    xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5
    indices = cv2.dnn.NMSBoxes(
        [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy],
        [float(s) for s in scores],
        float(conf_threshold),
        0.45,
    )
    if len(indices) == 0:
        return []
    scale, dw, dh = pad
    ow, oh = orig_wh
    mh, mw = proto.shape[1], proto.shape[2]
    proto_flat = proto.reshape(nm, -1)
    out: list[RawDetection] = []
    y_end = in_h - dh if dh else in_h
    x_end = in_w - dw if dw else in_w
    for i in np.asarray(indices).flatten():
        cls_name = class_by_index.get(int(cls_ids[i]))
        if cls_name is None:
            continue
        x0 = float(np.clip((xyxy[i, 0] - dw) / scale, 0.0, ow))
        y0 = float(np.clip((xyxy[i, 1] - dh) / scale, 0.0, oh))
        x1 = float(np.clip((xyxy[i, 2] - dw) / scale, 0.0, ow))
        y1 = float(np.clip((xyxy[i, 3] - dh) / scale, 0.0, oh))
        if x1 <= x0 or y1 <= y0:
            continue
        raw_mask = 1.0 / (1.0 + np.exp(-(coeffs[i] @ proto_flat).reshape(mh, mw)))
        up = cv2.resize(raw_mask.astype(np.float32), (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        unpadded = up[dh:y_end, dw:x_end]
        full = (unpadded if unpadded.shape == (oh, ow) else cv2.resize(unpadded, (ow, oh), interpolation=cv2.INTER_LINEAR)) > 0.5
        out.append(RawDetection(cls_name, float(scores[i]), x0, y0, x1, y1, crop_mask(full, x0, y0, x1, y1)))
    return out


def create_backend(backend: str, *, class_names: list[str], class_by_index: dict[int, str],
                   model_name: str, weights_path: str, input_px: int = 640) -> DetectorBackend:
    """Instantiate the requested detector backend."""
    kind = backend.strip().lower()
    if kind == "mock":
        return MockDetector(class_names=class_names, model_name=model_name)
    if kind == "onnx":
        return OnnxDetector(weights_path=weights_path, class_by_index=class_by_index,
                            model_name=model_name, input_px=input_px)
    if kind == "pytorch":
        return UltralyticsDetector(weights_path=weights_path, class_by_index=class_by_index,
                                   model_name=model_name, precision="fp32", input_px=input_px)
    if kind == "tensorrt":
        return UltralyticsDetector(weights_path=weights_path, class_by_index=class_by_index,
                                   model_name=model_name, precision="fp16", input_px=input_px)
    raise ValueError(f"unsupported yolo_seg backend {backend!r} (expected mock|onnx|pytorch|tensorrt)")
