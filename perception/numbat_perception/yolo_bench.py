"""Benchmark harness plug-in for exported YOLO-seg ONNX models (#40, #7)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from numbat_bench.plugin import ModelPlugin


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _letterbox_rgb(rgb: np.ndarray, imgsz: int) -> np.ndarray:
    """Resize with aspect ratio preserved and pad to ``(imgsz, imgsz, 3)`` uint8."""
    h, w = rgb.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    try:
        import cv2  # noqa: PLC0415

        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        from PIL import Image  # noqa: PLC0415

        resized = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    dw, dh = (imgsz - nw) // 2, (imgsz - nh) // 2
    canvas[dh:dh + nh, dw:dw + nw] = resized
    return canvas


class YoloOnnxPlugin(ModelPlugin):
    """``numbat_bench`` plug-in running ONNX Runtime inference on exported YOLO-seg models."""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.weights = str(options.get("weights", ""))
        self.name = str(options.get("model_name") or (Path(self.weights).stem if self.weights else "yolo-seg"))
        self.imgsz = int(options.get("imgsz", 640))
        self.norm_embedded = _as_bool(options.get("norm_embedded", True))
        self.conf = float(options.get("conf", 0.25))
        self._session = None
        self._input_name = ""
        self._providers: list[str] = []

    def load(self) -> None:
        if not self.weights:
            raise ValueError("YoloOnnxPlugin requires weights=<path.onnx>")
        import onnxruntime as ort  # noqa: PLC0415

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self._session = ort.InferenceSession(self.weights, providers=providers or ["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        self._providers = list(self._session.get_providers())

    def sample_input(self, index: int) -> np.ndarray:
        rng = np.random.default_rng(index)
        return rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)

    def preprocess(self, raw: np.ndarray) -> np.ndarray:
        canvas = _letterbox_rgb(raw, self.imgsz)
        arr = canvas.astype(np.float32)
        if not self.norm_embedded:
            arr /= 255.0
        return np.transpose(arr, (2, 0, 1))[None, ...]

    def infer(self, x: np.ndarray) -> list[np.ndarray]:
        if self._session is None:
            raise RuntimeError("YoloOnnxPlugin.load() must be called before infer()")
        return [np.asarray(o) for o in self._session.run(None, {self._input_name: x})]

    def postprocess(self, y: list[np.ndarray]) -> dict[str, Any]:
        if not y:
            return {"det_shape": [], "proto_shape": [], "num_dets": 0}
        det = np.asarray(y[0])
        proto_shape = list(np.asarray(y[1]).shape) if len(y) > 1 else []
        num_dets = 0
        if det.ndim == 3 and det.shape[0] == 1:
            arr = det[0]
            # YOLO26 end-to-end head: [N, 6+nm] where col 4 is confidence score.
            if arr.shape[0] <= 1000 and arr.shape[1] >= 6 and arr.shape[0] != arr.shape[1]:
                if arr.shape[1] < arr.shape[0]:
                    scores = arr[:, 4]
                else:
                    # YOLO11 head: [4+nc+nm, N] (e.g. [116, 8400])
                    nm = proto_shape[1] if len(proto_shape) >= 2 else 32
                    nc = max(1, arr.shape[0] - 4 - nm)
                    scores = arr[4:4 + nc, :].max(axis=0)
            else:
                nm = proto_shape[1] if len(proto_shape) >= 2 else 32
                nc = max(1, arr.shape[0] - 4 - nm)
                scores = arr[4:4 + nc, :].max(axis=0)
            num_dets = int((scores >= self.conf).sum())
        return {
            "det_shape": list(det.shape),
            "proto_shape": proto_shape,
            "num_dets": num_dets,
        }

    def setup(self) -> dict[str, Any]:
        return {
            "weights": self.weights,
            "input_px": self.imgsz,
            "norm_embedded": self.norm_embedded,
            "providers": self._providers,
            "runtime": "onnxruntime",
        }

    def close(self) -> None:
        self._session = None
