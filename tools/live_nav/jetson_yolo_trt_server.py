#!/usr/bin/env python3
"""Jetson host TensorRT 8.5 FP16 YOLO-seg HTTP inference server (Python 3.8+ compatible).

Runs natively on the Jetson JetPack 5.1.2 host (where TensorRT 8.5.2.2 + PyTorch CUDA live)
to drop YOLO26n-seg inference from ~420 ms CPU ONNX down to ~15-25 ms GPU FP16.

Endpoints:
  GET  /health         -> {"ok": true, "model": ..., "input_hw": [H, W]}
  POST /infer?conf=... -> {"model": ..., "inference_ms": ..., "image_width": W, "image_height": H, "detections": [...]}
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

CLASS_NAMES = {0: "screwdriver", 1: "eraser", 2: "glue_stick", 3: "small_block"}


class _TrtYoloRunner:
    """TensorRT 8.5 engine wrapper using CUDA torch.Tensor bindings (matches smolvla_trt.py)."""

    def __init__(self, engine_path: str) -> None:
        import tensorrt as trt
        import torch

        self._torch = torch
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        with open(engine_path, "rb") as f:
            self.engine = self._runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Failed to create TensorRT execution context: {engine_path}")

        self.inputs: Dict[str, object] = {}
        self.outputs: List[Tuple[str, object]] = []
        self._np_dtypes: Dict[str, np.dtype] = {}
        self.binding_ptrs: List[int] = [0] * self.engine.num_bindings
        self.input_name: Optional[str] = None
        self.input_hw: Tuple[int, int] = (480, 640)

        for idx in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(idx)
            shape = tuple(self.engine.get_binding_shape(idx))
            np_dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(idx)))
            self._np_dtypes[name] = np_dtype
            tensor = torch.empty(shape, dtype=torch.from_numpy(np.empty((), dtype=np_dtype)).dtype, device="cuda")
            self.binding_ptrs[idx] = int(tensor.data_ptr())
            if self.engine.binding_is_input(idx):
                self.inputs[name] = tensor
                if self.input_name is None:
                    self.input_name = name
                    if len(shape) == 4 and shape[2] > 0 and shape[3] > 0:
                        self.input_hw = (int(shape[2]), int(shape[3]))
            else:
                self.outputs.append((name, tensor))
        torch.cuda.synchronize()
        self._lock = threading.Lock()

    def infer_raw(self, blob: np.ndarray) -> List[np.ndarray]:
        torch = self._torch
        assert self.input_name is not None
        with self._lock:
            tensor = self.inputs[self.input_name]
            src = np.ascontiguousarray(blob, dtype=self._np_dtypes[self.input_name])
            tensor.copy_(torch.from_numpy(src).to(device=tensor.device))
            stream = int(torch.cuda.current_stream().cuda_stream)
            ok = self.context.execute_async_v2(bindings=self.binding_ptrs, stream_handle=stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v2 failed")
            torch.cuda.synchronize()
            return [t.detach().cpu().numpy().copy() for _, t in self.outputs]


def _preprocess_bgr(bgr: np.ndarray, input_hw: Tuple[int, int]) -> Tuple[np.ndarray, Tuple[float, int, int]]:
    h, w = bgr.shape[:2]
    in_h, in_w = input_hw
    scale = min(float(in_w) / float(w), float(in_h) / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = bgr if (nw == w and nh == h) else cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (in_w - nw) // 2, (in_h - nh) // 2
    if dw == 0 and dh == 0 and nw == in_w and nh == in_h:
        canvas = resized
    else:
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        canvas[dh:dh + nh, dw:dw + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    blob = np.transpose(rgb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
    return blob, (scale, dw, dh)


def _decode_yolo_seg(
    outputs: List[np.ndarray],
    conf_threshold: float,
    class_by_index: Dict[int, str],
    orig_wh: Tuple[int, int],
    pad: Tuple[float, int, int],
    iou_threshold: float = 0.45,
) -> List[Dict[str, object]]:
    """Decode Ultralytics YOLO-seg outputs [1, 4+nc+nm, N] with class-agnostic NMS."""
    if not outputs:
        return []
    # Find detection tensor [1, 4+nc+nm, N] (rank 3)
    det_out = None
    proto_out = None
    for arr in outputs:
        if arr.ndim == 3:
            det_out = arr
        elif arr.ndim == 4:
            proto_out = arr
    if det_out is None:
        return []

    preds = det_out[0].T  # (N, 4 + nc + nm)
    nm = int(proto_out.shape[1]) if proto_out is not None else 32
    nc = preds.shape[1] - 4 - nm
    if nc <= 0:
        return []

    boxes_xywh = preds[:, :4]
    scores_all = preds[:, 4:4 + nc]
    cls_ids = np.argmax(scores_all, axis=1)
    scores = scores_all[np.arange(len(preds)), cls_ids]
    keep = scores >= float(conf_threshold)
    if not np.any(keep):
        return []

    boxes_xywh = boxes_xywh[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]

    xyxy = np.empty_like(boxes_xywh)
    xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
    xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
    xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5
    xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5

    # Class-agnostic NMS suppresses cross-class duplicate boxes on the same object
    indices = cv2.dnn.NMSBoxes(
        [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy],
        [float(s) for s in scores],
        float(conf_threshold),
        float(iou_threshold),
    )
    if len(indices) == 0:
        return []

    scale, dw, dh = pad
    ow, oh = orig_wh
    out: List[Dict[str, object]] = []
    for idx in np.asarray(indices).flatten():
        cls_name = class_by_index.get(int(cls_ids[idx]))
        if cls_name is None:
            continue
        x0 = float(np.clip((xyxy[idx, 0] - dw) / scale, 0.0, ow))
        y0 = float(np.clip((xyxy[idx, 1] - dh) / scale, 0.0, oh))
        x1 = float(np.clip((xyxy[idx, 2] - dw) / scale, 0.0, ow))
        y1 = float(np.clip((xyxy[idx, 3] - dh) / scale, 0.0, oh))
        if x1 <= x0 or y1 <= y0:
            continue
        out.append({
            "object_class": cls_name,
            "score": round(float(scores[idx]), 4),
            "x_min": round(x0, 1),
            "y_min": round(y0, 1),
            "x_max": round(x1, 1),
            "y_max": round(y1, 1),
        })
    return out


class _MockRunner:
    input_hw = (480, 640)

    def infer_bgr(self, bgr: np.ndarray, conf: float) -> List[Dict[str, object]]:
        h, w = bgr.shape[:2]
        if conf > 0.95:
            return []
        return [{
            "object_class": "screwdriver",
            "score": 0.91,
            "x_min": round(w * 0.35, 1),
            "y_min": round(h * 0.55, 1),
            "x_max": round(w * 0.55, 1),
            "y_max": round(h * 0.80, 1),
        }]


def _make_handler(runner, model_label: str, default_conf: float):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if urlparse(self.path).path == "/health":
                self._send_json(200, {
                    "ok": True,
                    "model": model_label,
                    "input_hw": list(runner.input_hw),
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/infer":
                self._send_json(404, {"error": "not found"})
                return
            qs = parse_qs(parsed.query)
            try:
                conf = float(qs.get("conf", [default_conf])[0])
            except Exception:
                conf = default_conf
            ln = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(ln) if ln > 0 else b""
            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size > 0 else None
            if bgr is None:
                self._send_json(400, {"error": "invalid image payload"})
                return
            h, w = bgr.shape[:2]
            t0 = time.monotonic()
            if isinstance(runner, _MockRunner):
                dets = runner.infer_bgr(bgr, conf)
            else:
                blob, pad = _preprocess_bgr(bgr, runner.input_hw)
                outs = runner.infer_raw(blob)
                dets = _decode_yolo_seg(outs, conf, CLASS_NAMES, (w, h), pad)
            dt_ms = (time.monotonic() - t0) * 1000.0
            self._send_json(200, {
                "model": model_label,
                "inference_ms": round(dt_ms, 2),
                "image_width": w,
                "image_height": h,
                "detections": dets,
            })

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Jetson TensorRT 8.5 FP16 YOLO-seg HTTP server")
    ap.add_argument("--engine", default="/home/agilex/numbat_models/yolo26n-seg-opt_480x640_fp16.engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8895)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--mock", action="store_true", help="Run mock detector for local testing")
    args = ap.parse_args()

    if args.mock:
        runner = _MockRunner()
        label = "yolo26n-seg-mock"
    else:
        runner = _TrtYoloRunner(args.engine)
        label = f"yolo26n-seg-trt-fp16 ({runner.input_hw[0]}x{runner.input_hw[1]})"

    srv = ThreadingHTTPServer((args.host, args.port), _make_handler(runner, label, args.conf))
    print(f"jetson_yolo_trt_server listening on {args.host}:{args.port} ({label})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
