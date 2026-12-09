"""Dry-run YOLO-seg training, ONNX export with embedded normalization, and TRT command helper (#40).

All ML frameworks (``torch``, ``ultralytics``, ``onnx``, ``onnxruntime``) are
imported lazily inside functions so CPU-only CI environments without ML
dependencies can import this module and run unit tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from numbat_config import load_config


def list_candidates(
    config_dir: Path,
    roles: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Return perception model candidates from ``config/models.yaml`` with resolved weights."""
    cfg = load_config(config_dir)
    perception = cfg.models["perception"]
    input_px = int(perception["input_px"])
    out: list[dict[str, Any]] = []
    for entry in perception["candidates"]:
        role = entry.get("role", "")
        if roles is not None and role not in roles:
            continue
        weights = entry.get("weights", "TBD")
        resolved_weights = f"{entry['name']}.pt" if weights == "TBD" else str(weights)
        out.append({
            "name": entry["name"],
            "role": role,
            "weights": resolved_weights,
            "weights_configured": weights != "TBD",
            "input_px": input_px,
            "params_m": entry.get("params_m"),
            "gflops": entry.get("gflops"),
        })
    return out


def compare_outputs(
    pt_outputs: list[np.ndarray],
    ort_outputs: list[np.ndarray],
) -> list[dict[str, Any]]:
    """Compare PyTorch vs ONNX Runtime output tensors elementwise and by cosine similarity."""
    if len(pt_outputs) != len(ort_outputs):
        raise ValueError(f"Output count mismatch: {len(pt_outputs)} vs {len(ort_outputs)}")
    metrics: list[dict[str, Any]] = []
    for idx, (pt_arr, ort_arr) in enumerate(zip(pt_outputs, ort_outputs)):
        a = np.asarray(pt_arr, dtype=np.float64)
        b = np.asarray(ort_arr, dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(f"Output[{idx}] shape mismatch: {a.shape} vs {b.shape}")
        diff = np.abs(a - b)
        a_flat = a.ravel()
        b_flat = b.ravel()
        denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
        cos_sim = float(np.dot(a_flat, b_flat) / denom) if denom > 0.0 else (1.0 if np.allclose(a, b) else 0.0)
        metrics.append({
            "index": idx,
            "shape": list(a.shape),
            "max_abs_diff": float(diff.max()) if diff.size else 0.0,
            "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
            "cosine_similarity": cos_sim,
        })
    return metrics


def embed_uint8_norm_in_onnx(onnx_path: Path) -> None:
    """Prepend ``Div(input, 255.0)`` to an ONNX graph so inputs in ``[0, 255]`` normalize in-graph."""
    import onnx  # noqa: PLC0415
    from onnx import TensorProto, helper  # noqa: PLC0415

    model = onnx.load(str(onnx_path))
    graph = model.graph
    if not graph.input:
        raise ValueError(f"ONNX model {onnx_path} has no graph inputs")

    orig_input = graph.input[0]
    orig_name = orig_input.name
    raw_name = f"{orig_name}_raw_0_255"
    scale_name = "numbat_norm_scale_255"

    # Rewire every consumer of orig_name to read normalized orig_name, while graph input becomes raw_name.
    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp == orig_name:
                node.input[i] = f"{orig_name}_norm_0_1"

    orig_input.name = raw_name
    scale_tensor = helper.make_tensor(scale_name, TensorProto.FLOAT, [1, 1, 1, 1], [255.0])
    div_node = helper.make_node(
        "Div",
        inputs=[raw_name, scale_name],
        outputs=[f"{orig_name}_norm_0_1"],
        name="numbat_uint8_norm",
    )
    graph.initializer.append(scale_tensor)
    graph.node.insert(0, div_node)

    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dry_run_train(
    weights: str,
    data_yaml: str,
    output_dir: Path,
    *,
    imgsz: int = 640,
    epochs: int = 2,
    batch: int = 2,
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Run a short Ultralytics YOLO-seg training run and return checkpoint metadata."""
    import torch  # noqa: PLC0415
    from ultralytics import YOLO  # noqa: PLC0415

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model = YOLO(weights, task="segment")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=seed,
        project=str(output_dir),
        name="train",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    elapsed_s = time.perf_counter() - t0
    save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", output_dir / "train"))
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    ckpt = best_pt if best_pt.exists() else last_pt
    if not ckpt.exists():
        raise FileNotFoundError(f"Expected trained checkpoint under {save_dir / 'weights'}")

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if torch.cuda.is_available() and device != "cpu"
        else 0.0
    )
    return {
        "weights_pt": str(ckpt),
        "train_time_s": round(elapsed_s, 3),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "peak_vram_mb": round(peak_vram_mb, 2),
    }


def export_onnx(
    weights_pt: Path,
    *,
    imgsz: int = 640,
    opset: int = 17,
    simplify: bool = False,
    embed_norm: bool = True,
) -> dict[str, Any]:
    """Export a trained ``.pt`` YOLO-seg checkpoint to ONNX, optionally embedding ``/255`` normalization."""
    from ultralytics import YOLO  # noqa: PLC0415

    weights_pt = Path(weights_pt)
    model = YOLO(str(weights_pt), task="segment")
    exported = Path(model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        half=False,
        dynamic=False,
    ))
    if embed_norm:
        embed_uint8_norm_in_onnx(exported)

    return {
        "onnx_path": str(exported),
        "size_mib": round(exported.stat().st_size / (1024 * 1024), 3),
        "sha256": _sha256_file(exported),
        "norm_embedded": embed_norm,
        "opset": opset,
    }


def _to_numpy_outputs(raw: Any) -> list[np.ndarray]:
    import torch  # noqa: PLC0415

    tensors: list[np.ndarray] = []

    def _walk(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            tensors.append(item.detach().cpu().numpy())
        elif isinstance(item, (list, tuple)):
            for sub in item:
                _walk(sub)

    _walk(raw)
    return tensors


def verify_onnx_vs_pytorch(
    weights_pt: Path,
    onnx_path: Path,
    *,
    imgsz: int = 640,
    seed: int = 0,
    norm_embedded: bool = True,
) -> dict[str, Any]:
    """Compare PyTorch ``model.model`` forward outputs against ONNX Runtime on identical input."""
    import onnxruntime as ort  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from ultralytics import YOLO  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    rgb_u8 = rng.integers(0, 256, size=(1, 3, imgsz, imgsz), dtype=np.uint8)
    pt_in = torch.from_numpy(rgb_u8.astype(np.float32) / 255.0)
    ort_in = rgb_u8.astype(np.float32) if norm_embedded else (rgb_u8.astype(np.float32) / 255.0)

    yolo = YOLO(str(weights_pt), task="segment")
    net = yolo.model.eval().cpu()
    with torch.no_grad():
        pt_raw = net(pt_in)
    pt_outs = _to_numpy_outputs(pt_raw)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ort_outs = [np.asarray(o) for o in sess.run(None, {input_name: ort_in})]

    # Match PyTorch outputs by exact shape if PyTorch returned extra training head lists.
    if len(pt_outs) != len(ort_outs):
        matched: list[np.ndarray] = []
        used: set[int] = set()
        for ort_arr in ort_outs:
            found = None
            for i, pt_arr in enumerate(pt_outs):
                if i not in used and pt_arr.shape == ort_arr.shape:
                    found = pt_arr
                    used.add(i)
                    break
            if found is None:
                raise ValueError(
                    f"Could not match ONNX output shape {ort_arr.shape} against PyTorch {[p.shape for p in pt_outs]}"
                )
            matched.append(found)
        pt_outs = matched

    return {
        "input_name": input_name,
        "input_shape": list(ort_in.shape),
        "norm_embedded": norm_embedded,
        "outputs": compare_outputs(pt_outs, ort_outs),
    }


def build_trt_command(
    onnx_path: Path,
    engine_path: Path,
    *,
    fp16: bool = True,
    workspace_mib: int = 1024,
) -> list[str]:
    """Build the Jetson ``trtexec`` command line to compile an ONNX model to TensorRT."""
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--memPoolSize=workspace:{int(workspace_mib)}M",
    ]
    if fp16:
        cmd.append("--fp16")
    return cmd


def run_candidates(
    config_dir: Path,
    candidate_names: list[str],
    data_yaml: str,
    output_dir: Path,
    *,
    epochs: int = 2,
    batch: int = 2,
    imgsz: int | None = None,
    device: str = "cpu",
    opset: int = 17,
    embed_norm: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Train, export to ONNX, and verify ONNX-vs-PyTorch parity for named candidates."""
    available = {c["name"]: c for c in list_candidates(config_dir)}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for name in candidate_names:
        if name not in available:
            raise KeyError(f"Unknown candidate {name!r}; available: {sorted(available)}")
        cand = available[name]
        px = int(imgsz or cand["input_px"])
        cand_dir = output_dir / name
        train_info = dry_run_train(
            cand["weights"],
            data_yaml,
            cand_dir,
            imgsz=px,
            epochs=epochs,
            batch=batch,
            device=device,
            seed=seed,
        )
        ckpt_path = Path(train_info["weights_pt"])
        export_info = export_onnx(
            ckpt_path,
            imgsz=px,
            opset=opset,
            embed_norm=embed_norm,
        )
        onnx_path = Path(export_info["onnx_path"])
        target_onnx = cand_dir / f"{name}.onnx"
        if onnx_path != target_onnx:
            onnx_path.replace(target_onnx)
            export_info["onnx_path"] = str(target_onnx)
            onnx_path = target_onnx

        parity = verify_onnx_vs_pytorch(
            ckpt_path,
            onnx_path,
            imgsz=px,
            seed=seed,
            norm_embedded=embed_norm,
        )
        trt_cmd = build_trt_command(onnx_path, cand_dir / f"{name}_fp16.engine", fp16=True)
        results.append({
            "name": name,
            "role": cand["role"],
            "weights_source": cand["weights"],
            "train": train_info,
            "export": export_info,
            "parity": parity,
            "trt_command": " ".join(trt_cmd),
        })

    summary = {"data_yaml": data_yaml, "candidates": results}
    (output_dir / "dry_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dry-run YOLO-seg training and ONNX/TRT export (#40)")
    sub = parser.add_subparsers(dest="command", required=True)

    ls_p = sub.add_parser("list", help="List perception candidates from config/models.yaml")
    ls_p.add_argument("--config-dir", type=Path, default=Path("config"))

    run_p = sub.add_parser("run", help="Train, export ONNX, and verify PyTorch parity")
    run_p.add_argument("--config-dir", type=Path, default=Path("config"))
    run_p.add_argument("--candidates", nargs="+", default=["yolo11n-seg", "yolo26n-seg"])
    run_p.add_argument("--data", default="coco8-seg.yaml")
    run_p.add_argument("--epochs", type=int, default=2)
    run_p.add_argument("--batch", type=int, default=2)
    run_p.add_argument("--imgsz", type=int, default=None)
    run_p.add_argument("--device", default="cpu")
    run_p.add_argument("--opset", type=int, default=17)
    run_p.add_argument("--embed-norm", action="store_true")
    run_p.add_argument("--out", type=Path, default=Path("outputs/40-dry-run"))

    trt_p = sub.add_parser("trt-cmd", help="Print the Jetson trtexec FP16 conversion command")
    trt_p.add_argument("onnx", type=Path)
    trt_p.add_argument("engine", type=Path)
    trt_p.add_argument("--workspace-mib", type=int, default=1024)

    args = parser.parse_args(argv)
    if args.command == "list":
        print(json.dumps(list_candidates(args.config_dir), indent=2))
    elif args.command == "run":
        summary = run_candidates(
            args.config_dir,
            args.candidates,
            args.data,
            args.out,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            opset=args.opset,
            embed_norm=args.embed_norm,
        )
        print(json.dumps(summary, indent=2))
    else:
        print(" ".join(build_trt_command(args.onnx, args.engine, workspace_mib=args.workspace_mib)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
