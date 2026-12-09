# #40 — Dry-run YOLO-seg training + TensorRT export on public data

| Field | Value |
|---|---|
| Issue | #40 |
| PR | see PR (`Closes #40`) |
| Author(s) | Nazar |
| Date | 2026-12-09 |
| Status | final |

## Report

**Goal / acceptance:** Validate training, ONNX export (with embedded normalisation), PyTorch-vs-ONNX numerical parity, Jetson TensorRT FP16 engine build path, and laptop latency via `numbat_bench` (`#7`) for the nano segmentation candidates in `config/models.yaml` (`yolo11n-seg`, `yolo26n-seg`).
**Result:** **pass** — Both `yolo11n-seg` (`2.87M` params, `9.8` GFLOPs fused) and `yolo26n-seg` (`2.72M` params, `9.3` GFLOPs fused) trained for 2 epochs on `coco8-seg`, exported to ONNX (opset 17) with in-graph `Div(input, 255.0)` normalisation, passed `onnx.checker.check_model`, matched PyTorch `model.model` outputs with cosine similarity `≥ 0.999999999997`, and completed `numbat_bench` 100-run laptop CPU benchmarks (`p50 = 317.5 ms` vs `313.5 ms`).

### What we did
- Added [`perception/numbat_perception/train_export.py`](../perception/numbat_perception/train_export.py): config-driven candidate listing (`list_candidates`), 2-epoch dry-run training (`dry_run_train`), ONNX opset-17 export with embedded `/255.0` graph input node (`embed_uint8_norm_in_onnx`), PyTorch-vs-ONNX Runtime parity check (`verify_onnx_vs_pytorch`), and Jetson `trtexec --fp16` command builder (`build_trt_command`). All ML imports remain lazy so CI without `torch`/`ultralytics`/`onnx` passes.
- Added [`perception/numbat_perception/yolo_bench.py`](../perception/numbat_perception/yolo_bench.py) (`YoloOnnxPlugin` for `numbat_bench`) and [`tools/build_trt_engine.sh`](../tools/build_trt_engine.sh) for building FP16 `.engine` files on the Jetson (`trtexec --fp16 --memPoolSize=workspace:1024M`).
- Added CPU-only unit tests in [`perception/tests/test_train_export.py`](../perception/tests/test_train_export.py).
- Ran `python -m numbat_perception.train_export run --config-dir config --candidates yolo11n-seg yolo26n-seg --data datasets/coco8-seg.yaml --epochs 2 --batch 2 --imgsz 640 --embed-norm --out outputs/40-dry-run`.
- Benchmarked both exported `.onnx` models on laptop CPU via `numbat_bench` (`--warmup 10 --runs 100`).

### Trials

#### 1. Dry-run training & ONNX export (`coco8-seg`, 2 epochs, batch 2, `640×640`, CPU)

| # | Model | Role | Train time (s) | Peak VRAM (MB) | ONNX size (MiB) | Output shapes | ONNX SHA-256 (prefix) |
|---|---|---|---:|---:|---:|---|---|
| 1 | `yolo11n-seg` | `baseline` | `19.489` | `0.0` (CPU) | `11.177` | `(1, 116, 8400)`, `(1, 32, 160, 160)` | `610d60243b8feb6d` |
| 2 | `yolo26n-seg` | `candidate` | `16.910` | `0.0` (CPU) | `10.636` | `(1, 116, 8400)`, `(1, 32, 160, 160)` | `7cdc5fffbc21fc52` |

- Both models export with input `images_raw_0_255` (`[1, 3, 640, 640]`, `float32` in `[0, 255]`) and identical dual-tensor output layouts (`(1, 116, 8400)` + `(1, 32, 160, 160)`), confirming direct compatibility with `numbat_yolo_seg` (`_decode_onnx_seg`).

#### 2. PyTorch vs. ONNX Runtime numerical parity (`[1, 3, 640, 640]` synthetic RGB, CPU)

| # | Model | Tensor | Shape | Max abs diff | Mean abs diff | Cosine similarity |
|---|---|---|---:|---:|---:|---:|
| 1 | `yolo11n-seg` | `det` (`[0]`) | `(1, 116, 8400)` | `9.460e-4` | `1.466e-6` | `0.999999999999957` |
| 2 | `yolo11n-seg` | `proto` (`[1]`) | `(1, 32, 160, 160)` | `1.407e-5` | `9.865e-7` | `0.999999999998744` |
| 3 | `yolo26n-seg` | `det` (`[0]`) | `(1, 116, 8400)` | `1.526e-3` | `1.838e-6` | `0.999999999999948` |
| 4 | `yolo26n-seg` | `proto` (`[1]`) | `(1, 32, 160, 160)` | `2.527e-5` | `7.808e-7` | `0.999999999997564` |

#### 3. Laptop CPU latency via `numbat_bench` (`onnxruntime 1.32.0` `CPUExecutionProvider`, `n = 100`, warmup `10`)

| # | Model | Load (s) | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Achieved Hz |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `yolo11n-seg` | `0.352` | `317.500` | `412.631` | `473.848` | `483.844` | `3.29` |
| 2 | `yolo26n-seg` | `0.394` | `313.481` | `404.093` | `438.829` | `448.961` | `3.30` |

- Note: Jetson TensorRT FP16 compilation (`tools/build_trt_engine.sh`) is scripted and ready to run on the target Jetson Orin Nano (`#45` / lab session) because `trtexec` must compile the `.engine` on the target GPU.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Ultralytics `requests` download hit Windows `SSLCertVerificationError` | Missing corporate/OS root CA in Python `certifi` bundle | Downloaded `yolo11n-seg.pt`, `yolo26n-seg.pt`, and `coco8-seg.zip` via Windows `curl.exe` into gitignored `datasets/` |
| First dry-run wrote `best.pt` under Ultralytics global `runs_dir` instead of `outputs/40-dry-run/` | Relative `project=` path passed to `model.train()` was joined with global `SETTINGS['runs_dir']` | Resolved `output_dir = Path(output_dir).resolve()` and read `model.trainer.save_dir` in `dry_run_train()` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Embed `Div(input, 255.0)` inside the ONNX graph (`images_raw_0_255`) | Normalize `[0, 1]` outside the ONNX/TRT model in every runtime | Keeps `[0, 255]` normalisation identical across ONNX Runtime and TensorRT FP16 without code duplication; cosine similarity vs PyTorch `≥ 0.999999999997` | — |
| Keep `.pt` and `.onnx` binaries out of git (`outputs/40-dry-run/`, `.gitignore`) | Commit 10–11 MiB ONNX binaries | Matches `.gitignore` policy; export is reproducible via `numbat_perception.train_export` and SHA-256 hashes are recorded above | — |

### Adjustments
- No `config/*.yaml` or `context/*.md` values were changed.

### Evidence
- `yolo11n-seg` latency plot & raw benchmark: ![yolo11n-seg latency](assets/40/yolo11n-seg/latency.png) ([result.json](assets/40/yolo11n-seg/result.json), [latencies.csv](assets/40/yolo11n-seg/latencies.csv))
- `yolo26n-seg` latency plot & raw benchmark: ![yolo26n-seg latency](assets/40/yolo26n-seg/latency.png) ([result.json](assets/40/yolo26n-seg/result.json), [latencies.csv](assets/40/yolo26n-seg/latencies.csv))
- External gitignored artifacts (local workstation): `outputs/40-dry-run/dry_run_summary.json`, `outputs/40-dry-run/yolo11n-seg/yolo11n-seg.onnx` (`sha256: 610d60243b8feb6d857997c4343e529b46749c85960e632cace6c17b5ac88594`), `outputs/40-dry-run/yolo26n-seg/yolo26n-seg.onnx` (`sha256: 7cdc5fffbc21fc52f14cf2398e5632ac4036b024a8f09874d2772990fc3b0c95`).
- Unit tests: `PYTHONPATH=perception;config;bench pytest perception/tests bench/tests config/tests -q` → `100 passed, 2 skipped`.
- Measurement setup: 13th Gen Intel Core i7-13700H (laptop CPU, no NVIDIA GPU), Windows 11, Python `3.12.4`, `torch 2.7.0+cpu`, `ultralytics 8.4.231`, `onnx 1.23.2`, `onnxruntime 1.32.0`, `numpy 1.26.4`, git base `9d7baa4`.

### Report-ready summary
Both nano segmentation candidates from `config/models.yaml` (`yolo11n-seg` baseline and `yolo26n-seg` candidate) completed 2-epoch dry-run training on `coco8-seg` and exported to ONNX (opset 17, `11.177 MiB` and `10.636 MiB`) with embedded `Div(input, 255.0)` normalisation. Both ONNX models matched PyTorch `model.model` outputs on identical `640×640` inputs with cosine similarity `≥ 0.999999999997` and produced identical `(1, 116, 8400)` + `(1, 32, 160, 160)` output layouts compatible with `numbat_yolo_seg`. On laptop CPU (`onnxruntime 1.32.0`, 100 runs, 10 warmups), `numbat_bench` measured `p50 = 317.5 ms` (`p95 = 412.6 ms`, `3.29 Hz`) for `yolo11n-seg` and `p50 = 313.5 ms` (`p95 = 404.1 ms`, `3.30 Hz`) for `yolo26n-seg`, and `tools/build_trt_engine.sh` is ready to compile TensorRT FP16 engines on the Jetson once `#45` trains on own data.

### Follow-ups
- `#45` — Train candidates on own `#43`/`#44` data, run `tools/build_trt_engine.sh` on Jetson Orin Nano for TensorRT FP16 latency, and select `perception.selected` in `config/models.yaml`.
