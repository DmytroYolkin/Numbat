# #63 — Multi-model pick VLA training, export, and optimization suite

| Field | Value |
|---|---|
| Issue | #63 |
| PR | TBD |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-13 |
| Status | interim |

## Report

**Goal / acceptance:** VLA-01..VLA-07, SYS-01, SYS-03, G-04..G-08, DEC-010, DEC-019, DEC-020 (covers #63 plus optimization and deployment wiring for #23, #59, #64, #65, #76-#83). Deliver split-safe kinesthetic dataset QA/export, multi-model pick training (`smolvla_1cam`, `smolvla_2cam`, class-conditioned `act`, and `xvla` with aggressive INT4/INT8 quantization for Jetson 8 GB), Jetson TensorRT 8.5 static opset-17 ONNX export + `PolicyServer` wrappers, real-checkpoint PTQ/pruning/KD/knob-sweep tools, and paired blind A/B evaluation tooling, all verified end-to-end on synthetic kinesthetic demos before real robot collection finishes.
**Result:** partial (interim — full software stack including NF4 QLoRA across all 3 LoRA models, 102 pure-Python tests, 121 VLA tests, and RTX 4070 end-to-end synthetic GPU pipeline passed; real-demo training accuracy and Jetson Orin Nano hardware benchmarks + live 20-trial A/B runs remain gated on finishing Friday kinesthetic pick collection and copying datasets off the robot).

### What we did
- **Dataset QA and split-safe export (`vla/recording/qa_demos.py`, `vla/recording/export.py`):**
  - Added kinesthetic demo auditor supporting both canonical `config/specimens.yaml` IDs (`glue_stick_01`, `small_block_01`, ...) and `kinesthetic_rec.py` shorthands (`glue_stick` `big`/`small`, `cube` `purple`/`cyan`/`wood`, `eraser` `green`/`purple`/`pink`, `screwdriver` `big`/`small`).
  - Enforced `G-08` / `DEC-019` test-specimen leakage detection (flagging definite test specimens such as `cube`/`purple`, `eraser`/`pink`, `glue_stick_02`, and ambiguous shorthands such as `glue_stick`/`small` so they are never mixed into training).
  - Added deterministic `dataset_sha256` manifest (`numbat-manifest.json`), `export_train_val_splits()`, optional leading-idle-frame trimming (`--trim-idle-rad`), 1-cam (`wrist`) vs 2-cam (`base,wrist`) camera selection, and class-only instruction normalization (`"pick up the cube"` -> `"pick up the small block"`).
- **Multi-model pick training, offline eval, and prompt probe (`vla/train/train_models.py`, `vla/train/eval_offline.py`, `vla/train/prompt_probe.py`, `vla/train/export_check.py`, `vla/train/train_pick_suite.sh`):**
  - Implemented unified training presets for `smolvla_1cam` (wrist only), `smolvla_2cam` (base + wrist), `act` / `act_1cam` / `act_2cam` (with automatic normalized class one-hot state conditioning via `prepare_class_conditioned_dataset`), and `xvla` (`lerobot/xvla-base`, `action_mode=auto`, frozen VLM, `tokenizer_max_length=64`, LoRA r=16, bf16, and `--quantize-xvla-bits 4|8` handoff), plus pure-PyTorch 4-bit NF4/INT4 QLoRA (`vla/train/train_qlora.py`, wired via `--qlora` in `train_models.py`, zero lockfile changes).
  - Implemented `eval_offline.py` reporting `finite_all`, joint RMSE/MAE/max-abs (deg/rad), gripper MAE/binary acc, horizon steps (0/9/24/49), and per-class / per-specimen tables across SmolVLA, ACT, and X-VLA checkpoints.
  - Implemented `prompt_probe.py` to rank pick prompts on stack alignment (`config/objects.yaml`), SmolVLM2 tokenization, text embedding separation, and zero-shot SmolVLA action delta.
- **Jetson TensorRT 8.5 export and `PolicyServer` runtime (`vla/env/export_smolvla_onnx.py`, `vla/env/export_act_onnx.py`, `vla/policy/numbat_vla_policy/smolvla_trt.py`, `ros2_ws/src/numbat_bringup/numbat_bringup/layers.py`):**
  - Upgraded `export_smolvla_onnx.py` to export fine-tuned 1-cam/2-cam/3-cam 7-DoF checkpoints to static opset-17 ONNX graphs (`vision_encoder.onnx`, `vlm_prefix.onnx`, `denoise_step.onnx`), state/action affine transforms, pre-tokenized `prompts.json` (DEC-020 zero-tokenizer Jetson runtime), and `build_trt_engines.sh`.
  - Added `export_act_onnx.py` for static opset-17 `act_policy.onnx` export with ONNX Runtime parity check and TensorRT build script.
  - Added `SmolVlaTrtPolicy` and `ActTrtPolicy` (`vla/policy/numbat_vla_policy/smolvla_trt.py`) with strictly stdlib + NumPy top-level imports (SYS-03), Python 3.8.10 + 3.12+ compatibility, pure-NumPy 512x512 preprocessing, `PromptTable` with synonym fallback, `DoneDetector` reading `carry_pose_deg` from `config/robot.yaml`, and `trt`/`onnx`/`callable` backends.
  - Exposed optional `use_base_image` and `request_ahead_s` launch arguments in `numbat_bringup/layers.py` for 1-cam vs 2-cam and async prefetch sweeps.
- **Real-checkpoint optimization and assignment suite (`vla/optimize/int8_ptq.py`, `ffn_prune.py`, `distill.py`, `knob_sweep.py`, `run_assignment_suite.py`):**
  - Upgraded `int8_ptq.py` with real-checkpoint mixed-precision INT8 PTQ + groupwise W4A16 packed INT4 (`WeightOnlyInt4Linear`, `group_size=128`), `trt_int8_scales.json` calibration export, and zero-silent-fallback checks.
  - Upgraded `ffn_prune.py` with ACT (`linear1`/`linear2`), SmolVLA SwiGLU (`gate_proj`/`up_proj`/`down_proj`), and X-VLA FFN block discovery, median-floored iterative water-filling ratio allocation, 8-aligned physical pruning, and low-LR recovery fine-tuning.
  - Upgraded `distill.py` with real teacher -> pruned-student action + feature KD compared against a matched no-KD baseline.
  - Upgraded `knob_sweep.py` with real-checkpoint flow-step (10/5/3) drift and `numbat_bench` latency/async-prefetch sweeps.
  - Added `run_assignment_suite.py` to aggregate results into the exact `docs/optimization-protocol.md` §5 table, emit `jetson_bench_variants.sh` (`>=10` warmup, `>=100` timed runs, `tegrastats`), and generate/score paired blind 20-trial A/B sheets with Wilson 95% CIs.

### Trials

#### Prompt probe on pinned `lerobot/smolvla_base` (RTX 4070)
| # | Glue Stick Prompt | Small Block Prompt | Stack Align | Zero Edits | Total Tokens | Emb Cos Sim | Action L2 Delta | Action Max Delta | Composite |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `grab the glue stick` | `pick up the small block` | 0.82 | No | 9 | 0.0922 | 3.9063 | 0.5266 | 0.9038 |
| 2 | `pick up the glue stick` | `pick up the small block` | 1.00 | Yes | 10 | 0.5651 | 2.6408 | 0.4818 | **0.8733** |
| 3 | `pick up the glue stick` | `pick up the block` | 0.82 | No | 9 | 0.6360 | 1.3623 | 0.2987 | 0.7162 |
| 4 | `pick up the glue stick` | `pick up the cube` | 0.60 | No | 9 | 0.6946 | 1.5836 | 0.2058 | 0.5913 |

#### End-to-end synthetic GPU smoke verification (RTX 4070 Laptop GPU, 8188 MiB VRAM)
| # | Pipeline / Variant | Setup | Measured Result | Observation |
|---|---|---|---|---|
| 1 | Dataset QA + split export | 12 synthetic kinesthetic episodes (8 train, 4 val, 20 frames) | 0 invalid, 1-cam & 2-cam LeRobot v3 exported + SHA-256 manifest | Clean train/val split isolation |
| 2 | `act` train + eval + ONNX | 51.6M params, 15 steps, batch 4, cuda | 7.85 steps/s; `finite_all=True`; `act_policy.onnx` 130.82 MB; ORT vs Torch max diff `1.34e-6` | Exact ONNX parity |
| 3 | `smolvla_1cam` & `smolvla_2cam` train + merge + eval | 450.0M (743K LoRA r=16), 10 steps, batch 4, bf16, cuda | ~1.6 steps/s; both merged & reloaded; `finite_all=True` on val split | Fits 8 GB VRAM cleanly |
| 4 | SmolVLA static ONNX + `PolicyServer` ORT check | `onnx-smolvla-1cam-fast` (`num_cams=1`, `empty_cameras=0`) & `onnx-smolvla-2cam` (`num_cams=3`, `empty_cameras=1`) + `onnx-act` | All 3 wrappers (`SmolVlaTrtPolicy`, `ActTrtPolicy`) loaded ONNX + `prompts.json` with zero torch/lerobot and returned finite `[50, 6]` + `[50]` chunks | Ready for Jetson `trtexec` build |
| 5 | `xvla` train + merge + eval | 879.5M (16.1M LoRA r=16), 5 steps, batch 2, bf16, `tokenizer_max_length=64`, cuda | Fits 8 GB VRAM (~0.8 s/step warm); merged 1681.4 MB bf16; state shape auto-declared `[8]->[7]`; `finite_all=True` | Full 879.5M architecture verified on laptop GPU |
| 6 | Mixed-precision PTQ (`int8_ptq.py`) | ACT INT8 / SmolVLA INT8 / SmolVLA W4A16-INT4 / X-VLA INT8 / X-VLA W4A16-INT4 (all `0` silent fallbacks) | ACT INT8: `83.4->52.8 MiB`, cos `0.99996`; SmolVLA INT8: `858.4->523.1 MiB` (`1.64x`), cos `0.99990`; SmolVLA INT4: `858.4->360.1 MiB` (`2.38x`), cos `0.9870`; X-VLA INT8: `1776.7->1022.2 MiB` (`1.74x`), cos `0.9986`; X-VLA INT4: `1776.7->655.2 MiB` (`556.4 MiB` actual buffers, `2.71x`), cos `0.8385` | W4A16 INT4 shrinks X-VLA below SmolVLA FP16 for Jetson 8 GB |
| 7 | Structured FFN pruning + recovery (`ffn_prune.py`) | ACT (5 active FFN blocks) & SmolVLA (44 FFN blocks), water-filled 8-aligned pruning + low-LR recovery | ACT 20%: `51.58M->48.31M` (`-6.34%`), `80.05%` MSE recovered, GPU p50 `21.29->17.31 ms` (`1.23x`); SmolVLA 20%: `450.05M->397.45M` (`-11.69%`, `-100.3 MiB`), `89.30%` MSE recovered (`0.497->0.053`, eval `0.421->0.073`) | Adaptive water-filling hits target budget across 44 layers |
| 8 | Teacher-student KD vs matched no-KD (`distill.py`) | ACT teacher (51.58M) -> 20%-pruned student (48.31M), 10 steps, action + `action_head:input` feature KD | KD val MSE `0.01642` vs matched no-KD `0.04868` (`2.96x` lower MSE) | Confirmed on real pruned checkpoint |
| 9 | Inference knob sweep (`knob_sweep.py`) | Merged SmolVLA, flow steps 10 / 5 / 3, 1-cam vs 2-cam, chunk 50/25, async 0/0.5/0.7 | Flow 5: cos `0.99950`, MSE `0.00201`; Flow 3: cos `0.99674`, MSE `0.01382`, eager GPU p50 `948.9->403.9 ms` (`2.35x`); async `>=0.5` removes inter-chunk stall (`0.0 ms` stall) | 5 flow steps is near-lossless |
| 10 | Pure-PyTorch NF4 QLoRA (`train_qlora.py`, `g=64`, double quant) | `smolvla_1cam` (15 steps, bs 4), `smolvla_2cam` (15 steps, bs 4), `xvla` (10 steps, bs 2), all `r=16`, `0` silent fallbacks | `smolvla_1cam/2cam`: linear `765.4->268.2 MiB` (`2.85x`), resident `365.8 MiB`, peak VRAM `1954/1956 MiB` vs `1932/1949 MiB` bf16 LoRA, merge cos `0.99996/0.99992`, `finite_all=True`; `xvla`: linear `1512.1->421.4 MiB` (`3.59x`), resident `618.0 MiB`, peak VRAM `4317.4` vs `4609.1 MiB` bf16 LoRA (`-291.7 MiB`), loss `0.328->0.0346`, merge cos `0.99953`, val RMSE `17.63 deg`, grip acc `74.0%` | High value on 879.5M X-VLA (VRAM + 4-bit adaptation); marginal training-VRAM benefit on 450M SmolVLA |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| `ModuleNotFoundError: No module named 'resource'` / missing `getrusage` on Windows | `vla/env/trt_smolvla_bench.py` and `vla/optimize/knob_sweep.py` assumed POSIX `resource` | Guarded `resource` import and `hasattr(resource, "getrusage")` with `psutil` fallback |
| `AttributeError: 'WeightOnlyInt8Linear' object has no attribute 'weight'` during ACT PTQ | `nn.MultiheadAttention.forward` reads `out_proj.weight` directly | Added `@property def weight` on `WeightOnlyInt8Linear` and `WeightOnlyInt4Linear` |
| `ModuleNotFoundError: No module named 'matplotlib'` inside `vla/env/train` | `vla/env/train/uv.lock` intentionally excludes `matplotlib` | Made `matplotlib` optional in `ffn_prune.py`, `distill.py`, and `knob_sweep.py` |
| `smolvla_1cam` ONNX exported with `num_cams=5` | `SmolVLAConfig.validate_features()` appends `empty_camera_*` into `input_features`, and `synthetic_batch` populated all visual keys | Pruned unused visual features on LoRA merge (`train_models.py`), filtered `empty_camera_*` in `extract_camera_metadata`, and added `--cameras` / `--empty-cameras` to `export_smolvla_onnx.py` |
| `RuntimeError: element 0 of tensors does not require grad` in ACT pruning recovery | ACT asserts `"action" in batch` under `use_vae and training`, and training-only `vae_encoder` FFN blocks had 0 inference sensitivity, absorbing all pruning budget | Ran `inner_model.eval()` inside `torch.enable_grad()` when `"action"` is absent, and excluded training-only `vae_encoder` blocks from `discover_ffn_blocks` |
| SmolVLA pruning recovery shape mismatch `[1, 50, 32]` vs `[1, 50, 7]` | `inner_model.sample_actions()` returns `max_action_dim=32` instead of unpadded `action_dim=7` | Unpadded `out[:, :, :action_dim]` in `predict_action_chunk_differentiable` |
| SmolVLA 44-block pruning cut only `0.94%` of params | A near-zero-sensitivity layer monopolized `1/sqrt(mse)` weight and starved active layers | Replaced single-pass rescaling in `choose_block_ratios` with median-floored iterative water-filling |
| `lerobot-train` rejected `--xvla-path=""` with `--peft.method_type=LORA` | LeRobot forbids PEFT when training from scratch without `--policy.path` | Emitted `--peft.*` only when `eff_policy_path` is non-empty; added `tokenizer_max_length=64` to X-VLA preset |
| `ModuleNotFoundError: No module named 'numbat_bench'` running `knob_sweep.py` directly from `vla/env/train` | `bench/` is a separate package outside `vla/env/train/uv.lock` | Added automatic `<repo>/bench` `sys.path` fallback in `knob_sweep.py` |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Keep `specimen_id` out of VLA prompts; pass class-only instructions (`"pick up the glue stick"`, `"pick up the small block"`) | Passing specimen colour/size in prompts | Deployment only sends class-level commands (`config/objects.yaml`); encoding colour/size would overfit training specimens and hurt generalization to held-out `test` specimens (`G-08`, `DEC-019`) | — (consistent with DEC-010, DEC-019) |
| Use consistent-verb `"pick up the glue stick"` + `"pick up the small block"` | `"pick up the cube"`, `"grab the glue stick"` | Highest consistent-verb prompt-probe score (`0.8733`), beats `"pick up the cube"` on embedding separation (`0.565` vs `0.695`) and zero-shot action delta (`2.64` vs `1.58`), zero config/parser edits; mixed verbs (`grab` vs `pick up`) risk conditioning on verb rather than object | — (consistent with DEC-010) |
| Train and compare both 1-cam wrist-only (`smolvla_1cam`) and 2-cam (`smolvla_2cam`), plus `act` and `xvla` (with W4A16 INT4 / INT8) | 2-cam SmolVLA only | New carry pose (`[9.9, -15, -56, -10, 4, -126.7]`) points wrist camera 98.5% straight down covering ~56x42 cm pick zone, avoids kinesthetic hand-in-base-cam artifacts, cuts Jetson TRT latency (~507 ms -> ~280-368 ms with 1-cam fast prefix), and satisfies #80 camera-count ablation | — |
| Keep `friday-pick-arc` clean at `b417d8b` and land VLA training/optimization suite on branch `63-vla-pick-training-suite` | Committing directly onto `friday-pick-arc` | Follows `CONTRIBUTING.md` (`one issue -> one branch`) while inheriting Nazar's kinesthetic recorder and updated `carry_pose_deg` | — |
| Use NF4 QLoRA primarily for `xvla` (879.5M) and standard bf16 LoRA + TensorRT INT8/FP16 for `smolvla_1cam`/`smolvla_2cam` (450M) | QLoRA on all models vs bf16 LoRA on all models | On 879.5M X-VLA, NF4 QLoRA saves `291.7 MiB` peak training VRAM, cuts resident model to `618 MiB` (`3.59x` linear compression), and adapts LoRA directly to 4-bit weights (`0.99953` merge cosine vs `0.8385` raw INT4 PTQ). On 450M SmolVLA, bf16 LoRA already uses only `~1.94 GB` of 8 GB VRAM and reaches TensorRT Hybrid/INT8 (`0.99990` cosine) without 4-bit base noise | — |

### Adjustments
- `ros2_ws/src/numbat_bringup/numbat_bringup/layers.py`: added optional `use_base_image` and `request_ahead_s` launch args to the `manipulation` layer (defaults unchanged) -> supports #80 camera/async-prefetch sweeps without affecting existing bringup.

### Evidence
- Unit tests (pure Python `.venv`): `python -m numbat_config` OK; `pytest config/tests tools/tests/test_vla_isolation.py vla/policy/tests bench/tests -q` -> **102 passed**.
- Lockfile and VLA tests (`vla/env/train`): `uv lock --check --project vla/env/train` OK; `pytest vla/recording/tests vla/train/tests vla/env/tests/test_checkpoint_export_helpers.py vla/policy/tests vla/optimize/tests -q` -> **121 passed** (`vla/train/tests`: 29 passed incl. 4 QLoRA tests; `vla/env/tests`: 18 passed).
- Local synthetic GPU verification outputs (git-ignored): `outputs/smoke-e2e/` (`prompt-probe/`, `train-act/`, `train-smolvla/`, `train-xvla/`, `onnx-act/`, `onnx-smolvla-1cam-fast/`, `onnx-smolvla-2cam/`, `ptq-*/`, `prune-*/`, `distill-act/`, `knob-smolvla/`, `assignment-suite-final/`).
- Measurement setup: Windows 11 laptop, NVIDIA GeForce RTX 4070 Laptop GPU (8188 MiB VRAM), Python 3.12.3, PyTorch `2.14.1+cu126`, LeRobot `0.7.0`, Transformers `5.22.2`, PEFT `0.22.0`, ONNX `1.23.2`, ONNX Runtime `1.32.0`.

### Report-ready summary
We built and verified the complete Numbat pick VLA training, optimization, and Jetson deployment pipeline ahead of real demo completion, covering split-safe kinesthetic dataset QA/export (blocking `DEC-019` test-specimen leakage), four policy architectures (`smolvla_1cam`, `smolvla_2cam`, class-conditioned `act`, and `xvla`), static opset-17 TensorRT 8.5 ONNX export with zero-tokenizer `PolicyServer` wrappers, mixed-precision INT8 and W4A16 INT4 PTQ, water-filled 8-aligned FFN pruning with recovery, teacher-student KD vs matched no-KD baselines, flow-step/camera/async knob sweeps, and paired blind A/B trial tooling. Empirical prompt probing on pinned `lerobot/smolvla_base` confirmed `"pick up the glue stick"` and `"pick up the small block"` as the strongest zero-edit consistent-verb prompt pair (action delta `2.64` vs `1.58` for `"pick up the cube"`). All four models and every optimization stage passed end-to-end verification on an RTX 4070 (including W4A16 INT4 compressing 879.5M X-VLA from `1776.7 MiB` down to `556.4 MiB` actual weight buffers for Jetson Orin Nano 8 GB headroom), ready for one-command execution once real Friday kinesthetic pick demos are copied from the robot.

### Follow-ups
- Copy finished Friday kinesthetic pick demos off the robot and run `qa_demos.py` -> `export.py --split train_val` -> `train_models.py --models all` -> `eval_offline.py` -> `run_assignment_suite.py`.
- Build TensorRT 8.5 engines on Jetson Orin Nano (`build_trt_engines.sh`), run `jetson_bench_variants.sh` (`>=100` timed runs with `tegrastats`), and complete the 20-trial paired blind A/B test (#65, #82, #83).
