# #16 — [vla] EC-08 Secure training GPU; dry-run LoRA on public set

| Field | Value |
|---|---|
| Issue | #16 |
| PR | see PR "Closes #16" |
| Author(s) | Dmytro |
| Date | 2026-12-03 |
| Status | final |

## Report

**Goal / acceptance:** EC-08, R-07, context/01 §9.3.
1. GPU access is documented (how, cost, limits).
2. Training runs end to end, the loss decreases, and the checkpoint loads in the Jetson environment (#15).
3. Time per 1k steps and peak VRAM are reported.

**Result:** pass. One part is checked on a stand-in for the Jetson; see (2).
- (1) **pass.** [`vla/train/README.md`](../vla/train/README.md) covers:
  - the team laptop RTX 4070 8 GB (free, used here);
  - Hugging Face Jobs (live prices, 0.80–2.50 USD/h; LeRobot submits jobs directly);
  - RunPod (≈ 0.34–2.19 USD/h);
  - the lab GPU (still to ask).
- (2) **pass.**
  - 1000 LoRA steps end to end.
  - Training loss 1.68 → 0.12. Held-out loss (3 episodes not trained on) **0.618 → 0.126**.
  - The checkpoint (adapter, and merged) loads and predicts in an environment with the **Jetson lock's exact LeRobot / Transformers / PEFT versions and torch 2.8.0**. That run uses the CPU build on x86, because the aarch64 + CUDA 12.9 lock cannot run on this laptop. The run on the real Jetson is #23 (EC-07).
- (3) **pass.** RTX 4070 Laptop, batch 16, bf16 autocast:
  - **1.24 s/step ≈ 21 min per 1k steps** (training only; 34.7 min wall time including 10 held-out evaluations);
  - **peak VRAM 5.65 GB** (`nvidia-smi`; PyTorch allocator 4.97 GB).

### What we did
- `vla/train/prepare_public_dataset.py` downloads `isYes/mycobot280-pick-place` at a pinned commit (`67eafbf…`: 15 episodes, 7944 frames, 30 fps, one 424 × 240 camera). It repairs four defects that stopped LeRobot 0.7 or would have spoiled training silently (trials 1–5). Each change is printed and checked.
- `vla/train/dry_run_lora.sh` holds the exact training command:
  - `lerobot_train` from `lerobot/smolvla_base` (same pinned base as #15);
  - LoRA r = 16, α = 16 on LeRobot's SmolVLA default targets (action-expert q/v projections, state/action projections, time MLP): **742,656 trainable of 450.8 M parameters (0.16 %)**;
  - batch 16, 1000 steps, bf16, seed 1000;
  - the dataset camera mapped to `camera1`, plus 2 empty cameras;
  - 3 of 15 episodes held out (`eval_split=0.2`), validation loss every 100 steps.
- `vla/train/export_check.py`:
  - loads base + adapter, merges the adapter into the weights (the deployment form, no PEFT at runtime), then saves and reloads with strict loading, comparing outputs at each step with a fixed noise;
  - `torch.compile` vs eager;
  - ONNX export (dynamo) of the vision encoder and of the whole chunk prediction, checked with ONNX Runtime.
- Training environment (#15 lock): added `onnx 1.23.2`, `onnxscript 0.7.2`, `onnxruntime 1.32.0` for the export check. `uv lock` added only these and their dependencies; no other version changed.
- Tests: `vla/train/tests/test_prepare_public_dataset.py` covers each repair on small synthetic tables with the same defects (8 tests). They run in the `vla` CI job.
- `vla/train/README.md`: pipeline, GPU options, decision.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | `lerobot-train` with `--dataset.repo_id` only | fail: "Your dataset must be tagged with a codebase version" | The Hub repo has no `v3.0` tag. Fix: download the pinned commit ourselves, train with `--dataset.root` |
| 2 | Load the local copy | fail: cannot cast `list<float>` to `List(float32, length=6)` | **Every row has 7 values** in `action` and `observation.state`; `info.json` declares 6, `stats.json` covers 6. Columns 1, 2 and 7 move; columns 3–6 are always 0. Column 7 behaves like a gripper (range −0.7…0, correlation 0.99 between action and next state). → shape 7, names `joint1…6, gripper` (assumed), stats recomputed |
| 3 | 30-step trial, batch 8 | ran: 0.65 s/step, 3.3 GB VRAM, 743 K trainable parameters | **Discarded**: trial 4 showed its action targets were wrong |
| 4 | First 1000-step run with `eval_split` | fail at start: `KeyError: 2326` in the episode sampler | **`index` restarts at 0 in every episode** (= `frame_index`). LeRobot fetches the 50-step action chunk through `index`, so episodes 1–14 would have trained on episode 0's actions. → global index from `meta/episodes`, checked: chunk of episode 0/5/14 frame 10 = that episode's frames 10–59 |
| 5 | Fetch with action chunks | fail: `FrameTimestampError` (0.1 ms tolerance) | **`timestamp` is up to 0.310 s off** `frame_index / 30`, while the video has exactly one frame per row at 30 fps → timestamp = frame_index / 30. 200 random items then decode. The jitter suggests irregular capture timing in the source; one more reason never to use this set for a real model |
| 6 | **Dry run**: 1000 steps, batch 16, bf16, r = 16 | exit 0, wall 2081 s. Loss (training / held-out): step 100 0.857 / **0.618**, 200 0.291 / 0.255, 500 0.139 / 0.142, 1000 0.121 (step 950) / **0.126** | Decreases on held-out episodes too, so the model learns the task, not the 12 training episodes. [Loss plot](assets/16/dry1-loss.png), [log excerpt](assets/16/dry1-train-log.txt) |
| 7 | Speed and memory (trial 6) | step time mean **1.235 s** (median 1.067 s) → **≈ 21 min per 1k steps**; peak VRAM **5650 MiB** (`nvidia-smi`, 1 s samples), allocator 4.96–4.97 GB; GPU utilisation 68 % mean, board power 72 W mean; each held-out evaluation ≈ 15–40 s | Update time varied 0.95–1.57 s between log windows (laptop clocks) |
| 8 | Export check, first run | (a) **`torch.compile` failed**: "Failed to find C compiler" (Triton needs gcc; the slim container has none). (b) Vision encoder **ONNX exported** (393 MB). (c) **Full-chunk ONNX export did not finish within 28 min** on the laptop CPU; the run was stopped at its time limit (exit 124) | (a) is an environment requirement, now documented. (c) is a loop of 10 flow steps over a KV cache: export by component (vision encoder, prefix, one denoise step) is the way for #64 / #77 |
| 9 | Merged checkpoint in the **Jetson-version environment** (x86, Jetson lock's pins, torch 2.8.0+cpu) via `smoke.py` | **pass**: strict load, 450.0 M parameters, chunk [1, 50, 7] finite; load 32.3 s, forward 5.21 s (CPU), peak RSS 2703 MB. Raw LoRA checkpoint also loads with PEFT 0.22.0 (742,656 LoRA parameters) | First attempt failed: the merged folder lacked the `tokenizer` artifact, and the config declared state [6] while the normalizer has 7 (see Errors). Both fixed in `export_check.py` |
| 10 | Export check rerun (gcc installed in the test container), `--onnx vision`, held-out frame (episode 14), fixed noise | Merge: max diff **0.0073** vs fixed bound 1e-3 → first counted as FAIL | SmolVLA keeps most VLM/expert weights in **bf16** (24 of the 37 LoRA-targeted layers), so merging rounds the LoRA delta and 10 flow steps carry it on. The fixed bound was the wrong test (see Decisions) |
| 11 | Same, merge judged against scale: base vs fine-tuned and action range measured on the same input + noise | **PASS**. Action range max 1.32; fine-tuning changed the chunk by up to **2.04**; merge changed it by **0.0073** (0.55 % of the range, 0.36 % of the fine-tuning effect). Reload of the merged policy: **0.0** difference. Merged policy **1142 MB** (bf16 + FP32 mix) | Deployment form works: one plain checkpoint, no PEFT at runtime |
| 12 | `torch.compile` (default mode) of the chunk prediction vs eager, RTX 4070, 20 calls each | **warm median 233.5 ms vs eager 903.0 ms (3.9× faster)**; first call **497 s** with a cold compile cache (trial 10), **53 s** with a warm cache; max difference vs eager 0.032 (2.4 % of the action range) | Large one-time compile cost: on the Jetson, cache the compiled artefacts or compile at startup, before trials (#64). Whether the 0.032 difference matters is a task-success question (VLA-03), not a numeric one |
| 13 | Vision encoder → ONNX (dynamo, FP32) → ONNX Runtime CPU | exported in **15.2 s**, **375.9 MB**; ONNX Runtime vs PyTorch max abs diff **5.9 × 10⁻⁵** | First component ready for TensorRT (#64 / #77) |
| 14 | Merged policy written by trial 11 (no manual steps) in the Jetson-version environment | **pass**: strict load, chunk [1, 50, 7] finite, load 32.1 s, forward 4.8 s (CPU), peak RSS 2695 MB | [export_check.json](assets/16/export_check.json), [jetson_proxy_smoke.json](assets/16/jetson_proxy_smoke.json) |

Measurement setup: Windows 11 laptop, Ryzen 9 7940HX, RTX 4070 Laptop GPU 8 GB (driver 555.97), Docker Desktop 27.5.1 (WSL2), container `python:3.12-slim-bookworm` + `vla/env/train` lock (`--extra cu126`: torch 2.14.1+cu126, LeRobot 0.7.0, Transformers 5.22.2, PEFT 0.22.0). bf16 autocast for training; FP32 for export and ONNX checks. Not robot numbers.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Four defects of the public dataset (trials 1, 2, 4, 5) | Dataset written by a non-standard pipeline | `prepare_public_dataset.py` repairs and checks each one; tests cover them |
| `torchcodec` cannot decode videos | It needs system FFmpeg libraries; the pinned environment has none | `--dataset.video_backend=pyav` (FFmpeg bundled in the `av` wheel) |
| `torch.compile` failed (trial 8a) | Triton compiles kernels with a C compiler | `gcc` on the training machine (documented). It cannot come from the Python lock |
| Merged policy failed to load its preprocessor (trial 9) | `save_pretrained` writes weights + config; the processor's `tokenizer` folder is a separate artifact | `export_check.py` copies all processor files and the `tokenizer` folder |
| Merged config declared state shape [6] (trial 9) | When fine-tuning from `smolvla_base`, LeRobot keeps the base's declared input features; the model and normalizer were trained on 7 values (state is padded to 32 inside, so training was not affected) | `export_check.py` writes the dataset's state shape into the merged config. This matters for the adapter (#55), which reads the declared inputs |
| Two heredoc edits produced invalid Python | Shell heredoc turned `\n` inside string literals into newlines | Fixed in the files directly |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Dry runs and the pilot loop on the team laptop RTX 4070 | Cloud from the start | Free, available now; batch 16 fits in 5.65 GB of 8 GB; 21 min per 1k steps | — |
| Full training (#63) on HF Jobs or RunPod if the laptop is too slow or busy; cost estimated in #63 from a short timed run | Decide now | The step count and batch for 440 episodes are not known yet; laptop timing does not transfer to other GPUs | — |
| Keep all 7 values (6 joints + gripper) | Truncate to the declared 6 | Column 7 is the moving gripper-like channel; columns 3–6 are dead. Our arm is also 6 joints + gripper, so the dry run exercises the same action size | — |
| LoRA on LeRobot's SmolVLA default targets, r = 16 | Full fine-tuning; larger rank | EC-08 is a pipeline check; context/01 §8.3 plans LoRA. Rank and targets are tuned in #63 | — |
| Hold out 3 whole episodes for validation loss | Training loss only | Shows learning beyond the training episodes; same split rule as §9 (by whole episode) | — |
| ONNX by component in later issues | Keep trying the full-chunk export | Trial 8c; a TensorRT engine also needs fixed-shape components | — |
| Merge check relative to scale (≤ 2 % of the action range and ≤ 10 % of the fine-tuning effect), reload exact | Fixed absolute bound 1e-3; merging into FP32 copies of the bf16 layers | Trials 10–11: bf16 storage is SmolVLA's design. FP32 copies would change the deployed model's memory and its numerics against the base. Task success after optimization is judged by VLA-03, not by this check | — |

### Adjustments
- `vla/env/train` lock: three export packages added (see What we did). Affects #15's environment only by addition; the Jetson lock is unchanged.
- No design change. R-07 (no training GPU) is reduced: one free GPU is proven, with costed fallbacks.

### Evidence
- [Loss plot](assets/16/dry1-loss.png), [training log excerpt](assets/16/dry1-train-log.txt), [loss values](assets/16/dry1-losses.json).
- Files: `vla/train/` (`prepare_public_dataset.py`, `dry_run_lora.sh`, `export_check.py`, `tests/`, `README.md`), `vla/env/train/` (lock), `.github/workflows/vla.yml`.
- Checkpoints (`checkpoints/000500`, `001000`), merged policy and ONNX file are kept on the training machine (Docker volume `numbat-vla-runs`), not in git (large artefacts). They are reproducible with the three commands in `vla/train/README.md`.

### Report-ready summary
Before collecting our own demonstrations, we tested the whole VLA fine-tuning pipeline on a public myCobot 280 dataset of 15 episodes. Four defects in that dataset had to be repaired: missing version tag, a 7th action value, a per-episode frame index and timestamps up to 0.31 s off. Two of them would otherwise have silently trained the model on wrong action targets. LoRA fine-tuning of SmolVLA trained 0.16 % of its 451 M parameters for 1000 steps on a laptop RTX 4070. It needed 5.7 GB of GPU memory and about 21 minutes per 1000 steps, and the loss on held-out episodes fell from 0.62 to 0.13. The adapter merges into a plain checkpoint (output change 0.5 % of the action range) that loads with the robot environment's library versions. torch.compile cut one action-chunk prediction from 903 ms to 234 ms on the laptop GPU, and the vision encoder exports to ONNX with a 6 × 10⁻⁵ maximum difference. Hugging Face Jobs and RunPod (0.34–2.50 USD/h) are costed fallbacks for the full training run.

### Follow-ups
- #23 (EC-07): load the merged dry-run checkpoint on the Jetson with `vla/env/jetson` (CUDA), then compile and run `numbat_bench`.
- #55: the adapter reads the input contract from the policy config; make sure exported checkpoints declare the real state shape (as `export_check.py` does).
- #63: choose the GPU and step count from a short timed run; check rank/targets.
- #64 / #77: ONNX/TensorRT by component (vision encoder exported here; prefix and denoise step next).
- Ask course staff whether a lab GPU exists (README table).
- #64: `torch.compile` cold start took 497 s on the laptop. Plan cached or pre-trial compilation on the Jetson.
