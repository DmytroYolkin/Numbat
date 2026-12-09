# VLA Optimization Tooling (`#77`–`#81`)

Offline optimization pipelines for fine-tuned SmolVLA checkpoints following `docs/optimization-protocol.md`:

- `int8_ptq.py` (`#77`): Mixed-precision INT8 post-training quantization (linear backbone/expert layers in INT8; action heads, state/time projections, norms, and softmax kept in FP16), with calibration hooks and explicit no-silent-FP-fallback verification.

## Usage (proxy check, CPU)

```bash
python vla/optimize/int8_ptq.py --proxy --calib-samples 32 --runs 50 --out reports/assets/77
```

## Usage (merged SmolVLA checkpoint on training GPU / Jetson)

```bash
python vla/optimize/int8_ptq.py --checkpoint <merged_smolvla_dir> --calib-samples 256 --out outputs/77-ptq
```
