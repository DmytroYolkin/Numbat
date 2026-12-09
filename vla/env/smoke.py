#!/usr/bin/env python3
"""VLA environment smoke test (#15): load SmolVLA and run one forward pass.

Runs inside a VLA environment (vla/env/train or vla/env/jetson), never in the ROS environment.

    python vla/env/smoke.py                      # CPU, pinned lerobot/smolvla_base revision
    python vla/env/smoke.py --device cuda --json smoke.json
    python vla/env/smoke.py --device cuda --warmup 10 --runs 100 --json benchmark.json

Steps: print the versions, load the SmolVLA config, load the policy weights, build the
pre/post-processors, feed one synthetic observation (3 cameras, 6 joint values, instruction)
and check that one action chunk comes out with the right shape and finite values.
Exit 0 = pass. With --json the timings and versions are written for the report.

The VLM backbone is built from its config only (load_vlm_weights=False): every weight,
backbone included, comes from the policy checkpoint, so only one ~0.9 GB file is downloaded.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

# Baseline model of config/models.yaml (vla.candidates, role baseline), pinned to one commit.
MODEL_REPO = "lerobot/smolvla_base"
MODEL_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"  # 2026-10-06
INSTRUCTION = "pick up the red cube"


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process in MB (None where not available)."""
    try:
        import resource
    except ImportError:  # Windows
        try:
            import psutil

            return psutil.Process().memory_info().peak_wset / 2**20
        except (ImportError, AttributeError):
            return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def versions() -> dict[str, str]:
    import lerobot
    import torch
    import transformers

    out = {
        "python": platform.python_version(),
        "platform": f"{sys.platform}-{platform.machine()}",
        "torch": torch.__version__,
        "torch_cuda": str(torch.version.cuda),
        "lerobot": lerobot.__version__,
        "transformers": transformers.__version__,
    }
    try:
        import peft

        out["peft"] = peft.__version__
    except ImportError:
        out["peft"] = "not installed"
    return out


def synthetic_batch(config, torch) -> dict:
    """One observation matching the policy's input features: random images, zero joints."""
    generator = torch.Generator().manual_seed(0)
    batch = {}
    for key, feature in config.input_features.items():
        shape = tuple(feature.shape)
        if key.startswith("observation.images."):
            batch[key] = torch.rand(shape, generator=generator)  # float image in [0, 1], CHW
        else:
            batch[key] = torch.zeros(shape)
    batch["task"] = INSTRUCTION
    return batch


def run(repo: str, revision: str, device: str, *, warmup: int = 0, runs: int = 1) -> dict:
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be nonnegative and runs must be positive")
    timings: dict[str, float] = {}
    result: dict = {"repo": repo, "revision": revision, "device": device, "versions": versions()}

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t0 = time.perf_counter()
    config = PreTrainedConfig.from_pretrained(repo, revision=revision)
    timings["config_s"] = time.perf_counter() - t0
    if config.type != "smolvla":
        raise SystemExit(f"FAIL: {repo}@{revision} is a '{config.type}' policy, expected 'smolvla'")
    config.device = device
    config.load_vlm_weights = False  # backbone weights come from the policy checkpoint
    result["config"] = {
        "vlm_model_name": config.vlm_model_name,
        "chunk_size": config.chunk_size,
        "num_steps": config.num_steps,
        "num_vlm_layers": config.num_vlm_layers,
        "inputs": {k: list(v.shape) for k, v in config.input_features.items()},
        "action_dim": list(config.output_features["action"].shape),
    }

    t0 = time.perf_counter()
    # strict: every model tensor must come from the checkpoint (none left randomly initialised).
    policy = SmolVLAPolicy.from_pretrained(repo, config=config, revision=revision, strict=True)
    policy.eval()
    preprocess, postprocess = make_pre_post_processors(
        config,
        pretrained_path=repo,
        pretrained_revision=revision,
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    timings["load_s"] = time.perf_counter() - t0
    result["params_m"] = round(sum(p.numel() for p in policy.parameters()) / 1e6, 1)

    batch = preprocess(synthetic_batch(config, torch))
    cuda = device.startswith("cuda")
    forward_ms = []
    with torch.inference_mode():
        for _ in range(warmup):
            policy.predict_action_chunk(batch)
        if cuda:
            torch.cuda.synchronize(device)
        for _ in range(runs):
            t0 = time.perf_counter()
            chunk = policy.predict_action_chunk(batch)
            if cuda:
                torch.cuda.synchronize(device)
            forward_ms.append((time.perf_counter() - t0) * 1000)
    timings["forward_s"] = forward_ms[0] / 1000
    if warmup or runs > 1:
        p50 = p95 = p99 = forward_ms[0]
        if runs > 1:
            cuts = statistics.quantiles(forward_ms, n=100, method="inclusive")
            p50, p95, p99 = cuts[49], cuts[94], cuts[98]
        result["benchmark"] = {
            "warmup": warmup,
            "runs": runs,
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "forward_ms": forward_ms,
        }
    actions = postprocess(chunk)

    action_dim = config.output_features["action"].shape[0]
    expected = (1, config.chunk_size, action_dim)
    result["action_shape"] = list(actions.shape)
    result["finite"] = bool(torch.isfinite(actions).all())
    result["timings_s"] = {k: round(v, 2) for k, v in timings.items()}
    result["peak_rss_mb"] = None if (rss := peak_rss_mb()) is None else round(rss)
    if cuda:
        result["peak_cuda_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
    result["passed"] = tuple(actions.shape) == expected and result["finite"]
    if not result["passed"]:
        result["error"] = f"expected a finite action chunk of shape {expected}"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=MODEL_REPO, help="Hugging Face repo of a SmolVLA policy")
    parser.add_argument("--revision", default=MODEL_REVISION, help="commit of the repo (pinned)")
    parser.add_argument("--device", default="cpu", help="cpu | cuda | cuda:N")
    parser.add_argument("--warmup", type=int, default=0, help="untimed forward passes")
    parser.add_argument("--runs", type=int, default=1, help="timed forward passes")
    parser.add_argument("--json", type=Path, help="write the result here")
    args = parser.parse_args(argv)

    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must be nonnegative and --runs must be positive")
    result = run(args.repo, args.revision, args.device, warmup=args.warmup, runs=args.runs)
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print("PASS" if result["passed"] else f"FAIL: {result['error']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
