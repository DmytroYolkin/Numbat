"""Reproducible, assumption-led memory/roofline planning (#8), not a benchmark."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PRECISIONS = {"fp32": 4, "fp16": 2, "int8": 1}


def positive(value, name, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric data")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}")
    return value


def calculate(models, robot, scenario):
    for key, value in scenario.items():
        if key != "description":
            positive(value, key, allow_zero=key.endswith("_gb") and key != "capacity_gb")
    if not 0 < scenario["effective_bandwidth_fraction"] <= 1:
        raise ValueError("effective bandwidth fraction must be in (0, 1]")
    for key in ("chunk_steps", "remaining_steps_at_async_trigger", "serial_bytes_per_control_step",
                "serial_bits_per_byte", "streamed_weight_passes_per_inference", "dense_parameter_passes_proxy"):
        if int(scenario[key]) != scenario[key]:
            raise ValueError(f"{key} must be an integer")
    if scenario["remaining_steps_at_async_trigger"] > scenario["chunk_steps"]:
        raise ValueError("remaining steps exceed chunk size")
    hz = positive(robot["timing"]["control_loop_hz"], "control_loop_hz")
    reserve = positive(robot["timing"]["min_free_ram_gb"], "min_free_ram_gb")
    baud = positive(robot["arm"]["serial"]["baud"], "baud")
    link_s = scenario["serial_bytes_per_control_step"] * scenario["serial_bits_per_byte"] / baud
    # Full-duplex byte accounting is intentionally conservative: assumed total
    # serialized request/response traffic, not a measured firmware protocol budget.
    rows = []
    for role in ("perception", "vla", "speech"):
        for model in models[role]["candidates"]:
            params = positive(model["params_m"], f"{model['name']} params_m") * 1e6
            for precision, width in PRECISIONS.items():
                weight_gb = params * width / 1e9
                traffic_gb = weight_gb * scenario["streamed_weight_passes_per_inference"]
                lower_s = traffic_gb / scenario["bandwidth_gb_s"]
                streamed_s = lower_s / scenario["effective_bandwidth_fraction"]
                rows.append({"role": role, "name": model["name"], "precision": precision,
                             "params_m": model["params_m"], "weight_gb": weight_gb,
                             "configured_gflops": model.get("gflops"),
                             "configured_gmacs_if_two_flops_per_mac": model.get("gflops", 0) / 2 if "gflops" in model else None,
                             "dense_gflops_proxy": 2 * params * scenario["dense_parameter_passes_proxy"] / 1e9,
                             "streaming_lower_bound_ms": lower_s * 1000,
                             "bandwidth_scenario_ms": streamed_s * 1000})
    yolo = next(m for m in models["perception"]["candidates"] if m["role"] == "baseline")
    components = {k: scenario[k] for k in ("os_gb", "ros_gb", "nav2_gb", "sensor_buffers_gb", "cuda_runtime_gb")}
    components["yolo_weights_gb"] = yolo["params_m"] * 1e6 * 2 / 1e9
    components["yolo_activations_buffers_gb"] = scenario["yolo_activations_buffers_gb"]
    predictions = []
    for row in rows:
        if row["role"] != "vla":
            continue
        vla = {"vla_weights_gb": row["weight_gb"],
               "vla_activations_gb": row["params_m"] * 1e6 * 2 / 1e9 * scenario["vla_activations_per_fp16_weight_byte"],
               "vla_extra_buffers_gb": scenario["vla_extra_buffers_gb"]}
        peak = sum(components.values()) + sum(vla.values())
        free = scenario["capacity_gb"] - peak
        deadline = scenario["remaining_steps_at_async_trigger"] / hz
        inference_s = row["bandwidth_scenario_ms"] / 1000
        timing_possible = inference_s < deadline and link_s < 1 / hz
        predictions.append({"name": row["name"], "precision": row["precision"],
                            "components_gb": {**components, **vla},
                            "peak_ram_gb": peak, "free_ram_gb": free,
                            "memory_prediction": "PASS" if free >= reserve else "FAIL",
                            "optimistic_chunk_rate_ceiling_hz": 1 / (row["streaming_lower_bound_ms"] / 1000),
                            "bandwidth_scenario_chunk_ceiling_hz": 1 / inference_s,
                            "required_chunk_refresh_hz": hz / (scenario["chunk_steps"] - scenario["remaining_steps_at_async_trigger"]) if scenario["chunk_steps"] > scenario["remaining_steps_at_async_trigger"] else None,
                            "conditional_sys01_prediction": "PASS (assumptions only)" if free >= reserve and timing_possible else "FAIL (scenario)",
                            "measured_sustainable_chunk_rate_hz": None})
    return {"scenario": scenario, "models": rows, "vla_predictions": predictions,
            "control_period_ms": 1000 / hz,
            "sync_chunk_deadline_ms": scenario["chunk_steps"] / hz * 1000,
            "async_remaining_deadline_ms": scenario["remaining_steps_at_async_trigger"] / hz * 1000,
            "serial_wire_time_per_step_ms": link_s * 1000,
            "serial_wire_rate_ceiling_hz": 1 / link_s,
            "reserve_gb": reserve,
            "whisper_jetson_scenario_gb": {m["name"]: {"weights_gb": m["weight_gb"],
                "total_gb": m["weight_gb"] + scenario["whisper_activations_buffers_gb"]}
                for m in rows if m["role"] == "speech" and m["precision"] == "int8"}}


def markdown(data):
    lines = ["# Jetson memory and timing planning budget (#8)", "",
             "Generated by `python tools/memory_budget.py --markdown docs/budget.md`.", "",
             "**Conditional planning model, not measured performance.** All GB are decimal (10^9 bytes),",
             "not GiB. Advertised capacity is not usable RAM; replace it with EC-06 available RAM.",
             "Model sizes/FLOPs come from config/models.yaml and remain unverified draft inputs.",
             "X-VLA has no frozen model ID. FP16/INT8 rows do not assert runtime/quantization support.", "",
             "## Sources and formulas", "",
             "- [NVIDIA original Orin Nano specifications](https://developer.nvidia.com/blog/solving-entry-level-edge-ai-challenges-with-nvidia-jetson-orin-nano): nominal non-Super bandwidth. Confirm clocks, power mode and bandwidth in #19.",
             "- [NVIDIA roofline explanation](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html): time >= max(bytes/bandwidth, FLOPs/compute throughput). This script computes only the weight-streaming term; real bytes also include activations/buffers.",
             "- [LeRobot asynchronous inference](https://huggingface.co/docs/lerobot/v0.5.0/async): overlap action prediction with execution; available queue time limits inference.",
             "- Weight bytes = params_m × 10^6 × precision bytes. Streaming time = weight bytes × assumed passes / bandwidth. Rate ceiling = 1 / lower-bound time; this is **not a sustainable measured rate**.",
             "- A dense parameter pass proxy is 2 × parameters FLOPs (one multiply and add per parameter). This is not a VLA FLOP count: token/camera shapes, attention, active submodules, diffusion steps and caches are unspecified. Configured YOLO GFLOPs are listed separately; MACs assume two FLOPs/MAC. No INT8 TOPS value is treated as FP16 throughput.",
             "- Peak RAM = sum of listed components; free = capacity - peak; memory PASS requires free >= configured reserve. VLA activation budget scales from FP16 weight bytes regardless of weight precision.",
             "- Sync deadline = h / control_hz; async deadline = remaining_steps / control_hz. Require inference time **strictly below** the deadline. The bandwidth scenario substitutes an explicit effective-bandwidth fraction; compute, scheduling, transfer and firmware delay are missing, so timing PASS is conditional only.",
             "- Serial wire time = assumed bytes per control step × framing bits per byte / configured baud. Excludes firmware/USB turnaround; measure all traffic, not just joint writes.", "",
             "## Assumptions (editable scenario, not robot configuration)", "", "```json",
             json.dumps(data["scenario"], indent=2, sort_keys=True), "```", "",
             "## Every configured candidate and precision", "",
             "| Role/model | Precision | Params M | Weight GB | Config GFLOPs / GMACs | Dense-pass proxy GFLOPs | Streaming lower bound ms |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in data["models"]:
        ops = "unknown" if r["configured_gflops"] is None else f"{r['configured_gflops']:.3f} / {r['configured_gmacs_if_two_flops_per_mac']:.3f}"
        lines.append(f"| {r['role']}/{r['name']} | {r['precision']} | {r['params_m']:.3f} | {r['weight_gb']:.6f} | {ops} | {r['dense_gflops_proxy']:.3f} | {r['streaming_lower_bound_ms']:.3f} |")
    lines += ["", "## VLA predictions", "", "| Model | Precision | Peak RAM GB | Free GB | Memory | Optimistic chunk ceiling Hz | Bandwidth-scenario ceiling Hz | SYS-01 scenario |", "|---|---|---:|---:|---|---:|---:|---|"]
    for r in data["vla_predictions"]:
        lines.append(f"| {r['name']} | {r['precision']} | {r['peak_ram_gb']:.6f} | {r['free_ram_gb']:.6f} | {r['memory_prediction']} | {r['optimistic_chunk_rate_ceiling_hz']:.3f} | {r['bandwidth_scenario_chunk_ceiling_hz']:.3f} | {r['conditional_sys01_prediction']} |")
    lines += ["", "## Phase memory ledger (FP16 VLA)", "", "YOLO baseline is retained while paused. VLA allocations are retained after first pick,",
              "so warmed search and pick have the same conservative peak. Pausing inference does",
              "not unload weights or free allocators. Both phases retain OS/ROS/Nav2 for safety.", "",
              "| Model/phase | Component | GB |", "|---|---|---:|"]
    for r in data["vla_predictions"]:
        if r["precision"] == "fp16":
            for phase in ("warm search", "pick (YOLO paused)"):
                for component, gb in r["components_gb"].items():
                    lines.append(f"| {r['name']}/{phase} | {component} | {gb:.6f} |")
    lines += ["", "## Control and serial checks", ""]
    for key in ("control_period_ms", "sync_chunk_deadline_ms", "async_remaining_deadline_ms", "serial_wire_time_per_step_ms", "serial_wire_rate_ceiling_hz", "reserve_gb"):
        lines.append(f"- {key}: {data[key]:.6f}")
    lines += ["", "## Whisper on Jetson (G-12 what-if)", "", "Speech remains on the laptop. Incremental Jetson allocations below are INT8 weights",
              "plus the shared assumed speech activation/buffer allowance; add them to either phase.", "", "| Model | INT8 weight GB | Incremental scenario GB |", "|---|---:|---:|"]
    for name, row in data["whisper_jetson_scenario_gb"].items():
        lines.append(f"| {name} | {row['weights_gb']:.6f} | {row['total_gb']:.6f} |")
    lines += ["", "## Reproduce, sensitivity and lab comparison", "",
              "```bash", "python tools/memory_budget.py --json /tmp/budget.json --markdown /tmp/budget.md",
              "diff docs/budget.md /tmp/budget.md", "python tools/memory_budget.py --scenario /path/to/revised-scenario.json", "```", "",
              "Change capacity, bandwidth, effective fraction and per-component allowances in a copy",
              "of tools/budget_scenario.json. Increasing either bandwidth or weight compression cannot",
              "establish a latency pass without measured end-to-end inference. Actual sustainable",
              "chunk rate and complete VLA FLOPs/MACs remain unknown; ceilings must not be reported",
              "as measured throughput. Fragmentation, TensorRT build peaks, allocator retention,",
              "OS reserve and USB traffic can invalidate a scenario PASS.", "",
              "For #19/#23, record JetPack, exact hardware/model revision, power mode, clocks, input",
              "shapes, chunk length, denoising steps and precision; collect per-phase process + total",
              "RAM, free RAM, peak startup/build RAM, tegrastats bandwidth and p95/p99 chunk latency",
              "with navigation active. Check async queue starvation, firmware round trips and the",
              "20 Hz arm loop separately. Compare against the generated JSON, replace assumptions",
              "with evidence, and have a second teammate rerun this script. No teammate rerun or",
              "hardware validation has been performed by this automated calculation.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, default=ROOT / "config")
    parser.add_argument("--scenario", type=Path, default=Path(__file__).with_name("budget_scenario.json"))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    data = calculate(yaml.safe_load((args.config_dir / "models.yaml").read_text()),
                     yaml.safe_load((args.config_dir / "robot.yaml").read_text()),
                     json.loads(args.scenario.read_text()))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_bytes(markdown(data).encode("utf-8"))
    if not args.json and not args.markdown:
        print(json.dumps(data, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
