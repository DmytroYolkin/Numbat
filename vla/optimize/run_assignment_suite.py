#!/usr/bin/env python3
"""One-command VLA optimization suite runner, report builder, Jetson bench generator & A/B scorer.

Implements ``docs/optimization-protocol.md`` (#76-#83, VLA-07, G-04, G-05, G-07):
- Runs or aggregates all 4 models (smolvla_1cam, smolvla_2cam, act, xvla) and all 5 optimization
  steps (Baseline FP16, INT8 PTQ, INT4 W4A16 for X-VLA, FFN Prune 10%/20% + recovery,
  Prune 20% + KD vs no-KD, Knob Sweep, Best Combination).
- Computes static/hooked parameter counts & GMACs (2 FLOPs = 1 MAC), on-disk sizes, latency,
  achieved Hz, numerical drift, and renders the exact ``docs/optimization-protocol.md`` §5 table.
- Generates a ready-to-run Jetson ``numbat_bench`` script (``jetson_bench_variants.sh`` for #82).
- Generates paired, interleaved, blind-scorer live A/B trial sheets and scores results with exact
  Wilson 95 % CIs against VLA-01 and VLA-03 pass marks from ``config/models.yaml`` (#65 / #83).
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import platform
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

_Z_95 = 1.959963984540054

MODEL_SLOTS: tuple[str, ...] = ("smolvla_1cam", "smolvla_2cam", "act", "xvla")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _import_sibling(module_name: str):
    if __package__:
        return importlib.import_module(f".{module_name}", package=__package__)
    return importlib.import_module(module_name)


def _wilson_ci(successes: int, n: int) -> tuple[float, float]:
    """Exact Wilson 95 % CI matching ``numbat_bench.stats.wilson_ci``."""
    try:
        from numbat_bench.stats import wilson_ci as nb_wilson  # noqa: PLC0415

        return nb_wilson(successes, n)
    except ImportError:
        bench_dir = _repo_root() / "bench"
        if bench_dir.is_dir() and str(bench_dir) not in sys.path:
            sys.path.insert(0, str(bench_dir))
            try:
                from numbat_bench.stats import wilson_ci as nb_wilson  # noqa: PLC0415

                return nb_wilson(successes, n)
            except ImportError:
                pass
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, n], got {successes}/{n}")
    p = successes / n
    z = _Z_95
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    lo = 0.0 if successes == 0 else max(0.0, centre - half)
    hi = 1.0 if successes == n else min(1.0, centre + half)
    return lo, hi


def _load_yaml(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # noqa: PLC0415

        parsed = yaml.safe_load(text)
        return parsed if isinstance(parsed, dict) else None
    except ImportError:
        return None


def load_vla_pass_marks(config_path: Path | None = None) -> dict[str, Any]:
    """Read VLA-01/02/03 & SYS-01 pass marks from ``config/models.yaml`` (DEC-010)."""
    cfg_file = Path(config_path) if config_path is not None else (_repo_root() / "config" / "models.yaml")
    defaults = {
        "min_pick_successes": 16,
        "min_pick_trials": 20,
        "min_pick_rate": 0.80,
        "min_place_successes": 16,
        "min_place_trials": 20,
        "min_place_rate": 0.80,
        "max_success_drop_pts": 5.0,
        "min_free_ram_gb": 1.0,
        "source": str(cfg_file),
    }
    data = _load_yaml(cfg_file)
    if data and isinstance(data.get("vla"), dict):
        sel = data["vla"].get("selection") or {}
        pick = sel.get("min_pick_success") or {}
        place = sel.get("min_place_success") or {}
        if "successes" in pick and "trials" in pick:
            defaults["min_pick_successes"] = int(pick["successes"])
            defaults["min_pick_trials"] = int(pick["trials"])
            defaults["min_pick_rate"] = defaults["min_pick_successes"] / max(1, defaults["min_pick_trials"])
        if "successes" in place and "trials" in place:
            defaults["min_place_successes"] = int(place["successes"])
            defaults["min_place_trials"] = int(place["trials"])
            defaults["min_place_rate"] = defaults["min_place_successes"] / max(1, defaults["min_place_trials"])
        if "max_success_drop_after_optimization_pts" in sel:
            defaults["max_success_drop_pts"] = float(sel["max_success_drop_after_optimization_pts"])
        if "min_free_ram_gb" in sel:
            defaults["min_free_ram_gb"] = float(sel["min_free_ram_gb"])
        return defaults

    # Lightweight regex fallback if PyYAML is unavailable
    if cfg_file.is_file():
        text = cfg_file.read_text(encoding="utf-8")
        m_pick = re.search(r"min_pick_success:\s*\{successes:\s*(\d+),\s*trials:\s*(\d+)\}", text)
        if m_pick:
            defaults["min_pick_successes"] = int(m_pick.group(1))
            defaults["min_pick_trials"] = int(m_pick.group(2))
            defaults["min_pick_rate"] = defaults["min_pick_successes"] / max(1, defaults["min_pick_trials"])
        m_drop = re.search(r"max_success_drop_after_optimization_pts:\s*([0-9.]+)", text)
        if m_drop:
            defaults["max_success_drop_pts"] = float(m_drop.group(1))
        m_ram = re.search(r"min_free_ram_gb:\s*([0-9.]+)", text)
        if m_ram:
            defaults["min_free_ram_gb"] = float(m_ram.group(1))
    return defaults


def load_object_box_map(config_path: Path | None = None) -> dict[str, int]:
    """Read object class -> box_id mapping from ``config/objects.yaml`` (DEC-010)."""
    cfg_file = Path(config_path) if config_path is not None else (_repo_root() / "config" / "objects.yaml")
    data = _load_yaml(cfg_file)
    if data and isinstance(data.get("classes"), list):
        return {str(c["name"]): int(c["box"]) for c in data["classes"] if "name" in c and "box" in c}
    if cfg_file.is_file():
        text = cfg_file.read_text(encoding="utf-8")
        mapping: dict[str, int] = {}
        cur_name: str | None = None
        for line in text.splitlines():
            m_name = re.match(r"\s*name:\s*([A-Za-z0-9_]+)", line)
            if m_name:
                cur_name = m_name.group(1)
            m_box = re.match(r"\s*box:\s*(\d+)", line)
            if m_box and cur_name:
                mapping[cur_name] = int(m_box.group(1))
                cur_name = None
        if mapping:
            return mapping
    return {"screwdriver": 1, "eraser": 2, "glue_stick": 3, "small_block": 4}


def estimate_params_and_gmacs(
    model: nn.Module,
    sample_input: Any = None,
    *,
    forward_fn: Callable[[nn.Module, Any], Any] | None = None,
    default_seq_len: int = 64,
) -> dict[str, Any]:
    """Compute logical parameter count, storage size, and GMACs (2 FLOPs = 1 MAC).

    Accounts for packed ``WeightOnlyInt8Linear`` and ``WeightOnlyInt4Linear`` modules so
    logical architectural parameter counts remain accurate while storage bytes reflect
    real INT8/INT4 compression. Uses dynamic forward hooks when ``sample_input`` is provided,
    otherwise computes a clean static MAC estimate.
    """
    int8_mod = _import_sibling("int8_ptq")
    quant_linear_types = (int8_mod.WeightOnlyInt8Linear, int8_mod.WeightOnlyInt4Linear)

    logical_params = 0
    quant_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, quant_linear_types):
            logical_params += int(mod.out_features) * int(mod.in_features)
            if mod.bias is not None:
                logical_params += int(mod.bias.numel())
                quant_param_ids.add(id(mod.bias))

    for p in model.parameters():
        if id(p) not in quant_param_ids:
            logical_params += int(p.numel())

    storage_bytes = 0
    for p in model.parameters():
        storage_bytes += p.numel() * p.element_size()
    for b in model.buffers():
        storage_bytes += b.numel() * b.element_size()

    total_macs = 0
    if sample_input is not None:
        hooks = []

        def _lin_hook(mod: nn.Module, inputs: tuple[Any, ...], _out: Any) -> None:
            nonlocal total_macs
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            in_f = int(mod.in_features)
            out_f = int(mod.out_features)
            tokens = inputs[0].numel() // max(1, in_f)
            total_macs += int(tokens) * in_f * out_f

        def _conv2d_hook(mod: nn.Conv2d, _inputs: tuple[Any, ...], out: Any) -> None:
            nonlocal total_macs
            if not isinstance(out, torch.Tensor) or out.ndim != 4:
                return
            b, c_out, h_out, w_out = out.shape
            k_h, k_w = mod.kernel_size
            total_macs += int(b * c_out * h_out * w_out * (mod.in_channels // mod.groups) * k_h * k_w)

        def _conv1d_hook(mod: nn.Conv1d, _inputs: tuple[Any, ...], out: Any) -> None:
            nonlocal total_macs
            if not isinstance(out, torch.Tensor) or out.ndim != 3:
                return
            b, c_out, l_out = out.shape
            k = mod.kernel_size[0]
            total_macs += int(b * c_out * l_out * (mod.in_channels // mod.groups) * k)

        for mod in model.modules():
            if isinstance(mod, (nn.Linear, *quant_linear_types)):
                hooks.append(mod.register_forward_hook(_lin_hook))
            elif isinstance(mod, nn.Conv2d):
                hooks.append(mod.register_forward_hook(_conv2d_hook))
            elif isinstance(mod, nn.Conv1d):
                hooks.append(mod.register_forward_hook(_conv1d_hook))

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                if forward_fn is not None:
                    forward_fn(model, sample_input)
                else:
                    model(sample_input)
        finally:
            for h in hooks:
                h.remove()
            if was_training:
                model.train()
        mode = "hooked_forward"
    else:
        seq = max(1, int(default_seq_len))
        for mod in model.modules():
            if isinstance(mod, (nn.Linear, *quant_linear_types)):
                total_macs += seq * int(mod.in_features) * int(mod.out_features)
            elif isinstance(mod, nn.Conv2d):
                k_h, k_w = mod.kernel_size
                total_macs += 64 * 64 * int(mod.out_channels) * (int(mod.in_channels) // mod.groups) * k_h * k_w
            elif isinstance(mod, nn.Conv1d):
                k = mod.kernel_size[0]
                total_macs += seq * int(mod.out_channels) * (int(mod.in_channels) // mod.groups) * k
        mode = "static_estimate"

    return {
        "params": int(logical_params),
        "params_m": round(logical_params / 1e6, 3),
        "macs": int(total_macs),
        "gmacs": round(total_macs / 1e9, 4),
        "gflops": round((2.0 * total_macs) / 1e9, 4),
        "storage_bytes": int(storage_bytes),
        "size_mb": round(storage_bytes / (1024 ** 2), 3),
        "size_gb": round(storage_bytes / (1024 ** 3), 4),
        "mode": mode,
    }


def _fmt_num(val: Any, fmt: str = ".2f", fallback: str = "TBD") -> str:
    if val is None or val == "":
        return fallback
    if isinstance(val, (int, float)):
        return format(val, fmt)
    return str(val)


def _fmt_latency_pair(row: dict[str, Any]) -> str:
    if row.get("p50_p99_ms"):
        return str(row["p50_p99_ms"])
    p50 = row.get("p50_ms")
    p99 = row.get("p99_ms")
    if p50 is not None and p99 is not None:
        return f"{float(p50):.1f} / {float(p99):.1f}"
    if p50 is not None:
        return f"{float(p50):.1f} / TBD"
    return "TBD"


def _fmt_success(row: dict[str, Any]) -> str:
    if row.get("success_str"):
        return str(row["success_str"])
    k = row.get("successes")
    n = row.get("trials")
    if k is not None and n:
        lo, hi = _wilson_ci(int(k), int(n))
        return f"{int(k)}/{int(n)} ({int(k) / int(n):.0%}, [{lo:.0%}, {hi:.0%}])"
    return "TBD"


def _fmt_partial(row: dict[str, Any]) -> str:
    if row.get("partial_str"):
        return str(row["partial_str"])
    ps = row.get("partial_stages")
    if isinstance(ps, dict):
        return f"{ps.get('reach', 0)}/{ps.get('grasp', 0)}/{ps.get('lift', 0)}/{ps.get('place', 0)}"
    return "TBD"


def render_protocol_markdown_table(
    rows: list[dict[str, Any]],
    *,
    hardware_meta: str = "TBD",
    calibration_meta: str = "TBD",
    export_check_meta: str = "TBD",
) -> str:
    """Render the exact ``docs/optimization-protocol.md`` §5 Markdown result table + setup footer."""
    header = (
        "| Variant | Precision | Params (M) | GMACs | Size (GB) | Peak RAM (GB) | "
        "p50 / p99 (ms) | Rate (Hz) | Energy/inf (mJ) | Energy/ep (J) | "
        "Success (95% Wilson CI) | Partial (R/G/L/P) |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row.get('variant', 'unnamed')} "
            f"| {row.get('precision', 'TBD')} "
            f"| {_fmt_num(row.get('params_m'), '.1f')} "
            f"| {_fmt_num(row.get('gmacs'), '.3f')} "
            f"| {_fmt_num(row.get('size_gb'), '.3f')} "
            f"| {_fmt_num(row.get('peak_ram_gb'), '.2f')} "
            f"| {_fmt_latency_pair(row)} "
            f"| {_fmt_num(row.get('rate_hz'), '.1f')} "
            f"| {_fmt_num(row.get('energy_inf_mj'), '.1f')} "
            f"| {_fmt_num(row.get('energy_ep_j'), '.1f')} "
            f"| {_fmt_success(row)} "
            f"| {_fmt_partial(row)} |"
        )
    lines.extend([
        "",
        f"- **Hardware / Power mode / JetPack:** {hardware_meta}",
        f"- **Calibration set:** {calibration_meta}",
        f"- **On-device export check (vs FP16):** {export_check_meta}",
    ])
    return "\n".join(lines) + "\n"


def generate_jetson_bench_script(
    out_path: Path,
    *,
    variants: list[dict[str, Any]] | None = None,
    warmup: int = 10,
    runs: int = 100,
    tegrastats_interval_ms: int = 100,
    results_dir: str = "bench/results/82-jetson",
) -> Path:
    """Generate a ready-to-run Jetson Orin Nano ``numbat_bench`` shell script (#82, VLA-07)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    variant_list = variants or [
        {"name": "smolvla_1cam_fp16", "checkpoint": "outputs/models/smolvla_1cam", "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": 1},
        {"name": "smolvla_2cam_fp16", "checkpoint": "outputs/models/smolvla_2cam", "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2},
        {"name": "act_fp16", "checkpoint": "outputs/models/act", "precision": "fp16", "flow_steps": 1, "chunk_len": 50, "num_cameras": 2},
        {"name": "xvla_fp16", "checkpoint": "outputs/models/xvla", "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2},
        {"name": "xvla_int4_w4a16", "checkpoint": "outputs/models/xvla", "quantized_state": "outputs/77-xvla-int4/quantized_state.pt", "precision": "int4_w4a16_g128", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2},
        {"name": "smolvla_int8_ptq", "checkpoint": "outputs/models/smolvla_2cam", "quantized_state": "outputs/77-ptq/quantized_state.pt", "precision": "int8", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2},
        {"name": "smolvla_prune_10pct", "checkpoint": "outputs/78-prune/pruned_10pct", "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2},
        {"name": "smolvla_prune_20pct", "checkpoint": "outputs/78-prune/pruned_20pct", "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2},
        {"name": "smolvla_prune_20pct_kd", "checkpoint": "outputs/79-distill/kd_student", "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2},
        {"name": "smolvla_best_combo", "checkpoint": "outputs/79-distill/kd_student", "quantized_state": "outputs/81-best-combo/quantized_state.pt", "precision": "int8", "flow_steps": 5, "chunk_len": 50, "num_cameras": 2},
    ]

    lines = [
        "#!/usr/bin/env bash",
        "# Jetson Orin Nano benchmark runner for #82 (docs/optimization-protocol.md §1-2).",
        "# Runs numbat_bench with tegrastats, >= 10 untimed warm-up runs, and >= 100 timed runs (batch 1).",
        "set -euo pipefail",
        "",
        f'OUT_ROOT="${{1:-{results_dir}}}"',
        'DATA_ROOT="${2:-}"',
        'DEVICE="${DEVICE:-cuda}"',
        'mkdir -p "${OUT_ROOT}"',
        "",
        'echo "=== Jetson Hardware & Power Metadata ==="',
        'POWER_MODE="$(nvpmodel -q 2>/dev/null | awk -F: \'/Power Mode/{gsub(/^ +| +$/, "", $2); print $2; exit}\' || echo unknown)"',
        'JETPACK="$(head -n 1 /etc/nv_tegra_release 2>/dev/null || echo unknown)"',
        'echo "Power mode : ${POWER_MODE}"',
        'echo "JetPack/L4T: ${JETPACK}"',
        'echo "Free RAM (SYS-01 >= 1.0 GB check):"',
        'free -h || true',
        'which tegrastats >/dev/null 2>&1 && echo "tegrastats : available" || echo "WARNING: tegrastats not found"',
        "",
        "run_variant() {",
        '  local name="$1"',
        '  local ckpt="$2"',
        '  local prec="$3"',
        '  local fsteps="$4"',
        '  local clen="$5"',
        '  local ncams="$6"',
        '  local qstate="${7:-}"',
        '  if [[ ! -d "${ckpt}" ]]; then',
        '    echo "[SKIP] ${name}: checkpoint dir not found (${ckpt})"',
        "    return 0",
        "  fi",
        '  local args=(',
        "    python3 -m numbat_bench run",
        "    --plugin vla.optimize.knob_sweep:CheckpointKnobBenchPlugin",
        '    --option "model_name=${name}"',
        '    --option "checkpoint_dir=${ckpt}"',
        '    --option "device=${DEVICE}"',
        '    --option "flow_steps=${fsteps}"',
        '    --option "chunk_len=${clen}"',
        '    --option "num_cameras=${ncams}"',
        '    --option "precision=${prec}"',
        f"    --warmup {int(warmup)}",
        f"    --runs {int(runs)}",
        f"    --tegrastats-interval-ms {int(tegrastats_interval_ms)}",
        '    --precision "${prec}"',
        '    --power-mode "${POWER_MODE}"',
        '    --jetpack "${JETPACK}"',
        '    --runtime "PyTorch-Jetson"',
        '    --out "${OUT_ROOT}/${name}"',
        "  )",
        '  if [[ -n "${qstate}" && -f "${qstate}" ]]; then',
        '    args+=(--option "quantized_state=${qstate}")',
        "  fi",
        '  if [[ -n "${DATA_ROOT}" && -d "${DATA_ROOT}" ]]; then',
        '    args+=(--option "data_root=${DATA_ROOT}")',
        "  fi",
        '  echo ">>> Benchmarking ${name} (${prec}, flow=${fsteps}, chunk=${clen}, cams=${ncams})"',
        '  "${args[@]}"',
        "}",
        "",
    ]
    for v in variant_list:
        qstate = v.get("quantized_state", "")
        lines.append(
            f'run_variant "{v["name"]}" "{v["checkpoint"]}" "{v.get("precision", "fp16")}" '
            f'"{int(v.get("flow_steps", 10))}" "{int(v.get("chunk_len", 50))}" '
            f'"{int(v.get("num_cameras", 2))}" "{qstate}"'
        )
    lines.extend([
        "",
        'echo "=== Done. Aggregate into protocol Markdown table with: ==="',
        'echo "python3 vla/optimize/run_assignment_suite.py --mode aggregate --inputs-dir ${OUT_ROOT} --out ${OUT_ROOT}/report"',
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def generate_ab_trial_sheet(
    variant_a: str,
    variant_b: str,
    *,
    n_trials: int = 20,
    classes: tuple[str, ...] = ("glue_stick", "small_block"),
    seed: int = 42,
    grid_cells: int = 12,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate a paired, interleaved, blind-scorer live A/B trial sheet (#65 / #83).

    Follows ``docs/optimization-protocol.md`` §3:
    - ``n_trials`` paired trials per condition (default 20 per variant, 40 total).
    - Matched start positions (``object_class``, ``grid_cell``, ``orientation_deg``) across each pair.
    - Interleaved order with balanced AB/BA counterbalancing across pairs.
    - Blind scorer codes (``Policy-X`` / ``Policy-Y``) separated from the unblinding key.
    """
    if n_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {n_trials}")
    if not classes:
        raise ValueError("classes must contain at least one object class")

    rng = random.Random(seed)
    box_map = load_object_box_map()

    blind_codes = ["Policy-X", "Policy-Y"]
    rng.shuffle(blind_codes)
    code_for_cond = {"A": blind_codes[0], "B": blind_codes[1]}
    blind_key = {blind_codes[0]: variant_a, blind_codes[1]: variant_b}

    pair_classes = [classes[i % len(classes)] for i in range(n_trials)]
    rng.shuffle(pair_classes)

    pair_cells = [(i % max(1, grid_cells)) + 1 for i in range(n_trials)]
    rng.shuffle(pair_cells)

    orient_pool = (0, 45, 90, 135, 180, 225, 270, 315)
    pair_orientations = [rng.choice(orient_pool) for _ in range(n_trials)]

    # Strict interleaving per pair, counterbalanced AB vs BA across pairs
    pair_orders = [("A", "B") if i % 2 == 0 else ("B", "A") for i in range(n_trials)]
    rng.shuffle(pair_orders)

    trials: list[dict[str, Any]] = []
    blind_trials: list[dict[str, Any]] = []
    trial_id = 1
    for pair_idx in range(1, n_trials + 1):
        cls_name = pair_classes[pair_idx - 1]
        cell = pair_cells[pair_idx - 1]
        orient = pair_orientations[pair_idx - 1]
        box_id = box_map.get(cls_name)
        for cond in pair_orders[pair_idx - 1]:
            variant = variant_a if cond == "A" else variant_b
            bcode = code_for_cond[cond]
            base_fields = {
                "trial_id": trial_id,
                "pair_id": pair_idx,
                "blind_code": bcode,
                "object_class": cls_name,
                "box_id": box_id,
                "grid_cell": cell,
                "orientation_deg": orient,
                "reach": None,
                "grasp": None,
                "lift": None,
                "place": None,
                "success": None,
                "notes": "",
            }
            blind_trials.append(dict(base_fields))
            trials.append({
                **base_fields,
                "condition": cond,
                "variant": variant,
            })
            trial_id += 1

    md_lines = [
        "# Blind Live A/B Trial Scorer Sheet (#65 / #83)",
        "",
        f"- **Pairs:** {n_trials} ({2 * n_trials} total trials, interleaved within each matched pair)",
        f"- **Classes:** {', '.join(classes)}",
        f"- **Seed:** {seed}",
        "- **Rule:** Score `reach`, `grasp`, `lift`, `place`, and `success` (`1`/`0`) without consulting the unblinding key.",
        "",
        "| Trial | Pair | Blind Policy | Object Class | Box | Grid Cell | Yaw (deg) | Reach | Grasp | Lift | Place | Success | Notes |",
        "|---:|---:|---|---|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|---|",
    ]
    for t in blind_trials:
        md_lines.append(
            f"| {t['trial_id']} | {t['pair_id']} | {t['blind_code']} | {t['object_class']} "
            f"| {t['box_id'] if t['box_id'] is not None else '-'} | {t['grid_cell']} | {t['orientation_deg']} "
            f"| [ ] | [ ] | [ ] | [ ] | [ ] | |"
        )
    scorer_markdown = "\n".join(md_lines) + "\n"

    sheet = {
        "schema_version": 1,
        "variant_a": variant_a,
        "variant_b": variant_b,
        "n_trials_per_condition": n_trials,
        "total_trials": len(trials),
        "classes": list(classes),
        "seed": seed,
        "grid_cells": grid_cells,
        "blind_key": blind_key,
        "trials": trials,
    }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ab_trials_template.json").write_text(json.dumps(sheet, indent=2), encoding="utf-8")
        (out_dir / "ab_scorer_sheet.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "n_trials_per_condition": n_trials,
                    "total_trials": len(blind_trials),
                    "classes": list(classes),
                    "seed": seed,
                    "trials": blind_trials,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (out_dir / "ab_scorer_sheet.md").write_text(scorer_markdown, encoding="utf-8")
        (out_dir / "ab_unblinding_key.json").write_text(
            json.dumps({"variant_a": variant_a, "variant_b": variant_b, "blind_key": blind_key}, indent=2),
            encoding="utf-8",
        )

    return sheet


def _as_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "pass", "ok"):
            return True
        if s in ("0", "false", "no", "fail"):
            return False
    return None


def score_ab_results(
    trials_json: Path | str | dict[str, Any],
    *,
    models_config_path: Path | None = None,
) -> dict[str, Any]:
    """Score completed paired A/B trials with exact Wilson 95 % CIs and VLA-01 / VLA-03 checks."""
    if isinstance(trials_json, (str, Path)):
        data = json.loads(Path(trials_json).read_text(encoding="utf-8"))
    else:
        data = trials_json

    pass_marks = load_vla_pass_marks(models_config_path)
    variant_a = str(data.get("variant_a", "baseline"))
    variant_b = str(data.get("variant_b", "candidate"))
    blind_key: dict[str, str] = dict(data.get("blind_key") or {})
    trials: list[dict[str, Any]] = list(data.get("trials") or [])

    buckets: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
    pair_outcomes: dict[Any, dict[str, bool]] = {}

    for t in trials:
        cond = t.get("condition")
        if cond not in ("A", "B"):
            var = t.get("variant") or blind_key.get(str(t.get("blind_code", "")))
            if var == variant_a:
                cond = "A"
            elif var == variant_b:
                cond = "B"
            else:
                raise ValueError(f"Cannot resolve trial {t.get('trial_id')} to condition A or B")

        succ = _as_bool(t.get("success"))
        if succ is None:
            stages = [_as_bool(t.get(s)) for s in ("reach", "grasp", "lift", "place")]
            if all(s is not None for s in stages):
                succ = all(stages)
            else:
                continue

        rec = {
            "success": bool(succ),
            "reach": bool(_as_bool(t.get("reach")) if _as_bool(t.get("reach")) is not None else succ),
            "grasp": bool(_as_bool(t.get("grasp")) if _as_bool(t.get("grasp")) is not None else succ),
            "lift": bool(_as_bool(t.get("lift")) if _as_bool(t.get("lift")) is not None else succ),
            "place": bool(_as_bool(t.get("place")) if _as_bool(t.get("place")) is not None else succ),
            "object_class": str(t.get("object_class", "unknown")),
            "pair_id": t.get("pair_id"),
        }
        buckets[cond].append(rec)
        if rec["pair_id"] is not None:
            pair_outcomes.setdefault(rec["pair_id"], {})[cond] = rec["success"]

    if not buckets["A"] or not buckets["B"]:
        raise ValueError(
            f"Both conditions must have at least 1 scored trial (got A={len(buckets['A'])}, B={len(buckets['B'])})"
        )

    def _summarize_bucket(name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        k = sum(1 for x in items if x["success"])
        lo, hi = _wilson_ci(k, n)
        stages = {s: sum(1 for x in items if x[s]) for s in ("reach", "grasp", "lift", "place")}
        by_class: dict[str, dict[str, Any]] = {}
        for cls_name in sorted({x["object_class"] for x in items}):
            c_items = [x for x in items if x["object_class"] == cls_name]
            ck = sum(1 for x in c_items if x["success"])
            cn = len(c_items)
            clo, chi = _wilson_ci(ck, cn)
            by_class[cls_name] = {
                "successes": ck,
                "trials": cn,
                "rate": round(ck / cn, 6),
                "ci95_low": round(clo, 6),
                "ci95_high": round(chi, 6),
            }
        return {
            "variant": name,
            "successes": k,
            "trials": n,
            "rate": round(k / n, 6),
            "rate_pct": round(100.0 * k / n, 2),
            "ci95_low": round(lo, 6),
            "ci95_high": round(hi, 6),
            "wilson_ci_95": [round(lo, 6), round(hi, 6)],
            "partial_stages": stages,
            "partial_formatted": f"{stages['reach']}/{stages['grasp']}/{stages['lift']}/{stages['place']}",
            "by_class": by_class,
        }

    base_stats = _summarize_bucket(variant_a, buckets["A"])
    cand_stats = _summarize_bucket(variant_b, buckets["B"])

    delta_pts = round((cand_stats["rate"] - base_stats["rate"]) * 100.0, 2)
    drop_pts = round(max(0.0, (base_stats["rate"] - cand_stats["rate"]) * 100.0), 2)

    paired = {"both_pass": 0, "baseline_only": 0, "candidate_only": 0, "both_fail": 0}
    for outcome in pair_outcomes.values():
        if "A" in outcome and "B" in outcome:
            a_ok, b_ok = outcome["A"], outcome["B"]
            if a_ok and b_ok:
                paired["both_pass"] += 1
            elif a_ok and not b_ok:
                paired["baseline_only"] += 1
            elif not a_ok and b_ok:
                paired["candidate_only"] += 1
            else:
                paired["both_fail"] += 1

    min_rate = float(pass_marks["min_pick_rate"])
    max_drop = float(pass_marks["max_success_drop_pts"])
    vla_01_base = base_stats["rate"] + 1e-9 >= min_rate
    vla_01_cand = cand_stats["rate"] + 1e-9 >= min_rate
    vla_03_drop = drop_pts <= max_drop + 1e-9
    overall_pass = bool(vla_01_cand and vla_03_drop)

    md_lines = [
        "| Condition | Variant | Successes | Rate | Wilson 95% CI | Partial (R/G/L/P) |",
        "|---|---|---:|---:|---|---|",
        f"| Baseline (A) | {base_stats['variant']} | {base_stats['successes']}/{base_stats['trials']} "
        f"| {base_stats['rate_pct']:.1f}% | [{base_stats['ci95_low']:.1%}, {base_stats['ci95_high']:.1%}] "
        f"| {base_stats['partial_formatted']} |",
        f"| Candidate (B) | {cand_stats['variant']} | {cand_stats['successes']}/{cand_stats['trials']} "
        f"| {cand_stats['rate_pct']:.1f}% | [{cand_stats['ci95_low']:.1%}, {cand_stats['ci95_high']:.1%}] "
        f"| {cand_stats['partial_formatted']} |",
        "",
        f"- **Delta (B - A):** {delta_pts:+.2f} pts (drop: {drop_pts:.2f} pts; VLA-03 limit <= {max_drop:.1f} pts -> **{'PASS' if vla_03_drop else 'FAIL'}**)",
        f"- **VLA-01 candidate threshold (>= {min_rate:.0%}):** **{'PASS' if vla_01_cand else 'FAIL'}**",
        f"- **Overall A/B Gate:** **{'PASS' if overall_pass else 'FAIL'}**",
    ]

    return {
        "baseline": base_stats,
        "candidate": cand_stats,
        "comparison": {
            "delta_pts": delta_pts,
            "drop_pts": drop_pts,
            "paired_counts": paired,
        },
        "pass_marks": pass_marks,
        "checks": {
            "vla_01_baseline_pass": vla_01_base,
            "vla_01_candidate_pass": vla_01_cand,
            "vla_03_drop_pass": vla_03_drop,
            "overall_pass": overall_pass,
        },
        "markdown": "\n".join(md_lines) + "\n",
    }


def _row_from_numbat_bench_result(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("metadata") or {}
    lat = (data.get("latency") or {}).get("total") or {}
    sys_info = data.get("system") or {}
    energy_j = data.get("energy_per_inference_j")
    peak_mb = sys_info.get("ram_peak_mb")
    return {
        "variant": meta.get("model", path.parent.name),
        "precision": meta.get("precision", "TBD"),
        "params_m": meta.get("params_m"),
        "gmacs": meta.get("gmacs"),
        "size_gb": meta.get("size_gb"),
        "peak_ram_gb": round(float(peak_mb) / 1024.0, 2) if peak_mb is not None else None,
        "p50_ms": lat.get("p50_ms"),
        "p95_ms": lat.get("p95_ms"),
        "p99_ms": lat.get("p99_ms"),
        "rate_hz": data.get("achieved_hz"),
        "energy_inf_mj": round(float(energy_j) * 1000.0, 2) if energy_j is not None else None,
        "energy_ep_j": None,
        "source_file": str(path),
    }


def aggregate_summaries(inputs_dir: Path) -> list[dict[str, Any]]:
    """Discover and aggregate pre-run PTQ, pruning, KD, knob sweep, and ``numbat_bench`` JSON summaries."""
    inputs_dir = Path(inputs_dir)
    rows: list[dict[str, Any]] = []
    if not inputs_dir.is_dir():
        return rows

    for res_json in sorted(inputs_dir.rglob("result.json")):
        try:
            rows.append(_row_from_numbat_bench_result(res_json))
        except Exception:
            continue

    for ptq_json in sorted(inputs_dir.rglob("ptq_*summary.json")):
        try:
            d = json.loads(ptq_json.read_text(encoding="utf-8"))
            drift = d.get("drift") or {}
            lat = d.get("latency_quant") or d.get("latency_int8_weight_cpu") or {}
            size_mib = d.get("quant_size_mib") or drift.get("quant_size_mib")
            default_prec = f"int{d.get('bits', 8)}"
            prec_label = d.get("precision", default_prec)
            rows.append({
                "variant": f"{d.get('policy_type') or d.get('model', 'model')} ({prec_label})",
                "precision": prec_label,
                "size_gb": round(float(size_mib) / 1024.0, 4) if size_mib is not None else None,
                "p50_ms": lat.get("p50_ms"),
                "p99_ms": lat.get("p99_ms") or lat.get("max_ms"),
                "rate_hz": lat.get("hz_from_mean"),
                "drift_max_abs": drift.get("max_abs_diff"),
                "drift_mse": drift.get("mse"),
                "source_file": str(ptq_json),
            })
        except Exception:
            continue

    for prune_json in sorted(inputs_dir.rglob("pruning_*summary.json")):
        try:
            d = json.loads(prune_json.read_text(encoding="utf-8"))
            model_tag = d.get("policy_type") or d.get("model", "model")
            for vname, v in (d.get("variants") or {}).items():
                p_stats = v.get("pruning") or {}
                lat = v.get("latency") or v.get("latency_cpu") or {}
                fp16_mib = p_stats.get("fp16_mib_after")
                rows.append({
                    "variant": f"{model_tag} ({vname} + recovery)",
                    "precision": "fp16",
                    "params_m": round(float(p_stats["params_after"]) / 1e6, 3) if "params_after" in p_stats else None,
                    "size_gb": round(float(fp16_mib) / 1024.0, 4) if fp16_mib is not None else None,
                    "p50_ms": lat.get("p50_ms"),
                    "p99_ms": lat.get("p99_ms") or lat.get("max_ms"),
                    "rate_hz": lat.get("hz_from_mean"),
                    "source_file": str(prune_json),
                })
        except Exception:
            continue

    return rows


def run_proxy_assignment_suite(
    out_dir: Path,
    *,
    runs: int = 20,
    steps: int = 20,
) -> dict[str, Any]:
    """Run all optimization stages end-to-end on compact proxies and build the complete §5 report."""
    int8_mod = _import_sibling("int8_ptq")
    prune_mod = _import_sibling("ffn_prune")
    distill_mod = _import_sibling("distill")
    knob_mod = _import_sibling("knob_sweep")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # 1. Baseline FP16 + INT8 PTQ + INT4 W4A16 (X-VLA lightweight path) on SmolVLAProxy
    torch.manual_seed(0)
    fp_model = int8_mod.SmolVLAProxy().eval()
    eval_samples = int8_mod._proxy_samples(8, seed=99)
    fp_stats = estimate_params_and_gmacs(fp_model, eval_samples[0])
    fp_lat = int8_mod._bench_latency(fp_model, eval_samples[0], runs=runs, warmup=5)
    rows.append({
        "variant": "Baseline (SmolVLAProxy FP16)",
        "precision": "fp16",
        "params_m": fp_stats["params_m"],
        "gmacs": fp_stats["gmacs"],
        "size_gb": round((fp_stats["params"] * 2) / (1024 ** 3), 4),
        "p50_ms": fp_lat["p50_ms"],
        "p99_ms": fp_lat["p99_ms"],
        "rate_hz": fp_lat["hz_from_mean"],
    })

    ptq8_summary = int8_mod.run_proxy_ptq(out_dir / "77_int8", calib_samples=16, runs=runs, bits=8)
    q8_model, _ = int8_mod.quantize_model_int8(fp_model)
    q8_stats = estimate_params_and_gmacs(q8_model, eval_samples[0])
    rows.append({
        "variant": "INT8 PTQ (SmolVLAProxy)",
        "precision": "int8",
        "params_m": q8_stats["params_m"],
        "gmacs": q8_stats["gmacs"],
        "size_gb": round(ptq8_summary["drift"]["quant_size_mib"] / 1024.0, 4),
        "p50_ms": ptq8_summary["latency_int8_weight_cpu"]["p50_ms"],
        "p99_ms": ptq8_summary["latency_int8_weight_cpu"]["p99_ms"],
        "rate_hz": ptq8_summary["latency_int8_weight_cpu"]["hz_from_mean"],
        "drift_vs_fp16": ptq8_summary["drift"],
    })

    ptq4_summary = int8_mod.run_proxy_ptq(out_dir / "77_int4_xvla", calib_samples=16, runs=runs, bits=4, group_size=128)
    q4_model, _ = int8_mod.quantize_model_int4(fp_model, group_size=128)
    q4_stats = estimate_params_and_gmacs(q4_model, eval_samples[0])
    rows.append({
        "variant": "INT4 W4A16 (X-VLA lightweight path)",
        "precision": "int4_w4a16_g128",
        "params_m": q4_stats["params_m"],
        "gmacs": q4_stats["gmacs"],
        "size_gb": round(ptq4_summary["drift"]["quant_size_mib"] / 1024.0, 4),
        "p50_ms": ptq4_summary["latency_int8_weight_cpu"]["p50_ms"],
        "p99_ms": ptq4_summary["latency_int8_weight_cpu"]["p99_ms"],
        "rate_hz": ptq4_summary["latency_int8_weight_cpu"]["hz_from_mean"],
        "drift_vs_fp16": ptq4_summary["drift"],
    })

    # 2. FFN Pruning 10% and 20% + recovery
    prune_summary = prune_mod.run_proxy_pruning(out_dir / "78_prune", steps=steps, runs=runs)
    for tag in ("prune_10pct", "prune_20pct"):
        v = prune_summary["variants"][tag]
        p_after = v["pruning"]["params_after"]
        rows.append({
            "variant": f"FFN {tag} + recovery",
            "precision": "fp16",
            "params_m": round(p_after / 1e6, 3),
            "gmacs": None,
            "size_gb": round(v["pruning"]["fp16_mib_after"] / 1024.0, 4),
            "p50_ms": v["latency_cpu"]["p50_ms"],
            "p99_ms": v["latency_cpu"]["p99_ms"],
            "rate_hz": v["latency_cpu"]["hz_from_mean"],
        })

    # 3. Knowledge Distillation (Prune 20% + KD vs no-KD)
    kd_summary = distill_mod.run_proxy_distillation(out_dir / "79_distill", steps=steps)
    rows.append({
        "variant": "Prune 20% + KD student",
        "precision": "fp16",
        "params_m": round(kd_summary["student_params"] / 1e6, 3),
        "size_gb": round((kd_summary["student_params"] * 2) / (1024 ** 3), 4),
    })

    # 4. Knob sweep shortlist (proxy)
    knob_cfgs = (knob_mod.DEFAULT_SWEEP[0], knob_mod.DEFAULT_SWEEP[4], knob_mod.DEFAULT_SWEEP[10])
    knob_summary = knob_mod.run_sweep(knob_cfgs, out_dir / "80_knobs", runs=min(runs, 10), warmup=2)
    best_knob = knob_summary["results"][-1]
    rows.append({
        "variant": f"Knob Sweep ({best_knob['name']})",
        "precision": "fp16",
        "p50_ms": best_knob["p50_ms"],
        "p99_ms": best_knob["p99_ms"],
        "rate_hz": best_knob["effective_hz"],
    })

    # 5. Best combination: Prune 20% + INT8 on SwiGLUProxyVLA
    sw_fp = prune_mod.SwiGLUProxyVLA().eval()
    sw_samples = prune_mod._proxy_samples(6, seed=7)
    sw_specs = prune_mod.discover_ffn_blocks(sw_fp)
    sw_pruned, _ = prune_mod.apply_structured_pruning(sw_fp, {s.name: 0.20 for s in sw_specs})
    prune_mod.recovery_finetune(sw_fp, sw_pruned, sw_samples, base_lr=1e-3, lr_divisor=20.0, steps=max(5, steps // 2))
    sw_combo, sw_pmap = int8_mod.quantize_model_int8(sw_pruned)
    int8_mod.verify_no_silent_fp_fallback(sw_combo, sw_pmap)
    combo_drift = int8_mod.measure_ptq_drift(sw_fp, sw_combo, sw_samples, precision_map=sw_pmap)
    combo_stats = estimate_params_and_gmacs(sw_combo, sw_samples[0])
    combo_lat = int8_mod._bench_latency(sw_combo, sw_samples[0], runs=runs, warmup=5)
    rows.append({
        "variant": "Best Combination (Prune 20% + Recovery + INT8)",
        "precision": "int8",
        "params_m": combo_stats["params_m"],
        "gmacs": combo_stats["gmacs"],
        "size_gb": round(combo_drift["quant_size_mib"] / 1024.0, 4),
        "p50_ms": combo_lat["p50_ms"],
        "p99_ms": combo_lat["p99_ms"],
        "rate_hz": combo_lat["hz_from_mean"],
        "drift_vs_fp16": combo_drift,
    })

    jetson_script = generate_jetson_bench_script(out_dir / "jetson_bench_variants.sh")
    ab_sheet = generate_ab_trial_sheet(
        "smolvla_fp16_baseline",
        "smolvla_best_combo",
        n_trials=20,
        classes=("glue_stick", "small_block"),
        seed=42,
        out_dir=out_dir / "ab_trial_sheet",
    )

    export_check_str = (
        f"INT8 max_abs={ptq8_summary['drift']['max_abs_diff']:.4f}, "
        f"mse={ptq8_summary['drift']['mse']:.6f}; "
        f"INT4 max_abs={ptq4_summary['drift']['max_abs_diff']:.4f}, "
        f"mse={ptq4_summary['drift']['mse']:.6f}"
    )
    report_md = render_protocol_markdown_table(
        rows,
        hardware_meta=f"{platform.system()} {platform.machine()} (proxy CPU verification; Jetson #82 pending)",
        calibration_meta="synthetic proxy calibration (16 samples); replace with real val demos on Jetson",
        export_check_meta=export_check_str,
    )
    (out_dir / "assignment_report.md").write_text(report_md, encoding="utf-8")

    summary = {
        "mode": "proxy",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "rows": rows,
        "jetson_bench_script": str(jetson_script),
        "ab_trial_sheet_trials": ab_sheet["total_trials"],
        "report_md": str(out_dir / "assignment_report.md"),
    }
    (out_dir / "assignment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_checkpoint_assignment_suite(
    out_dir: Path,
    *,
    checkpoints: dict[str, Path | None],
    data_root: Path | None = None,
    val_root: Path | None = None,
    repo_id: str = "numbat/local-demonstrations",
    device: str = "cpu",
    calib_samples: int = 32,
    recovery_steps: int = 20,
    distill_steps: int = 50,
    runs: int = 20,
) -> dict[str, Any]:
    """Run all optimization stages across the 4 real model slots (smolvla_1cam, smolvla_2cam, act, xvla)."""
    int8_mod = _import_sibling("int8_ptq")
    prune_mod = _import_sibling("ffn_prune")
    distill_mod = _import_sibling("distill")
    knob_mod = _import_sibling("knob_sweep")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    jetson_variants: list[dict[str, Any]] = []
    drift_notes: list[str] = []

    for slot in MODEL_SLOTS:
        ckpt = checkpoints.get(slot)
        if ckpt is None or not Path(ckpt).is_dir():
            continue
        ckpt = Path(ckpt)
        policy, config, policy_type = int8_mod.load_lerobot_policy(ckpt, device=device)
        static_stats = estimate_params_and_gmacs(policy)
        del policy

        # Quantization step: INT4 W4A16 for X-VLA (~900M -> Jetson 8 GB), INT8 PTQ for SmolVLA/ACT
        bits = 4 if slot == "xvla" or policy_type in ("xvla", "x_vla") else 8
        ptq_dir = out_dir / f"77_{slot}_int{bits}"
        ptq_res = int8_mod.run_checkpoint_ptq(
            ckpt,
            ptq_dir,
            bits=bits,
            group_size=128,
            data_root=data_root,
            repo_id=repo_id,
            calib_samples=calib_samples,
            device=device,
            runs=runs,
        )
        rows.append({
            "variant": f"{slot} (Baseline FP16)",
            "precision": "fp16",
            "params_m": static_stats["params_m"],
            "gmacs": static_stats["gmacs"],
            "size_gb": round(ptq_res["fp16_size_mib"] / 1024.0, 4),
            "p50_ms": ptq_res["latency_fp"]["p50_ms"],
            "p99_ms": ptq_res["latency_fp"]["p99_ms"],
            "rate_hz": ptq_res["latency_fp"]["hz_from_mean"],
        })
        rows.append({
            "variant": f"{slot} ({ptq_res['precision']})",
            "precision": ptq_res["precision"],
            "params_m": static_stats["params_m"],
            "gmacs": static_stats["gmacs"],
            "size_gb": round(ptq_res["quant_size_mib"] / 1024.0, 4),
            "p50_ms": ptq_res["latency_quant"]["p50_ms"],
            "p99_ms": ptq_res["latency_quant"]["p99_ms"],
            "rate_hz": ptq_res["latency_quant"]["hz_from_mean"],
        })
        drift_notes.append(
            f"{slot} {ptq_res['precision']}: max_abs={ptq_res['drift']['max_abs_diff']:.4f}, "
            f"mse={ptq_res['drift']['mse']:.6f}"
        )
        ncams = 1 if slot == "smolvla_1cam" else 2
        jetson_variants.append({"name": f"{slot}_fp16", "checkpoint": str(ckpt), "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": ncams})
        jetson_variants.append({"name": f"{slot}_{ptq_res['precision']}", "checkpoint": str(ckpt), "quantized_state": ptq_res.get("quantized_state_path") or "", "precision": ptq_res["precision"], "flow_steps": 10, "chunk_len": 50, "num_cameras": ncams})

    # Primary SmolVLA checkpoint for #78 pruning, #79 KD, #80 knob sweep, #81 best combination
    primary_ckpt = checkpoints.get("smolvla_2cam") or checkpoints.get("smolvla_1cam")
    if primary_ckpt is not None and Path(primary_ckpt).is_dir():
        primary_ckpt = Path(primary_ckpt)
        prune_dir = out_dir / "78_prune"
        prune_res = prune_mod.run_checkpoint_pruning(
            primary_ckpt,
            prune_dir,
            data_root=data_root,
            repo_id=repo_id,
            target_ratios=(0.10, 0.20),
            calib_samples=min(16, calib_samples),
            recovery_steps=recovery_steps,
            device=device,
            runs=runs,
        )
        for tag, v in prune_res["variants"].items():
            rows.append({
                "variant": f"smolvla ({tag} + recovery)",
                "precision": "fp16",
                "params_m": round(v["pruning"]["params_after"] / 1e6, 3),
                "size_gb": round(v["pruning"]["fp16_mib_after"] / 1024.0, 4),
                "p50_ms": v["latency"]["p50_ms"],
                "p99_ms": v["latency"]["p99_ms"],
                "rate_hz": v["latency"]["hz_from_mean"],
            })
            if v.get("saved_checkpoint"):
                jetson_variants.append({"name": f"smolvla_{tag}", "checkpoint": v["saved_checkpoint"], "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2})

        pruned_20_dir = prune_res["variants"].get("pruned_20pct", {}).get("saved_checkpoint")
        kd_student_dir: Path | None = None
        if pruned_20_dir and Path(pruned_20_dir).is_dir():
            kd_res = distill_mod.run_checkpoint_distillation(
                primary_ckpt,
                Path(pruned_20_dir),
                out_dir / "79_distill",
                data_root=data_root,
                val_root=val_root,
                repo_id=repo_id,
                steps=distill_steps,
                device=device,
            )
            kd_student_dir = Path(kd_res["kd_student"]["saved_checkpoint"])
            rows.append({
                "variant": "smolvla (Prune 20% + KD)",
                "precision": "fp16",
                "params_m": round(kd_res["student_params"] / 1e6, 3),
                "size_gb": round((kd_res["student_params"] * 2) / (1024 ** 3), 4),
            })
            jetson_variants.append({"name": "smolvla_prune20_kd", "checkpoint": str(kd_student_dir), "precision": "fp16", "flow_steps": 10, "chunk_len": 50, "num_cameras": 2})

        knob_res = knob_mod.run_checkpoint_knob_sweep(
            primary_ckpt,
            out_dir / "80_knobs",
            data_root=data_root,
            repo_id=repo_id,
            runs=runs,
            warmup=min(5, runs),
            device=device,
        )
        if knob_res["results"]:
            best_name = knob_res["shortlist_for_83"][0] if knob_res["shortlist_for_83"] else knob_res["results"][0]["name"]
            best_row = next((r for r in knob_res["results"] if r["name"] == best_name), knob_res["results"][0])
            rows.append({
                "variant": f"smolvla Knob Sweep ({best_row['name']})",
                "precision": "fp16",
                "p50_ms": best_row["p50_ms"],
                "p99_ms": best_row["p99_ms"],
                "rate_hz": best_row["effective_hz"],
            })

        # Best combination: Prune 20% + KD + INT8 PTQ
        if kd_student_dir is not None and kd_student_dir.is_dir():
            combo_policy, _, _ptype, _ = prune_mod.load_pruned_checkpoint(kd_student_dir, device=device)
            q_combo, pmap_combo = int8_mod.quantize_model_int8(combo_policy)
            int8_mod.verify_no_silent_fp_fallback(q_combo, pmap_combo)
            combo_dir = out_dir / "81_best_combo"
            combo_dir.mkdir(parents=True, exist_ok=True)
            combo_state = combo_dir / "quantized_state.pt"
            torch.save(
                {"format": "numbat_weight_only_int8_v1", "bits": 8, "state_dict": {k: v.detach().cpu() for k, v in q_combo.state_dict().items()}},
                combo_state,
            )
            combo_stats = estimate_params_and_gmacs(q_combo)
            rows.append({
                "variant": "Best Combination (Prune 20% + KD + INT8 + flow=5)",
                "precision": "int8",
                "params_m": combo_stats["params_m"],
                "gmacs": combo_stats["gmacs"],
                "size_gb": combo_stats["size_gb"],
            })
            jetson_variants.append({
                "name": "smolvla_best_combo",
                "checkpoint": str(kd_student_dir),
                "quantized_state": str(combo_state),
                "precision": "int8",
                "flow_steps": 5,
                "chunk_len": 50,
                "num_cameras": 2,
            })

    jetson_script = generate_jetson_bench_script(out_dir / "jetson_bench_variants.sh", variants=jetson_variants or None)
    ab_sheet = generate_ab_trial_sheet(
        "smolvla_fp16_baseline",
        "smolvla_best_combo",
        n_trials=20,
        classes=("glue_stick", "small_block"),
        seed=42,
        out_dir=out_dir / "ab_trial_sheet",
    )
    report_md = render_protocol_markdown_table(
        rows,
        hardware_meta=f"{platform.system()} {platform.machine()} / device={device}",
        calibration_meta=f"{data_root or 'synthetic'} ({calib_samples} samples)",
        export_check_meta="; ".join(drift_notes) if drift_notes else "TBD",
    )
    (out_dir / "assignment_report.md").write_text(report_md, encoding="utf-8")

    summary = {
        "mode": "checkpoints",
        "device": device,
        "rows": rows,
        "jetson_bench_script": str(jetson_script),
        "ab_trial_sheet_trials": ab_sheet["total_trials"],
        "report_md": str(out_dir / "assignment_report.md"),
    }
    (out_dir / "assignment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Numbat VLA optimization assignment suite runner (#76-#83)")
    parser.add_argument("--mode", choices=["proxy", "checkpoints", "aggregate", "ab-sheet", "score-ab", "jetson-script"], default="proxy")
    parser.add_argument("--smolvla-1cam", type=Path, default=None)
    parser.add_argument("--smolvla-2cam", type=Path, default=None)
    parser.add_argument("--act", type=Path, default=None)
    parser.add_argument("--xvla", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--val-root", type=Path, default=None)
    parser.add_argument("--repo-id", default="numbat/local-demonstrations")
    parser.add_argument("--inputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--calib-samples", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--distill-steps", type=int, default=50)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--variant-a", default="smolvla_fp16_baseline")
    parser.add_argument("--variant-b", default="smolvla_best_combo")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--classes", nargs="+", default=["glue_stick", "small_block"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials-json", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/assignment-suite"))
    args = parser.parse_args(argv)

    if args.mode == "proxy":
        result = run_proxy_assignment_suite(args.out, runs=args.runs, steps=args.steps)
    elif args.mode == "checkpoints":
        result = run_checkpoint_assignment_suite(
            args.out,
            checkpoints={
                "smolvla_1cam": args.smolvla_1cam,
                "smolvla_2cam": args.smolvla_2cam,
                "act": args.act,
                "xvla": args.xvla,
            },
            data_root=args.data_root,
            val_root=args.val_root,
            repo_id=args.repo_id,
            device=args.device,
            calib_samples=args.calib_samples,
            recovery_steps=args.steps,
            distill_steps=args.distill_steps,
            runs=args.runs,
        )
    elif args.mode == "aggregate":
        args.out.mkdir(parents=True, exist_ok=True)
        rows = aggregate_summaries(args.inputs_dir)
        md = render_protocol_markdown_table(rows)
        (args.out / "assignment_report.md").write_text(md, encoding="utf-8")
        result = {"mode": "aggregate", "rows_count": len(rows), "report_md": str(args.out / "assignment_report.md"), "rows": rows}
        (args.out / "assignment_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.mode == "ab-sheet":
        result = generate_ab_trial_sheet(
            args.variant_a,
            args.variant_b,
            n_trials=args.n_trials,
            classes=tuple(args.classes),
            seed=args.seed,
            out_dir=args.out,
        )
    elif args.mode == "score-ab":
        if args.trials_json is None:
            parser.error("--trials-json is required for --mode score-ab")
        result = score_ab_results(args.trials_json)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "ab_score_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (args.out / "ab_score_summary.md").write_text(result["markdown"], encoding="utf-8")
    else:
        script_path = generate_jetson_bench_script(args.out / "jetson_bench_variants.sh")
        result = {"mode": "jetson-script", "script": str(script_path)}

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
