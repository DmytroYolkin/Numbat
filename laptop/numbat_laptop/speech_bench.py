"""Benchmark faster-whisper sizes and alternatives on the #52 speech dataset (#53)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Sequence

from numbat_config import load_config
from numbat_laptop.parser import CommandParser, ParseError
from numbat_laptop.speech_dataset import SpeechDatasetRecorder
from numbat_laptop.whisper_bench import pcm16_wav_to_float32

try:
    from numbat_bench.stats import latency_summary, wilson_ci
except ImportError:  # pragma: no cover - pure-Python fallback if bench is not installed
    Z_95 = 1.959963984540054

    def _percentile(values: Sequence[float], q: float) -> float:
        xs = sorted(values)
        pos = (len(xs) - 1) * q / 100.0
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

    def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
        n = len(latencies_ms)
        if n == 0:
            raise ValueError("no latencies")
        mean = sum(latencies_ms) / n
        var = sum((x - mean) ** 2 for x in latencies_ms) / (n - 1) if n > 1 else 0.0
        return {
            "n": n,
            "p50_ms": _percentile(latencies_ms, 50),
            "p95_ms": _percentile(latencies_ms, 95),
            "p99_ms": _percentile(latencies_ms, 99),
            "max_ms": max(latencies_ms),
            "min_ms": min(latencies_ms),
            "mean_ms": mean,
            "std_ms": math.sqrt(var),
            "hz_from_mean": 1000.0 / mean if mean > 0 else float("inf"),
        }

    def wilson_ci(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
        if n <= 0:
            raise ValueError("n must be positive")
        if not 0 <= successes <= n:
            raise ValueError(f"successes must be in [0, n], got {successes}/{n}")
        p = successes / n
        denom = 1.0 + z * z / n
        centre = (p + z * z / (2.0 * n)) / denom
        half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
        lo = 0.0 if successes == 0 else max(0.0, centre - half)
        hi = 1.0 if successes == n else min(1.0, centre + half)
        return lo, hi


_PUNCT_RE = re.compile(r"[^\w\s']")


def normalize_words(text: str) -> list[str]:
    """Lowercase and strip punctuation except apostrophes for WER comparison."""
    cleaned = _PUNCT_RE.sub(" ", text.casefold())
    return cleaned.split()


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        return _levenshtein(b, a)
    prev = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, start=1):
        curr = [i]
        for j, tok_b in enumerate(b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def word_error_rate(pairs: Sequence[tuple[str, str]]) -> dict[str, float | int]:
    """Compute corpus-level WER = sum(edits) / sum(ref_words) over (reference, hypothesis) pairs."""
    total_edits = 0
    total_ref_words = 0
    for ref, hyp in pairs:
        ref_w = normalize_words(ref)
        hyp_w = normalize_words(hyp)
        total_edits += _levenshtein(ref_w, hyp_w)
        total_ref_words += len(ref_w)
    wer = total_edits / total_ref_words if total_ref_words > 0 else 0.0
    return {"wer": wer, "edits": total_edits, "ref_words": total_ref_words}


def expected_scope_for_action(action: str) -> str:
    """Return expected scope string for a TaskCommand action."""
    if action in ("collect", "sort"):
        return "all"
    return ""


def _expected_label(entry: dict[str, Any]) -> str:
    if entry["split_type"] == "negative":
        return f"negative:{entry.get('category', 'unknown')}"
    act = entry["expected_action"]
    cls = entry.get("expected_object_class", "")
    return f"{act}:{cls}" if cls else act


def _rate_block(successes: int, total: int) -> dict[str, Any]:
    if total == 0:
        return {"successes": 0, "total": 0, "rate": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    lo, hi = wilson_ci(successes, total)
    return {
        "successes": successes,
        "total": total,
        "rate": successes / total,
        "ci95_low": lo,
        "ci95_high": hi,
    }


def make_faster_whisper_fn(
    model_name: str,
    compute_type: str = "int8",
    *,
    device: str = "cpu",
    cpu_threads: int = 0,
    beam_size: int = 1,
    vad_filter: bool = False,
    initial_prompt: str = "",
    condition_on_previous_text: bool = True,
) -> Callable[[Any], str]:
    """Load faster-whisper model and return a callable(float32_audio) -> transcript."""
    fw = importlib.import_module("faster_whisper")
    model = fw.WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )
    prompt = initial_prompt.strip() or None

    def _run(audio_f32: Any) -> str:
        segments, _ = model.transcribe(
            audio_f32,
            language="en",
            beam_size=beam_size,
            vad_filter=vad_filter,
            initial_prompt=prompt,
            condition_on_previous_text=condition_on_previous_text,
        )
        return " ".join(s.text.strip() for s in list(segments)).strip()

    return _run


def evaluate_dataset(
    dataset_dir: str | Path,
    transcriber: Callable[[Any], str],
    parser: CommandParser,
    *,
    model_name: str,
    params_m: float | None = None,
    config_dir: str | Path | None = None,
    warmup: int = 10,
    task_id: str = "bench-task",
    phone_overhead_ms: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a speech-to-text transcriber + CommandParser on the #52 dataset."""
    root = Path(dataset_dir)
    recorder = SpeechDatasetRecorder(root, parser=parser, config_dir=config_dir)
    entries_map = recorder.latest_entries()
    entries = [entries_map[cid] for cid in sorted(entries_map)]
    if not entries:
        raise ValueError(f"No recorded clips found in {root}")

    # Load all WAVs upfront so disk I/O does not pollute inference timing;
    # decode raw WAV bytes per clip inside timed section just like control_server.
    raw_wavs: dict[str, bytes] = {}
    for e in entries:
        raw_wavs[e["clip_id"]] = (root / e["wav_path"]).read_bytes()

    if warmup > 0:
        first_pcm, _ = pcm16_wav_to_float32(raw_wavs[entries[0]["clip_id"]])
        for _ in range(warmup):
            transcriber(first_pcm)

    latencies_all: list[float] = []
    latencies_laptop: list[float] = []
    latencies_phone: list[float] = []

    cmd_correct = 0
    cmd_total = 0
    neg_false_actions = 0
    neg_total = 0

    wer_all_pairs: list[tuple[str, str]] = []
    wer_cmd_pairs: list[tuple[str, str]] = []
    wer_neg_pairs: list[tuple[str, str]] = []

    by_device: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_distance: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_action: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_class: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    errors: list[dict[str, Any]] = []

    for e in entries:
        cid = e["clip_id"]
        wav_bytes = raw_wavs[cid]

        t0 = time.perf_counter_ns()
        pcm, _ = pcm16_wav_to_float32(wav_bytes)
        hyp = transcriber(pcm).strip()
        try:
            parsed = parser.parse(hyp, task_id=task_id, source="voice")
            parse_err: str | None = None
        except ParseError as exc:
            parsed = None
            parse_err = exc.code
        t1 = time.perf_counter_ns()

        lat_ms = (t1 - t0) / 1_000_000.0
        latencies_all.append(lat_ms)
        dev = str(e.get("device", ""))
        if "laptop" in dev.lower():
            latencies_laptop.append(lat_ms)
        else:
            latencies_phone.append(lat_ms)

        ref = str(e.get("reference_transcript", ""))
        wer_all_pairs.append((ref, hyp))

        exp_lbl = _expected_label(e)
        if parsed is not None:
            pred_lbl = f"{parsed.action}:{parsed.object_class}" if parsed.object_class else parsed.action
        else:
            pred_lbl = f"rejected:{parse_err}"
        confusion[exp_lbl][pred_lbl] += 1

        if e["split_type"] == "command":
            wer_cmd_pairs.append((ref, hyp))
            cmd_total += 1
            exp_act = str(e.get("expected_action", ""))
            exp_cls = str(e.get("expected_object_class", ""))
            exp_scope = expected_scope_for_action(exp_act)
            ok = (
                parsed is not None
                and parsed.action == exp_act
                and parsed.object_class == exp_cls
                and parsed.scope == exp_scope
            )
            if ok:
                cmd_correct += 1
            else:
                errors.append(
                    {
                        "clip_id": cid,
                        "split_type": "command",
                        "speaker_id": e.get("speaker_id", ""),
                        "device": dev,
                        "distance_m": e.get("distance_m"),
                        "category": e.get("category", ""),
                        "reference_transcript": ref,
                        "hypothesis_transcript": hyp,
                        "expected": exp_lbl,
                        "predicted": pred_lbl,
                        "error_code": parse_err or "mismatch",
                    }
                )

            by_device[dev][0] += int(ok)
            by_device[dev][1] += 1
            dist_key = f"{float(e.get('distance_m', 0.0)):.1f}"
            by_distance[dist_key][0] += int(ok)
            by_distance[dist_key][1] += 1
            by_action[exp_act][0] += int(ok)
            by_action[exp_act][1] += 1
            if exp_cls:
                by_class[exp_cls][0] += int(ok)
                by_class[exp_cls][1] += 1
        else:
            wer_neg_pairs.append((ref, hyp))
            neg_total += 1
            if parsed is not None:
                neg_false_actions += 1
                errors.append(
                    {
                        "clip_id": cid,
                        "split_type": "negative",
                        "speaker_id": e.get("speaker_id", ""),
                        "device": dev,
                        "distance_m": e.get("distance_m"),
                        "category": e.get("category", ""),
                        "reference_transcript": ref,
                        "hypothesis_transcript": hyp,
                        "expected": exp_lbl,
                        "predicted": pred_lbl,
                        "error_code": "false_action",
                    }
                )

    lat_all_summary = latency_summary(latencies_all)
    lat_laptop_summary = latency_summary(latencies_laptop) if latencies_laptop else None
    lat_phone_summary = latency_summary(latencies_phone) if latencies_phone else None
    phone_with_tunnel_p95_ms = (
        lat_phone_summary["p95_ms"] + phone_overhead_ms
        if lat_phone_summary is not None
        else None
    )

    return {
        "model": model_name,
        "params_m": params_m,
        "clips_total": len(entries),
        "commands": _rate_block(cmd_correct, cmd_total),
        "false_actions": _rate_block(neg_false_actions, neg_total),
        "wer": {
            "all": word_error_rate(wer_all_pairs),
            "commands": word_error_rate(wer_cmd_pairs),
            "negatives": word_error_rate(wer_neg_pairs),
        },
        "latency_ms": {
            "all": lat_all_summary,
            "laptop": lat_laptop_summary,
            "phone": lat_phone_summary,
            "phone_overhead_ms": phone_overhead_ms,
            "phone_with_tunnel_p95_ms": phone_with_tunnel_p95_ms,
        },
        "breakdowns": {
            "device": {k: _rate_block(v[0], v[1]) for k, v in sorted(by_device.items())},
            "distance_m": {k: _rate_block(v[0], v[1]) for k, v in sorted(by_distance.items())},
            "action": {k: _rate_block(v[0], v[1]) for k, v in sorted(by_action.items())},
            "object_class": {k: _rate_block(v[0], v[1]) for k, v in sorted(by_class.items())},
        },
        "confusion": {k: dict(sorted(v.items())) for k, v in sorted(confusion.items())},
        "errors": errors,
    }


def select_smallest_passing(
    results: Sequence[dict[str, Any]],
    selection_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Apply SPE-01/02/03 selection rules to model evaluation results."""
    min_acc = float(selection_cfg["min_command_accuracy"])
    max_false = int(selection_cfg["max_false_actions"])
    max_p95_ms = float(selection_cfg["max_p95_speech_to_command_s"]) * 1000.0

    evaluations: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []

    for r in results:
        cmd = r["commands"]
        fa = r["false_actions"]
        lat = r["latency_ms"]

        min_correct_int = math.ceil(min_acc * cmd["total"]) if cmd["total"] > 0 else 0
        acc_ok = cmd["total"] > 0 and cmd["successes"] >= min_correct_int and cmd["rate"] >= min_acc
        fa_ok = fa["successes"] <= max_false

        laptop_p95 = lat["laptop"]["p95_ms"] if lat["laptop"] is not None else lat["all"]["p95_ms"]
        phone_p95 = lat["phone_with_tunnel_p95_ms"]
        laptop_lat_ok = laptop_p95 <= max_p95_ms
        phone_lat_ok = phone_p95 is None or phone_p95 <= max_p95_ms
        lat_ok = laptop_lat_ok and phone_lat_ok

        passed = acc_ok and fa_ok and lat_ok
        ev = {
            "model": r["model"],
            "params_m": r.get("params_m"),
            "passed": passed,
            "acc_ok": acc_ok,
            "fa_ok": fa_ok,
            "laptop_lat_ok": laptop_lat_ok,
            "phone_lat_ok": phone_lat_ok,
        }
        evaluations.append(ev)
        if passed:
            passing.append(ev)

    passing.sort(key=lambda x: (float("inf") if x["params_m"] is None else float(x["params_m"]), x["model"]))
    selected = passing[0]["model"] if passing else None
    return {
        "rule": selection_cfg.get("rule", "smallest_passing"),
        "selected": selected,
        "thresholds": {
            "min_command_accuracy": min_acc,
            "max_false_actions": max_false,
            "max_p95_speech_to_command_ms": max_p95_ms,
        },
        "evaluations": evaluations,
    }


def render_markdown_summary(
    results: Sequence[dict[str, Any]],
    selection: dict[str, Any],
) -> str:
    """Render Markdown comparison table for reports."""
    ev_by_model = {e["model"]: e for e in selection["evaluations"]}
    lines = [
        "| Model | Params (M) | Commands | Acc (95% Wilson CI) | False Actions (95% CI) | WER (Cmd / All) | Laptop p50 / p95 / p99 (ms) | Phone+Tunnel p95 (ms) | Pass |",
        "|---|---:|---:|---|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        cmd = r["commands"]
        fa = r["false_actions"]
        lat = r["latency_ms"]
        lap = lat["laptop"] or lat["all"]
        ph_p95 = f"{lat['phone_with_tunnel_p95_ms']:.1f}" if lat["phone_with_tunnel_p95_ms"] is not None else "n/a"
        passed = "PASS" if ev_by_model[r["model"]]["passed"] else "FAIL"
        params_s = f"{r['params_m']:.0f}" if r.get("params_m") is not None else "?"
        lines.append(
            f"| `{r['model']}` | {params_s} | {cmd['successes']}/{cmd['total']} | "
            f"{cmd['rate']:.1%} [{cmd['ci95_low']:.1%}, {cmd['ci95_high']:.1%}] | "
            f"{fa['successes']}/{fa['total']} [{fa['ci95_low']:.1%}, {fa['ci95_high']:.1%}] | "
            f"{r['wer']['commands']['wer']:.1%} / {r['wer']['all']['wer']:.1%} | "
            f"{lap['p50_ms']:.1f} / {lap['p95_ms']:.1f} / {lap['p99_ms']:.1f} | "
            f"{ph_p95} | {passed} |"
        )
    return "\n".join(lines)


def plot_benchmark_results(
    results: Sequence[dict[str, Any]],
    selection: dict[str, Any],
    out_dir: str | Path,
) -> list[Path]:
    """Generate benchmark comparison plots in out_dir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    models = [r["model"] for r in results]
    x = np.arange(len(models))

    # 1. Accuracy + 95% Wilson CI
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    rates = [r["commands"]["rate"] * 100.0 for r in results]
    yerr_lo = [rates[i] - results[i]["commands"]["ci95_low"] * 100.0 for i in range(len(results))]
    yerr_hi = [results[i]["commands"]["ci95_high"] * 100.0 - rates[i] for i in range(len(results))]
    colors = ["#2e7d32" if any(e["model"] == m and e["passed"] for e in selection["evaluations"]) else "#c62828" for m in models]
    bars = ax.bar(x, rates, yerr=[yerr_lo, yerr_hi], capsize=6, color=colors, alpha=0.88, width=0.52)
    thresh_pct = selection["thresholds"]["min_command_accuracy"] * 100.0
    ax.axhline(thresh_pct, color="#111111", linestyle="--", linewidth=1.2, label=f"SPE-01 threshold ({thresh_pct:.0f}% = 143/150)")
    for i, bar in enumerate(bars):
        cmd = results[i]["commands"]
        fa = results[i]["false_actions"]
        top_y = cmd["ci95_high"] * 100.0 + 1.2
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(103.5, top_y),
            f"{cmd['successes']}/{cmd['total']} ({cmd['rate']:.1%})\nFA: {fa['successes']}/{fa['total']}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Command Accuracy (%)")
    ax.set_title("Whisper int8 Command Accuracy (95% Wilson CI) & False Actions")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    acc_path = out / "accuracy_wilson.png"
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)
    created.append(acc_path)

    # 2. Latency Percentiles
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    w = 0.20
    p50 = [(r["latency_ms"]["laptop"] or r["latency_ms"]["all"])["p50_ms"] for r in results]
    p95 = [(r["latency_ms"]["laptop"] or r["latency_ms"]["all"])["p95_ms"] for r in results]
    p99 = [(r["latency_ms"]["laptop"] or r["latency_ms"]["all"])["p99_ms"] for r in results]
    ph95 = [r["latency_ms"]["phone_with_tunnel_p95_ms"] or 0.0 for r in results]

    b1 = ax.bar(x - 1.5 * w, p50, width=w, label="Laptop p50", color="#42a5f5")
    b2 = ax.bar(x - 0.5 * w, p95, width=w, label="Laptop p95", color="#1e88e5")
    b3 = ax.bar(x + 0.5 * w, p99, width=w, label="Laptop p99", color="#0d47a1")
    b4 = ax.bar(x + 1.5 * w, ph95, width=w, label="Phone + Tunnel p95", color="#fb8c00")

    max_p95 = selection["thresholds"]["max_p95_speech_to_command_ms"]
    ax.axhline(max_p95, color="#c62828", linestyle="--", linewidth=1.2, label=f"SPE-02 p95 budget ({max_p95:.0f} ms)")
    for grp in (b1, b2, b3, b4):
        for bar in grp:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2.0, h + 25, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, rotation=45)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Latency (ms)")
    ax.set_ylim(0, max(max_p95 * 1.15, max(p99 + ph95) * 1.22))
    ax.set_title("Speech-to-Command Latency Percentiles (faster-whisper int8, CPU)")
    ax.legend(loc="upper left", ncol=2, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    lat_path = out / "latency_percentiles.png"
    fig.savefig(lat_path, dpi=150)
    plt.close(fig)
    created.append(lat_path)

    # 3. Confusion Matrix for selected (or highest-accuracy) model
    target_name = selection["selected"] or max(results, key=lambda r: r["commands"]["successes"])["model"]
    target_res = next(r for r in results if r["model"] == target_name)
    conf = target_res["confusion"]
    exp_labels = sorted(conf.keys())
    pred_set = sorted({p for row in conf.values() for p in row.keys()})
    mat = np.zeros((len(exp_labels), len(pred_set)), dtype=int)
    for i, el in enumerate(exp_labels):
        for j, pl in enumerate(pred_set):
            mat[i, j] = conf[el].get(pl, 0)

    fig, ax = plt.subplots(figsize=(max(7.5, 0.85 * len(pred_set) + 2.5), max(4.8, 0.45 * len(exp_labels) + 1.8)))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(pred_set)))
    ax.set_yticks(np.arange(len(exp_labels)))
    ax.set_xticklabels(pred_set, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(exp_labels, fontsize=8)
    ax.set_xlabel("Predicted Command / Rejection")
    ax.set_ylabel("Expected Label")
    ax.set_title(f"Confusion Matrix — {target_name} (int8)")
    thresh = mat.max() / 2.0 if mat.size else 0.0
    for i in range(len(exp_labels)):
        for j in range(len(pred_set)):
            val = mat[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=8, color="white" if val > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
    fig.tight_layout()
    conf_path = out / "confusion_selected.png"
    fig.savefig(conf_path, dpi=150)
    plt.close(fig)
    created.append(conf_path)

    return created


def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numbat-speech-bench", description=__doc__)
    ap.add_argument("--dataset", required=True, help="Path to #52 speech dataset directory")
    ap.add_argument("--config", default=None, help="Path to config directory (default: auto-discover)")
    ap.add_argument("--models", nargs="*", default=None, help="Optional subset of model names (default: models.yaml candidates)")
    ap.add_argument("--beam-size", type=int, default=1)
    ap.add_argument("--vad-filter", action="store_true")
    ap.add_argument("--initial-prompt", default="")
    ap.add_argument("--no-condition-on-previous-text", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cpu-threads", type=int, default=0)
    ap.add_argument("--phone-overhead-ms", type=float, default=257.0,
                    help="Tunnel upload + opus decode overhead in ms (default 257 ms from #18 phone p95)")
    ap.add_argument("--out", required=True, help="Output directory for results.json and summary.md")
    ap.add_argument("--plots-dir", default=None, help="Optional directory for PNG plots (defaults to --out)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    speech_cfg = cfg.models["speech"]
    compute_type = str(speech_cfg["compute_type"])
    candidates = speech_cfg["candidates"]
    if args.models:
        wanted = set(args.models)
        candidates = [c for c in candidates if c["name"] in wanted]
        missing = wanted - {c["name"] for c in candidates}
        for m in sorted(missing):
            candidates.append({"name": m, "role": "optional", "params_m": None})

    parser = CommandParser(args.config)
    results: list[dict[str, Any]] = []
    for cand in candidates:
        name = cand["name"]
        params_m = cand.get("params_m")
        fn = make_faster_whisper_fn(
            name,
            compute_type,
            cpu_threads=args.cpu_threads,
            beam_size=args.beam_size,
            vad_filter=args.vad_filter,
            initial_prompt=args.initial_prompt,
            condition_on_previous_text=not args.no_condition_on_previous_text,
        )
        res = evaluate_dataset(
            args.dataset,
            fn,
            parser,
            model_name=name,
            params_m=params_m,
            config_dir=args.config,
            warmup=args.warmup,
            phone_overhead_ms=args.phone_overhead_ms,
        )
        res["role"] = cand.get("role", "candidate")
        results.append(res)

    selection = select_smallest_passing(results, speech_cfg["selection"])
    md_summary = render_markdown_summary(results, selection)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = Path(args.plots_dir) if args.plots_dir else out_dir
    plot_benchmark_results(results, selection, plots_dir)

    payload = {
        "runtime": {
            "faster_whisper": _pkg_ver("faster-whisper"),
            "ctranslate2": _pkg_ver("ctranslate2"),
            "compute_type": compute_type,
            "beam_size": args.beam_size,
            "vad_filter": args.vad_filter,
            "initial_prompt": args.initial_prompt,
            "condition_on_previous_text": not args.no_condition_on_previous_text,
            "warmup": args.warmup,
        },
        "selection": selection,
        "results": results,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(md_summary + "\n", encoding="utf-8")
    print(md_summary)
    print(f"\nSelected model: {selection['selected']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
