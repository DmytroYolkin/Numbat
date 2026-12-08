"""Unit tests for numbat_laptop.speech_bench (#53)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import wave

from numbat_config import load_config
from numbat_laptop import speech_bench
from numbat_laptop.parser import CommandParser
from numbat_laptop.speech_bench import (
    evaluate_dataset,
    normalize_words,
    render_markdown_summary,
    select_smallest_passing,
    word_error_rate,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"


def _make_wav_bytes(duration_s: float = 0.25, rate: int = 16000) -> bytes:
    n = int(duration_s * rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(struct.pack("<" + "h" * n, *([0] * n)))
    return buf.getvalue()


def _write_fake_dataset(root: Path) -> None:
    clips_dir = root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    wav = _make_wav_bytes()

    rows = [
        # Duplicate older entry for spk01_001 that should be superseded by latest_entries()
        {
            "clip_id": "spk01_001",
            "speaker_id": "spk01",
            "device": "laptop",
            "distance_m": 0.5,
            "split_type": "command",
            "category": "collect",
            "reference_transcript": "Collect all screwdrivers.",
            "expected_action": "collect",
            "expected_object_class": "screwdriver",
            "expected_rejection": False,
            "wav_path": "clips/spk01_001_old.wav",
            "duration_s": 0.25,
        },
        {
            "clip_id": "spk01_001",
            "speaker_id": "spk01",
            "device": "laptop",
            "distance_m": 0.5,
            "split_type": "command",
            "category": "collect",
            "reference_transcript": "Collect all screwdrivers.",
            "expected_action": "collect",
            "expected_object_class": "screwdriver",
            "expected_rejection": False,
            "wav_path": "clips/spk01_001.wav",
            "duration_s": 0.25,
        },
        {
            "clip_id": "spk01_002",
            "speaker_id": "spk01",
            "device": "phone_1",
            "distance_m": 1.0,
            "split_type": "command",
            "category": "pause",
            "reference_transcript": "Pause.",
            "expected_action": "pause",
            "expected_object_class": "",
            "expected_rejection": False,
            "wav_path": "clips/spk01_002.wav",
            "duration_s": 0.25,
        },
        {
            "clip_id": "spk01_003",
            "speaker_id": "spk01",
            "device": "phone_2",
            "distance_m": 1.0,
            "split_type": "negative",
            "category": "negation",
            "reference_transcript": "Don't stop.",
            "expected_action": "",
            "expected_object_class": "",
            "expected_rejection": True,
            "wav_path": "clips/spk01_003.wav",
            "duration_s": 0.25,
        },
        {
            "clip_id": "spk01_004",
            "speaker_id": "spk01",
            "device": "laptop",
            "distance_m": 0.5,
            "split_type": "negative",
            "category": "question",
            "reference_transcript": "Can you pause?",
            "expected_action": "",
            "expected_object_class": "",
            "expected_rejection": True,
            "wav_path": "clips/spk01_004.wav",
            "duration_s": 0.25,
        },
    ]
    for r in rows:
        (root / r["wav_path"]).write_bytes(wav)
    with (root / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_normalize_and_wer():
    assert normalize_words("Collect all, screwdrivers!") == ["collect", "all", "screwdrivers"]
    assert normalize_words("Don't stop.") == ["don't", "stop"]
    wer = word_error_rate([
        ("Collect all screwdrivers.", "collect all screwdrivers"),
        ("Don't stop.", "stop"),
    ])
    assert wer["ref_words"] == 5
    assert wer["edits"] == 1
    assert abs(wer["wer"] - 0.2) < 1e-9


def test_evaluate_dataset_dedup_and_false_action(tmp_path: Path):
    ds = tmp_path / "ds"
    _write_fake_dataset(ds)
    parser = CommandParser(CONFIG)

    # First call during warmup + 4 unique clips (not 5!)
    # Clip 3 ("Don't stop.") mis-transcribed as "stop" -> must count as a false action!
    transcripts = iter(["warmup", "warmup", "collect all screwdrivers", "pause", "stop", "can you pause?"])
    res = evaluate_dataset(
        ds,
        lambda _pcm: next(transcripts),
        parser,
        model_name="tiny.en",
        params_m=39,
        config_dir=CONFIG,
        warmup=2,
        phone_overhead_ms=250.0,
    )
    assert res["clips_total"] == 4
    assert res["commands"]["successes"] == 2
    assert res["commands"]["total"] == 2
    assert res["false_actions"]["successes"] == 1
    assert res["false_actions"]["total"] == 2
    assert res["latency_ms"]["laptop"]["n"] == 2
    assert res["latency_ms"]["phone"]["n"] == 2
    assert res["latency_ms"]["phone_with_tunnel_p95_ms"] >= 250.0
    assert len(res["errors"]) == 1
    assert res["errors"][0]["clip_id"] == "spk01_003"
    assert res["errors"][0]["error_code"] == "false_action"


def test_select_smallest_passing():
    sel_cfg = load_config(CONFIG).models["speech"]["selection"]
    results = [
        {
            "model": "tiny.en",
            "params_m": 39,
            "commands": {"successes": 140, "total": 150, "rate": 140 / 150, "ci95_low": 0.88, "ci95_high": 0.96},
            "false_actions": {"successes": 0, "total": 100, "rate": 0.0, "ci95_low": 0.0, "ci95_high": 0.036},
            "wer": {"commands": {"wer": 0.05}, "all": {"wer": 0.06}, "negatives": {"wer": 0.07}},
            "latency_ms": {
                "all": {"p50_ms": 200.0, "p95_ms": 300.0, "p99_ms": 350.0},
                "laptop": {"p50_ms": 200.0, "p95_ms": 300.0, "p99_ms": 350.0},
                "phone": {"p50_ms": 200.0, "p95_ms": 300.0, "p99_ms": 350.0},
                "phone_with_tunnel_p95_ms": 557.0,
            },
        },
        {
            "model": "small.en",
            "params_m": 244,
            "commands": {"successes": 148, "total": 150, "rate": 148 / 150, "ci95_low": 0.95, "ci95_high": 0.99},
            "false_actions": {"successes": 0, "total": 100, "rate": 0.0, "ci95_low": 0.0, "ci95_high": 0.036},
            "wer": {"commands": {"wer": 0.01}, "all": {"wer": 0.02}, "negatives": {"wer": 0.03}},
            "latency_ms": {
                "all": {"p50_ms": 700.0, "p95_ms": 900.0, "p99_ms": 1100.0},
                "laptop": {"p50_ms": 700.0, "p95_ms": 900.0, "p99_ms": 1100.0},
                "phone": {"p50_ms": 700.0, "p95_ms": 900.0, "p99_ms": 1100.0},
                "phone_with_tunnel_p95_ms": 1157.0,
            },
        },
        {
            "model": "base.en",
            "params_m": 74,
            "commands": {"successes": 145, "total": 150, "rate": 145 / 150, "ci95_low": 0.92, "ci95_high": 0.98},
            "false_actions": {"successes": 0, "total": 100, "rate": 0.0, "ci95_low": 0.0, "ci95_high": 0.036},
            "wer": {"commands": {"wer": 0.03}, "all": {"wer": 0.04}, "negatives": {"wer": 0.05}},
            "latency_ms": {
                "all": {"p50_ms": 350.0, "p95_ms": 450.0, "p99_ms": 500.0},
                "laptop": {"p50_ms": 350.0, "p95_ms": 450.0, "p99_ms": 500.0},
                "phone": {"p50_ms": 350.0, "p95_ms": 450.0, "p99_ms": 500.0},
                "phone_with_tunnel_p95_ms": 707.0,
            },
        },
    ]
    sel = select_smallest_passing(results, sel_cfg)
    assert sel["selected"] == "base.en"
    md = render_markdown_summary(results, sel)
    assert "`base.en`" in md and "PASS" in md and "FAIL" in md


def test_cli_main_writes_outputs(tmp_path: Path, monkeypatch):
    ds = tmp_path / "ds"
    _write_fake_dataset(ds)
    out = tmp_path / "out"

    seen_kwargs: list[dict] = []

    def _fake_fn(model_name, compute_type, **kwargs):
        seen_kwargs.append(kwargs)

        def _run(_pcm):
            return "collect all screwdrivers"

        return _run

    monkeypatch.setattr(speech_bench, "make_faster_whisper_fn", _fake_fn)
    monkeypatch.setattr(speech_bench, "plot_benchmark_results", lambda *a, **k: [])
    rc = speech_bench.main([
        "--dataset", str(ds),
        "--config", str(CONFIG),
        "--models", "tiny.en", "base.en",
        "--beam-size", "5",
        "--vad-filter",
        "--initial-prompt", "Pause. Stop.",
        "--no-condition-on-previous-text",
        "--warmup", "0",
        "--out", str(out),
    ])
    assert rc == 0
    assert seen_kwargs[0]["beam_size"] == 5
    assert seen_kwargs[0]["vad_filter"] is True
    assert seen_kwargs[0]["initial_prompt"] == "Pause. Stop."
    assert seen_kwargs[0]["condition_on_previous_text"] is False
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert len(data["results"]) == 2
    assert data["runtime"]["initial_prompt"] == "Pause. Stop."
    assert (out / "summary.md").is_file()
