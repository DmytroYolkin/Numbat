"""Tests for #52 speech command test-set plan, recorder, validator, dataset card, and /record API."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import struct
import threading
import urllib.error
import urllib.request
import wave

import pytest

from numbat_laptop.control_server import ControlServer, NoopBridge, create_http_server
from numbat_laptop.parser import CommandParser
from numbat_laptop.speech_dataset import (
    EXPECTED_COMMANDS,
    EXPECTED_NEGATIVES,
    EXPECTED_TOTAL,
    SpeechDatasetRecorder,
    build_recording_plan,
    render_dataset_card,
    validate_dataset,
    verify_plan_against_parser,
)

CONFIG = Path(__file__).resolve().parents[2] / "config"


def make_tone_wav(seconds: float = 0.8, amp: int = 4000, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    nframes = int(seconds * rate)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = bytearray()
        for i in range(nframes):
            val = int(amp * math.sin(2.0 * math.pi * 440.0 * i / rate))
            frames.extend(struct.pack("<h", val))
        w.writeframes(bytes(frames))
    return buf.getvalue()


def test_plan_counts_coverage_and_parser_agreement():
    plan = build_recording_plan(CONFIG)
    assert len(plan) == EXPECTED_TOTAL == 250
    cmds = [p for p in plan if p["split_type"] == "command"]
    negs = [p for p in plan if p["split_type"] == "negative"]
    assert len(cmds) == EXPECTED_COMMANDS == 150
    assert len(negs) == EXPECTED_NEGATIVES == 100

    assert len({p["clip_id"] for p in plan}) == 250
    assert len({p["speaker_id"] for p in plan}) == 10
    assert {p["expected_action"] for p in cmds} == {"collect", "sort", "pause", "continue", "stop"}
    assert {p["expected_object_class"] for p in cmds if p["expected_action"] == "collect"} == {
        "screwdriver", "eraser", "glue_stick", "small_block"
    }
    assert {p["category"] for p in negs} == {"question", "negation", "unknown_object", "unrelated"}
    assert {p["target_device"] for p in plan} == {"laptop", "phone_1", "phone_2"}
    assert {p["target_distance_m"] for p in plan} == {0.5, 1.0}

    parser = CommandParser(CONFIG)
    assert verify_plan_against_parser(plan, parser) == []


def test_recorder_save_retake_consent_and_warnings(tmp_path: Path):
    rec = SpeechDatasetRecorder(tmp_path / "ds", parser=CommandParser(CONFIG), config_dir=CONFIG)
    tone = make_tone_wav(seconds=0.8, amp=4000)

    with pytest.raises(PermissionError):
        rec.save_clip(tone, clip_id="spk01_001", speaker_id="spk01", device="laptop", distance_m=0.5, consent=False)

    entry1 = rec.save_clip(
        make_tone_wav(seconds=0.2, amp=10),
        clip_id="spk01_001",
        speaker_id="spk01",
        device="laptop",
        distance_m=0.5,
        consent=True,
    )
    assert "too_short" in entry1["warnings"]
    assert "near_silent" in entry1["warnings"]

    # Retake overwrites active WAV and deduplicates in latest_entries().
    entry2 = rec.save_clip(
        tone,
        clip_id="spk01_001",
        speaker_id="spk01",
        device="laptop",
        distance_m=0.5,
        consent=True,
    )
    assert entry2["warnings"] == []
    latest = rec.latest_entries()
    assert list(latest.keys()) == ["spk01_001"]
    assert latest["spk01_001"]["sha256"] == entry2["sha256"]
    assert rec.audio_path_for("spk01_001").read_bytes() == tone


def test_validate_complete_dataset_and_render_card(tmp_path: Path):
    ds_dir = tmp_path / "ds_full"
    rec = SpeechDatasetRecorder(ds_dir, parser=CommandParser(CONFIG), config_dir=CONFIG)
    wav_bytes = make_tone_wav(seconds=0.7, amp=3000)

    for item in rec.plan:
        rec.save_clip(
            wav_bytes,
            clip_id=item["clip_id"],
            speaker_id=item["speaker_id"],
            device=item["target_device"],
            distance_m=item["target_distance_m"],
            consent=True,
            room="quiet",
        )

    report = validate_dataset(ds_dir, config_dir=CONFIG)
    assert report["ok"] is True, report["errors"]
    assert report["errors"] == []
    assert report["summary"]["recorded_total"] == 250

    card = render_dataset_card(ds_dir, config_dir=CONFIG)
    assert "VALID (pass)" in card
    assert "250 / 250 (150 commands + 100 negatives)" in card
    assert "`screwdriver`" in card
    assert "`question`" in card

    # Removing one WAV fails validation cleanly.
    (ds_dir / "clips" / "spk01_001.wav").unlink()
    bad_report = validate_dataset(ds_dir, config_dir=CONFIG)
    assert bad_report["ok"] is False
    assert any("missing WAV file" in err for err in bad_report["errors"])


def test_validate_four_speakers_with_min_speakers_override(tmp_path: Path):
    ds_dir = tmp_path / "ds_4spk"
    rec = SpeechDatasetRecorder(ds_dir, parser=CommandParser(CONFIG), config_dir=CONFIG)
    wav_bytes = make_tone_wav(seconds=0.7, amp=3000)
    speakers = ("person_a", "person_b", "person_c", "person_d")

    for idx, item in enumerate(rec.plan):
        rec.save_clip(
            wav_bytes,
            clip_id=item["clip_id"],
            speaker_id=speakers[idx % len(speakers)],
            device=item["target_device"],
            distance_m=item["target_distance_m"],
            consent=True,
        )

    strict = validate_dataset(ds_dir, config_dir=CONFIG)
    assert strict["ok"] is False
    assert any("10 distinct speakers" in err for err in strict["errors"])

    relaxed = validate_dataset(ds_dir, config_dir=CONFIG, min_speakers=4)
    assert relaxed["ok"] is True, relaxed["errors"]
    assert any("4 distinct speakers" in w for w in relaxed["warnings"])


def test_streamed_wav_ffffffff_header_is_canonicalized(tmp_path: Path):
    rec = SpeechDatasetRecorder(tmp_path / "ds_stream", parser=CommandParser(CONFIG), config_dir=CONFIG)
    good = bytearray(make_tone_wav(seconds=0.6, amp=3000))
    # Simulate `ffmpeg -f wav pipe:1` which writes 0xFFFFFFFF in RIFF and data chunk sizes.
    good[4:8] = b"\xff\xff\xff\xff"
    data_idx = bytes(good).find(b"data")
    assert data_idx != -1
    good[data_idx + 4 : data_idx + 8] = b"\xff\xff\xff\xff"

    entry = rec.save_clip(
        bytes(good),
        clip_id="spk01_001",
        speaker_id="spk01",
        device="phone_1",
        distance_m=0.5,
        consent=True,
    )
    assert entry["duration_s"] == pytest.approx(0.6, abs=0.01)
    with wave.open(str(rec.audio_path_for("spk01_001")), "rb") as w:
        assert w.getnframes() == int(0.6 * 16000)


def _req(url: str, *, method: str = "GET", body: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_record_endpoints_disabled_when_no_recorder(tmp_path: Path):
    srv = ControlServer(NoopBridge(), CommandParser(CONFIG), None, access_code="sec", timing_log=tmp_path / "t.jsonl")
    httpd = create_http_server(srv, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        assert _req(f"{base}/record")[0] == 404
        assert _req(f"{base}/api/record/plan", headers={"X-Access-Code": "sec"})[0] == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_record_endpoints_flow(tmp_path: Path):
    rec = SpeechDatasetRecorder(tmp_path / "rec", parser=CommandParser(CONFIG), config_dir=CONFIG)
    srv = ControlServer(
        NoopBridge(),
        CommandParser(CONFIG),
        lambda _audio: "collect all screwdrivers",
        access_code="sec",
        recorder=rec,
    )
    httpd = create_http_server(srv, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        st_page, html = _req(f"{base}/record")
        assert st_page == 200 and b"Numbat Speech Test Set (#52)" in html

        assert _req(f"{base}/api/record/plan")[0] == 401
        st_plan, raw_plan = _req(f"{base}/api/record/plan", headers={"X-Access-Code": "sec"})
        assert st_plan == 200
        plan_json = json.loads(raw_plan)
        assert len(plan_json["plan"]) == 250
        assert plan_json["speech_preview"] is True

        wav_bytes = make_tone_wav(seconds=0.6, amp=3500)
        st_post, raw_post = _req(
            f"{base}/api/record/clip",
            method="POST",
            body=wav_bytes,
            headers={
                "X-Access-Code": "sec",
                "X-Clip-Id": "spk01_001",
                "X-Speaker-Id": "spk01",
                "X-Device": "phone_1",
                "X-Distance-M": "0.5",
                "X-Consent": "true",
                "X-Room": "quiet",
            },
        )
        assert st_post == 200, raw_post
        post_json = json.loads(raw_post)
        assert post_json["ok"] is True
        assert post_json["record"]["whisper_preview"] == "collect all screwdrivers"
        assert post_json["summary"]["recorded_total"] == 1

        st_audio, got_wav = _req(f"{base}/api/record/audio/spk01_001", headers={"X-Access-Code": "sec"})
        assert st_audio == 200 and got_wav == wav_bytes
    finally:
        httpd.shutdown()
        httpd.server_close()
