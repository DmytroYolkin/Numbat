"""Unit tests for numbat_laptop.whisper_bench and numbat_laptop.ptt_server (#18)."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
from pathlib import Path
import threading
import types
import urllib.error
import urllib.request
import wave

import numpy as np
import pytest

from numbat_laptop.ptt_server import DEFAULT_MAX_UPLOAD_BYTES, create_server
from numbat_laptop.whisper_bench import WhisperPlugin, pcm16_wav_to_float32


def _make_wav_bytes(duration_s: float = 0.5, rate: int = 16000, channels: int = 1) -> bytes:
    nframes = int(duration_s * rate)
    samples = np.zeros(nframes * channels, dtype="<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_pcm16_wav_to_float32_valid_and_rejects_bad_format(tmp_path: Path):
    wav_path = tmp_path / "ok.wav"
    wav_path.write_bytes(_make_wav_bytes(duration_s=1.0, rate=16000, channels=1))
    arr, dur = pcm16_wav_to_float32(wav_path)
    assert arr.dtype == np.float32
    assert len(arr) == 16000
    assert dur == pytest.approx(1.0)

    with pytest.raises(ValueError, match="mono WAV"):
        pcm16_wav_to_float32(_make_wav_bytes(channels=2))
    with pytest.raises(ValueError, match="16000 Hz"):
        pcm16_wav_to_float32(_make_wav_bytes(rate=44100))

    # Streamed WAV from `ffmpeg -f wav pipe:1` may carry a 0xFFFFFFFF data-chunk placeholder.
    streamed = bytearray(_make_wav_bytes(duration_s=0.5))
    data_idx = streamed.index(b"data")
    streamed[data_idx + 4 : data_idx + 8] = b"\xff\xff\xff\xff"
    arr_s, dur_s = pcm16_wav_to_float32(bytes(streamed))
    assert len(arr_s) == 8000
    assert dur_s == pytest.approx(0.5)


def test_whisper_plugin_with_mock_faster_whisper(monkeypatch, tmp_path: Path):
    wav_path = tmp_path / "cmd_3s.wav"
    wav_path.write_bytes(_make_wav_bytes(duration_s=3.0))

    class FakeModel:
        def __init__(self, model_name, device="cpu", compute_type="int8", cpu_threads=0):
            self.init_args = (model_name, device, compute_type, cpu_threads)

        def transcribe(self, audio, language="en", beam_size=1, vad_filter=False):
            # Return a generator to verify infer() materializes it
            def _gen():
                yield types.SimpleNamespace(text=" Collect all ")
                yield types.SimpleNamespace(text="screwdrivers. ")

            return _gen(), types.SimpleNamespace(language="en")

    fake_fw = types.SimpleNamespace(WhisperModel=FakeModel)
    monkeypatch.setattr("numbat_laptop.whisper_bench.importlib.import_module", lambda name: fake_fw)

    plugin = WhisperPlugin(model="base.en", compute_type="int8", audio_path=str(wav_path))
    plugin.load()
    raw = plugin.sample_input(0)
    x = plugin.preprocess(raw)
    segs = plugin.infer(x)
    assert isinstance(segs, list) and len(segs) == 2
    transcript = plugin.postprocess(segs)
    assert transcript == "Collect all screwdrivers."
    meta = plugin.setup()
    assert meta["model_variant"] == "base.en"
    assert meta["precision"] == "int8"
    assert "3.00s @ 16kHz mono" in meta["input_size"]


def test_ptt_server_endpoints(tmp_path: Path):
    log_file = tmp_path / "phone.jsonl"
    srv = create_server(
        "127.0.0.1",
        0,
        model_name="base.en",
        compute_type="int8",
        transcriber=lambda audio: "collect all screwdrivers",
        log_file=log_file,
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "Numbat EC-10" in html
        assert "/api/upload-bench" in html

        health = json.loads(urllib.request.urlopen(base + "/api/health").read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["whisper_loaded"] is True

        req_bench = urllib.request.Request(
            base + "/api/upload-bench",
            data=b"x" * 50000,
            method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        bench_res = json.loads(urllib.request.urlopen(req_bench).read().decode("utf-8"))
        assert bench_res["bytes"] == 50000

        req_tr = urllib.request.Request(
            base + "/api/transcribe",
            data=_make_wav_bytes(duration_s=0.5),
            method="POST",
            headers={"Content-Type": "application/octet-stream", "X-Audio-Mime": "audio/wav"},
        )
        tr_res = json.loads(urllib.request.urlopen(req_tr).read().decode("utf-8"))
        assert tr_res["transcript"] == "collect all screwdrivers"
        assert tr_res["parsed"]["action"] == "collect"
        assert tr_res["parsed"]["object_class"] == "screwdriver"
        assert log_file.is_file()
    finally:
        srv.shutdown()
        srv.server_close()


@contextlib.contextmanager
def _running_server(**kwargs):
    """Start a ptt server on a free port with a mock transcriber (no faster-whisper needed)."""
    srv = create_server("127.0.0.1", 0, transcriber=lambda audio: "collect all screwdrivers", **kwargs)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


def _post_headers_only(port: int, path: str, headers: dict[str, str]) -> tuple[int, dict]:
    """Send a POST with the given headers but no body, so the server must answer before reading one."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.putrequest("POST", path)
        for name, value in headers.items():
            conn.putheader(name, value)
        conn.endheaders()
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def _request(port: int, path: str, data: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method="POST" if data is not None else "GET",
        headers=headers or {},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


@pytest.mark.parametrize("path", ["/api/transcribe", "/api/upload-bench"])
def test_ptt_server_rejects_oversize_body_before_reading(path: str):
    with _running_server() as port:
        # Only headers are sent: a 413 proves the server rejected without waiting for the body.
        status, body = _post_headers_only(port, path, {"Content-Length": str(DEFAULT_MAX_UPLOAD_BYTES + 1)})
        assert status == 413
        assert "exceeds limit" in body["error"]


def test_ptt_server_upload_limit_flag_and_length_header():
    with _running_server(max_upload_bytes=1000) as port:
        assert _request(port, "/api/upload-bench", b"x" * 1000)[0] == 200
        assert _post_headers_only(port, "/api/upload-bench", {"Content-Length": "1001"})[0] == 413
        assert _post_headers_only(port, "/api/transcribe", {})[0] == 411
        assert _post_headers_only(port, "/api/transcribe", {"Content-Length": "abc"})[0] == 400
        assert _post_headers_only(port, "/api/upload-bench", {"Content-Length": "-5"})[0] == 400


def test_ptt_server_access_code():
    wav = _make_wav_bytes(duration_s=0.5)
    with _running_server(access_code="numbat-123") as port:
        # The page itself is served without a code and offers the code field.
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode("utf-8")
        assert 'id="accessCode"' in html
        assert "X-Access-Code" in html

        for headers in ({}, {"X-Access-Code": "wrong"}, {"X-Access-Code": ""}):
            assert _request(port, "/api/health", headers=headers)[0] == 401
            # Headers only: the 401 must come before any body is read.
            for path in ("/api/upload-bench", "/api/transcribe"):
                status, body = _post_headers_only(port, path, {**headers, "Content-Length": "100"})
                assert status == 401
                assert "X-Access-Code" in body["error"]

        good = {"X-Access-Code": "numbat-123"}
        assert _request(port, "/api/health", headers=good)[0] == 200
        status, bench = _request(port, "/api/upload-bench", b"x" * 100, good)
        assert (status, bench["bytes"]) == (200, 100)
        status, tr = _request(port, "/api/transcribe", wav, good)
        assert status == 200
        assert tr["parsed"]["object_class"] == "screwdriver"


def test_ptt_server_rejects_bad_settings():
    with pytest.raises(ValueError):
        create_server("127.0.0.1", 0, access_code="")
    with pytest.raises(ValueError):
        create_server("127.0.0.1", 0, max_upload_bytes=0)


def test_make_faster_whisper_transcriber_enables_vad_filter(monkeypatch):
    from types import SimpleNamespace
    from numbat_laptop import ptt_server

    calls = []

    class _FakeModel:
        def __init__(self, model_name, device, compute_type):
            self.args = (model_name, device, compute_type)

        def transcribe(self, audio, **kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(text=" pause ")], None

    fake_fw = SimpleNamespace(WhisperModel=_FakeModel)
    monkeypatch.setattr(ptt_server.importlib, "import_module", lambda name: fake_fw)

    fn = ptt_server.make_faster_whisper_transcriber("base.en", "int8")
    out = fn([0.0, 0.1])
    assert out == "pause"
    assert calls[0]["vad_filter"] is True
    assert calls[0]["condition_on_previous_text"] is False

