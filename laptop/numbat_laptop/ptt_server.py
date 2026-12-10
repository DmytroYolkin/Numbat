"""Minimal push-to-talk HTTPS-tunnel test server for EC-10 (#18).

This is an EC-10 measurement tool only: it times Whisper and phone uploads through a
Cloudflare quick tunnel. It is NOT the #49 control server and publishes nothing to ROS.

Because a quick tunnel is public, request bodies are capped (``--max-upload-bytes``) and
``--access-code`` can require an ``X-Access-Code`` header on every ``/api/*`` request.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import importlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from numbat_laptop.parser import CommandParser, ParseError
from numbat_laptop.whisper_bench import pcm16_wav_to_float32


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Numbat EC-10 Push-To-Talk</title>
  <style>
    :root { font-family: system-ui, -apple-system, sans-serif; color: #111; background: #f6f7f9; }
    body { max-width: 560px; margin: 0 auto; padding: 16px; }
    .card { background: #fff; border-radius: 12px; padding: 16px; margin-bottom: 14px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 13px; font-weight: 600; }
    .ok { background: #dcfce7; color: #166534; }
    .warn { background: #fef3c7; color: #92400e; }
    button { width: 100%; padding: 16px; border: 0; border-radius: 10px; font-size: 18px; font-weight: 700; cursor: pointer; }
    #recBtn { background: #2563eb; color: #fff; }
    #recBtn.recording { background: #dc2626; }
    #benchBtn { background: #0f766e; color: #fff; margin-top: 8px; font-size: 15px; padding: 12px; }
    pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 13px; white-space: pre-wrap; }
    .meta { font-size: 13px; color: #475569; margin-top: 8px; }
    #accessCode { width: 100%; box-sizing: border-box; padding: 10px; margin-top: 6px; font-size: 16px; border: 1px solid #cbd5e1; border-radius: 8px; }
  </style>
</head>
<body>
  <div class="card">
    <h2 style="margin:0 0 8px">Numbat EC-10 Voice &amp; Tunnel Check</h2>
    <div id="envBadge" class="badge warn">Checking HTTPS &amp; mic...</div>
    <div class="meta" id="envMeta"></div>
  </div>

  <div class="card">
    <label for="accessCode" class="meta">Access code (only if the server was started with --access-code)</label>
    <input id="accessCode" type="password" autocomplete="off" />
  </div>

  <div class="card">
    <button id="recBtn" type="button">Tap to Record Command</button>
    <div class="meta" id="recStatus">Say e.g. "collect all screwdrivers", "sort everything", "pause", "stop".</div>
    <pre id="transcribeOut">Waiting for recording...</pre>
  </div>

  <div class="card">
    <button id="benchBtn" type="button">Run 50 KB Upload Test (10x)</button>
    <pre id="benchOut">Not run yet.</pre>
  </div>

  <script>
    const envBadge = document.getElementById("envBadge");
    const envMeta = document.getElementById("envMeta");
    const recBtn = document.getElementById("recBtn");
    const recStatus = document.getElementById("recStatus");
    const transcribeOut = document.getElementById("transcribeOut");
    const benchBtn = document.getElementById("benchBtn");
    const benchOut = document.getElementById("benchOut");
    const accessCode = document.getElementById("accessCode");

    function apiHeaders(extra) {
      const h = Object.assign({}, extra);
      if (accessCode.value) h["X-Access-Code"] = accessCode.value;
      return h;
    }

    const secure = window.isSecureContext;
    const hasMic = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
    envBadge.textContent = (secure && hasMic) ? "HTTPS + Mic Ready" : "Mic Unavailable (check HTTPS)";
    envBadge.className = "badge " + ((secure && hasMic) ? "ok" : "warn");
    envMeta.textContent = `Origin: ${location.origin} | UA: ${navigator.userAgent.slice(0, 90)}`;

    function pickMime() {
      if (typeof MediaRecorder === "undefined") return "";
      for (const m of ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"]) {
        if (MediaRecorder.isTypeSupported(m)) return m;
      }
      return "";
    }

    let recorder = null;
    let chunks = [];
    let stream = null;
    let startedAt = 0;

    recBtn.addEventListener("click", async () => {
      if (!recorder) {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
          const mime = pickMime();
          recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
          chunks = [];
          recorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunks.push(e.data); };
          recorder.onstop = async () => {
            const clipMs = Math.round(performance.now() - startedAt);
            const blob = new Blob(chunks, { type: recorder.mimeType || "application/octet-stream" });
            stream.getTracks().forEach(t => t.stop());
            recorder = null;
            recBtn.textContent = "Tap to Record Command";
            recBtn.classList.remove("recording");
            recStatus.textContent = `Uploading ${(blob.size / 1024).toFixed(1)} KB (${blob.type || "raw"}, ${clipMs} ms clip)...`;
            const t0 = performance.now();
            try {
              const resp = await fetch("/api/transcribe", {
                method: "POST",
                headers: apiHeaders({ "Content-Type": "application/octet-stream", "X-Audio-Mime": blob.type || "" }),
                body: blob
              });
              const rttMs = (performance.now() - t0).toFixed(1);
              const data = await resp.json();
              data.client_rtt_ms = Number(rttMs);
              data.clip_duration_ms = clipMs;
              transcribeOut.textContent = JSON.stringify(data, null, 2);
              recStatus.textContent = `Done in ${rttMs} ms RTT (Whisper ${data.whisper_ms ?? "?"} ms).`;
            } catch (err) {
              transcribeOut.textContent = "Upload/transcribe error: " + err;
              recStatus.textContent = "Error.";
            }
          };
          startedAt = performance.now();
          recorder.start();
          recBtn.textContent = "Tap to Stop & Transcribe";
          recBtn.classList.add("recording");
          recStatus.textContent = "Recording...";
        } catch (err) {
          recStatus.textContent = "Mic permission failed: " + err;
        }
      } else {
        recorder.stop();
      }
    });

    function pct(sorted, p) {
      const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
      return sorted[idx];
    }

    benchBtn.addEventListener("click", async () => {
      benchBtn.disabled = true;
      benchOut.textContent = "Uploading 10 x 50 KB payloads...";
      const payload = new Uint8Array(50000);
      const times = [];
      try {
        for (let i = 0; i < 10; i++) {
          const t0 = performance.now();
          const r = await fetch("/api/upload-bench", {
            method: "POST",
            headers: apiHeaders({ "Content-Type": "application/octet-stream" }),
            body: payload
          });
          const data = await r.json();
          if (!r.ok) throw new Error(`HTTP ${r.status}: ${data.error ?? ""}`);
          times.push(performance.now() - t0);
        }
        const s = [...times].sort((a, b) => a - b);
        benchOut.textContent = JSON.stringify({
          payload_bytes: 50000,
          trials: times.length,
          p50_ms: Number(pct(s, 50).toFixed(1)),
          p95_ms: Number(pct(s, 95).toFixed(1)),
          max_ms: Number(s[s.length - 1].toFixed(1)),
          all_ms: times.map(x => Number(x.toFixed(1)))
        }, null, 2);
      } catch (err) {
        benchOut.textContent = "Upload bench error: " + err;
      } finally {
        benchBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


def _decode_audio_with_pyav(audio_bytes: bytes) -> bytes:
    """Decode browser audio (webm/opus/mp4/ogg) to 16 kHz mono PCM16 WAV via PyAV."""
    import io  # noqa: PLC0415
    import wave  # noqa: PLC0415
    import av  # noqa: PLC0415

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    pcm_chunks: list[bytes] = []
    with av.open(io.BytesIO(audio_bytes)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise RuntimeError("No audio stream found in clip")
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                pcm_chunks.append(bytes(out_frame.planes[0]))
        for out_frame in resampler.resample(None):
            pcm_chunks.append(bytes(out_frame.planes[0]))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"".join(pcm_chunks))
    return buf.getvalue()


def decode_audio_to_pcm16_wav(audio_bytes: bytes) -> bytes:
    """Convert uploaded browser audio (webm/mp4/ogg/wav) to 16 kHz mono 16-bit WAV via ffmpeg or PyAV."""
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            pcm16_wav_to_float32(audio_bytes)
            return audio_bytes
        except ValueError:
            pass

    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"],
            input=audio_bytes,
            capture_output=True,
            timeout=15.0,
            check=False,
        )
    except FileNotFoundError:
        return _decode_audio_with_pyav(audio_bytes)

    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg decode failed (rc={proc.returncode}): {err}")
    return proc.stdout


DEFAULT_MAX_UPLOAD_BYTES = 2_000_000
ACCESS_CODE_HEADER = "X-Access-Code"


@dataclass
class ServerState:
    model_name: str
    compute_type: str
    transcriber: Callable[[Any], str] | None
    parser: CommandParser
    log_file: Path | None
    lock: threading.Lock
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    access_code: str | None = None


def make_faster_whisper_transcriber(
    model_name: str,
    compute_type: str,
    *,
    vad_filter: bool = True,
    condition_on_previous_text: bool = False,
) -> Callable[[Any], str]:
    """Load faster-whisper model once and return a callable(float32_audio) -> str."""
    fw = importlib.import_module("faster_whisper")
    model = fw.WhisperModel(model_name, device="cpu", compute_type=compute_type)

    def _run(audio_f32: Any) -> str:
        segments, _ = model.transcribe(
            audio_f32,
            language="en",
            beam_size=1,
            vad_filter=vad_filter,
            condition_on_previous_text=condition_on_previous_text,
        )
        return " ".join(s.text.strip() for s in list(segments)).strip()

    return _run


def make_handler(state: ServerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stderr.write(f"[ptt] {self.address_string()} - {format % args}\n")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _reject(self, status: int, message: str) -> None:
            # Any request body is left unread, so the connection must not be reused.
            self.close_connection = True
            self._send_json(status, {"error": message})

        def _authorized(self) -> bool:
            """Check the access code on /api/* requests; send 401 and return False if it fails."""
            if not self.path.startswith("/api/") or state.access_code is None:
                return True
            given = self.headers.get(ACCESS_CODE_HEADER, "")
            if hmac.compare_digest(given.encode("utf-8"), state.access_code.encode("utf-8")):
                return True
            self._reject(HTTPStatus.UNAUTHORIZED, f"missing or wrong {ACCESS_CODE_HEADER}")
            return False

        def _read_body(self) -> bytes | None:
            """Check Content-Length before reading; send 411/400/413 and return None if it fails."""
            header = self.headers.get("Content-Length")
            if header is None:
                self._reject(HTTPStatus.LENGTH_REQUIRED, "Content-Length required")
                return None
            try:
                length = int(header.strip())
            except ValueError:
                length = -1
            if length < 0:
                self._reject(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
                return None
            if length > state.max_upload_bytes:
                self._reject(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"body of {length} bytes exceeds limit of {state.max_upload_bytes} bytes",
                )
                return None
            return self.rfile.read(length) if length > 0 else b""

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "model": state.model_name,
                        "compute_type": state.compute_type,
                        "whisper_loaded": state.transcriber is not None,
                    },
                )
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return

            if self.path == "/api/upload-bench":
                t0 = time.perf_counter()
                body = self._read_body()
                if body is None:
                    return
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._send_json(HTTPStatus.OK, {"bytes": len(body), "server_read_ms": round(elapsed_ms, 2)})
                return

            if self.path == "/api/transcribe":
                raw = self._read_body()
                if raw is None:
                    return
                if not raw:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty audio payload"})
                    return
                if state.transcriber is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "whisper not loaded (--no-whisper)"})
                    return

                t_dec0 = time.perf_counter()
                try:
                    wav_bytes = decode_audio_to_pcm16_wav(raw)
                    audio_f32, duration_s = pcm16_wav_to_float32(wav_bytes)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                decode_ms = (time.perf_counter() - t_dec0) * 1000.0

                t_w0 = time.perf_counter()
                with state.lock:
                    transcript = state.transcriber(audio_f32)
                whisper_ms = (time.perf_counter() - t_w0) * 1000.0

                parsed: dict[str, Any] | None = None
                parse_error: str | None = None
                try:
                    parsed = state.parser.parse(transcript, source="voice").to_dict()
                except ParseError as exc:
                    parse_error = f"{exc.code}: {exc}"

                result: dict[str, Any] = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "bytes": len(raw),
                    "mime": self.headers.get("X-Audio-Mime", ""),
                    "audio_duration_s": round(duration_s, 3),
                    "decode_ms": round(decode_ms, 2),
                    "whisper_ms": round(whisper_ms, 2),
                    "transcript": transcript,
                    "parsed": parsed,
                    "parse_error": parse_error,
                    "user_agent": self.headers.get("User-Agent", ""),
                }
                if state.log_file is not None:
                    state.log_file.parent.mkdir(parents=True, exist_ok=True)
                    with state.log_file.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(result) + "\n")
                self._send_json(HTTPStatus.OK, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    model_name: str = "base.en",
    compute_type: str = "int8",
    transcriber: Callable[[Any], str] | None = None,
    log_file: Path | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    access_code: str | None = None,
) -> ThreadingHTTPServer:
    if max_upload_bytes < 1:
        raise ValueError("max_upload_bytes must be >= 1")
    if access_code == "":
        raise ValueError("access_code must be non-empty (use None to disable)")
    state = ServerState(
        model_name=model_name,
        compute_type=compute_type,
        transcriber=transcriber,
        parser=CommandParser(),
        log_file=log_file,
        lock=threading.Lock(),
        max_upload_bytes=max_upload_bytes,
        access_code=access_code,
    )
    return ThreadingHTTPServer((host, port), make_handler(state))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--log-file", type=Path, default=Path("/tmp/ec10_phone_log.jsonl"))
    parser.add_argument("--no-whisper", action="store_true", help="Start without loading faster-whisper")
    parser.add_argument(
        "--max-upload-bytes",
        type=int,
        default=DEFAULT_MAX_UPLOAD_BYTES,
        help="Reject request bodies larger than this with 413 (default: %(default)s)",
    )
    parser.add_argument(
        "--access-code",
        default=None,
        help=f"If set, every /api/* request must send header {ACCESS_CODE_HEADER} with this value (default: none)",
    )
    args = parser.parse_args(argv)
    if args.max_upload_bytes < 1:
        parser.error("--max-upload-bytes must be >= 1")
    if args.access_code == "":
        parser.error("--access-code must not be empty")

    transcriber = None if args.no_whisper else make_faster_whisper_transcriber(args.model, args.compute_type)
    srv = create_server(
        args.host,
        args.port,
        model_name=args.model,
        compute_type=args.compute_type,
        transcriber=transcriber,
        log_file=args.log_file,
        max_upload_bytes=args.max_upload_bytes,
        access_code=args.access_code,
    )
    print(
        f"numbat-ptt listening on http://{args.host}:{srv.server_address[1]} "
        f"(model={args.model} {args.compute_type}, max_upload_bytes={args.max_upload_bytes}, "
        f"access_code={'on' if args.access_code else 'off'})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
