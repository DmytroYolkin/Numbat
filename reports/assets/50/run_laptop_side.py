"""#50 demo, laptop side: the real control server (numbat_laptop) + a scripted transcriber.

The browser records real audio (Chromium's fake microphone). The server decodes it with ffmpeg and
checks that it is a real clip (≥ 0.3 s), then "transcribes" it to the next phrase of
reports/assets/50/voice_script.txt. Whisper accuracy is #53's subject, not this page's. Everything after
transcription is the production path: parser → rosbridge → /task_command → ack in /task_status.

    PYTHONPATH="laptop;config" python reports/assets/50/run_laptop_side.py --rosbridge ws://localhost:9090
"""
from __future__ import annotations

import argparse
from pathlib import Path
import threading

from numbat_laptop.control_server import ControlServer, create_http_server
from numbat_laptop.parser import CommandParser
from numbat_laptop.rosbridge import RosbridgeClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def scripted_transcriber(phrases: list[str], log):
    lock, queue = threading.Lock(), list(phrases)

    def transcribe(audio) -> str:
        seconds = len(audio) / 16000
        if seconds < 0.3:
            raise ValueError(f"clip too short ({seconds:.2f} s): the browser sent no real recording")
        with lock:
            text = queue.pop(0) if queue else ""
        log(f"clip {seconds:.2f} s, peak {float(abs(audio).max()):.3f} -> scripted transcript {text!r}")
        return text

    return transcribe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rosbridge", default="ws://localhost:9090")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--access-code", default="numbat-demo")
    ap.add_argument("--script", type=Path, default=HERE / "voice_script.txt")
    ap.add_argument("--timing-log", type=Path, default=None)
    a = ap.parse_args()
    log = lambda m: print(f"[laptop] {m}", flush=True)  # noqa: E731
    phrases = [ln.strip() for ln in a.script.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    bridge = RosbridgeClient(a.rosbridge, log=log)
    server = ControlServer(bridge, CommandParser(ROOT / "config"), scripted_transcriber(phrases, log),
                           access_code=a.access_code, timing_log=a.timing_log, log=log)
    bridge.start()
    httpd = create_http_server(server, "127.0.0.1", a.port)
    log(f"control page on http://127.0.0.1:{a.port}/ (code {a.access_code}); rosbridge {a.rosbridge}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
