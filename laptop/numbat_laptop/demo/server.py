"""Mission Control web server (laptop, port 8765).

Serves the demo site, runs the missions, transcribes voice, keeps telemetry history, and proxies the
robot pages (``/nav/*`` → :8888, ``/vla/*`` → :8892, ``/agent/*`` → :8893) so the browser talks to one
origin. The microphone needs localhost or HTTPS, which is why this runs on the laptop.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .mission import MissionController
from .robot import RobotError, RobotLink
from .skills import SKILLS, VLA_CLASSES, stop_everything

STATIC = Path(__file__).resolve().parent / "static"
COLLECT_VERBS = ("collect", "pick", "grab", "bring", "get", "take", "gather", "fetch", "sort", "put away", "tidy")
STOP_WORDS = ("stop", "pause", "halt", "wait", "freeze", "cancel")
GO_WORDS = ("continue", "resume", "go on", "carry on", "keep going")
HOME_WORDS = ("go home", "return home", "back home", "go back", "return to base", "go to the station")


class VoiceEngine:
    """Lazy faster-whisper transcriber (loaded on the first clip, or warmed up at start)."""

    def __init__(self, config_dir: str | None, enabled: bool = True):
        self.config_dir = config_dir
        self.enabled = enabled
        self._fn: Callable[[Any], str] | None = None
        self._lock = threading.Lock()
        self.error = "" if enabled else "Voice is off (--no-whisper): type the command instead"
        self.model = ""

    def load(self) -> bool:
        if not self.enabled:
            return False
        with self._lock:
            if self._fn is not None:
                return True
            try:
                from ..control_server import speech_model_from_config
                from ..ptt_server import make_faster_whisper_transcriber

                model, compute, _, _ = speech_model_from_config(self.config_dir)
                override = os.environ.get("NUMBAT_WHISPER_MODEL", "").strip()
                target = override or model
                self._fn = make_faster_whisper_transcriber(target, compute)
                self.model, self.error = (Path(override).name if override else model), ""
                return True
            except Exception as exc:  # noqa: BLE001 - missing package / model shows on the page
                self.error = f"Whisper not available: {exc}"
                return False

    def transcribe(self, audio: bytes) -> tuple[str, float, float]:
        """Return (text, clip_seconds, whisper_ms)."""
        if not self.load():
            raise RuntimeError(self.error)
        from ..ptt_server import decode_audio_to_pcm16_wav
        from ..whisper_bench import pcm16_wav_to_float32

        wav = audio if audio[:4] == b"RIFF" else decode_audio_to_pcm16_wav(audio)
        samples, duration = pcm16_wav_to_float32(wav)
        t0 = time.perf_counter()
        assert self._fn is not None
        text = self._fn(samples).strip()
        return text, duration, (time.perf_counter() - t0) * 1000.0


class Telemetry:
    """Samples robot power/compute once a second, tagged with the phase that was running."""

    def __init__(self, app: "App", keep_s: int = 3600):
        self.app = app
        self.samples: deque[dict] = deque(maxlen=keep_s)
        self.bytes_in: dict[str, int] = {"nav": 0, "vla": 0, "agent": 0}
        self._prev_bytes = dict(self.bytes_in)
        self._lock = threading.Lock()
        self.chunk_marks: deque[dict] = deque(maxlen=600)   # VLA chunk arrivals for the close-up chart
        self._last_chunks = 0

    def add_bytes(self, service: str, n: int) -> None:
        with self._lock:
            self.bytes_in[service] = self.bytes_in.get(service, 0) + n

    def phase_now(self) -> str:
        ctl = self.app.ctl
        if ctl._running_skill:
            return ctl._running_skill
        vla = (self.app.link.latest("vla").get("data") or {}).get("episode", {}) or {}
        if vla.get("state") in ("running", "moving_carry"):
            return "vla_pick"
        nav = self.app.link.latest("nav").get("data") or {}
        if nav.get("scan_active"):
            return "drive_to_object"
        return "idle"

    def sample(self) -> None:
        link = self.app.link
        agent = link.latest("agent")
        vla = link.latest("vla")
        nav = link.latest("nav")
        tel = ((agent.get("data") or {}).get("telemetry") or {}) if agent["ok"] else {}
        comp = ((vla.get("data") or {}).get("compute") or {}) if vla["ok"] else {}
        ep = ((vla.get("data") or {}).get("episode") or {}) if vla["ok"] else {}
        navd = (nav.get("data") or {}) if nav["ok"] else {}
        with self._lock:
            total = {k: self.bytes_in.get(k, 0) + link.bytes_in.get(k, 0) for k in self.bytes_in}
            rates = {k: total[k] - self._prev_bytes.get(k, 0) for k in total}
            self._prev_bytes = total
        s = {
            "t": round(time.time(), 2), "phase": self.phase_now(),
            "power_w": tel.get("power_w"), "energy_j": tel.get("energy_j"),
            "gpu_pct": tel.get("gpu_pct", comp.get("gpu_pct")), "cpu_pct": tel.get("cpu_pct", comp.get("cpu_pct")),
            "ram_free_gb": tel.get("ram_free_gb", comp.get("ram_free_gb")),
            "ram_total_gb": tel.get("ram_total_gb", comp.get("ram_total_gb")),
            "temp_c": tel.get("temp_c", comp.get("temp_c")),
            "yolo_ms": navd.get("yolo_ms"), "chunk_hz": comp.get("chunk_hz"),
            "chunk_gap_ms": comp.get("last_chunk_gap_ms"), "image_age_ms": comp.get("last_image_age_ms"),
            "vlm_ms": tel.get("vlm_ms"), "expert_ms": tel.get("expert_ms"),
            "kbps": {k: round(v * 8 / 1000, 1) for k, v in rates.items()},
        }
        self.samples.append(s)

    def watch_chunks(self, stop: threading.Event) -> None:
        """4 Hz: one mark per new VLA action chunk (gap = the VLA page's latest chunk gap)."""
        while not stop.wait(0.25):
            e = self.app.link.latest("vla")
            d = (e.get("data") or {}) if e["ok"] else {}
            ep, comp = d.get("episode") or {}, d.get("compute") or {}
            chunks = int(ep.get("chunks") or 0)
            if ep.get("state") == "running" and chunks > self._last_chunks:
                for c in range(self._last_chunks + 1, chunks + 1):
                    self.chunk_marks.append({"t": time.time(), "chunks": c, "gap_ms": comp.get("last_chunk_gap_ms")})
            self._last_chunks = chunks

    def run(self, stop: threading.Event) -> None:
        threading.Thread(target=self.watch_chunks, args=(stop,), daemon=True, name="chunks").start()
        while not stop.wait(1.0):
            try:
                self.sample()
            except Exception:  # noqa: BLE001 - telemetry must never stop
                pass


class App:
    def __init__(self, link: RobotLink, config_dir: str | None, whisper: bool, fake: Any = None):
        from ..parser import CommandParser

        self.link = link
        self.fake = fake
        self.parser = CommandParser(config_dir)
        self.classes = self.parser.classes
        self.ctl = MissionController(link, {c["name"]: int(c["box"]) for c in self.classes})
        self.voice = VoiceEngine(config_dir, whisper)
        self.telemetry = Telemetry(self)
        self.stop = threading.Event()
        self.started = time.time()
        self.voice_log: deque[dict] = deque(maxlen=30)

    def start(self) -> None:
        self.link.start_polling()
        if self.fake and not self.ctl.log:
            self.ctl.note("Connected to robot (FAKE mode) · arena map loaded", mode="auto")
            self.ctl.note("YOLO detected 6 objects on the map (2 screwdrivers, 2 glue sticks, 1 eraser, 1 cube)", mode="auto")
            self.ctl.note("VLA pick model smolvla-v2-trt ready on Jetson", mode="auto")
            self.ctl.note("System idle — hold mic button or press Space to issue a voice command")
        elif not self.ctl.log:
            self.ctl.note("Mission Control started — connecting to live robot services")
        threading.Thread(target=self.telemetry.run, args=(self.stop,), daemon=True, name="telemetry").start()
        if self.voice.enabled:
            threading.Thread(target=self.voice.load, daemon=True, name="whisper-load").start()

    # --- commands -------------------------------------------------------------------------------
    def _match_class(self, text: str) -> str | None:
        t = text.lower()
        for c in self.classes:
            words = {c["name"].replace("_", " "), c["label"].lower(), c["name"].replace("_", "")}
            words |= {w + "s" for w in list(words)} | {w + "es" for w in list(words)}
            if c["name"] == "small_block":
                words |= {"block", "blocks", "cube", "cubes"}
            if any(re.search(rf"\b{re.escape(w)}\b", t) for w in words):
                return c["name"]
        return None

    def handle_text(self, text: str, source: str, chain: list[dict] | None = None) -> dict:
        from ..parser import ParseError

        chain = list(chain or [])
        text = text.strip()
        if not text:
            return {"ok": False, "message": "Nothing heard. Hold the button and speak."}
        m = self.ctl.mission
        task_id = m.id if m is not None and m.state == "running" else ""
        action, cls = None, None
        try:
            cmd = self.parser.parse(text, task_id=task_id or "none", source=source)
            action, cls = cmd.action, (cmd.object_class or "")
            chain.append({"name": "Parser", "detail": f"{action}" + (f" · {cls}" if cls else ""), "ok": True})
        except ParseError:
            low = text.lower()
            if any(w in low for w in HOME_WORDS):
                action = "home"
            elif any(re.search(rf"\b{w}\b", low) for w in STOP_WORDS):
                action = "stop"
            elif any(w in low for w in GO_WORDS):
                action = "continue"
            elif "everything" in low or "all objects" in low:
                action, cls = "sort", ""
            else:
                cls = self._match_class(low)
                if cls and any(v in low for v in COLLECT_VERBS):
                    action = "collect"
            if action is None:
                self.ctl.note(f"Not understood: “{text}”", level="warn")
                return {"ok": False, "message": "Not understood. Try “collect all screwdrivers”.", "text": text}
            chain.append({"name": "Parser", "detail": f"{action}" + (f" · {cls}" if cls else "") + " (loose match)",
                          "ok": True})
        self.voice_log.appendleft({"t": time.time(), "text": text, "action": action, "class": cls, "source": source})
        if action in ("collect", "sort"):
            return {**self.ctl.start(cls or "", command=text, source=source, chain=chain), "text": text}
        if action in ("stop", "pause", "cancel"):
            return {**self.ctl.interrupt(source), "text": text}
        if action in ("continue", "resume"):
            return {**self.ctl.resume_auto(), "text": text}
        if action == "home":
            if self.ctl.active():
                return {**self.ctl.end(go_home=True), "text": text}
            return {**self.ctl.run_skill("go_home"), "text": text}
        return {"ok": False, "message": f"Unsupported action {action}", "text": text}

    def handle_voice(self, audio: bytes) -> dict:
        try:
            text, dur, ms = self.voice.transcribe(audio)
        except Exception as exc:  # noqa: BLE001
            self.ctl.note(f"Voice failed: {exc}", level="warn")
            return {"ok": False, "message": str(exc)}
        chain = [{"name": "Voice", "detail": f"{dur:.1f} s clip", "ok": True},
                 {"name": "Whisper", "detail": f"{self.voice.model} · {ms:.0f} ms", "ok": True}]
        self.ctl.note(f"Heard: “{text}” ({ms:.0f} ms)")
        return {**self.handle_text(text, "voice", chain), "whisper_ms": round(ms), "clip_s": round(dur, 1)}

    def estop(self) -> dict:
        try:
            self.link.post("nav", "/estop")
        except RobotError as exc:
            self.ctl.note(f"E-STOP to navigation failed: {exc}", level="error")
        self.ctl.interrupt("E-STOP")
        self.ctl.stop_adhoc()
        stop_everything(self.link)
        self.ctl.note("E-STOP pressed", "manual", "error")
        return {"ok": True, "message": "E-STOP: base stopped, VLA cancelled, arm holds"}

    # --- state for the page -------------------------------------------------------------------------
    def state(self, since_t: float = 0.0) -> dict:
        robot = {}
        for s in ("nav", "vla", "agent"):
            e = self.link.latest(s)
            robot[s] = {"ok": e["ok"], "age_s": round(time.time() - e["t"], 1) if e["t"] else None,
                        "error": e["error"], "data": e["data"]}
        nav = robot["nav"]["data"] or {}
        if nav:
            nav = {k: v for k, v in nav.items() if k not in ("scan_pts",)}
            robot["nav"]["data"] = nav
        samples = [s for s in self.telemetry.samples if s["t"] > since_t]
        return {
            "t": time.time(), "uptime_s": round(time.time() - self.started),
            "fake": self.fake is not None,
            "classes": self.classes, "vla_classes": list(VLA_CLASSES),
            "skills": [{"name": k, "label": v.label, "needs_target": v.needs_target} for k, v in SKILLS.items()],
            "voice": {"enabled": self.voice.enabled, "ready": self.voice._fn is not None, "model": self.voice.model,
                      "error": self.voice.error, "recent": list(self.voice_log)[:8]},
            "robot": robot,
            "ctl": self.ctl.snapshot(),
            "telemetry": samples[-900:],
            "chunks": list(self.telemetry.chunk_marks)[-120:],
        }


# ---------------------------------------------------------------------------------------------------
def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    routes_post: dict[str, Callable[[dict], dict]] = {
        "/api/mission/start": lambda b: app.ctl.start(str(b.get("object_class", "")),
                                                      command=str(b.get("command", "")), source="button"),
        "/api/mission/interrupt": lambda b: app.ctl.interrupt("button"),
        "/api/mission/resume": lambda b: app.ctl.resume_auto(),
        "/api/mission/run_step": lambda b: app.ctl.run_step(b.get("step_id")),
        "/api/mission/mark_done": lambda b: app.ctl.mark_done(),
        "/api/mission/skip": lambda b: app.ctl.skip(),
        "/api/mission/end": lambda b: app.ctl.end(go_home=bool(b.get("go_home", True))),
        "/api/mission/include": lambda b: app.ctl.set_include(str(b.get("key", "")), bool(b.get("include", True))),
        "/api/pending/replace": lambda b: app.ctl.replace_with_pending(),
        "/api/pending/queue": lambda b: app.ctl.queue_pending(),
        "/api/pending/dismiss": lambda b: app.ctl.dismiss_pending(),
        "/api/skill": lambda b: app.ctl.run_skill(str(b.get("name", "")), b.get("target")),
        "/api/skill/stop": lambda b: (app.ctl.stop_adhoc(), {"ok": True, "message": "Stopped"})[1],
        "/api/text": lambda b: app.handle_text(str(b.get("text", "")), "typed"),
        "/api/estop": lambda b: app.estop(),
        "/api/settings": lambda b: (app.ctl.settings.update(b), {"ok": True})[1],
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "NumbatMissionControl/1.0"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, ctype: str, data: bytes, extra: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, "application/json", json.dumps(obj, default=str).encode("utf-8"))

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        # --- static & api -----------------------------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            p = u.path
            if p in ("/", "/index.html"):
                return self._static("index.html")
            if p.startswith("/static/"):
                return self._static(p[len("/static/"):])
            if p == "/api/state":
                return self._json(200, app.state())
            if p == "/events":
                return self._sse()
            if p.split("/")[1] in ("nav", "vla", "agent"):
                return self._proxy("GET")
            self._json(404, {"ok": False, "message": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            if p == "/api/voice":
                return self._json(200, app.handle_voice(self._body()))
            if p in routes_post:
                try:
                    body = json.loads(self._body() or b"{}")
                except ValueError:
                    body = {}
                try:
                    out = routes_post[p](body if isinstance(body, dict) else {})
                except Exception as exc:  # noqa: BLE001
                    out = {"ok": False, "message": f"Error: {exc}"}
                return self._json(200, out)
            if p.split("/")[1] in ("nav", "vla", "agent"):
                return self._proxy("POST")
            self._json(404, {"ok": False, "message": "not found"})

        def _static(self, rel: str) -> None:
            path = (STATIC / rel).resolve()
            if STATIC.resolve() not in path.parents or not path.is_file():
                return self._json(404, {"ok": False})
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript",):
                ctype += "; charset=utf-8"
            self._send(200, ctype, path.read_bytes())

        def _sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            last_t = 0.0
            try:
                full = app.state()
                self.wfile.write(b"event: full\ndata: " + json.dumps(full, default=str).encode() + b"\n\n")
                self.wfile.flush()
                last_t = full["t"]
                while not app.stop.is_set():
                    time.sleep(0.5)
                    st = app.state(since_t=last_t)
                    last_t = st["t"] if not st["telemetry"] else st["telemetry"][-1]["t"]
                    self.wfile.write(b"data: " + json.dumps(st, default=str).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                pass

        # --- robot proxy (streams pass through) -------------------------------------------------
        def _proxy(self, method: str) -> None:
            parts = self.path.split("/", 2)
            service, rest = parts[1], (parts[2] if len(parts) > 2 else "")
            if service not in app.link.urls:
                return self._json(404, {"ok": False})
            url = app.link.urls[service] + "/" + rest
            data = self._body() if method == "POST" else None
            req = urllib.request.Request(url, data=data, method=method,
                                         headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
            stream = rest.split("?")[0].endswith(".mjpg")
            try:
                resp = urllib.request.urlopen(req, timeout=None if stream else 8)
            except urllib.error.HTTPError as exc:
                body = exc.read()
                return self._send(exc.code, exc.headers.get("Content-Type", "application/json"), body)
            except (urllib.error.URLError, OSError) as exc:
                return self._json(502, {"ok": False, "message": f"{service} unreachable: {getattr(exc, 'reason', exc)}"})
            with resp:
                ctype = resp.headers.get("Content-Type", "application/octet-stream")
                if not stream:
                    body = resp.read()
                    app.telemetry.add_bytes(service, len(body))
                    return self._send(resp.status, ctype, body)
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while not app.stop.is_set():
                        chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(16384)
                        if not chunk:
                            break
                        app.telemetry.add_bytes(service, len(chunk))
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except OSError:
                    pass

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Numbat Mission Control demo site")
    ap.add_argument("--robot", default="", help="robot IP or hostname (nav :8888, VLA :8892, agent :8893)")
    ap.add_argument("--fake", action="store_true", help="simulated robot for rehearsal (no Jetson)")
    ap.add_argument("--fake-speed", type=float, default=1.0)
    ap.add_argument("--nav-url", default="")
    ap.add_argument("--vla-url", default="")
    ap.add_argument("--agent-url", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--no-whisper", action="store_true", help="buttons and typed commands only")
    args = ap.parse_args(argv)

    fake = None
    if args.fake:
        from .fake_robot import serve

        fake, urls, _ = serve(speed=args.fake_speed)
    elif args.robot:
        urls = {"nav": f"http://{args.robot}:8888", "vla": f"http://{args.robot}:8892",
                "agent": f"http://{args.robot}:8893"}
    else:
        ap.error("give --robot <ip> or --fake")
    urls.update({k: v for k, v in (("nav", args.nav_url), ("vla", args.vla_url), ("agent", args.agent_url)) if v})

    app = App(RobotLink(urls), args.config_dir, whisper=not args.no_whisper, fake=fake)
    app.start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    srv.daemon_threads = True
    print(f"Numbat Mission Control: http://{'127.0.0.1' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:"
          f"{args.port}  (robot: {'FAKE' if fake else urls})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop.set()
        app.link.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
