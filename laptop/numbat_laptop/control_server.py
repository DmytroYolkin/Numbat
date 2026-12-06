"""Laptop control server (#49, SYS-02, SPE-02, context/01 §3.1).

    numbat-control --rosbridge ws://<robot>:9090 --access-code <code> [--port 8080] [--timing-log t.jsonl]

HTTP API (JSON; every /api/* request needs the access code: header X-Access-Code, or ?code= for the
EventSource stream, which cannot set headers):
  POST /api/clip      body = audio (16 kHz mono WAV, or any format ffmpeg reads), ≤ max_clip_s
                      headers: X-Speech-End-Ms (Unix ms, end of speech on the phone), X-Task-Id (optional)
                      → faster-whisper (model from config/models.yaml) → parser (#48) → /task_command
                      via rosbridge → waits for the coordinator's ack in /task_status (last_command_id)
  POST /api/command   {"text": "pause" | "sort everything" | …, "source": "button"|"text", "task_id": ""}
  GET  /api/status    latest robot status (phase, counts per box, battery, last error, paused, …)
  GET  /api/events    Server-Sent Events: the same status on every change (+ keep-alive comments)
  GET  /api/timings   last per-command timing records
  GET  /api/config    classes (name, label, box) for the command buttons, max clip length, speech on/off
  GET  /api/metrics   latest /metrics DiagnosticArray + /targets + robot pose + /map for /dashboard (#70)
  GET  /              the control page (#50): push-to-talk, a button per command, status, task report
  GET  /dashboard     the dashboard page (#70): computing, models, and task/map panels
  GET  /api           this API list (JSON)
  POST /api/heartbeat {"page": "<id>"} sent by every open control page at 2 Hz (SAF-03, #126). Each ping is
                      relayed as /control_heartbeat (std_msgs/Header, ≥ heartbeat_min_interval_s apart), so the
                      robot hears a heartbeat only while at least one page is alive: tab closed, phone offline or
                      tunnel down → no heartbeat → the coordinator pauses after 3 s (robot.yaml contact_loss_pause_s).
                      The server never sends a heartbeat on its own.
The latest /task_report (TaskReport, end of task, TSK-02) is part of /api/status and /api/events as "report".
Control commands (pause/continue/stop) without a task_id use the robot's current task_id.

Timing log per command (JSON lines with --timing-log, and /api/timings), all in ms relative to the end of
speech (voice) or the request (buttons): received, decoded, transcribed, parsed, published, acked. SPE-02:
speech → command = published, speech → ack = acked.
"""
from __future__ import annotations

import argparse
import hmac
import json
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from numbat_laptop.parser import CommandParser, ParseError
from numbat_laptop.rosbridge import BridgeError, RosbridgeClient

TASK_COMMAND = ("/task_command", "numbat_interfaces/msg/TaskCommand")
TASK_STATUS = ("/task_status", "numbat_interfaces/msg/TaskStatus")
TASK_REPORT = ("/task_report", "numbat_interfaces/msg/TaskReport")
METRICS_TOPIC = ("/metrics", "diagnostic_msgs/msg/DiagnosticArray")
TARGETS_TOPIC = ("/targets", "numbat_interfaces/msg/TargetArray")
ODOM_TOPIC = ("/odometry/filtered", "nav_msgs/msg/Odometry")
MAP_TOPIC = ("/map", "nav_msgs/msg/OccupancyGrid")
HEARTBEAT = ("/control_heartbeat", "std_msgs/msg/Header")
HEARTBEAT_FRAME = "control_page"
MAX_PAGE_ID = 64
REPORT_KEYS = ("task_id", "action", "object_class", "completed", "stopped_by_user", "duration_s", "objects_per_box",
               "objects_unresolved", "interventions", "failure_causes", "failure_counts")
PAGE = Path(__file__).with_name("static") / "control.html"
DASHBOARD_PAGE = Path(__file__).with_name("static") / "dashboard.html"
STATUS_KEYS = ("task_id", "state", "paused", "phase", "action", "object_class", "objects_per_box", "objects_found",
               "objects_unresolved", "retries", "battery_voltage", "battery_percentage", "last_error",
               "last_command_id", "last_command_reply", "last_command_message")
PHASES = {0: "command", 1: "where am I", 2: "search", 3: "approach", 4: "pick", 5: "place", 6: "return"}
DEFAULT_MAX_UPLOAD_BYTES = 2_000_000
ACCESS_CODE_HEADER = "X-Access-Code"


def speech_model_from_config(config_dir: str | None = None) -> tuple[str, str, float, int]:
    """(model, compute_type, max_clip_s, sample_rate_hz). `selected` once #53 sets it, else `default`."""
    from numbat_config import is_tbd, load_config

    speech = load_config(config_dir).models["speech"]
    model = speech["default"] if is_tbd(speech.get("selected")) else speech["selected"]
    return model, speech["compute_type"], float(speech["input"]["max_clip_s"]), int(speech["input"]["sample_rate_hz"])


@dataclass
class ControlServer:
    bridge: Any                                      # RosbridgeClient or a test double (publish/subscribe/connected)
    parser: CommandParser
    transcriber: Callable[[Any], str] | None         # float32 16 kHz audio → text
    access_code: str | None = None
    max_clip_s: float = 6.0
    ack_timeout_s: float = 3.0
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    heartbeat_min_interval_s: float = 0.25           # relay at most 4 Hz however many pages are open
    page_alive_s: float = 1.5                        # a page counts as open this long after its last ping
    timing_log: Path | None = None
    log: Callable[[str], None] = lambda m: print(m, file=sys.stderr, flush=True)
    status: dict = field(default_factory=dict)
    report: dict | None = None
    metrics: dict = field(default_factory=dict)
    metrics_received_s: float | None = None
    targets: list[dict] = field(default_factory=list)
    robot_pose: dict | None = None
    arena_map: dict | None = None
    status_seq: int = 0
    timings: deque = field(default_factory=lambda: deque(maxlen=200))

    def __post_init__(self) -> None:
        self._cond = threading.Condition()
        self._log_lock = threading.Lock()
        self._whisper_lock = threading.Lock()        # one transcription at a time (CPU)
        self._hb_lock = threading.Lock()
        self._pages: dict[str, float] = {}           # page id → monotonic time of its last ping
        self._hb_last = float("-inf")                # monotonic time of the last relayed heartbeat
        self.heartbeats_sent = 0
        self.bridge.advertise(*TASK_COMMAND)
        self.bridge.advertise(*HEARTBEAT)
        self.bridge.subscribe(*TASK_STATUS, self._on_status)
        self.bridge.subscribe(*TASK_REPORT, self._on_report)
        self.bridge.subscribe(*METRICS_TOPIC, self._on_metrics)
        self.bridge.subscribe(*TARGETS_TOPIC, self._on_targets)
        self.bridge.subscribe(*ODOM_TOPIC, self._on_odom)
        self.bridge.subscribe(*MAP_TOPIC, self._on_map)

    # ------------------------------------------------------------------ robot side
    def _on_status(self, msg: dict) -> None:
        st = {k: msg.get(k) for k in STATUS_KEYS}
        st["phase_name"] = PHASES.get(st.get("phase"), "")
        with self._cond:
            st["received_s"] = time.time()
            self.status = st
            self.status_seq += 1
            self._cond.notify_all()

    def _on_report(self, msg: dict) -> None:
        rep = {k: msg.get(k) for k in REPORT_KEYS}
        with self._cond:
            rep["received_s"] = time.time()
            self.report = rep
            self.status_seq += 1
            self._cond.notify_all()

    def _on_metrics(self, msg: dict) -> None:
        parsed: dict[str, dict] = {}
        for st in msg.get("status") or []:
            name = st.get("name", "")
            if not name:
                continue
            vals = {kv["key"]: kv.get("value", "") for kv in (st.get("values") or []) if "key" in kv}
            parsed[name] = {
                "level": int(st.get("level", 0)),
                "message": st.get("message", ""),
                "values": vals,
            }
        with self._cond:
            self.metrics = parsed
            self.metrics_received_s = time.time()
            self.status_seq += 1
            self._cond.notify_all()

    def _on_targets(self, msg: dict) -> None:
        out = []
        for t in msg.get("targets") or []:
            pose = (t.get("pose") or {}).get("position") or {}
            out.append({
                "id": t.get("id", ""),
                "object_class": t.get("object_class", ""),
                "state": t.get("state", ""),
                "x": float(t["x"] if "x" in t else pose.get("x", 0.0)),
                "y": float(t["y"] if "y" in t else pose.get("y", 0.0)),
                "attempts": int(t.get("attempts", 0)),
            })
        with self._cond:
            self.targets = out
            self.status_seq += 1
            self._cond.notify_all()

    def _on_odom(self, msg: dict) -> None:
        pose = (msg.get("pose") or {}).get("pose") or {}
        pos = pose.get("position") or {}
        q = pose.get("orientation") or {}
        qx, qy, qz, qw = float(q.get("x", 0.0)), float(q.get("y", 0.0)), float(q.get("z", 0.0)), float(q.get("w", 1.0))
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        with self._cond:
            self.robot_pose = {"x": float(pos.get("x", 0.0)), "y": float(pos.get("y", 0.0)), "yaw": yaw}
            self.status_seq += 1
            self._cond.notify_all()

    def _on_map(self, msg: dict) -> None:
        info = msg.get("info") or {}
        w, h = int(info.get("width", 0)), int(info.get("height", 0))
        res = float(info.get("resolution", 0.05))
        orig = (info.get("origin") or {}).get("position") or {}
        data = msg.get("data") or []
        if w <= 0 or h <= 0 or len(data) != w * h:
            return
        step = max(1, max(w, h) // 120)
        dw, dh = (w + step - 1) // step, (h + step - 1) // step
        grid = [int(data[y * w + x]) for y in range(0, h, step) for x in range(0, w, step)]
        with self._cond:
            self.arena_map = {
                "width": dw,
                "height": dh,
                "resolution": res * step,
                "origin_x": float(orig.get("x", 0.0)),
                "origin_y": float(orig.get("y", 0.0)),
                "data": grid,
            }
            self.status_seq += 1
            self._cond.notify_all()

    def public_metrics(self) -> dict:
        with self._cond:
            st = dict(self.status)
            report = dict(self.report) if self.report else None
            metrics = {k: {"level": v["level"], "message": v["message"], "values": dict(v["values"])}
                       for k, v in self.metrics.items()}
            targets = list(self.targets)
            robot_pose = dict(self.robot_pose) if self.robot_pose else None
            arena_map = dict(self.arena_map) if self.arena_map else None
            m_age = time.time() - self.metrics_received_s if self.metrics_received_s is not None else None
        st.pop("received_s", None)
        return {
            "connected": bool(self.bridge.connected),
            "metrics_age_s": m_age,
            "metrics": metrics,
            "status": st,
            "report": report,
            "targets": targets,
            "robot_pose": robot_pose,
            "map": arena_map,
        }

    def public_status(self) -> dict:
        with self._cond:
            st = dict(self.status)
            report = dict(self.report) if self.report else None
        age = time.time() - st.pop("received_s") if "received_s" in st else None
        return {"connected": bool(self.bridge.connected), "status_age_s": age, "status": st, "report": report,
                "pages_open": self.pages_open()}

    # ------------------------------------------------------------------ SAF-03 heartbeat
    def page_heartbeat(self, page_id: str) -> tuple[int, dict]:
        """One ping from an open page → maybe one /control_heartbeat. Never sends without a ping."""
        now = time.monotonic()
        with self._hb_lock:
            self._pages[page_id] = now
            for k in [k for k, t in self._pages.items() if now - t > self.page_alive_s]:
                del self._pages[k]
            pages = len(self._pages)
            due = now - self._hb_last >= self.heartbeat_min_interval_s
            if due:
                self._hb_last = now
        result, reason = "rate_limited", ""
        if due:
            t = time.time_ns()
            try:
                self.bridge.publish(HEARTBEAT[0], {"stamp": {"sec": t // 1_000_000_000, "nanosec": t % 1_000_000_000},
                                                   "frame_id": HEARTBEAT_FRAME})
                result = "sent"
                self.heartbeats_sent += 1
            except BridgeError as exc:
                result, reason = "not_sent", str(exc)
                with self._hb_lock:
                    self._hb_last = float("-inf")    # the next ping retries at once
        return HTTPStatus.OK, {"ok": result != "not_sent", "heartbeat": result, "reason": reason, "pages": pages,
                               "robot_link": bool(self.bridge.connected)}

    def pages_open(self) -> int:
        now = time.monotonic()
        with self._hb_lock:
            return sum(1 for t in self._pages.values() if now - t <= self.page_alive_s)

    def page_config(self) -> dict:
        return {"classes": self.parser.classes, "max_clip_s": self.max_clip_s, "ack_timeout_s": self.ack_timeout_s,
                "speech": self.transcriber is not None, "heartbeat_hz": 2.0,
                "commands": ["collect all <class>", "sort everything", "pause", "continue", "stop"]}

    def wait_status_change(self, seq: int, timeout_s: float) -> int:
        with self._cond:
            self._cond.wait_for(lambda: self.status_seq != seq, timeout_s)
            return self.status_seq

    def _wait_ack(self, command_id: str, timeout_s: float) -> dict | None:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while self.status.get("last_command_id") != command_id:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            return dict(self.status)

    # ------------------------------------------------------------------ commands
    def _current_task(self) -> str:
        with self._cond:
            return self.status.get("task_id") or ""

    def submit_text(self, text: str, *, source: str, task_id: str | None, t0_ns: int, marks: dict) -> tuple[int, dict]:
        """Parse → publish → wait for ack. marks: stage → time.time_ns() collected so far."""
        record: dict[str, Any] = {"source": source, "text": text}
        try:
            cmd = self.parser.parse(text, task_id=task_id or "", source=source, timestamp_ns=t0_ns)
        except ParseError as exc:
            if exc.code == "task_required" and not task_id and self._current_task():
                cmd = self.parser.parse(text, task_id=self._current_task(), source=source, timestamp_ns=t0_ns)
            else:
                marks["parsed"] = time.time_ns()
                self._timing(record | {"result": "rejected", "reason": str(exc)}, t0_ns, marks)
                return HTTPStatus.UNPROCESSABLE_ENTITY, {"ok": False, "stage": "parse", "text": text,
                                                         "reason": str(exc), "code": exc.code}
        marks["parsed"] = time.time_ns()
        payload = cmd.to_dict()
        record |= {"command_id": cmd.command_id, "action": cmd.action, "object_class": cmd.object_class}
        try:
            self.bridge.publish(TASK_COMMAND[0], payload)
        except BridgeError as exc:
            self._timing(record | {"result": "not_sent", "reason": str(exc)}, t0_ns, marks)
            return HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "stage": "publish", "text": text, "reason": str(exc),
                                                    "command": payload}
        marks["published"] = time.time_ns()
        ack = self._wait_ack(cmd.command_id, self.ack_timeout_s)
        if ack is None:
            self._timing(record | {"result": "no_ack"}, t0_ns, marks)
            return HTTPStatus.GATEWAY_TIMEOUT, {"ok": False, "stage": "ack", "text": text, "command": payload,
                                                "reason": f"no acknowledgement from the robot within {self.ack_timeout_s:.0f} s"}
        marks["acked"] = time.time_ns()
        reply, message = ack.get("last_command_reply", ""), ack.get("last_command_message", "")
        timing = self._timing(record | {"result": reply, "message": message}, t0_ns, marks)
        return HTTPStatus.OK, {"ok": reply in ("accepted", "duplicate"), "text": text, "command": payload,
                               "reply": reply, "message": message, "timing_ms": timing["ms"]}

    def submit_clip(self, audio: bytes, *, speech_end_ms: float | None, task_id: str | None) -> tuple[int, dict]:
        received = time.time_ns()
        t0 = int(speech_end_ms * 1e6) if speech_end_ms else received
        marks = {"received": received}
        if self.transcriber is None:
            return HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "stage": "transcribe",
                                                    "reason": "speech recognition not loaded (install numbat-laptop[speech])"}
        from numbat_laptop.ptt_server import decode_audio_to_pcm16_wav
        from numbat_laptop.whisper_bench import pcm16_wav_to_float32

        try:
            audio_f32, duration_s = pcm16_wav_to_float32(decode_audio_to_pcm16_wav(audio))
        except (RuntimeError, ValueError, OSError) as exc:
            return HTTPStatus.BAD_REQUEST, {"ok": False, "stage": "decode", "reason": str(exc)}
        if duration_s > self.max_clip_s + 0.05:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "stage": "decode",
                                                         "reason": f"clip {duration_s:.1f} s > {self.max_clip_s:.0f} s"}
        marks["decoded"] = time.time_ns()
        try:
            with self._whisper_lock:
                text = self.transcriber(audio_f32).strip()
        except Exception as exc:  # noqa: BLE001  a model error must still answer the page, not drop the connection
            self._timing({"source": "voice", "text": "", "result": "error", "reason": f"transcription failed: {exc}"},
                         t0, marks)
            return HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "stage": "transcribe",
                                                      "reason": f"speech recognition failed: {exc}"}
        marks["transcribed"] = time.time_ns()
        status, body = self.submit_text(text, source="voice", task_id=task_id, t0_ns=t0, marks=marks)
        body["transcript"] = text
        body["clip_s"] = round(duration_s, 2)
        return status, body

    def _timing(self, record: dict, t0_ns: int, marks: dict) -> dict:
        record = dict(record)
        record["t0_unix_ms"] = t0_ns / 1e6
        record["ms"] = {k: round((v - t0_ns) / 1e6, 1) for k, v in marks.items()}
        self.timings.append(record)
        self.log(f"command {record.get('result')}: {record.get('text')!r} {record['ms']}")
        if self.timing_log is not None:
            with self._log_lock, self.timing_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        return record

    def authorised(self, header_code: str | None, query_code: str | None) -> bool:
        if not self.access_code:
            return True
        given = header_code or query_code or ""
        return hmac.compare_digest(given.encode(), self.access_code.encode())


def make_handler(server: ControlServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _auth(self) -> bool:
            q = parse_qs(urlparse(self.path).query)
            if server.authorised(self.headers.get(ACCESS_CODE_HEADER), (q.get("code") or [None])[0]):
                return True
            self._json(HTTPStatus.UNAUTHORIZED, {"ok": False, "reason": "access code required"})
            return False

        def _body(self) -> bytes | None:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > server.max_upload_bytes:
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE if n > 0 else HTTPStatus.BAD_REQUEST,
                           {"ok": False, "reason": f"body must be 1..{server.max_upload_bytes} bytes"})
                return None
            return self.rfile.read(n)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self._page(PAGE)
            if path in ("/dashboard", "/dashboard.html"):
                return self._page(DASHBOARD_PAGE)
            if path == "/api":
                return self._json(HTTPStatus.OK, {"service": "numbat control server (#49, #50, #70)",
                                                  "api": ["/api/clip", "/api/command", "/api/status", "/api/events",
                                                          "/api/timings", "/api/config", "/api/heartbeat",
                                                          "/api/metrics"]})
            if not path.startswith("/api/") or not self._auth():
                return None if path.startswith("/api/") else self._json(HTTPStatus.NOT_FOUND, {"ok": False})
            if path == "/api/status":
                return self._json(HTTPStatus.OK, server.public_status())
            if path == "/api/metrics":
                return self._json(HTTPStatus.OK, server.public_metrics())
            if path == "/api/config":
                return self._json(HTTPStatus.OK, server.page_config())
            if path == "/api/timings":
                return self._json(HTTPStatus.OK, {"timings": list(server.timings)[-50:]})
            if path == "/api/events":
                return self._events()
            return self._json(HTTPStatus.NOT_FOUND, {"ok": False})

        def _page(self, page_path: Path) -> None:
            # The page itself holds no secrets; every /api/* call it makes needs the access code.
            body = page_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _events(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            seq = -1
            try:
                while True:
                    new = server.wait_status_change(seq, 10.0)
                    if new != seq:
                        seq = new
                        self.wfile.write(f"data: {json.dumps(server.public_status())}\n\n".encode())
                    else:
                        self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if not path.startswith("/api/") or not self._auth():
                return None if path.startswith("/api/") else self._json(HTTPStatus.NOT_FOUND, {"ok": False})
            body = self._body()
            if body is None:
                return None
            task_id = self.headers.get("X-Task-Id") or None
            if path == "/api/heartbeat":
                try:
                    page = str(json.loads(body)["page"])
                except (ValueError, KeyError, TypeError):
                    return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "reason": 'body must be {"page": "<id>"}'})
                if not 0 < len(page) <= MAX_PAGE_ID:
                    return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "reason": f"page id must be 1..{MAX_PAGE_ID} chars"})
                return self._json(*server.page_heartbeat(page))
            if path == "/api/clip":
                end = self.headers.get("X-Speech-End-Ms")
                try:
                    end_ms = float(end) if end else None
                except ValueError:
                    return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "reason": "X-Speech-End-Ms must be Unix ms"})
                return self._json(*server.submit_clip(body, speech_end_ms=end_ms, task_id=task_id))
            if path == "/api/command":
                try:
                    req = json.loads(body)
                    text = str(req["text"])
                except (ValueError, KeyError, TypeError):
                    return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "reason": 'body must be {"text": "..."}'})
                source = req.get("source", "button")
                if source not in ("button", "text"):
                    return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "reason": "source must be button or text"})
                t0 = time.time_ns()
                return self._json(*server.submit_text(text, source=source, task_id=req.get("task_id") or task_id,
                                                      t0_ns=t0, marks={"received": t0}))
            return self._json(HTTPStatus.NOT_FOUND, {"ok": False})

    return Handler


def create_http_server(server: ControlServer, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), make_handler(server))
    httpd.daemon_threads = True
    return httpd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numbat-control", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rosbridge", default="ws://localhost:9090")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (a tunnel/reverse proxy in front for phones)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--access-code", default=None, help="required on every /api/* request (strongly recommended)")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--model", default=None, help="override config/models.yaml speech model")
    ap.add_argument("--no-whisper", action="store_true", help="buttons/text only (no speech model loaded)")
    ap.add_argument("--ack-timeout-s", type=float, default=3.0)
    ap.add_argument("--timing-log", type=Path, default=None)
    a = ap.parse_args(argv)

    model, compute_type, max_clip_s, _rate = speech_model_from_config(a.config_dir)
    model = a.model or model
    transcriber = None
    if not a.no_whisper:
        from numbat_laptop.ptt_server import make_faster_whisper_transcriber
        transcriber = make_faster_whisper_transcriber(model, compute_type)
    log = lambda m: print(f"[control] {m}", file=sys.stderr, flush=True)  # noqa: E731
    bridge = RosbridgeClient(a.rosbridge, log=log)
    server = ControlServer(bridge, CommandParser(a.config_dir), transcriber, access_code=a.access_code,
                           max_clip_s=max_clip_s, ack_timeout_s=a.ack_timeout_s, timing_log=a.timing_log, log=log)
    bridge.start()
    if not a.access_code:
        log("WARNING: no --access-code; anyone who reaches this port can command the robot")
    httpd = create_http_server(server, a.host, a.port)
    log(f"listening on http://{a.host}:{a.port} (speech: {'off' if transcriber is None else model}); rosbridge {a.rosbridge}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        bridge.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
