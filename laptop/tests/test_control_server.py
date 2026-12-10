"""Laptop control server (#49) with a fake rosbridge and a fake transcriber (no ROS, no Whisper)."""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import pytest

from numbat_laptop.control_server import ControlServer, create_http_server, speech_model_from_config
from numbat_laptop.parser import CommandParser
from numbat_laptop.rosbridge import OP_PING, OP_TEXT, BridgeError, WebSocket, encode_frame

CONFIG = Path(__file__).resolve().parents[2] / "config"


def wav(seconds: float, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


class FakeBridge:
    """Records publishes; acknowledges like the coordinator (TaskStatus.last_command_id) when auto_ack."""

    def __init__(self, auto_ack=True, reply="accepted", connected=True):
        self.auto_ack, self.reply, self.connected = auto_ack, reply, connected
        self.published, self.ops, self.callbacks = [], [], {}
        self.task_id = ""

    def advertise(self, topic, msg_type):
        self.ops.append(("advertise", topic, msg_type))

    def subscribe(self, topic, msg_type, cb):
        self.ops.append(("subscribe", topic, msg_type))
        self.callbacks[topic] = cb

    def status(self, **fields):
        self.callbacks["/task_status"]({"state": "idle", "phase": 0, "objects_per_box": [0, 0, 0, 0], **fields})

    def publish(self, topic, msg):
        if not self.connected:
            raise BridgeError("not connected to rosbridge")
        self.published.append((topic, msg))
        if self.auto_ack and topic == "/task_command":
            if msg["action"] in ("collect", "sort") and not msg["task_id"]:
                self.task_id = "task-7"
            threading.Timer(0.05, lambda: self.status(task_id=self.task_id or msg["task_id"], state="running",
                                                      last_command_id=msg["command_id"], last_command_reply=self.reply,
                                                      last_command_message="ok")).start()


@pytest.fixture
def make(tmp_path):
    servers = []

    def _make(bridge=None, text="sort everything", code="secret", **kw):
        bridge = bridge or FakeBridge()
        srv = ControlServer(bridge, CommandParser(CONFIG), (lambda _audio: text) if text is not None else None,
                            access_code=code, timing_log=tmp_path / "timing.jsonl", log=lambda _m: None, **kw)
        httpd = create_http_server(srv, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return srv, bridge, f"http://127.0.0.1:{httpd.server_address[1]}"

    yield _make
    for h in servers:
        h.shutdown()
        h.server_close()


def call(url, path, body=None, headers=None, code="secret"):
    h = {"X-Access-Code": code} if code else {}
    h |= headers or {}
    req = urllib.request.Request(url + path, data=body, headers=h, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_clip_to_command_to_ack_with_timings(make, tmp_path):
    srv, bridge, url = make(text="sort everything")
    end_ms = time.time() * 1000 - 300                     # speech ended 300 ms ago on the phone
    status, body = call(url, "/api/clip", wav(1.5), {"X-Speech-End-Ms": f"{end_ms:.0f}"})
    assert status == 200 and body["ok"] and body["reply"] == "accepted", body
    assert body["transcript"] == "sort everything" and body["clip_s"] == 1.5
    topic, msg = bridge.published[0]
    assert topic == "/task_command"
    assert set(msg) == {"command_id", "task_id", "action", "object_class", "scope", "source", "stamp"}
    assert (msg["action"], msg["scope"], msg["source"], msg["task_id"]) == ("sort", "all", "voice", "")
    assert abs(msg["stamp"]["sec"] + msg["stamp"]["nanosec"] / 1e9 - end_ms / 1000) < 0.002   # stamp = end of speech
    t = body["timing_ms"]
    assert list(t) == ["received", "decoded", "transcribed", "parsed", "published", "acked"]
    assert 250 < t["received"] <= t["published"] <= t["acked"]
    rec = json.loads((tmp_path / "timing.jsonl").read_text().splitlines()[-1])
    assert rec["command_id"] == msg["command_id"] and rec["result"] == "accepted"
    status, timings = call(url, "/api/timings")
    assert timings["timings"][-1]["command_id"] == msg["command_id"]


def test_button_control_uses_current_task(make):
    srv, bridge, url = make()
    bridge.status(task_id="task-3", state="running", phase=2)
    status, body = call(url, "/api/command", json.dumps({"text": "pause", "source": "button"}).encode())
    assert status == 200 and body["reply"] == "accepted"
    msg = bridge.published[-1][1]
    assert (msg["action"], msg["task_id"], msg["source"]) == ("pause", "task-3", "button")


def test_rejections(make):
    srv, bridge, url = make(text="what time is it?")
    status, body = call(url, "/api/clip", wav(1.0))
    assert status == 422 and body["stage"] == "parse" and bridge.published == []
    status, body = call(url, "/api/clip", wav(7.0))                       # > max_clip_s = 6 s
    assert status == 413 and "6" in body["reason"]
    status, body = call(url, "/api/command", json.dumps({"text": "pause"}).encode())   # no task at all
    assert status == 422 and body["code"] == "task_required"
    status, body = call(url, "/api/command", b"not json")
    assert status == 400


def test_access_code(make):
    srv, bridge, url = make()
    assert call(url, "/api/status", code=None)[0] == 401
    assert call(url, "/api/status", code="wrong")[0] == 401
    assert call(url, "/api/command", json.dumps({"text": "sort everything"}).encode(), code="nope")[0] == 401
    assert bridge.published == []
    with urllib.request.urlopen(url + "/api/status?code=secret", timeout=5) as r:     # EventSource style
        assert r.status == 200


def test_no_ack_and_disconnected(make):
    srv, bridge, url = make(bridge=FakeBridge(auto_ack=False), ack_timeout_s=0.3)
    status, body = call(url, "/api/command", json.dumps({"text": "sort everything"}).encode())
    assert status == 504 and body["stage"] == "ack"
    srv2, bridge2, url2 = make(bridge=FakeBridge(connected=False))
    status, body = call(url2, "/api/command", json.dumps({"text": "sort everything"}).encode())
    assert status == 503 and body["stage"] == "publish"


def test_status_and_event_stream(make):
    srv, bridge, url = make()
    bridge.status(task_id="task-1", state="paused", paused=True, phase=4, objects_per_box=[1, 0, 2, 0],
                  battery_percentage=71.5, last_error="object not lifted")
    status, body = call(url, "/api/status")
    st = body["status"]
    assert body["connected"] and st["paused"] and st["phase_name"] == "pick"
    assert st["objects_per_box"] == [1, 0, 2, 0] and st["battery_percentage"] == 71.5
    assert st["last_error"] == "object not lifted"
    with urllib.request.urlopen(url + "/api/events?code=secret", timeout=5) as r:
        line = r.readline().decode()
        assert line.startswith("data: ") and json.loads(line[6:])["status"]["task_id"] == "task-1"
        bridge.status(task_id="task-1", state="running", phase=5)
        r.readline()
        line = r.readline().decode()
        assert json.loads(line[6:])["status"]["phase_name"] == "place"


def test_speech_model_from_config():
    model, compute, max_clip, rate = speech_model_from_config(str(CONFIG))
    assert (model, compute, max_clip, rate) == ("base.en", "int8", 6.0, 16000)   # selected is TBD (#53) → default


class _Sock:
    def __init__(self, data):
        self.data, self.sent = data, b""

    def recv(self, n):
        out, self.data = self.data[:n], self.data[n:]
        return out

    def sendall(self, b):
        self.sent += b


def _ws(data):
    ws = WebSocket.__new__(WebSocket)
    ws.sock, ws._buf, ws._send_lock = _Sock(data), b"", threading.Lock()
    return ws


def test_websocket_frames_fragments_ping_and_large():
    big = ("x" * 70000).encode()
    data = (encode_frame(OP_PING, b"hi", mask=False)
            + encode_frame(OP_TEXT, b'{"op":', mask=False, fin=False) + encode_frame(0x0, b'"publish"}', mask=False)
            + encode_frame(OP_TEXT, big, mask=True))
    ws = _ws(data)
    assert ws.recv() == '{"op":"publish"}'
    assert ws.sock.sent[:1] == b"\x8a"                    # pong answered the ping
    assert ws.recv() == big.decode()                      # 64-bit length + masked payload
    assert _ws(encode_frame(0x8, b"\x03\xe8", mask=False)).recv() is None


def test_transcriber_error_answers_with_json(make):
    """A failing speech model must give the page an error reply, not a dropped connection."""
    srv, bridge, url = make()

    def broken(_audio):
        raise RuntimeError("model crashed")

    srv.transcriber = broken
    status, body = call(url, "/api/clip", wav(1.0), {"Content-Type": "application/octet-stream"})
    assert status == 500 and body["stage"] == "transcribe" and "model crashed" in body["reason"]
    assert not bridge.published
    assert srv.timings[-1]["result"] == "error"
# ------------------------------------------------------------------ control page (#50)


def test_page_served_without_code_and_api_needs_code(make):
    srv, bridge, url = make()
    with urllib.request.urlopen(url + "/", timeout=5) as r:
        html = r.read().decode()
        assert r.headers["Content-Type"].startswith("text/html")
    for needle in ("Hold to talk", 'data-cmd="pause"', 'data-cmd="continue"', 'data-cmd="stop"', "/api/clip",
                   "/api/events", "Task report"):
        assert needle in html
    assert call(url, "/api/config", code=None)[0] == 401
    assert call(url, "/api", code=None)[0] == 200


def test_page_config_lists_every_class_for_buttons(make):
    srv, bridge, url = make()
    status, cfg = call(url, "/api/config")
    assert status == 200
    names = [c["name"] for c in cfg["classes"]]
    assert names == [c["name"] for c in srv.parser.classes] and "glue_stick" in names
    assert {c["name"]: c["label"] for c in cfg["classes"]}["glue_stick"] == "glue stick"
    assert cfg["max_clip_s"] == srv.max_clip_s and cfg["speech"] is True
    # every collect button text the page builds is accepted by the parser (CTL-06)
    for c in cfg["classes"]:
        assert srv.parser.parse(f"collect all {c['label']}", source="button").object_class == c["name"]


def test_task_report_in_status_and_events(make):
    srv, bridge, url = make()
    assert ("subscribe", "/task_report", "numbat_interfaces/msg/TaskReport") in bridge.ops
    assert call(url, "/api/status")[1]["report"] is None
    with urllib.request.urlopen(url + "/api/events?code=secret", timeout=5) as r:
        r.readline(); r.readline()
        bridge.callbacks["/task_report"]({"task_id": "task-9", "action": "sort", "completed": False,
                                          "stopped_by_user": True, "duration_s": 312.5, "objects_per_box": [2, 1, 0, 0],
                                          "objects_unresolved": 1, "interventions": 0,
                                          "failure_causes": ["grasp", "navigation"], "failure_counts": [2, 1]})
        line = r.readline().decode()
        rep = json.loads(line[6:])["report"]
    assert rep["task_id"] == "task-9" and rep["failure_counts"] == [2, 1] and rep["duration_s"] == 312.5
    assert call(url, "/api/status")[1]["report"]["objects_per_box"] == [2, 1, 0, 0]


# ---------------------------------------------------------------- SAF-03 heartbeat (#126)
def beat(url, page="page-a", code="secret"):
    return call(url, "/api/heartbeat", json.dumps({"page": page}).encode(), code=code)


def heartbeats(bridge):
    return [m for t, m in bridge.published if t == "/control_heartbeat"]


def test_heartbeat_only_from_page_pings(make):
    srv, bridge, url = make(heartbeat_min_interval_s=0.0)
    assert ("advertise", "/control_heartbeat", "std_msgs/msg/Header") in bridge.ops
    time.sleep(0.6)
    assert heartbeats(bridge) == []                       # the server never beats on its own
    t0 = time.time()
    status, body = beat(url)
    assert status == 200 and body == {"ok": True, "heartbeat": "sent", "reason": "", "pages": 1, "robot_link": True}
    (hb,) = heartbeats(bridge)
    assert hb["frame_id"] == "control_page" and abs(hb["stamp"]["sec"] + hb["stamp"]["nanosec"] / 1e9 - t0) < 1.0
    assert 0 <= hb["stamp"]["nanosec"] < 1_000_000_000
    for _ in range(3):
        beat(url)
    assert len(heartbeats(bridge)) == 4                   # one heartbeat per ping
    assert bridge.published[0][0] == "/control_heartbeat"  # nothing else was published


def test_heartbeat_needs_access_code_and_page_id(make):
    srv, bridge, url = make()
    assert beat(url, code=None)[0] == 401 and beat(url, code="wrong")[0] == 401
    assert call(url, "/api/heartbeat", b"{}")[0] == 400
    assert call(url, "/api/heartbeat", b"not json")[0] == 400
    assert beat(url, page="")[0] == 400 and beat(url, page="x" * 65)[0] == 400
    assert heartbeats(bridge) == []


def test_heartbeat_rate_limited_across_pages(make):
    srv, bridge, url = make(heartbeat_min_interval_s=0.25)
    results = [beat(url, page=p)[1]["heartbeat"] for p in ("phone", "laptop", "phone", "laptop")]
    assert results == ["sent", "rate_limited", "rate_limited", "rate_limited"]
    assert beat(url, page="phone")[1]["pages"] == 2       # both pages count as open
    time.sleep(0.3)
    assert beat(url, page="laptop")[1]["heartbeat"] == "sent"
    assert len(heartbeats(bridge)) == 2


def test_pages_expire_and_show_in_status(make):
    srv, bridge, url = make(page_alive_s=0.3)
    beat(url, page="a")
    beat(url, page="b")
    assert call(url, "/api/status")[1]["pages_open"] == 2
    time.sleep(0.4)
    assert call(url, "/api/status")[1]["pages_open"] == 0
    assert beat(url, page="a")[1]["pages"] == 1           # b expired


def test_heartbeat_with_robot_link_down(make):
    bridge = FakeBridge(connected=False)
    srv, bridge, url = make(bridge=bridge, heartbeat_min_interval_s=10.0)
    status, body = beat(url)
    assert status == 200 and not body["ok"] and body["heartbeat"] == "not_sent" and not body["robot_link"]
    bridge.connected = True                               # link back: the next ping sends at once,
    assert beat(url)[1]["heartbeat"] == "sent"            # not 10 s later
    assert len(heartbeats(bridge)) == 1


def test_control_page_includes_audio_feedback_controls(make):
    _, _, url = make()
    with urllib.request.urlopen(url + "/", timeout=5) as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
    for token in ("soundBtn", "voiceBtn", "speechSynthesis", "AudioContext", "numbat_sound", "numbat_voice",
                  "Warning. Safety link lost.", "/api/tts"):
        assert token in html
    assert "<script src=" not in html and "<link " not in html


def test_tts_endpoint_returns_wav_and_503_when_disabled(make):
    _, _, url_off = make()
    assert call(url_off, "/api/tts?text=Hello")[0] == 503

    fake_wav = wav(0.05)
    seen_voices = []

    def _synth(text, voice="female"):
        seen_voices.append((text, voice))
        return fake_wav

    _, _, url_on = make(synthesizer=_synth, tts_voices=["female", "male"])
    status, body = call(url_on, "/api/config")
    assert status == 200 and body["tts"] is True and body["tts_voices"] == ["female", "male"]
    for voice in ("female", "male"):
        with urllib.request.urlopen(
            urllib.request.Request(url_on + f"/api/tts?text=Robot%20paused.&voice={voice}",
                                   headers={"X-Access-Code": "secret"}),
            timeout=5,
        ) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "audio/wav"
            assert resp.read() == fake_wav
    assert seen_voices == [("Robot paused.", "female"), ("Robot paused.", "male")]
    assert call(url_on, "/api/tts?text=")[0] == 400
