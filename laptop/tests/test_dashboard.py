"""Tests for the dashboard page (#70) and /api/metrics endpoint."""
from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import urllib.error
import urllib.request

import pytest

from numbat_laptop.control_server import ControlServer, create_http_server
from numbat_laptop.parser import CommandParser

ROOT = Path(__file__).resolve().parents[2]


class FakeBridge:
    def __init__(self) -> None:
        self.connected = True
        self.subs: dict[str, list] = {}
        self.published: list[tuple[str, dict]] = []

    def advertise(self, topic: str, msg_type: str) -> None:  # noqa: ARG002
        pass

    def subscribe(self, topic: str, msg_type: str, cb) -> None:  # noqa: ARG002
        self.subs.setdefault(topic, []).append(cb)

    def publish(self, topic: str, msg: dict) -> None:
        self.published.append((topic, msg))

    def emit(self, topic: str, msg: dict) -> None:
        for cb in self.subs.get(topic, []):
            cb(msg)


@pytest.fixture
def dash_http():
    bridge = FakeBridge()
    srv = ControlServer(bridge, CommandParser(ROOT / "config"), transcriber=None, access_code="secret")
    httpd = create_http_server(srv, "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    yield base, bridge, srv
    httpd.shutdown()
    httpd.server_close()


def _get(url: str, headers: dict | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_dashboard_html_served_and_has_three_panels(dash_http):
    base, _, _ = dash_http
    code, body = _get(f"{base}/dashboard")
    assert code == 200
    html = body.decode("utf-8")
    assert "panel-computing" in html
    assert "panel-models" in html
    assert "panel-task" in html
    assert "mapCanvas" in html


def test_api_metrics_requires_access_code(dash_http):
    base, _, _ = dash_http
    code, _ = _get(f"{base}/api/metrics")
    assert code == 401
    code, raw = _get(f"{base}/api/metrics", {"X-Access-Code": "secret"})
    assert code == 200
    data = json.loads(raw)
    assert data["connected"] is True
    assert data["metrics"] == {}


def test_metrics_targets_odom_and_map_flow_to_api(dash_http):
    base, bridge, _ = dash_http
    bridge.emit("/metrics", {
        "status": [
            {"name": "numbat/compute", "level": 0, "message": "ok",
             "values": [{"key": "cpu_pct", "value": "35.0"}, {"key": "gpu_pct", "value": "52.0"},
                        {"key": "ram_used_mb", "value": "4100"}, {"key": "ram_total_mb", "value": "7620"},
                        {"key": "mem_available_mb", "value": "3200"}, {"key": "temp_max_c", "value": "54.0"},
                        {"key": "power_w", "value": "8.40"}]},
            {"name": "numbat/yolo", "level": 0, "message": "ok",
             "values": [{"key": "model", "value": "yolo11n-seg fp16"}, {"key": "rate_hz", "value": "10.00"},
                        {"key": "latency_ms_p50", "value": "18.20"}, {"key": "latency_ms_p99", "value": "24.10"}]},
            {"name": "numbat/vla", "level": 1, "message": "chunks with image age > 500 ms",
             "values": [{"key": "chunk_rate_hz", "value": "2.00"}, {"key": "action_rate_hz", "value": "20.00"},
                        {"key": "image_age_over_500ms", "value": "1"}]},
            {"name": "numbat/control", "level": 0, "message": "ok",
             "values": [{"key": "joint_state_rate_hz", "value": "20.00"}, {"key": "deadline_misses", "value": "0"}]},
            {"name": "numbat/task", "level": 0, "message": "ok",
             "values": [{"key": "state", "value": "running"}, {"key": "phase", "value": "4"},
                        {"key": "retries", "value": "1"}, {"key": "failures", "value": "0"}]},
        ]
    })
    bridge.emit("/targets", {
        "targets": [
            {"id": "t1", "object_class": "screwdriver", "state": "pending", "pose": {"position": {"x": 1.2, "y": 2.4}}},
            {"id": "t2", "object_class": "eraser", "state": "picked", "x": 2.0, "y": 1.0, "attempts": 1},
        ]
    })
    half_yaw = math.pi / 4.0  # yaw = pi/2
    bridge.emit("/odometry/filtered", {
        "pose": {"pose": {"position": {"x": 1.5, "y": 1.5},
                          "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(half_yaw), "w": math.cos(half_yaw)}}}
    })
    bridge.emit("/map", {
        "info": {"width": 4, "height": 4, "resolution": 1.0, "origin": {"position": {"x": 0.0, "y": 0.0}}},
        "data": [0] * 16,
    })

    code, raw = _get(f"{base}/api/metrics", {"X-Access-Code": "secret"})
    assert code == 200
    data = json.loads(raw)
    assert data["metrics"]["numbat/compute"]["values"]["gpu_pct"] == "52.0"
    assert data["metrics"]["numbat/yolo"]["values"]["model"] == "yolo11n-seg fp16"
    assert data["metrics"]["numbat/vla"]["level"] == 1
    assert len(data["targets"]) == 2
    assert data["targets"][0]["object_class"] == "screwdriver"
    assert data["robot_pose"]["x"] == pytest.approx(1.5)
    assert data["robot_pose"]["yaw"] == pytest.approx(math.pi / 2.0, abs=1e-5)
    assert data["map"]["width"] == 4 and data["map"]["height"] == 4
