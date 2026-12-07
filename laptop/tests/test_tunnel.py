"""Tests for quick tunnel, terminal QR code, and self-signed TLS fallback (#51)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import ssl
import sys
import threading
import urllib.request

import pytest

from numbat_laptop.control_server import ControlServer, create_http_server
from numbat_laptop.parser import CommandParser
from numbat_laptop.tunnel import (
    QuickTunnel,
    TunnelError,
    ensure_self_signed_cert,
    qr_matrix,
    render_qr_terminal,
    wrap_server_tls,
)

ROOT = Path(__file__).resolve().parents[2]


class _FakeBridge:
    connected = True

    def advertise(self, *_a):
        pass

    def subscribe(self, *_a):
        pass

    def publish(self, *_a):
        pass


def test_qr_matrix_and_terminal_rendering():
    url = "https://amber-sky-1234.trycloudflare.com/?code=a1b2c3d4"
    mat = qr_matrix(url)
    n = len(mat)
    assert n in (29, 33, 37)  # V3..V5
    assert all(len(row) == n for row in mat)
    qr = render_qr_terminal(url)
    lines = qr.splitlines()
    assert len(lines) >= (n + 4) // 2
    assert any(ch in qr for ch in ("█", "▀", "▄"))


def test_self_signed_tls_serves_control_page_and_api(tmp_path):
    cert, key = ensure_self_signed_cert(tmp_path / "tls", extra_ips=["127.0.0.1"])
    assert cert.exists() and key.exists()
    # Second call reuses cached cert/key
    cert2, key2 = ensure_self_signed_cert(tmp_path / "tls")
    assert cert2 == cert and key2 == key

    srv = ControlServer(_FakeBridge(), CommandParser(ROOT / "config"), transcriber=None, access_code="deadbeef")
    httpd = create_http_server(srv, "127.0.0.1", 0)
    wrap_server_tls(httpd, cert, key)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        base = f"https://127.0.0.1:{httpd.server_port}"
        with urllib.request.urlopen(f"{base}/", context=ctx, timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "URLSearchParams(location.search).get(\"code\")" in html
        req = urllib.request.Request(f"{base}/api/status", headers={"X-Access-Code": "deadbeef"})
        with urllib.request.urlopen(req, context=ctx, timeout=5) as r:
            assert r.status == 200
            assert json.loads(r.read())["connected"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_quick_tunnel_extracts_url_and_stops_cleanly(tmp_path, monkeypatch):
    script = tmp_path / "cloudflared"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys, time\n"
        "print('INF Starting tunnel', flush=True)\n"
        "print('INF +-------------------------------------------+', flush=True)\n"
        "print('INF | https://mock-numbat-test.trycloudflare.com |', flush=True)\n"
        "while True: time.sleep(0.2)\n",
        encoding="utf-8",
    )
    os.chmod(script, 0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")

    qt = QuickTunnel("http://127.0.0.1:8080")
    url = qt.start(timeout_s=5.0)
    assert url == "https://mock-numbat-test.trycloudflare.com"
    qt.stop()
    assert qt._proc is None


def test_quick_tunnel_missing_binary_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    qt = QuickTunnel("http://127.0.0.1:8080", binary="nonexistent-cloudflared")
    with pytest.raises(TunnelError, match="not found"):
        qt.start(timeout_s=1.0)
