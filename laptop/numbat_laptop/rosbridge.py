"""Minimal rosbridge client (stdlib only) for the laptop control server (#49).

WebSocket (RFC 6455) client: handshake, masked text frames, ping/pong, fragmented messages, close.
Rosbridge v2 protocol ops used: advertise, publish, subscribe. The client reconnects in the background
and re-sends its advertise/subscribe ops after every reconnect, so a robot restart or Wi-Fi drop heals
by itself; `publish` raises while disconnected (the caller reports that to the operator).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
MAX_MESSAGE = 16 << 20


class BridgeError(RuntimeError):
    pass


def _mask(payload: bytes, key: bytes) -> bytes:
    n = len(payload)
    if n == 0:
        return b""
    k = (key * (n // 4 + 1))[:n]
    return (int.from_bytes(payload, "big") ^ int.from_bytes(k, "big")).to_bytes(n, "big")


def encode_frame(opcode: int, payload: bytes, mask: bool = True, fin: bool = True) -> bytes:
    head = bytes([(0x80 if fin else 0) | opcode])
    n = len(payload)
    m = 0x80 if mask else 0
    if n < 126:
        head += bytes([m | n])
    elif n < 1 << 16:
        head += bytes([m | 126]) + struct.pack(">H", n)
    else:
        head += bytes([m | 127]) + struct.pack(">Q", n)
    if not mask:
        return head + payload
    key = os.urandom(4)
    return head + key + _mask(payload, key)


class WebSocket:
    """Blocking WebSocket client connection."""

    def __init__(self, url: str, timeout_s: float = 5.0) -> None:
        u = urlparse(url)
        if u.scheme not in ("ws", "wss"):
            raise BridgeError(f"rosbridge URL must be ws:// or wss://, got {url!r}")
        host, port = u.hostname or "localhost", u.port or (443 if u.scheme == "wss" else 80)
        sock = socket.create_connection((host, port), timeout=timeout_s)
        if u.scheme == "wss":
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        key = base64.b64encode(os.urandom(16)).decode()
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        sock.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                      f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise BridgeError("connection closed during WebSocket handshake")
            buf += chunk
            if len(buf) > 65536:
                raise BridgeError("WebSocket handshake response too large")
        head, self._buf = buf.split(b"\r\n\r\n", 1)
        lines = head.decode("latin-1").split("\r\n")
        if " 101 " not in lines[0] + " ":
            raise BridgeError(f"WebSocket upgrade refused: {lines[0]}")
        headers = {k.strip().lower(): v.strip() for k, _, v in (ln.partition(":") for ln in lines[1:])}
        accept = base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()
        if headers.get("sec-websocket-accept") != accept:
            raise BridgeError("bad Sec-WebSocket-Accept")
        sock.settimeout(None)
        self.sock = sock
        self._send_lock = threading.Lock()

    def _read(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise BridgeError("connection closed")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _frame(self) -> tuple[bool, int, bytes]:
        b0, b1 = self._read(2)
        n = b1 & 0x7F
        if n == 126:
            (n,) = struct.unpack(">H", self._read(2))
        elif n == 127:
            (n,) = struct.unpack(">Q", self._read(8))
        if n > MAX_MESSAGE:
            raise BridgeError(f"frame too large: {n} bytes")
        key = self._read(4) if b1 & 0x80 else None
        payload = self._read(n)
        return bool(b0 & 0x80), b0 & 0x0F, _mask(payload, key) if key else payload

    def send_text(self, text: str) -> None:
        self._send(OP_TEXT, text.encode())

    def _send(self, opcode: int, payload: bytes) -> None:
        with self._send_lock:
            self.sock.sendall(encode_frame(opcode, payload))

    def recv(self) -> str | None:
        """Next text message; None when the server closed the connection."""
        parts: list[bytes] = []
        while True:
            fin, op, payload = self._frame()
            if op == OP_PING:
                self._send(OP_PONG, payload)
            elif op == OP_PONG:
                continue
            elif op == OP_CLOSE:
                try:
                    self._send(OP_CLOSE, payload[:2])
                except OSError:
                    pass
                return None
            elif op in (OP_TEXT, OP_BINARY, OP_CONT):
                parts.append(payload)
                if sum(map(len, parts)) > MAX_MESSAGE:
                    raise BridgeError("message too large")
                if fin:
                    return b"".join(parts).decode("utf-8", errors="replace")

    def close(self) -> None:
        try:
            self._send(OP_CLOSE, struct.pack(">H", 1000))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class RosbridgeClient:
    """Background-connected rosbridge client: advertise / publish / subscribe."""

    def __init__(self, url: str, reconnect_s: float = 1.0, log: Callable[[str], None] = lambda _m: None) -> None:
        self.url, self.reconnect_s, self.log = url, reconnect_s, log
        self._ws: WebSocket | None = None
        self._ops: list[dict] = []                         # advertise/subscribe, re-sent after reconnect
        self._callbacks: dict[str, list[Callable[[dict], None]]] = {}
        self._lock = threading.Lock()
        self._connected = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connects = 0

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def start(self) -> "RosbridgeClient":
        self._thread = threading.Thread(target=self._run, name="rosbridge", daemon=True)
        self._thread.start()
        return self

    def wait_connected(self, timeout_s: float = 5.0) -> bool:
        return self._connected.wait(timeout_s)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ws = WebSocket(self.url)
                with self._lock:
                    self._ws = ws
                    for op in self._ops:
                        ws.send_text(json.dumps(op))
                self.connects += 1
                self._connected.set()
                self.log(f"rosbridge connected: {self.url}")
                while not self._stop.is_set():
                    text = ws.recv()
                    if text is None:
                        break
                    self._dispatch(text)
            except (OSError, BridgeError) as exc:
                if not self._stop.is_set():
                    self.log(f"rosbridge {self.url}: {exc}")
            finally:
                self._connected.clear()
                with self._lock:
                    if self._ws is not None:
                        self._ws.close()
                    self._ws = None
            self._stop.wait(self.reconnect_s)

    def _dispatch(self, text: str) -> None:
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            return
        if msg.get("op") == "publish":
            for cb in list(self._callbacks.get(msg.get("topic", ""), [])):
                try:
                    cb(msg.get("msg", {}))
                except Exception as exc:  # noqa: BLE001 — a bad callback must not kill the reader
                    self.log(f"rosbridge callback for {msg.get('topic')}: {exc}")
        elif msg.get("op") == "status" and msg.get("level") in ("error", "warning"):
            self.log(f"rosbridge {msg.get('level')}: {msg.get('msg')}")

    def _register(self, op: dict) -> None:
        with self._lock:
            self._ops.append(op)
            if self._ws is not None:
                try:
                    self._ws.send_text(json.dumps(op))
                except OSError:
                    pass                       # re-sent on reconnect

    def advertise(self, topic: str, msg_type: str) -> None:
        self._register({"op": "advertise", "topic": topic, "type": msg_type})

    def subscribe(self, topic: str, msg_type: str, callback: Callable[[dict], None], queue_length: int = 1) -> None:
        self._callbacks.setdefault(topic, []).append(callback)
        self._register({"op": "subscribe", "topic": topic, "type": msg_type, "queue_length": queue_length})

    def publish(self, topic: str, msg: dict[str, Any]) -> None:
        with self._lock:
            if self._ws is None:
                raise BridgeError(f"not connected to rosbridge at {self.url}")
            try:
                self._ws.send_text(json.dumps({"op": "publish", "topic": topic, "msg": msg}))
            except OSError as exc:
                raise BridgeError(f"publish failed: {exc}") from exc

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            if self._ws is not None:
                self._ws.close()
        if self._thread is not None:
            self._thread.join(timeout=3)
