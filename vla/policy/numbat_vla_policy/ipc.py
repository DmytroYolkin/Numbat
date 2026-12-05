"""Local IPC between the ROS adapter (ROS env) and the VLA policy process (VLA env), SYS-03 / #55.

Transport: a stream socket — Unix domain socket by default (``unix:///tmp/numbat_vla.sock``), or TCP on
localhost (``tcp://127.0.0.1:5571``) when the two processes live in different containers.
Stdlib + numpy only, so both environments import this file without new dependencies.

Frame:  uint32 big-endian header length | UTF-8 JSON header | blob 0 | blob 1 | ...
The header lists its blobs as ``{"blobs": [{"name", "dtype", "shape", "nbytes"}, ...]}``; images travel as
raw bytes (a 640 × 480 RGB frame = 0.9 MB), never base64.

Messages (request → reply):
  {"type": "info"}                                   → {"type": "info", "policy", "chunk_size", "dt_s", "units"}
  {"type": "reset", "goal_id", "instruction"}        → {"type": "ok"}
  {"type": "infer", "goal_id", "phase", "instruction", "joints": [6 rad], "gripper": 0..1,
   "image_stamps_ns": {"wrist": int, "base": int}} + image blobs named "wrist" / "base"
                                                     → {"type": "chunk", "goal_id", "positions": [[6]...],
                                                        "gripper": [...], "dt_s", "units": "rad"|"normalized",
                                                        "inference_ms", "done": bool, "outcome": str, "reason": str}
  any error                                          → {"type": "error", "reason"}
"""
from __future__ import annotations

import json
import os
import socket
import struct
from typing import Any

import numpy as np

DEFAULT_ENDPOINT = "unix:///tmp/numbat_vla.sock"
MAX_HEADER = 1 << 20          # 1 MiB of JSON
MAX_BLOB = 64 << 20           # 64 MiB per blob
_LEN = struct.Struct(">I")


class IPCError(RuntimeError):
    pass


def parse_endpoint(endpoint: str) -> tuple[int, Any]:
    """'unix:///path' → (AF_UNIX, path); 'tcp://host:port' → (AF_INET, (host, port))."""
    if endpoint.startswith("unix://"):
        if not hasattr(socket, "AF_UNIX"):
            raise IPCError("Unix sockets not available on this OS; use tcp://127.0.0.1:<port>")
        return socket.AF_UNIX, endpoint[len("unix://"):]
    if endpoint.startswith("tcp://"):
        host, _, port = endpoint[len("tcp://"):].rpartition(":")
        return socket.AF_INET, (host or "127.0.0.1", int(port))
    raise IPCError(f"endpoint must start with unix:// or tcp://, got {endpoint!r}")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise IPCError("connection closed")
        got += k
    return bytes(buf)


def send_message(sock: socket.socket, header: dict, arrays: dict[str, np.ndarray] | None = None) -> None:
    arrays = arrays or {}
    blobs, payload = [], []
    for name, arr in arrays.items():
        a = np.ascontiguousarray(arr)
        blobs.append({"name": name, "dtype": a.dtype.str, "shape": list(a.shape), "nbytes": a.nbytes})
        payload.append(a.tobytes())
    head = json.dumps({**header, "blobs": blobs}, separators=(",", ":")).encode()
    sock.sendall(_LEN.pack(len(head)) + head + b"".join(payload))


def recv_message(sock: socket.socket) -> tuple[dict, dict[str, np.ndarray]]:
    (n,) = _LEN.unpack(_recv_exact(sock, _LEN.size))
    if n > MAX_HEADER:
        raise IPCError(f"header too large: {n} bytes")
    header = json.loads(_recv_exact(sock, n))
    arrays = {}
    for b in header.pop("blobs", []):
        if b["nbytes"] > MAX_BLOB:
            raise IPCError(f"blob {b['name']} too large: {b['nbytes']} bytes")
        dtype = np.dtype(b["dtype"])
        if dtype.hasobject or int(np.prod(b["shape"], dtype=np.int64)) * dtype.itemsize != b["nbytes"]:
            raise IPCError(f"blob {b['name']}: shape/dtype do not match nbytes")
        arrays[b["name"]] = np.frombuffer(_recv_exact(sock, b["nbytes"]), dtype=dtype).reshape(b["shape"])
    return header, arrays


class Client:
    """Blocking request/reply client used by the ROS adapter (one request in flight at a time)."""

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, timeout_s: float = 10.0) -> None:
        self.endpoint, self.timeout_s = endpoint, timeout_s
        self.sock: socket.socket | None = None

    def connect(self) -> None:
        family, addr = parse_endpoint(self.endpoint)
        s = socket.socket(family, socket.SOCK_STREAM)
        s.settimeout(self.timeout_s)
        try:
            s.connect(addr)
        except OSError as exc:
            s.close()
            raise IPCError(f"cannot connect to policy at {self.endpoint}: {exc}") from exc
        if family == socket.AF_INET:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock = s

    def request(self, header: dict, arrays: dict[str, np.ndarray] | None = None) -> tuple[dict, dict]:
        if self.sock is None:
            self.connect()
        try:
            send_message(self.sock, header, arrays)
            reply, blobs = recv_message(self.sock)
        except (OSError, IPCError) as exc:
            self.close()
            raise IPCError(f"policy request failed: {exc}") from exc
        if reply.get("type") == "error":
            raise IPCError(f"policy error: {reply.get('reason', '')}")
        return reply, blobs

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


def listen(endpoint: str) -> socket.socket:
    family, addr = parse_endpoint(endpoint)
    s = socket.socket(family, socket.SOCK_STREAM)
    if family == getattr(socket, "AF_UNIX", None):
        if os.path.exists(addr):
            os.unlink(addr)           # stale socket from a previous run
    else:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(addr)
    s.listen(4)
    return s
