"""IPC protocol and policy server with the dummy policy (#55)."""
import os
import socket
import sys
import tempfile
import threading
import uuid

import numpy as np
import pytest

from numbat_vla_policy import ipc
from numbat_vla_policy.dummy import PICK, PLACE, DummyPolicy
from numbat_vla_policy.server import PolicyServer, load_policy


def endpoint():
    if hasattr(socket, "AF_UNIX") and sys.platform != "win32":
        return f"unix://{tempfile.gettempdir()}/numbat_vla_test_{uuid.uuid4().hex[:8]}.sock"
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"tcp://127.0.0.1:{port}"


@pytest.fixture
def server():
    srv = PolicyServer(DummyPolicy(episode_chunks=2), endpoint())
    srv.start()
    yield srv
    srv.stop()


def obs_header(goal="g1", phase=PICK):
    return {"type": "infer", "goal_id": goal, "phase": phase, "instruction": "pick up the eraser",
            "joints": [0.0] * 6, "gripper": 1.0, "image_stamps_ns": {"wrist": 123}}


def test_frame_roundtrip_with_images():
    a, b = socket.socketpair()
    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    depth = np.arange(12, dtype=np.float32).reshape(3, 4)
    t = threading.Thread(target=ipc.send_message, args=(a, {"type": "x", "n": 1}, {"img": img, "d": depth}))
    t.start()
    header, arrays = ipc.recv_message(b)
    t.join()
    assert header == {"type": "x", "n": 1}
    assert np.array_equal(arrays["img"], img) and np.array_equal(arrays["d"], depth)


def test_bad_frames_rejected():
    a, b = socket.socketpair()
    a.sendall(ipc._LEN.pack(ipc.MAX_HEADER + 1))
    with pytest.raises(ipc.IPCError, match="header too large"):
        ipc.recv_message(b)
    a, b = socket.socketpair()
    head = b'{"blobs":[{"name":"x","dtype":"<f4","shape":[4],"nbytes":3}]}'
    a.sendall(ipc._LEN.pack(len(head)) + head + b"abc")
    with pytest.raises(ipc.IPCError, match="do not match"):
        ipc.recv_message(b)
    a, b = socket.socketpair()
    a.close()
    with pytest.raises(ipc.IPCError, match="closed"):
        ipc.recv_message(b)


def test_endpoints():
    assert ipc.parse_endpoint("tcp://127.0.0.1:5571")[1] == ("127.0.0.1", 5571)
    with pytest.raises(ipc.IPCError):
        ipc.parse_endpoint("http://x")


def test_info_reset_infer(server):
    c = ipc.Client(server.endpoint)
    info, _ = c.request({"type": "info"})
    assert info["policy"] == "dummy" and info["chunk_size"] == 10 and info["units"] == "rad"
    assert c.request({"type": "reset", "goal_id": "g1", "instruction": "pick up the eraser"})[0]["type"] == "ok"
    img = np.zeros((480, 640, 3), np.uint8)
    r1, _ = c.request(obs_header(), {"wrist": img})
    assert r1["type"] == "chunk" and len(r1["positions"]) == 10 and len(r1["positions"][0]) == 6
    assert r1["gripper"] == [0.0] * 10 and not r1["done"] and r1["inference_ms"] >= 0
    r2, _ = c.request(obs_header(), {"wrist": img})
    assert r2["done"] and r2["outcome"] == "success"
    r3, _ = c.request(obs_header(goal="g2", phase=PLACE), {"wrist": img})
    assert not r3["done"] and r3["gripper"][0] == 1.0          # new goal resets the episode
    c.close()


def test_policy_error_is_reported_not_fatal(server):
    c = ipc.Client(server.endpoint)
    with pytest.raises(ipc.IPCError, match="wrist image"):
        c.request(obs_header())                                 # no image
    info, _ = c.request({"type": "info"})                      # server still alive
    assert info["policy"] == "dummy"
    with pytest.raises(ipc.IPCError, match="unknown request"):
        c.request({"type": "dance"})


def test_client_reports_missing_server():
    c = ipc.Client(endpoint(), timeout_s=0.5)
    with pytest.raises(ipc.IPCError, match="cannot connect"):
        c.request({"type": "info"})


def test_load_policy_spec():
    assert isinstance(load_policy("dummy"), DummyPolicy)
    assert isinstance(load_policy("numbat_vla_policy.dummy:DummyPolicy", chunk_size=4), DummyPolicy)


def test_dummy_moves_toward_goal_and_limits_step():
    p = DummyPolicy(step_rad=0.02)
    out = p.infer({"goal_id": "g", "phase": PICK, "joints": [0.0] * 6, "images": {"wrist": np.zeros((4, 4, 3), np.uint8)}})
    pos = np.array(out["positions"])
    assert np.all(np.abs(np.diff(pos, axis=0)) <= 0.02 + 1e-9)
    assert pos[-1][1] == pytest.approx(-0.2)                   # 10 steps of 0.02 toward -0.6
