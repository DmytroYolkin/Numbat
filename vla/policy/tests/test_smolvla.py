"""Unit and IPC round-trip tests for SmolVlaPolicy (no torch or checkpoint weights needed)."""
from types import SimpleNamespace

import numpy as np
import pytest

from numbat_vla_policy import ipc
from numbat_vla_policy.server import PolicyServer
from numbat_vla_policy.smolvla import SmolVlaPolicy


class _FakePolicy:
    def __init__(self, chunk_steps: int = 12) -> None:
        self.config = SimpleNamespace(n_action_steps=chunk_steps)
        self.resets = 0
        self.seen_batches: list[dict] = []

    def reset(self) -> None:
        self.resets += 1

    def predict_action_chunk(self, batch: dict) -> np.ndarray:
        self.seen_batches.append(batch)
        steps = self.config.n_action_steps
        out = np.zeros((1, steps, 7), dtype=np.float32)
        out[0, :, :6] = 0.25
        out[0, :, 6] = np.linspace(-0.2, 1.3, steps)
        return out


def _obs(goal_id: str = "g1", with_base: bool = True) -> dict:
    images = {"wrist": np.full((64, 64, 3), 255, dtype=np.uint8)}
    if with_base:
        images["base"] = np.full((64, 64, 3), 128, dtype=np.uint8)
    return {
        "goal_id": goal_id,
        "phase": 4,
        "instruction": "pick up the glue stick",
        "joints": [0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
        "gripper": 0.9,
        "images": images,
        "image_stamps_ns": {"wrist": 1},
    }


def test_smolvla_infer_and_max_chunks():
    fake = _FakePolicy(chunk_steps=8)
    pol = SmolVlaPolicy(_policy=fake, dt_s=0.1, max_chunks=2, chunk_steps=5)
    assert pol.info() == {"policy": "smolvla", "chunk_size": 5, "dt_s": 0.1, "units": "rad"}

    out1 = pol.infer(_obs("g1"))
    assert fake.resets == 1
    batch = fake.seen_batches[0]
    assert batch["observation.state"].shape == (7,)
    assert np.isclose(batch["observation.state"][6], 0.9)
    assert batch["observation.images.wrist"].shape == (3, 64, 64)
    assert np.isclose(batch["observation.images.wrist"].max(), 1.0)
    assert batch["observation.images.base"].shape == (3, 64, 64)
    assert batch["task"] == "pick up the glue stick"

    assert len(out1["positions"]) == 5
    assert len(out1["positions"][0]) == 6
    assert all(0.0 <= g <= 1.0 for g in out1["gripper"])
    assert out1["done"] is False

    out2 = pol.infer(_obs("g1"))
    assert out2["done"] is True
    assert out2["outcome"] == "success"


def test_smolvla_requires_checkpoint_without_injection(monkeypatch):
    monkeypatch.delenv("NUMBAT_VLA_CHECKPOINT", raising=False)
    with pytest.raises(ValueError, match="NUMBAT_VLA_CHECKPOINT"):
        SmolVlaPolicy()


def test_smolvla_ipc_roundtrip(tmp_path):
    fake = _FakePolicy(chunk_steps=4)
    pol = SmolVlaPolicy(_policy=fake, dt_s=0.1, max_chunks=1)
    port = 15571
    endpoint = f"tcp://127.0.0.1:{port}"
    srv = PolicyServer(pol, endpoint)
    t = srv.start()
    try:
        cli = ipc.Client(endpoint, timeout_s=5.0)
        try:
            assert cli.request({"type": "info"})[0]["policy"] == "smolvla"
            assert cli.request({"type": "reset", "goal_id": "g2", "instruction": "pick cube"})[0]["type"] == "ok"
            obs = _obs("g2", with_base=False)
            images = obs.pop("images")
            reply, _ = cli.request({"type": "infer", **obs}, images)
            assert reply["type"] == "chunk"
            assert len(reply["positions"]) == 4
            assert reply["done"] is True
        finally:
            cli.close()
    finally:
        srv.stop()
        t.join(timeout=2)
