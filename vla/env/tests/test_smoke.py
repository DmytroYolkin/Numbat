"""One SmolVLA forward pass on CPU (#15 acceptance: smoke test runs in CI).

Needs a VLA environment (vla/env/train with --extra cpu) and the pinned checkpoint
(~0.9 GB, downloaded once into the Hugging Face cache).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("lerobot", reason="run inside a VLA environment (vla/env/README.md)")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smoke  # noqa: E402


def test_smolvla_forward_pass_on_cpu():
    result = smoke.run(smoke.MODEL_REPO, smoke.MODEL_REVISION, "cpu")
    assert result["config"]["vlm_model_name"] == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    assert result["action_shape"] == [1, result["config"]["chunk_size"], 6]
    assert result["finite"]
    assert 400 < result["params_m"] < 500  # SmolVLA ≈ 450 M parameters (context/01 §8.3)
    assert result["passed"]


def test_ros_is_not_in_the_vla_environment():
    """SYS-03: the VLA reaches ROS only through the adapter, never by importing rclpy here."""
    with pytest.raises(ImportError):
        import rclpy  # noqa: F401
