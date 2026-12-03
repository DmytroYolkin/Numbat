"""CPU dummy model for testing the harness without ML libraries: a small MLP in NumPy."""
from __future__ import annotations

from typing import Any

import numpy as np

from .plugin import ModelPlugin


class DummyModel(ModelPlugin):
    """Fake 'image → class scores' model: resize-like flatten, 2 dense layers, argmax.

    Options: ``input_px`` (default 64), ``hidden`` (default 256), ``classes`` (default 4), ``seed``.
    """

    name = "dummy-mlp"

    def load(self) -> None:
        self.input_px = int(self.options.get("input_px", 64))
        hidden = int(self.options.get("hidden", 256))
        classes = int(self.options.get("classes", 4))
        rng = np.random.default_rng(int(self.options.get("seed", 0)))
        n_in = self.input_px * self.input_px * 3
        self.w1 = rng.standard_normal((n_in, hidden), dtype=np.float32) / np.sqrt(n_in)
        self.w2 = rng.standard_normal((hidden, classes), dtype=np.float32) / np.sqrt(hidden)
        self._rng = rng

    def sample_input(self, index: int) -> Any:
        return self._rng.integers(0, 256, size=(self.input_px, self.input_px, 3), dtype=np.uint8)

    def preprocess(self, raw: Any) -> Any:
        return (raw.astype(np.float32) / 255.0).reshape(1, -1)  # batch 1

    def infer(self, x: Any) -> Any:
        return np.maximum(x @ self.w1, 0.0) @ self.w2

    def postprocess(self, y: Any) -> Any:
        return int(np.argmax(y, axis=1)[0])

    def setup(self) -> dict[str, Any]:
        return {"input_size": f"{self.input_px}x{self.input_px}x3", "precision": "fp32", "runtime": f"numpy {np.__version__}"}
