"""Model plug-in interface: every model is benchmarked through the same four steps.

A plug-in implements load → preprocess → infer → postprocess. The harness times each step
and the end-to-end sum. Add a model by writing a subclass and passing its import path
(``package.module:ClassName``) to ``python -m numbat_bench run --plugin``.
"""
from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import Any


class ModelPlugin(ABC):
    """Base class for benchmarked models. Batch size is always 1 (robot control loop)."""

    #: Short model name stored with every result, e.g. "yolo11n-seg".
    name: str = "unnamed"

    def __init__(self, **options: Any) -> None:
        self.options = options

    @abstractmethod
    def load(self) -> None:
        """Load weights / build the engine. Not timed per run; load time is recorded once."""

    @abstractmethod
    def sample_input(self, index: int) -> Any:
        """Raw input for run ``index`` (e.g. a camera frame, audio clip). Not timed."""

    @abstractmethod
    def preprocess(self, raw: Any) -> Any:
        """Raw input → model input (resize, normalise, tokenise)."""

    @abstractmethod
    def infer(self, x: Any) -> Any:
        """Forward pass. Must return only after the result is ready (see ``synchronize``)."""

    @abstractmethod
    def postprocess(self, y: Any) -> Any:
        """Model output → usable result (NMS, masks, decoded actions, transcript)."""

    def synchronize(self) -> None:
        """Wait for asynchronous work (e.g. ``torch.cuda.synchronize()``). Called after every step."""

    def setup(self) -> dict[str, Any]:
        """Model-specific setup metadata: input size, precision, runtime. Merged into the result."""
        return {}

    def close(self) -> None:
        """Free resources after the benchmark."""


def load_plugin(path: str, **options: Any) -> ModelPlugin:
    """Instantiate ``package.module:ClassName``."""
    module_name, sep, class_name = path.partition(":")
    if not sep or not class_name:
        raise ValueError(f"plug-in path must look like 'package.module:ClassName', got {path!r}")
    cls = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(cls, type) and issubclass(cls, ModelPlugin)):
        raise TypeError(f"{path} is not a ModelPlugin subclass")
    return cls(**options)
