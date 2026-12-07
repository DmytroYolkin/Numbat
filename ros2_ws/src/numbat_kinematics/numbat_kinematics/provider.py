"""``fk_provider`` for the arm driver's hardware gate (#17, #134).

Use with ``fk_provider:=numbat_kinematics.provider:fk``. The driver calls ``fk(joints_rad)`` and
checks the returned TCP position (m, ``base_footprint``) against ``arm.workspace_box_m`` (VLA-06).

Config comes from ``$NUMBAT_CONFIG_DIR`` or the repo's ``config/`` folder (``numbat_config``).
Calling ``fk`` while the mount or TCP length is still TBD raises ``CalibrationMissing`` instead of
returning a guessed position.
"""
from __future__ import annotations

import threading
from typing import Sequence

from .core import ArmKinematics

_lock = threading.Lock()
_model: ArmKinematics | None = None


def load_model(config_dir: str | None = None) -> ArmKinematics:
    from numbat_config import load_file
    return ArmKinematics.from_robot_config(load_file("robot", config_dir))


def _get_model() -> ArmKinematics:
    global _model
    with _lock:
        if _model is None:
            _model = load_model()
        return _model


def reset() -> None:
    """Forget the cached model (tests, or after editing config/robot.yaml in a running process)."""
    global _model
    with _lock:
        _model = None


def fk(joints_rad: Sequence[float]) -> tuple[float, float, float]:
    """TCP position (x, y, z) in metres in ``base_footprint``."""
    p = _get_model().tcp_in_base_footprint(joints_rad)[:3, 3]
    return float(p[0]), float(p[1]), float(p[2])
