"""Floor-mark and docking poses from config/arena.yaml (validated by numbat_config; TBD → error)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

from .geometry import Pose2D

ROOT = Path(__file__).resolve().parents[2]


def _config():
    try:
        import numbat_config
    except ImportError:
        sys.path.insert(0, str(ROOT / "config"))
        import numbat_config
    return numbat_config


def _pose(d: dict) -> Pose2D:
    return Pose2D(0.0, float(d["x_m"]), float(d["y_m"]), math.radians(float(d["yaw_deg"])))


def _require(items: list[tuple[str, dict]], what: str, config_dir) -> None:
    cfg = _config()
    missing = [f"{name}: {k}" for name, pose in items for k, v in pose.items() if cfg.is_tbd(v)]
    if missing:
        raise SystemExit(
            f"error: {what} in {Path(config_dir or cfg.default_config_dir()) / 'arena.yaml'} are still TBD "
            f"(measured in #11): {', '.join(missing)}. Never guess them; use --config-dir with measured values.")


def floor_marks(config_dir: str | Path | None = None) -> list[tuple[str, Pose2D]]:
    arena = _config().load_file("arena", config_dir)
    items = [(str(m["id"]), m["pose"]) for m in arena["floor_marks"]]
    _require(items, "floor-mark poses", config_dir)
    return [(i, _pose(p)) for i, p in items]


def docking_poses(config_dir: str | Path | None = None) -> list[tuple[str, Pose2D]]:
    arena = _config().load_file("arena", config_dir)
    items = [(s["name"], s["docking_pose"]) for s in arena["stations"]]
    _require(items, "station docking poses", config_dir)
    return [(n, _pose(p)) for n, p in items]
