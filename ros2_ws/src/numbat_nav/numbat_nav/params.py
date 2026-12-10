"""Path resolution and parameter helpers for numbat_nav."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

VALID_CONTROLLERS = ("rpp", "dwb", "mppi")

EXPECTED_PLUGINS = {
    "rpp": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
    "dwb": "dwb_core::DWBLocalPlanner",
    "mppi": "nav2_mppi_controller::MPPIController",
}


def share_root() -> Path:
    """Return the package share directory when installed, else the source package root."""
    try:
        from ament_index_python.packages import get_package_share_directory

        return Path(get_package_share_directory("numbat_nav"))
    except Exception:
        return Path(__file__).resolve().parents[1]


def default_base_params_path() -> Path:
    """Return path to the shared Nav2 + AMCL base parameter YAML."""
    return share_root() / "config" / "nav2_base.yaml"


def controller_params_path(controller: str) -> Path:
    """Return path to the parameter override YAML for a supported controller."""
    if controller not in VALID_CONTROLLERS:
        valid = ", ".join(VALID_CONTROLLERS)
        raise ValueError(f"Unsupported controller {controller!r}; expected one of: {valid}")
    return share_root() / "config" / "controllers" / f"{controller}.yaml"


def default_map_path() -> Path:
    """Return path to the packaged 3x3 m test arena map YAML (DEC-021)."""
    return share_root() / "maps" / "test_arena.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from disk."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def merge_controller_params(controller: str) -> dict[str, Any]:
    """Return the merged Nav2 parameter dict for a given controller."""
    return _deep_merge(load_yaml(default_base_params_path()), load_yaml(controller_params_path(controller)))
