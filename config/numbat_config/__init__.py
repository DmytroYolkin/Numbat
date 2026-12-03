"""Validated Numbat configuration: objects, arena, robot limits, model candidates (DEC-010).

    from numbat_config import load_config
    cfg = load_config()                 # $NUMBAT_CONFIG_DIR or the repo's config/
    cfg.object_class("eraser")["box"]   # -> 2
    cfg.require("robot", "arm", "gripper_max_opening_mm")  # ConfigError while still TBD
"""
from .loader import (
    CONFIG_FILES,
    ENV_CONFIG_DIR,
    TBD,
    ConfigError,
    NumbatConfig,
    default_config_dir,
    is_tbd,
    load_config,
    load_file,
    load_schema,
    validate_data,
)

__all__ = [
    "CONFIG_FILES",
    "ENV_CONFIG_DIR",
    "TBD",
    "ConfigError",
    "NumbatConfig",
    "default_config_dir",
    "is_tbd",
    "load_config",
    "load_file",
    "load_schema",
    "validate_data",
]
__version__ = "0.1.0"
