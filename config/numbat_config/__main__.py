"""Validate the config folder: python -m numbat_config [--dir DIR] [--tbd]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .loader import CONFIG_FILES, ConfigError, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="numbat-config", description="Validate Numbat config files.")
    parser.add_argument("--dir", type=Path, default=None, help="config folder (default: $NUMBAT_CONFIG_DIR or repo config/)")
    parser.add_argument("--tbd", action="store_true", help="list every value still marked TBD")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.dir)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    tbd = cfg.tbd_paths()
    print(f"OK: {', '.join(f'{n}.yaml' for n in CONFIG_FILES)} valid in {cfg.config_dir} "
          f"({len(cfg.classes)} classes, {len(cfg.arena['stations'])} stations, {len(tbd)} TBD values)")
    if args.tbd:
        for path in tbd:
            print(f"  TBD  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
