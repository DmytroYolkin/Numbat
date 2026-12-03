"""Setup metadata stored with every result (context/03 §6: state model, input size, precision,
hardware, power mode, SDK/JetPack, runtime, batch). Auto-detected where possible; values that
cannot be detected are "unknown" and should be passed explicitly on the command line."""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

UNKNOWN = "unknown"


def _run(cmd: list[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(errors="replace").strip("\x00\n ")
    except OSError:
        return None


def detect_hardware() -> str:
    model = _read("/proc/device-tree/model")  # e.g. "NVIDIA Jetson Orin Nano Developer Kit"
    if model:
        return model
    cpu = platform.processor() or platform.machine()
    return f"{platform.system()} {cpu}".strip()


def detect_l4t() -> str:
    rel = _read("/etc/nv_tegra_release")  # "# R36 (release), REVISION: 4.0, ..."
    if not rel:
        return UNKNOWN
    first = rel.splitlines()[0]
    return first.lstrip("# ").split(", GCID")[0]


def detect_power_mode() -> str:
    out = _run(["nvpmodel", "-q"])  # "NV Power Mode: 15W\n0"
    if out:
        for line in out.splitlines():
            if "Power Mode" in line:
                return line.split(":", 1)[1].strip()
    return UNKNOWN


def git_commit() -> str:
    return _run(["git", "rev-parse", "--short", "HEAD"]) or UNKNOWN


def collect(model: str, overrides: dict | None = None, plugin_setup: dict | None = None) -> dict:
    """Metadata dict. Precedence: explicit overrides > plug-in setup > auto-detection."""
    meta = {
        "model": model,
        "input_size": UNKNOWN,
        "precision": UNKNOWN,
        "runtime": UNKNOWN,
        "batch": 1,
        "hardware": detect_hardware(),
        "power_mode": detect_power_mode(),
        "jetpack_l4t": detect_l4t(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta.update({k: v for k, v in (plugin_setup or {}).items() if v is not None})
    meta.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return meta
