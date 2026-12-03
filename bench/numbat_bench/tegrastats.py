"""tegrastats logger and parser (Jetson): CPU/GPU load, RAM, temperatures, power rails.

Line formats handled (JetPack 5 and 6), e.g.:

  12-03-2026 14:31:01 RAM 2861/7620MB (lfb 4x4MB) SWAP 0/3810MB (cached 0MB)
  CPU [12%@1510,8%@1510,off,off] GR3D_FREQ 31% cpu@48.5C gpu@47.6C tj@48.5C
  VDD_IN 4920mW/4920mW VDD_CPU_GPU_CV 557mW/557mW VDD_SOC 1430mW/1430mW

Power rails are "current/average" in mW. ``VDD_IN`` is the module input power (Jetson only,
not the whole robot) and is the default rail for energy per inference.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO, Iterable

DEFAULT_POWER_RAIL = "VDD_IN"

_TS_RE = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})\s+")
_RAM_RE = re.compile(r"\bRAM (\d+)/(\d+)MB")
_SWAP_RE = re.compile(r"\bSWAP (\d+)/(\d+)MB")
_CPU_RE = re.compile(r"\bCPU \[([^\]]*)\]")
_GPU_RE = re.compile(r"\bGR3D_FREQ (\d+)%")
_TEMP_RE = re.compile(r"\b([A-Za-z][\w]*)@(-?\d+(?:\.\d+)?)C\b")
_POWER_RE = re.compile(r"\b((?:VDD|POM)_[A-Z0-9_]+) (\d+)(?:mW)?/(\d+)(?:mW)?\b")


@dataclass
class TegraSample:
    """One parsed tegrastats line. Missing fields are None (format differs per JetPack)."""

    timestamp: str | None = None
    t_mono: float | None = None              # time.monotonic() when the line was read (logger only)
    ram_used_mb: int | None = None
    ram_total_mb: int | None = None
    swap_used_mb: int | None = None
    cpu_pct: list[float | None] = field(default_factory=list)   # per core; None = core off
    gpu_pct: float | None = None
    temps_c: dict[str, float] = field(default_factory=dict)
    power_mw: dict[str, int] = field(default_factory=dict)      # current value per rail
    power_avg_mw: dict[str, int] = field(default_factory=dict)  # tegrastats running average per rail
    mem_available_mb: int | None = None      # /proc/meminfo MemAvailable at the same time (logger only)

    @property
    def cpu_avg_pct(self) -> float | None:
        on = [c for c in self.cpu_pct if c is not None]
        return sum(on) / len(on) if on else None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cpu_avg_pct"] = self.cpu_avg_pct
        return d


def parse_line(line: str) -> TegraSample | None:
    """Parse one tegrastats line; None for lines that are not tegrastats output."""
    line = line.strip()
    if not line or "RAM " not in line:
        return None
    s = TegraSample()
    if m := _TS_RE.match(line):
        s.timestamp = m.group(1)
    if m := _RAM_RE.search(line):
        s.ram_used_mb, s.ram_total_mb = int(m.group(1)), int(m.group(2))
    if m := _SWAP_RE.search(line):
        s.swap_used_mb = int(m.group(1))
    if m := _CPU_RE.search(line):
        for core in m.group(1).split(","):
            core = core.strip()
            s.cpu_pct.append(None if core == "off" or not core else float(core.split("%")[0]))
    if m := _GPU_RE.search(line):
        s.gpu_pct = float(m.group(1))
    for name, value in _TEMP_RE.findall(line):
        if float(value) > -100:  # disabled sensors report e.g. -256C
            s.temps_c[name.lower()] = float(value)
    for rail, cur, avg in _POWER_RE.findall(line):
        s.power_mw[rail] = int(cur)
        s.power_avg_mw[rail] = int(avg)
    return s


def parse_lines(lines: Iterable[str]) -> list[TegraSample]:
    return [s for s in (parse_line(line) for line in lines) if s is not None]


def parse_file(path: str | Path) -> list[TegraSample]:
    return parse_lines(Path(path).read_text(encoding="utf-8", errors="replace").splitlines())


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(samples: list[TegraSample], rail: str = DEFAULT_POWER_RAIL) -> dict:
    """Averages and extremes over a window of samples (e.g. the timed benchmark runs)."""
    if not samples:
        return {"samples": 0}
    ram = [s.ram_used_mb for s in samples if s.ram_used_mb is not None]
    total = next((s.ram_total_mb for s in samples if s.ram_total_mb), None)
    avail = [s.mem_available_mb for s in samples if s.mem_available_mb is not None]
    power = [s.power_mw[rail] for s in samples if rail in s.power_mw]
    temps = [max(s.temps_c.values()) for s in samples if s.temps_c]
    cpu = [s.cpu_avg_pct for s in samples if s.cpu_avg_pct is not None]
    gpu = [s.gpu_pct for s in samples if s.gpu_pct is not None]
    return {
        "samples": len(samples),
        "cpu_avg_pct": _mean(cpu),
        "gpu_avg_pct": _mean(gpu),
        "gpu_max_pct": max(gpu) if gpu else None,
        "ram_used_max_mb": max(ram) if ram else None,
        "ram_total_mb": total,
        # tegrastats has no "available"; total − used is an upper bound. MemAvailable (if sampled) is the real one.
        "ram_free_min_mb": (total - max(ram)) if (ram and total) else None,
        "mem_available_min_mb": min(avail) if avail else None,
        "temp_max_c": max(temps) if temps else None,
        "power_rail": rail,
        "power_avg_w": _mean(power) / 1000 if power else None,
        "power_max_w": max(power) / 1000 if power else None,
    }


def energy_per_inference_j(power_avg_w: float | None, latency_ms: float) -> float | None:
    """Energy per inference = average power × latency (context/03 formula sheet)."""
    if power_avg_w is None:
        return None
    return power_avg_w * latency_ms / 1000.0


def read_mem_available_mb(meminfo: str | Path = "/proc/meminfo") -> int | None:
    try:
        for line in Path(meminfo).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


class TegrastatsLogger:
    """Run ``tegrastats`` in the background, keep parsed samples, optionally write the raw log.

    ``command`` defaults to ``tegrastats --interval <ms>``; tests and the mock stack pass a fake
    command. When the binary is missing (laptop), ``available`` is False and no samples are
    collected, so power and energy are reported as None instead of guessed.
    """

    def __init__(self, interval_ms: int = 100, command: list[str] | None = None,
                 raw_log: str | Path | None = None, sample_meminfo: bool = True) -> None:
        self.interval_ms = interval_ms
        if command is None:
            exe = shutil.which("tegrastats")
            command = [exe, "--interval", str(interval_ms)] if exe else None
        self.command = command
        self.raw_log = Path(raw_log) if raw_log else None
        self.sample_meminfo = sample_meminfo and os.path.exists("/proc/meminfo")
        self.samples: list[TegraSample] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._first_sample = threading.Event()

    @property
    def available(self) -> bool:
        return self.command is not None

    def start(self) -> "TegrastatsLogger":
        if not self.available:
            return self
        self._proc = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      text=True, bufsize=1)
        self._thread = threading.Thread(target=self._read, args=(self._proc.stdout,), daemon=True)
        self._thread.start()
        return self

    def _read(self, stream: IO[str]) -> None:
        raw = self.raw_log.open("w", encoding="utf-8") if self.raw_log else None
        try:
            for line in stream:
                if raw:
                    raw.write(line)
                s = parse_line(line)
                if s is None:
                    continue
                s.t_mono = time.monotonic()
                if self.sample_meminfo:
                    s.mem_available_mb = read_mem_available_mb()
                with self._lock:
                    self.samples.append(s)
                self._first_sample.set()
        finally:
            if raw:
                raw.close()

    def wait_for_sample(self, timeout_s: float = 10.0) -> bool:
        """Block until the first sample has been parsed (True) or timeout / the command exited (False).

        Call before timing: the command (``tegrastats``, or ``ros2 run …`` for the fake stream)
        can take a second or more to print its first line, longer than a short benchmark.
        """
        if not self.available or self._proc is None:
            return False
        deadline = time.monotonic() + timeout_s
        while not self._first_sample.wait(timeout=0.05):
            if self._proc.poll() is not None:  # exited without a parsable line
                self._first_sample.wait(timeout=0.2)  # let the reader finish the last lines
                return self._first_sample.is_set()
            if time.monotonic() >= deadline:
                return False
        return True

    def window(self, t_start: float, t_end: float) -> list[TegraSample]:
        """Samples read between two time.monotonic() stamps (e.g. the timed runs)."""
        with self._lock:
            return [s for s in self.samples if s.t_mono is not None and t_start <= s.t_mono <= t_end]

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def __enter__(self) -> "TegrastatsLogger":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
