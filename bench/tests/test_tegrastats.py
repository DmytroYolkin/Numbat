import sys
from pathlib import Path

import pytest

from numbat_bench.tegrastats import (TegrastatsLogger, energy_per_inference_j, parse_file, parse_line,
                                     read_mem_available_mb, summarize)

FIX = Path(__file__).parent / "fixtures"


def test_parse_jp6_fixture():
    samples = parse_file(FIX / "tegrastats_jp6_orin_nano.log")
    assert len(samples) == 6
    s = samples[2]
    assert s.timestamp == "12-03-2026 10:00:02"
    assert (s.ram_used_mb, s.ram_total_mb, s.swap_used_mb) == (3412, 7620, 0)
    assert s.cpu_pct == [40.0, 35.0, 22.0, 18.0, None, None]
    assert s.cpu_avg_pct == pytest.approx(28.75)
    assert s.gpu_pct == 88.0
    assert s.temps_c["gpu"] == 51.0 and s.temps_c["tj"] == 51.0
    assert s.power_mw == {"VDD_IN": 9800, "VDD_CPU_GPU_CV": 4300, "VDD_SOC": 2100}
    assert s.power_avg_mw["VDD_IN"] == 6800


def test_summary_of_jp6_fixture():
    summary = summarize(parse_file(FIX / "tegrastats_jp6_orin_nano.log"))
    assert summary["samples"] == 6
    assert summary["power_avg_w"] == pytest.approx(7.4333, abs=1e-4)
    assert summary["power_max_w"] == pytest.approx(10.0)
    assert summary["ram_used_max_mb"] == 3420 and summary["ram_free_min_mb"] == 7620 - 3420
    assert summary["gpu_max_pct"] == 92.0 and summary["temp_max_c"] == 52.8


def test_parse_jp5_fixture():
    samples = parse_file(FIX / "tegrastats_jp5.log")
    assert len(samples) == 2                      # the non-tegrastats line is skipped
    s = samples[1]
    assert s.timestamp is None
    assert len(s.cpu_pct) == 6 and None not in s.cpu_pct
    assert s.gpu_pct == 75.0                      # "GR3D_FREQ 75%" without frequency
    assert "gpu" not in s.temps_c                 # -256C = disabled sensor
    assert s.power_mw["VDD_IN"] == 7244


def test_parse_line_rejects_noise():
    assert parse_line("") is None
    assert parse_line("random text") is None


def test_energy_per_inference():
    assert energy_per_inference_j(7.5, 40.0) == pytest.approx(0.3)   # 7.5 W × 40 ms = 0.3 J
    assert energy_per_inference_j(None, 40.0) is None


def test_meminfo_reader(tmp_path):
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:  7802880 kB\nMemAvailable:  4194304 kB\n")
    assert read_mem_available_mb(f) == 4096
    assert read_mem_available_mb(tmp_path / "missing") is None


def test_logger_with_fake_stream(tmp_path):
    """Logger reads a live stream: here a fake tegrastats that replays the fixture."""
    fixture = FIX / "tegrastats_jp6_orin_nano.log"
    script = "import sys,time\nfor l in open(sys.argv[1]):\n    print(l, end='', flush=True); time.sleep(0.01)\ntime.sleep(5)\n"
    raw = tmp_path / "raw.log"
    logger = TegrastatsLogger(command=[sys.executable, "-c", script, str(fixture)], raw_log=raw)
    with logger:
        import time
        deadline = time.monotonic() + 5
        while len(logger.samples) < 6 and time.monotonic() < deadline:
            time.sleep(0.02)
    assert len(logger.samples) == 6
    assert all(s.t_mono is not None for s in logger.samples)
    assert len(raw.read_text().splitlines()) == 6


def test_logger_unavailable_without_binary(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: None)
    logger = TegrastatsLogger()
    assert not logger.available
    with logger:
        pass
    assert logger.samples == []
