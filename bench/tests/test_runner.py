import csv
import json
import sys

import pytest

from numbat_bench import ModelPlugin, load_plugin, run_benchmark
from numbat_bench.__main__ import main
from numbat_bench.dummy import DummyModel
from numbat_bench.output import write_all, write_success_plot
from numbat_bench.stats import success_table
from numbat_bench.tegrastats import TegrastatsLogger


class CountingModel(ModelPlugin):
    """Records the call order so the protocol (warm-up, timed runs) can be checked."""

    name = "counting"

    def load(self):
        self.calls = {"sample": 0, "pre": 0, "infer": 0, "post": 0, "sync": 0}

    def sample_input(self, i):
        self.calls["sample"] += 1
        return i

    def preprocess(self, raw):
        self.calls["pre"] += 1
        return raw

    def infer(self, x):
        self.calls["infer"] += 1
        return x

    def postprocess(self, y):
        self.calls["post"] += 1
        return y

    def synchronize(self):
        self.calls["sync"] += 1


def test_protocol_counts():
    m = CountingModel()
    r = run_benchmark(m, runs=100, warmup=10)
    assert m.calls["infer"] == 110                       # 10 warm-up + 100 timed
    assert m.calls["sync"] == 1 + 10 + 3 * 100           # after load, each warm-up, each timed step
    assert all(len(v) == 100 for v in r.latencies_ms.values())
    assert r.protocol == {**r.protocol, "warmup_runs": 10, "timed_runs": 100, "batch": 1, "ok": True}


def test_total_is_sum_of_steps_within_clock_overhead():
    r = run_benchmark(DummyModel(input_px=32), runs=100, warmup=5)
    for i in range(100):
        steps = sum(r.latencies_ms[k][i] for k in ("preprocess", "infer", "postprocess"))
        assert r.latencies_ms["total"][i] >= steps - 1e-6


def test_short_runs_and_batch_refused():
    with pytest.raises(ValueError, match="≥ 100"):
        run_benchmark(DummyModel(), runs=20)
    with pytest.raises(ValueError, match="batch 1"):
        run_benchmark(DummyModel(), batch=4)
    r = run_benchmark(DummyModel(input_px=16), runs=20, warmup=2, allow_short=True)
    assert r.protocol["ok"] is False


def test_metadata_fields():
    r = run_benchmark(DummyModel(input_px=32), runs=100, warmup=2, metadata={"power_mode": "15W", "hardware": None})
    m = r.metadata
    for key in ("model", "input_size", "precision", "hardware", "power_mode", "jetpack_l4t", "runtime", "batch"):
        assert key in m and m[key] not in (None, "")
    assert m["model"] == "dummy-mlp" and m["input_size"] == "32x32x3" and m["precision"] == "fp32"
    assert m["power_mode"] == "15W" and m["batch"] == 1


def test_writes_json_csv_plot(tmp_path):
    """Issue #7 acceptance: runs on laptop CPU with a dummy model; writes JSON + CSV + plot."""
    r = run_benchmark(DummyModel(), runs=100, warmup=10)
    files = write_all(r, tmp_path)
    data = json.loads(files["json"].read_text())
    assert set(data["latency"]["total"]) >= {"p50_ms", "p95_ms", "p99_ms", "max_ms"}
    assert data["achieved_hz"] > 0 and data["metadata"]["batch"] == 1
    rows = list(csv.DictReader(files["csv"].open()))
    assert len(rows) == 100 and float(rows[0]["total_ms"]) > 0
    assert files["plot"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_success_plot(tmp_path):
    path = write_success_plot(success_table([("A", 16, 20), ("B", 7, 10)]), tmp_path / "s.png")
    assert path.stat().st_size > 1000


def test_energy_from_fake_tegrastats(tmp_path):
    """Constant 8 W fake stream → energy per inference = 8 W × mean latency."""
    line = "RAM 3000/7620MB SWAP 0/3810MB CPU [10%@1510,off] GR3D_FREQ 50% gpu@50.0C VDD_IN 8000mW/8000mW"
    script = f"import time\nwhile True:\n    print({line!r}, flush=True); time.sleep(0.005)\n"
    logger = TegrastatsLogger(command=[sys.executable, "-c", script], sample_meminfo=False)
    with logger:
        r = run_benchmark(DummyModel(input_px=128, hidden=512), runs=100, warmup=5, logger=logger)
    assert r.system["samples"] > 0 and r.system["power_avg_w"] == pytest.approx(8.0)
    assert r.energy_per_inference_j == pytest.approx(8.0 * r.summary["total"]["mean_ms"] / 1000)


def _fake_stream(first_line_after_s: float, interval_s: float) -> list[str]:
    script = (f"import time\ntime.sleep({first_line_after_s})\n"
              f"while True:\n    print({LINE_8W!r}, flush=True); time.sleep({interval_s})\n")
    return [sys.executable, "-c", script]


LINE_8W = "RAM 3000/7620MB SWAP 0/3810MB CPU [10%@1510,off] GR3D_FREQ 50% gpu@50.0C VDD_IN 8000mW/8000mW"


class SleepyModel(DummyModel):
    """Dummy model with a fixed ≥ 2 ms inference: 100 timed runs always span ≥ 0.2 s.

    The plain dummy model can finish 100 runs in ~20 ms on a fast runner, too short a window
    for a 5 ms stream, which would make the sample count depend on scheduling.
    """

    def infer(self, x):
        import time
        time.sleep(0.002)
        return super().infer(x)


def test_waits_for_slow_tegrastats_start():
    """#96: the stream starts 1.5 s late (like `ros2 run`); a short benchmark still gets power."""
    logger = TegrastatsLogger(command=_fake_stream(1.5, 0.005), sample_meminfo=False)
    with logger:  # no sleep here: run_benchmark has to wait itself
        r = run_benchmark(SleepyModel(input_px=64, hidden=64), runs=100, warmup=1, logger=logger)
    assert r.system["samples"] >= 3, r.system
    assert r.system["power_avg_w"] == pytest.approx(8.0)
    assert r.energy_per_inference_j is not None
    assert "warning" not in r.system


def test_warns_when_window_has_too_few_samples():
    """One line every 5 s, timed loop ≪ 5 s: power is flagged, not silently n/a."""
    logger = TegrastatsLogger(command=_fake_stream(0.0, 5.0), sample_meminfo=False)
    with logger:
        r = run_benchmark(DummyModel(input_px=64, hidden=64), runs=100, warmup=1, logger=logger)
    assert r.system["samples"] < 3
    assert "only" in r.system["warning"] and "not reliable" in r.system["warning"]


def test_warns_when_tegrastats_prints_nothing():
    script = "import time\ntime.sleep(30)\n"
    logger = TegrastatsLogger(command=[sys.executable, "-c", script], sample_meminfo=False)
    with logger:
        r = run_benchmark(DummyModel(input_px=64, hidden=64), runs=100, warmup=1, logger=logger,
                          tegrastats_timeout_s=0.5)
    assert r.system["samples"] == 0 and r.energy_per_inference_j is None
    assert "no parsable line within 0.5 s" in r.system["warning"]


def test_wait_returns_when_command_exits():
    logger = TegrastatsLogger(command=[sys.executable, "-c", "print('not tegrastats')"], sample_meminfo=False)
    with logger:
        import time
        t0 = time.monotonic()
        assert logger.wait_for_sample(timeout_s=10) is False
        assert time.monotonic() - t0 < 5


def test_load_plugin():
    assert isinstance(load_plugin("numbat_bench.dummy:DummyModel", input_px=8), DummyModel)
    with pytest.raises(ValueError):
        load_plugin("numbat_bench.dummy.DummyModel")
    with pytest.raises(TypeError):
        load_plugin("numbat_bench.runner:BenchResult")


def test_cli_run_and_wilson(tmp_path, capsys):
    out = tmp_path / "run"
    assert main(["run", "--plugin", "numbat_bench.dummy:DummyModel", "--option", "input_px=32",
                 "--out", str(out), "--power-mode", "n/a (laptop)"]) == 0
    assert {"result.json", "latencies.csv", "latency.png"} <= {p.name for p in out.iterdir()}
    assert main(["wilson", "16", "20"]) == 0
    assert "Wilson 95 % CI [58.4%, 91.9%]" in capsys.readouterr().out
