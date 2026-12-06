"""MetricsCore without ROS (#69)."""
import math
from pathlib import Path

import pytest

from numbat_bench.tegrastats import parse_file
from numbat_metrics.core import MetricsCore, Rolling

FIXTURES = Path(__file__).resolve().parents[4] / "bench" / "tests" / "fixtures"


def test_rolling_p50_p99_over_window():
    r = Rolling(10.0)
    for i in range(100):
        r.add(float(i) * 0.1, float(i))          # t = 0 … 9.9 s, value = 0 … 99
    s = r.stats(9.9, "x")
    assert s["x_p50"] == pytest.approx(49.5) and s["x_p99"] == pytest.approx(98.01)
    s = r.stats(14.95, "x")                       # window now covers t ≥ 4.95 s → values 50 … 99
    assert s["x_p50"] == pytest.approx(74.5)
    assert r.count(14.95) == 50
    assert math.isnan(r.stats(100.0, "x")["x_p50"])  # everything expired


def test_rate_and_window_is_configurable():
    for window in (2.0, 5.0):
        r = Rolling(window)
        for i in range(101):
            r.add(i * 0.05)                         # 20 Hz for 5 s
        assert r.rate_hz(5.0) == pytest.approx(20.0, rel=1e-6)
        assert r.count(5.0) == int(window / 0.05) + 1


def test_yolo_and_vla_timings():
    m = MetricsCore(window_s=10.0)
    for i in range(50):                             # 10 Hz detections, latency 40 … 89 ms
        m.on_detections(i * 0.1, 40.0 + i, 25.0, "yolo11n-seg fp16")
    for i in range(10):                             # 2 Hz chunks of 10 points, image age 100 … 1000 ms
        m.on_chunk(i * 0.5, 100.0 * (i + 1), 180.0 + i, 10)
    s = m.snapshot(4.9)
    assert s["yolo"]["rate_hz"] == pytest.approx(10.0) and s["yolo"]["model"] == "yolo11n-seg fp16"
    assert s["yolo"]["latency_ms_p50"] == pytest.approx(64.5) and s["yolo"]["inference_ms_p99"] == 25.0
    assert s["vla"]["chunk_rate_hz"] == pytest.approx(2.0)
    assert s["vla"]["action_rate_hz"] == pytest.approx(20.0)      # 10 points every 0.5 s
    assert s["vla"]["image_age_ms_p50"] == pytest.approx(550.0)
    assert s["vla"]["image_age_over_500ms"] == 5


def test_control_loop_rate_and_deadline_misses():
    m = MetricsCore(window_s=10.0, control_loop_hz=20.0)
    t = 0.0
    for i in range(60):
        t += 0.05 if i not in (20, 40) else 0.2     # two gaps of 200 ms (> 1.5 × 50 ms)
        m.on_joint_state(t)
    s = m.snapshot(t)
    assert s["control"]["deadline_misses"] == 2
    assert 15.0 < s["control"]["joint_state_rate_hz"] < 20.0


@pytest.mark.parametrize("log", ["tegrastats_jp6_orin_nano.log", "tegrastats_jp5.log"])
def test_saved_tegrastats_log(log):
    samples = parse_file(FIXTURES / log)
    m = MetricsCore(window_s=60.0)
    for i, s in enumerate(samples):
        m.on_tegrastats(float(i), s, mem_available_mb=4000)
    c = m.snapshot(float(len(samples)))["compute"]
    last = samples[-1]
    assert c["tegrastats_samples"] == len(samples)
    assert c["ram_used_mb"] == last.ram_used_mb and c["ram_total_mb"] == last.ram_total_mb
    assert c["cpu_pct"] == pytest.approx(last.cpu_avg_pct)
    assert c["temp_max_c"] == max(last.temps_c.values())
    assert c["mem_available_mb"] == 4000
    if "VDD_IN" in last.power_mw:
        assert c["power_w"] == pytest.approx(last.power_mw["VDD_IN"] / 1000)
        assert c["power_w_p99"] >= c["power_w_p50"] > 0


def test_task_events():
    m = MetricsCore()
    m.on_task_status(0.0, "idle", 0, [0, 0, 0, 0], 0, "")
    m.on_task_status(1.0, "running", 2, [0, 0, 0, 0], 0, "")
    m.on_task_status(2.0, "running", 4, [0, 0, 0, 0], 0, "")
    m.on_task_status(3.0, "running", 5, [0, 0, 0, 0], 1, "")
    ev = m.on_task_status(4.0, "running", 2, [0, 1, 0, 0], 1, "")
    assert [e.kind for e in ev] == ["phase", "pick"]
    ev = m.on_task_status(5.0, "paused", 2, [0, 1, 0, 0], 1, "pick failed: object not lifted")
    assert [e.kind for e in ev] == ["state", "failure"]
    m.on_task_status(6.0, "paused", 2, [0, 1, 0, 0], 1, "pick failed: object not lifted")   # repeat: no event
    t = m.snapshot(6.0)["task"]
    assert t["picks"] == 1 and t["failures"] == 1 and t["retries"] == 1 and t["phase_changes"] == 4
    assert t["state"] == "paused" and t["last_event"].startswith("failure")
