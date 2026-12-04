import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("memory_budget", ROOT / "tools/memory_budget.py")
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)


def inputs():
    return (yaml.safe_load((ROOT / "config/models.yaml").read_text()),
            yaml.safe_load((ROOT / "config/robot.yaml").read_text()),
            json.loads((ROOT / "tools/budget_scenario.json").read_text()))


def test_units_and_deadlines():
    result = budget.calculate(*inputs())
    row = next(r for r in result["models"] if r["name"] == "smolvla" and r["precision"] == "fp16")
    assert row["weight_gb"] == pytest.approx(0.9)
    assert row["streaming_lower_bound_ms"] == pytest.approx(0.9 / 68 * 1000)
    assert row["configured_gflops"] is None
    assert result["control_period_ms"] == 50
    assert result["async_remaining_deadline_ms"] == 250
    assert result["serial_wire_time_per_step_ms"] == pytest.approx(64 * 10 / 115200 * 1000)


def test_phase_sum_reserve_and_precision():
    result = budget.calculate(*inputs())
    for row in result["vla_predictions"]:
        assert row["peak_ram_gb"] == pytest.approx(sum(row["components_gb"].values()))
        assert row["free_ram_gb"] + row["peak_ram_gb"] == pytest.approx(8)
        assert row["measured_sustainable_chunk_rate_hz"] is None
    rows = {r["precision"]: r for r in result["vla_predictions"] if r["name"] == "smolvla"}
    assert rows["int8"]["peak_ram_gb"] < rows["fp16"]["peak_ram_gb"] < rows["fp32"]["peak_ram_gb"]
    assert rows["int8"]["components_gb"]["vla_activations_gb"] == rows["fp16"]["components_gb"]["vla_activations_gb"]


def test_sensitivity_and_no_false_timing_pass():
    models, robot, scenario = inputs()
    scenario["bandwidth_gb_s"] = 0.001
    result = budget.calculate(models, robot, scenario)
    assert all(r["conditional_sys01_prediction"] == "FAIL (scenario)" for r in result["vla_predictions"])
    scenario["capacity_gb"] = 1
    assert all(r["memory_prediction"] == "FAIL" for r in budget.calculate(models, robot, scenario)["vla_predictions"])


@pytest.mark.parametrize("key,value", [("bandwidth_gb_s", 0), ("capacity_gb", float("nan")),
    ("effective_bandwidth_fraction", 1.1), ("chunk_steps", 0.5), ("remaining_steps_at_async_trigger", 50)])
def test_invalid_scenario(key, value):
    models, robot, scenario = inputs()
    scenario[key] = value
    with pytest.raises(ValueError):
        budget.calculate(models, robot, scenario)


def test_generated_document_is_current_and_deterministic(tmp_path):
    output = tmp_path / "budget.md"
    assert budget.main(["--markdown", str(output)]) == 0
    assert output.read_bytes() == (ROOT / "docs/budget.md").read_bytes()
