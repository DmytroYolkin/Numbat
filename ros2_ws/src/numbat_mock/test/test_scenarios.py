"""Scenario files are valid parameter files for existing nodes and parameters of the right type."""
from pathlib import Path

import pytest
import yaml

from numbat_mock import arm, base, camera_replay, control_link

SCENARIOS = sorted((Path(__file__).resolve().parents[1] / "config" / "scenarios").glob("*.yaml"))
NODE_DEFAULTS = {"mock_base": base.DEFAULTS, "mock_arm": arm.DEFAULTS, "camera_replay": camera_replay.DEFAULTS,
                 "wrist_camera_replay": camera_replay.DEFAULTS, "mock_control_link": control_link.DEFAULTS}
REQUIRED = {"nominal", "failed_pick", "nav_abort", "delayed_images", "disconnect"}  # issue #6 scope


def test_required_scenarios_exist():
    assert REQUIRED <= {p.stem for p in SCENARIOS}


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_scenario_file(path):
    data = yaml.safe_load(path.read_text())
    assert isinstance(data, dict) and data
    for node, section in data.items():
        assert node in NODE_DEFAULTS, f"{path.name}: unknown node {node}"
        params = section["ros__parameters"]
        for name, value in params.items():
            assert name in NODE_DEFAULTS[node], f"{path.name}: {node} has no parameter {name}"
            default = NODE_DEFAULTS[node][name]
            assert type(value) is type(default), f"{path.name}: {node}.{name} is {type(value).__name__}, node expects {type(default).__name__}"
