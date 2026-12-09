"""The VLA environments stay pinned and consistent (#15). Standard library + PyYAML only."""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ENV = Path(__file__).resolve().parents[1]
REPO = ENV.parents[1]
sys.path.insert(0, str(ENV))
import smoke  # noqa: E402

TARGETS = ("train",)


def pyproject(target: str) -> dict:
    return tomllib.loads((ENV / target / "pyproject.toml").read_text(encoding="utf-8"))


def lock(target: str) -> dict:
    return tomllib.loads((ENV / target / "uv.lock").read_text(encoding="utf-8"))


def pins(requirements: list[str]) -> dict[str, str]:
    """{'lerobot[smolvla,peft]': '0.7.0', ...} for 'name==version' lines; fails on any other form."""
    out = {}
    for req in requirements:
        match = re.fullmatch(r"([A-Za-z0-9_.\-]+(?:\[[a-z0-9_,\-]+\])?)==([0-9][^;\s]*)", req)
        assert match, f"not an exact pin: {req!r}"
        out[match.group(1)] = match.group(2)
    return out


def base(name: str) -> str:
    return name.split("[")[0]


def locked(target: str, name: str) -> list[dict]:
    return [p for p in lock(target)["package"] if p["name"] == name]


@pytest.mark.parametrize("target", TARGETS)
def test_every_direct_dependency_is_pinned(target):
    project = pyproject(target)["project"]
    assert project["requires-python"] == "==3.12.*"
    pins(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        pins(extra)


@pytest.mark.parametrize("target", TARGETS)
def test_lock_exists_and_matches_python(target):
    data = lock(target)
    assert data["requires-python"] == "==3.12.*"
    assert len(data["package"]) > 50


def test_cpu_and_gpu_builds_are_the_same_torch_version():
    project = pyproject("train")["project"]
    main = {base(n): v for n, v in pins(project["dependencies"]).items()}
    for extra in ("cpu", "cu126"):
        assert pins(project["optional-dependencies"][extra]) == {
            "torch": main["torch"],
            "torchvision": main["torchvision"],
        }
        for name in ("torch", "torchvision"):
            versions = {p["version"] for p in locked("train", name)}
            assert f"{main[name]}+{extra}" in versions


def test_torch_builds_come_from_their_index():
    for p in locked("train", "torch"):
        source = p["source"]["registry"]
        if p["version"].endswith("+cpu"):
            assert source == "https://download.pytorch.org/whl/cpu"
        elif p["version"].endswith("+cu126"):
            assert source == "https://download.pytorch.org/whl/cu126"


@pytest.mark.parametrize("target", TARGETS)
def test_every_locked_artifact_has_a_hash(target):
    for package in lock(target)["package"]:
        if "registry" not in package.get("source", {}):
            continue  # the project itself
        files = package.get("wheels", []) + ([package["sdist"]] if "sdist" in package else [])
        assert files, package["name"]
        for f in files:
            assert f["hash"].startswith("sha256:"), (package["name"], f)


def test_jetson_runtime_spec_matches_dec_020():
    """DEC-020: Jetson runs TensorRT 8.5.2.2 host engines (Hybrid default), no LeRobot."""
    jetson_dir = ENV / "jetson"
    runtime_path = jetson_dir / "runtime.yaml"
    assert runtime_path.is_file()
    assert not (jetson_dir / "pyproject.toml").exists()
    assert not (jetson_dir / "uv.lock").exists()

    spec = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    assert spec["decision"] == "DEC-020"
    assert spec["platform"]["l4t"] == "R35.4.1"
    assert spec["platform"]["tensorrt"] == "8.5.2.2"
    assert spec["host_python"] == "3.8.10"
    assert spec["default_precision_profile"] == "hybrid"
    assert spec["precision_profiles"]["hybrid"]["vision"] == "fp32"
    assert spec["precision_profiles"]["hybrid"]["prefix"] == "fp32"
    assert spec["precision_profiles"]["hybrid"]["denoise"] == "fp16"
    assert (REPO / spec["export_boundary"]["exporter"]).is_file()
    assert (REPO / spec["export_boundary"]["runner"]).is_file()
    assert "lerobot" in spec["forbidden_on_robot"]


def test_smoke_model_is_the_configured_baseline():
    models = yaml.safe_load((REPO / "config" / "models.yaml").read_text(encoding="utf-8"))
    (baseline,) = [c for c in models["vla"]["candidates"] if c["role"] == "baseline"]
    assert baseline["hf_id"] == smoke.MODEL_REPO
    assert re.fullmatch(r"[0-9a-f]{40}", smoke.MODEL_REVISION)
