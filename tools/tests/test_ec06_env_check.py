"""Unit tests for tools/ec06_env_check.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ec06_env_check as ec  # noqa: E402


EXPECTED_EC06_ITEMS = {
    "ROS distro",
    "pymycobot",
    "mycobot_280",
    "robot_localization",
    "apriltag_ros",
    "m-explore-ros2",
    "rosbridge_suite",
    "Nav2 Collision Monitor",
    "Nav2 docking server",
    "Host OS",
    "JetPack / L4T",
    "CUDA",
    "TensorRT",
    "PyTorch",
    "Python",
    "nvpmodel mode",
    "RAM",
    "Free disk (group folder)",
    "GPU access (CUDA op)",
    "Group-folder venv",
}


def test_no_sudo_allowed():
    with pytest.raises(ValueError, match="sudo is forbidden"):
        ec._run_cmd(["sudo", "nvpmodel", "-q"])


def test_absent_environment_never_crashes(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("ROS_DISTRO", raising=False)
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    monkeypatch.delenv("RMW_IMPLEMENTATION", raising=False)
    monkeypatch.setattr(ec, "_ros_distros", lambda: [])
    monkeypatch.setattr(ec, "_run_cmd", lambda cmd, timeout_s=10.0: (None, "", "not found"))
    monkeypatch.setattr(ec, "_read_text", lambda path: None)

    def _missing_import(name: str):
        raise ImportError(f"No module named {name}")

    monkeypatch.setattr(ec.importlib, "import_module", _missing_import)

    missing_dir = tmp_path / "does_not_exist"
    results = ec.run_all_checks(missing_dir, skip_venv=False)
    by_item = {r.item: r for r in results}

    assert EXPECTED_EC06_ITEMS.issubset(by_item.keys())
    for item in (
        "ROS distro",
        "pymycobot",
        "mycobot_280",
        "robot_localization",
        "apriltag_ros",
        "m-explore-ros2",
        "rosbridge_suite",
        "Nav2 Collision Monitor",
        "Nav2 docking server",
        "JetPack / L4T",
        "CUDA",
        "TensorRT",
        "PyTorch",
        "nvpmodel mode",
        "GPU access (CUDA op)",
        "Group-folder venv",
    ):
        assert by_item[item].status == "absent", f"{item} should be absent"

    md = ec.format_markdown(results, missing_dir)
    assert "| Category | Item | Status | Version / Value | Notes |" in md
    for item in EXPECTED_EC06_ITEMS:
        assert item in md


def test_m_explore_ros2_resolves_via_explore_lite(monkeypatch):
    def fake_run_cmd(cmd, timeout_s=10.0):
        if list(cmd) == ["ros2", "pkg", "prefix", "explore_lite"]:
            return 0, "/opt/ros/jazzy", ""
        return 1, "", "not found"

    monkeypatch.setattr(ec, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(ec, "_package_xml_version", lambda prefix, pkg: "1.0.0" if pkg == "explore_lite" else None)

    def _no_ament(name: str):
        raise ImportError("no ament")

    monkeypatch.setattr(ec.importlib, "import_module", _no_ament)
    results = {r.item: r for r in ec.check_ros_packages(["jazzy"])}

    assert results["m-explore-ros2"].status == "present"
    assert results["m-explore-ros2"].value == "1.0.0"
    assert "explore_lite" in results["m-explore-ros2"].notes


def test_present_jetson_and_cuda_mocks(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ROS_DISTRO", "jazzy")
    monkeypatch.setattr(ec, "_ros_distros", lambda: ["jazzy"])

    def fake_read_text(path: Path):
        p = str(path)
        if p == "/etc/nv_tegra_release":
            return "# R36 (release), REVISION: 4.0, GCID: 37537400"
        if p == "/etc/os-release":
            return 'PRETTY_NAME="Ubuntu 24.04.1 LTS"'
        if p == "/proc/meminfo":
            return "MemTotal:       8000000 kB\nMemAvailable:   4000000 kB\n"
        return None

    def fake_run_cmd(cmd, timeout_s=10.0):
        c = list(cmd)
        if c == ["nvpmodel", "-q"]:
            return 0, "NV Power Mode: MAXN_SUPER\n0", ""
        if c == ["nvcc", "--version"]:
            return 0, "Cuda compilation tools, release 12.6, V12.6.68", ""
        if c[:2] == ["dpkg-query", "-W"]:
            return 1, "", ""
        if c[:3] == ["ros2", "pkg", "prefix"]:
            return 0, "/opt/ros/jazzy", ""
        # Let real venv creation / python --version run
        proc = ec.subprocess.run(c, capture_output=True, text=True, timeout=timeout_s, check=False)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

    fake_torch = types.SimpleNamespace(
        __version__="2.5.0",
        version=types.SimpleNamespace(cuda="12.6"),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            synchronize=lambda: None,
            get_device_name=lambda idx: "Orin",
        ),
        ones=lambda shape, device=None: _FakeTensor(),
    )

    class _FakeTensor:
        def __matmul__(self, other):
            return self

        def sum(self):
            return self

        def item(self):
            return 4096.0

    def fake_import(name: str):
        if name == "torch":
            return fake_torch
        if name == "pymycobot":
            return types.SimpleNamespace(__version__="3.6.0")
        if name == "tensorrt":
            return types.SimpleNamespace(__version__="10.3.0")
        raise ImportError(name)

    monkeypatch.setattr(ec, "_read_text", fake_read_text)
    monkeypatch.setattr(ec, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(ec, "_package_xml_version", lambda prefix, pkg: "2.0.0")
    monkeypatch.setattr(ec.importlib, "import_module", fake_import)

    results = ec.run_all_checks(tmp_path, skip_venv=False)
    by_item = {r.item: r for r in results}

    assert by_item["JetPack / L4T"].status == "present"
    assert "L4T R36.4.0" in by_item["JetPack / L4T"].value
    assert by_item["CUDA"].value == "12.6"
    assert by_item["TensorRT"].value == "10.3.0"
    assert by_item["PyTorch"].value == "2.5.0"
    assert by_item["nvpmodel mode"].status == "present"
    assert by_item["GPU access (CUDA op)"].status == "present"
    assert by_item["Group-folder venv"].status == "present"
    # Temporary venv must be cleaned up
    assert not list(tmp_path.glob(".ec06_venv_test_*"))


def test_cli_json_and_output_file(monkeypatch, tmp_path: Path, capsys):
    out_file = tmp_path / "out.json"
    monkeypatch.setattr(
        ec,
        "run_all_checks",
        lambda group_dir, skip_venv=False: [
            ec.CheckResult("ROS 2", "ROS distro", "present", "jazzy", "/opt/ros: jazzy"),
        ],
    )
    rc = ec.main(["--group-dir", str(tmp_path), "--json", "--output", str(out_file)])
    assert rc == 0
    captured = capsys.readouterr().out
    data = json.loads(captured)
    assert data["results"][0]["status"] == "present"
    assert out_file.read_text(encoding="utf-8") == captured
