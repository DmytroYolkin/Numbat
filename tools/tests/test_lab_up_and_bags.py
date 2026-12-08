"""Unit tests for tools/lab_up.sh, tools/bag_presets.sh, and docs/lab-runbook.md (#10)."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
DOCS_DIR = REPO_ROOT / "docs"


def _run(cmd: list[str], env: dict[str, str | None] | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command; env values of None unset that variable."""
    full_env = dict(os.environ)
    for key, value in (env or {}).items():
        if value is None:
            full_env.pop(key, None)
        else:
            full_env[key] = value
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False, env=full_env)


def _place(tmp_path: Path, where: str, domain: str | None) -> dict[str, str | None]:
    """Environment that makes the scripts believe they run in the lab container, dev container or on a laptop.

    lab: /group/ws/src exists, no dev-image marker. dev: same, but the marker exists (compose and CI
    mount the repo at /group/ws/src/numbat too). laptop: no /group at all.
    """
    group = tmp_path / "group"
    marker = tmp_path / "colcon-defaults.yaml"
    if where in ("lab", "dev"):
        (group / "ws" / "src").mkdir(parents=True, exist_ok=True)
    if where == "dev":
        marker.write_text("{}\n", encoding="utf-8")
    return {
        "NUMBAT_GROUP_DIR": str(group),
        "NUMBAT_DEV_MARKER": str(marker),
        "NUMBAT_BAG_DIR": None,
        "NUMBAT_WS": None,
        "ROS_DOMAIN_ID": domain,
    }


def _lab_up(*args: str, env: dict[str, str | None]) -> subprocess.CompletedProcess[str]:
    return _run(["bash", str(TOOLS_DIR / "lab_up.sh"), "--dry-run", "--no-pull", *args], env)


def _documented_topics() -> set[str]:
    text = (DOCS_DIR / "topics.md").read_text(encoding="utf-8")
    return set(re.findall(r"`(/[a-z0-9_/*]+)`", text))


def test_lab_up_help_and_dry_run():
    res_help = _run(["bash", str(TOOLS_DIR / "lab_up.sh"), "--help"])
    assert res_help.returncode == 0
    assert "mock" in res_help.stdout

    res_dry = _run(["bash", str(TOOLS_DIR / "lab_up.sh"), "--dry-run", "--no-pull", "mock"])
    assert res_dry.returncode == 0
    assert "colcon build --symlink-install --packages-up-to numbat_mock" in res_dry.stdout
    assert "ros2 launch numbat_mock mock_robot.launch.py scenario:=nominal" in res_dry.stdout

    res_scen = _run(
        ["bash", str(TOOLS_DIR / "lab_up.sh"), "--dry-run", "--no-pull", "--no-build", "--scenario", "failed_pick", "mock"]
    )
    assert res_scen.returncode == 0
    assert "colcon build" not in res_scen.stdout
    assert "scenario:=failed_pick" in res_scen.stdout

    res_nav = _run(["bash", str(TOOLS_DIR / "lab_up.sh"), "--dry-run", "--no-pull", "nav", "--", "controller:=mppi"])
    assert res_nav.returncode == 0, res_nav.stderr
    assert "colcon build --symlink-install --packages-up-to numbat_nav" in res_nav.stdout
    assert "ros2 launch numbat_nav nav2.launch.py controller:=mppi" in res_nav.stdout


@pytest.mark.parametrize(
    "layer", ["drivers", "localization", "navigation", "perception", "manipulation", "control", "bringup"]
)
def test_lab_up_bringup_layers(layer: str):
    """#68: every DEL-01 layer launches numbat_bringup; --mock (and --scenario) select the robot-free stand-ins."""
    base = ["bash", str(TOOLS_DIR / "lab_up.sh"), "--dry-run", "--no-pull"]
    res = _run([*base, layer])
    assert res.returncode == 0, res.stderr
    assert "colcon build --symlink-install --packages-up-to numbat_bringup" in res.stdout
    assert f"ros2 launch numbat_bringup {layer}.launch.py\n" in res.stdout  # robot mode: no mock:=true
    res_mock = _run([*base, "--mock", "--scenario", "failed_pick", layer, "--", "log_level:=debug"])
    assert res_mock.returncode == 0, res_mock.stderr
    assert (f"ros2 launch numbat_bringup {layer}.launch.py mock:=true scenario:=failed_pick log_level:=debug"
            in res_mock.stdout)
    launch_file = REPO_ROOT / "ros2_ws/src/numbat_bringup/launch" / f"{layer}.launch.py"
    assert launch_file.is_file()


def test_lab_up_unknown_layer_fails_cleanly():
    res = _run(["bash", str(TOOLS_DIR / "lab_up.sh"), "nonexistent_layer"])
    assert res.returncode != 0
    assert "unknown layer" in res.stderr


@pytest.mark.parametrize(
    "script, preset",
    [
        ("record_nav.sh", "nav"),
        ("record_perception.sh", "perception"),
        ("record_vla.sh", "vla"),
        ("record_frames.sh", "perception"),
    ],
)
def test_bag_presets_dry_run_and_topics_documented(script: str, preset: str):
    res_dry = _run(["bash", str(TOOLS_DIR / script), "--dry-run", "--duration", "5"])
    assert res_dry.returncode == 0
    assert "--storage mcap" in res_dry.stdout
    assert "zstd_fast" in res_dry.stdout
    assert "--topics" in res_dry.stdout
    assert f"numbat_{preset}_" in res_dry.stdout

    res_topics = _run(["bash", str(TOOLS_DIR / script), "--list-topics"])
    assert res_topics.returncode == 0
    topics = [ln.strip() for ln in res_topics.stdout.splitlines() if ln.strip()]
    assert len(topics) >= 5
    documented = _documented_topics()
    for topic in topics:
        assert topic in documented, f"Preset {preset} topic {topic!r} not in docs/topics.md"


def test_vla_recorder_camera_topics_match_docs_and_bag_preset():
    recorder = REPO_ROOT / "ros2_ws/src/numbat_recording/numbat_recording/node.py"
    tree = ast.parse(recorder.read_text(encoding="utf-8"))
    recording_arm = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RecordingArm")
    init = next(node for node in recording_arm.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    defaults = next(
        node.value for node in init.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "defaults" for target in node.targets)
    )
    camera_params = {"base_image_topic", "wrist_image_topic"}
    camera_defaults = {
        key.value: ast.literal_eval(value)
        for key, value in zip(defaults.keys, defaults.values)
        if isinstance(key, ast.Constant) and key.value in camera_params
    }
    assert camera_defaults.keys() == camera_params

    readme = (REPO_ROOT / "vla/recording/README.md").read_text(encoding="utf-8")
    example = dict(re.findall(r"-p ((?:base|wrist)_image_topic):=([\w/]+)", readme))
    assert example == camera_defaults

    expected = {"/" + name.lstrip("/") for name in camera_defaults.values()}
    table = (DOCS_DIR / "topics.md").read_text(encoding="utf-8")
    recorder_topics = {
        match.group(1)
        for row in table.splitlines()
        if "numbat_recording" in row
        and (match := re.match(r"\| `(/[^ `]+/image_raw)` \|", row))
    }
    assert recorder_topics == expected

    result = _run(["bash", str(TOOLS_DIR / "record_vla.sh"), "--list-topics"])
    assert result.returncode == 0, result.stderr
    assert {topic for topic in result.stdout.splitlines() if topic.endswith("/image_raw")} == expected


def test_no_sudo_in_lab_scripts():
    for name in ("lab_up.sh", "bag_presets.sh", "record_nav.sh", "record_perception.sh", "record_vla.sh",
                 "record_frames.sh"):
        text = (TOOLS_DIR / name).read_text(encoding="utf-8")
        # Allow explanatory comment mentioning "no sudo", forbid any sudo command call
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or "no sudo" in stripped.lower():
                continue
            assert not re.search(r"\bsudo\b", stripped), f"sudo invocation found in {name}: {line}"


def test_runbook_and_session_template_cover_required_items():
    runbook = (DOCS_DIR / "lab-runbook.md").read_text(encoding="utf-8")
    for needle in ("2.5 h", "nvpmodel", "jetson_clocks", "ROS_DOMAIN_ID", "lab_up.sh", "record_nav", "record_perception", "record_vla", "rsync"):
        assert needle in runbook, f"Missing {needle!r} in docs/lab-runbook.md"

    template = (DOCS_DIR / "session-plan-template.md").read_text(encoding="utf-8")
    for needle in ("ROS_DOMAIN_ID", "E-stop", "Issue #", "Data to Bring Back"):
        assert needle in template, f"Missing {needle!r} in docs/session-plan-template.md"


@pytest.mark.parametrize("where", ["dev", "laptop"])
@pytest.mark.parametrize("domain", [None, "0"])
def test_lab_up_mock_needs_no_domain_outside_lab(tmp_path: Path, where: str, domain: str | None):
    res = _lab_up("mock", env=_place(tmp_path, where, domain))
    assert res.returncode == 0, res.stderr
    assert "colcon build --symlink-install --packages-up-to numbat_mock" in res.stdout


@pytest.mark.parametrize("domain", [None, "0", "00"])
def test_lab_up_in_lab_container_requires_domain(tmp_path: Path, domain: str | None):
    env = _place(tmp_path, "lab", domain)
    res = _lab_up("mock", env=env)
    assert res.returncode == 2
    assert "ROS_DOMAIN_ID" in res.stderr and "--allow-default-domain" in res.stderr
    assert "colcon build" not in res.stdout

    res_allow = _lab_up("--allow-default-domain", "mock", env=env)
    assert res_allow.returncode == 0, res_allow.stderr

    res_set = _lab_up("mock", env={**env, "ROS_DOMAIN_ID": "42"})
    assert res_set.returncode == 0, res_set.stderr
    assert f"ws={tmp_path / 'group' / 'ws'}" in res_set.stdout
    assert "ros_domain_id=42" in res_set.stdout


@pytest.mark.parametrize("layer", ["arm", "record_nav", "record_perception", "record_vla", "record_frames"])
@pytest.mark.parametrize("where", ["dev", "laptop"])
def test_lab_up_arm_and_record_layers_always_require_domain(tmp_path: Path, layer: str, where: str):
    env = _place(tmp_path, where, None)
    res = _lab_up(layer, env=env)
    assert res.returncode == 2
    assert f"required for layer '{layer}'" in res.stderr

    assert _lab_up(layer, env={**env, "ROS_DOMAIN_ID": "0"}).returncode == 2

    res_set = _lab_up(layer, env={**env, "ROS_DOMAIN_ID": "42"})
    assert res_set.returncode == 0, res_set.stderr
    # --dry-run reaches the record scripts too: nothing is recorded or launched
    assert "[dry-run]" in res_set.stdout


def test_lab_up_record_layer_forwards_allow_default_domain(tmp_path: Path):
    res = _lab_up("--allow-default-domain", "record_nav", env=_place(tmp_path, "lab", None))
    assert res.returncode == 0, res.stderr
    assert "[dry-run]" in res.stdout and "ros2 bag record" in res.stdout


@pytest.mark.parametrize(
    "where, domain, expected_root",
    [("laptop", None, "/tmp/numbat_bags"), ("dev", "0", "/tmp/numbat_bags"), ("lab", "42", "GROUP/bags")],
)
def test_bag_presets_default_bag_dir(tmp_path: Path, where: str, domain: str | None, expected_root: str):
    env = _place(tmp_path, where, domain)
    expected_root = expected_root.replace("GROUP", str(tmp_path / "group"))
    res = _run(["bash", str(TOOLS_DIR / "record_nav.sh"), "--dry-run"], env)
    assert res.returncode == 0, res.stderr
    assert f"-o {expected_root}/numbat_nav_" in res.stdout

    res_override = _run(
        ["bash", str(TOOLS_DIR / "record_nav.sh"), "--dry-run"], {**env, "NUMBAT_BAG_DIR": str(tmp_path / "bags")}
    )
    assert f"-o {tmp_path / 'bags'}/numbat_nav_" in res_override.stdout


def test_bag_presets_domain_guard_only_in_lab(tmp_path: Path):
    script = str(TOOLS_DIR / "bag_presets.sh")
    lab = _place(tmp_path / "lab", "lab", None)
    res = _run(["bash", script, "perception", "--dry-run"], lab)
    assert res.returncode == 2
    assert "required in the lab container" in res.stderr
    assert _run(["bash", script, "perception", "--dry-run"], {**lab, "ROS_DOMAIN_ID": "0"}).returncode == 2
    assert _run(["bash", script, "perception", "--dry-run", "--allow-default-domain"], lab).returncode == 0
    assert _run(["bash", script, "perception", "--dry-run"], {**lab, "ROS_DOMAIN_ID": "42"}).returncode == 0
    # Listing topics does not touch ROS
    assert _run(["bash", script, "perception", "--list-topics"], lab).returncode == 0

    for where in ("dev", "laptop"):
        res_other = _run(["bash", script, "perception", "--dry-run"], _place(tmp_path / where, where, None))
        assert res_other.returncode == 0, res_other.stderr


def test_runbook_review_fixes():
    runbook = (DOCS_DIR / "lab-runbook.md").read_text(encoding="utf-8")
    assert "Power-Mode Check" in runbook and "Power-Mode Lock" not in runbook
    assert "/group/bags" in runbook
    teardown = runbook.split("## 7.", 1)[1]
    # Data comes off the robot before it is parked and powered down
    assert teardown.index("rsync") < teardown.index("Park & power down")


CAMERA_TOPICS = {"/camera/color/image_raw", "/camera/color/camera_info", "/camera/depth/image_raw"}
CAPTURE_TOPICS = {"/capture/color/image_raw", "/capture/color/camera_info", "/capture/depth/image_raw"}


def _topics(*args: str) -> set[str]:
    res = _run(["bash", str(TOOLS_DIR / "bag_presets.sh"), *args, "--list-topics"])
    assert res.returncode == 0, res.stderr
    return {ln.strip() for ln in res.stdout.splitlines() if ln.strip()}


def test_max_rate_swaps_camera_topics_for_capture_topics():
    """#111: the throttled preset records the paired /capture/* copies, not the 30 Hz camera."""
    full = _topics("perception")
    throttled = _topics("perception", "--max-rate", "1")
    assert CAMERA_TOPICS <= full and not CAPTURE_TOPICS & full
    assert CAPTURE_TOPICS <= throttled and not CAMERA_TOPICS & throttled
    assert full - CAMERA_TOPICS == throttled - CAPTURE_TOPICS  # every other topic is kept

    res = _run(["bash", str(TOOLS_DIR / "record_frames.sh"), "--dry-run", "--duration", "5"])
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert "numbat_capture.node" in lines[0] and "max_rate_hz:=1" in lines[0] and "(background)" in lines[0]
    assert "ros2 bag record" in lines[1] and "/capture/depth/image_raw" in lines[1]
    assert "/camera/color/image_raw" not in lines[1]

    res = _run(["bash", str(TOOLS_DIR / "record_frames.sh"), "--dry-run", "--max-rate", "0.5",
                "--max-pair-skew-ms", "15"])
    assert res.returncode == 0, res.stderr
    assert "max_rate_hz:=0.5" in res.stdout and "max_pair_skew_ms:=15" in res.stdout


@pytest.mark.parametrize(
    "args, message",
    [
        (["nav", "--max-rate", "1"], "only for the perception preset"),
        (["vla", "--max-rate", "1"], "only for the perception preset"),
        (["perception", "--max-rate", "0"], "positive number"),
        (["perception", "--max-rate", "-1"], "positive number"),
        (["perception", "--max-rate", "fast"], "positive number"),
        (["perception", "--max-rate"], "requires a rate"),
        (["perception", "--max-pair-skew-ms", "10"], "needs --max-rate"),
        (["perception", "--max-rate", "1", "--max-pair-skew-ms", "0"], "positive number"),
    ],
)
def test_max_rate_rejects_bad_input(args: list[str], message: str):
    res = _run(["bash", str(TOOLS_DIR / "bag_presets.sh"), args[0], "--dry-run", *args[1:]])
    assert res.returncode == 2
    assert message in res.stderr
