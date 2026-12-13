"""Unit tests for tools/friday/test_localization_sample.py (#204, #46)."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "tools" / "friday" / "test_localization_sample.py"


def _load_script_module():
    mod_name = "_numbat_test_localization_sample_tool"
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


loc = _load_script_module()


# --------------------------------------------------------------------------- SYS-03 & defaults


def test_top_level_imports_strictly_stdlib_and_numpy():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    allowed = set(sys.stdlib_module_names) | {"__future__", "numpy"}
    top_level_modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_modules.add(node.module.split(".")[0])
    disallowed = top_level_modules - allowed
    assert not disallowed, f"Disallowed top-level imports (SYS-03): {sorted(disallowed)}"


def test_default_topics_and_thresholds_match_live_stack():
    assert loc.DEFAULT_DETECTIONS_TOPIC == "/detections"
    assert loc.DEFAULT_TARGETS_TOPIC == "/targets"
    assert loc.DEFAULT_POSE_TOPIC == "/amcl_pose"
    assert loc.DEFAULT_TOLERANCE_CM == pytest.approx(20.0)
    assert loc.DEFAULT_TIMEOUT_S == pytest.approx(20.0)


# --------------------------------------------------------------------------- DEC-010 class aliases


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("screwdriver", "screwdriver"),
        ("screwdrivers", "screwdriver"),
        ("screw driver", "screwdriver"),
        ("screw-drivers", "screwdriver"),
        ("eraser", "eraser"),
        ("Erasers", "eraser"),
        ("glue_stick", "glue_stick"),
        ("glue stick", "glue_stick"),
        ("glue-stick", "glue_stick"),
        ("gluestick", "glue_stick"),
        ("GLUE STICKS", "glue_stick"),
        ("small_block", "small_block"),
        ("small block", "small_block"),
        ("small-blocks", "small_block"),
        ("block", "small_block"),
        ("blocks", "small_block"),
        ("cube", "small_block"),
        ("cubes", "small_block"),
        ("CUBE", "small_block"),
        ("wooden cube", "small_block"),
        ("wooden_cube", "small_block"),
    ],
)
def test_class_alias_normalization_from_repo_objects_yaml(raw: str, expected: str):
    assert loc.normalize_class_name(raw) == expected


def test_catalog_loads_boxes_and_minimal_parser_matches_repo_yaml():
    catalog = loc.load_object_catalog()
    assert catalog.canonical_names == ("screwdriver", "eraser", "glue_stick", "small_block")
    assert catalog.box_by_class == {
        "screwdriver": 1,
        "eraser": 2,
        "glue_stick": 3,
        "small_block": 4,
    }
    text = (REPO / "config" / "objects.yaml").read_text(encoding="utf-8")
    parsed = loc._parse_objects_yaml_minimal(text)
    assert [c["name"] for c in parsed] == list(catalog.canonical_names)
    assert [c["box"] for c in parsed] == [1, 2, 3, 4]
    assert "block" in parsed[3]["synonyms"]


def test_custom_objects_yaml_aliases_and_unknown_class(tmp_path: Path):
    custom = tmp_path / "objects.yaml"
    custom.write_text(
        "schema_version: 1\n"
        "classes:\n"
        "  - id: 0\n"
        "    name: hex_nut\n"
        "    box: 1\n"
        "    synonyms: [hex nut, nut, nuts]\n"
        "  - id: 1\n"
        "    name: cube\n"
        "    box: 2\n"
        "    synonyms: [dice]\n",
        encoding="utf-8",
    )
    cat = loc.load_object_catalog(custom)
    assert loc.normalize_class_name("nut", catalog=cat) == "hex_nut"
    assert loc.normalize_class_name("hex-nut", catalog=cat) == "hex_nut"
    # Canonical class name from objects.yaml takes precedence over fallback aliases.
    assert loc.normalize_class_name("cube", catalog=cat) == "cube"
    assert loc.normalize_class_name("dice", catalog=cat) == "cube"
    with pytest.raises(ValueError, match="Unknown object class"):
        loc.normalize_class_name("banana", catalog=cat)
    with pytest.raises(ValueError, match="must not be empty"):
        loc.normalize_class_name("   ", catalog=cat)


# --------------------------------------------------------------------------- coordinates & math


def test_parse_true_xy_valid_and_invalid():
    assert loc.parse_true_xy("3.20,-0.40") == pytest.approx((3.20, -0.40))
    assert loc.parse_true_xy(" -1.25 , 2.5 ") == pytest.approx((-1.25, 2.5))
    for bad in ("3.20", "1,2,3", "abc,1.0", "nan,0.0", "inf,-1.0", ",1.0"):
        with pytest.raises(ValueError):
            loc.parse_true_xy(bad)


def test_compute_accuracy_exact_euclidean_math():
    acc = loc.compute_accuracy((3.23, -0.44), (3.20, -0.40), tolerance_cm=20.0)
    assert acc["true_x_m"] == pytest.approx(3.2)
    assert acc["true_y_m"] == pytest.approx(-0.4)
    assert acc["dx_cm"] == pytest.approx(3.0)
    assert acc["dy_cm"] == pytest.approx(-4.0)
    assert acc["euclidean_error_cm"] == pytest.approx(5.0)
    assert acc["within_tolerance"] is True

    # Exact tolerance boundary passes; strictly above fails.
    assert loc.compute_accuracy((1.03, 2.04), (1.00, 2.00), tolerance_cm=5.0)["within_tolerance"] is True
    assert loc.compute_accuracy((1.03, 2.04), (1.00, 2.00), tolerance_cm=4.99)["within_tolerance"] is False


def test_quaternion_to_yaw():
    assert loc.quaternion_to_yaw(0.0, 0.0, 0.0, 1.0) == pytest.approx(0.0)
    s = math.sin(math.pi / 4.0)
    c = math.cos(math.pi / 4.0)
    assert loc.quaternion_to_yaw(0.0, 0.0, s, c) == pytest.approx(math.pi / 2.0)
    assert loc.quaternion_to_yaw(0.0, 0.0, -s, c) == pytest.approx(-math.pi / 2.0)


# --------------------------------------------------------------------------- target matching


def test_match_target_nearest_to_true_xy_among_distractors():
    targets = [
        # Closer to true_xy, but wrong class — must be ignored.
        loc.TargetRecord(id=1, object_class="eraser", state="confirmed", x=3.20, y=-0.40, observations=25),
        # Same class, far away distractor with higher obs_count.
        loc.TargetRecord(id=2, object_class="glue_stick", state="confirmed", x=1.00, y=1.50, observations=40),
        # Same class, nearest to true_xy (3.20, -0.40).
        loc.TargetRecord(id=3, object_class="glue_stick", state="confirmed", x=3.26, y=-0.32, observations=8),
        # Same class, medium distance.
        loc.TargetRecord(id=4, object_class="glue_stick", state="confirmed", x=3.80, y=-0.40, observations=15),
    ]
    matched = loc.match_target(targets, "glue_stick", true_xy=(3.20, -0.40))
    assert matched is not None
    assert matched.id == 3


def test_match_target_without_true_xy_prefers_confirmed_highest_obs_and_confidence():
    targets = [
        loc.TargetRecord(id=1, object_class="small_block", state="candidate", x=1.0, y=1.0, observations=2, confidence=0.99),
        loc.TargetRecord(id=2, object_class="small_block", state="confirmed", x=2.0, y=1.0, observations=6, confidence=0.70),
        loc.TargetRecord(id=3, object_class="small_block", state="confirmed", x=2.5, y=1.0, observations=12, confidence=0.80),
        loc.TargetRecord(id=4, object_class="small_block", state="confirmed", x=2.8, y=1.0, observations=12, confidence=0.92),
        loc.TargetRecord(id=5, object_class="small_block", state="done", x=3.0, y=1.0, observations=99, confidence=0.99),
    ]
    matched = loc.match_target(targets, "small_block", true_xy=None)
    assert matched is not None
    assert matched.id == 4


def test_match_target_returns_none_when_class_absent():
    targets = [
        loc.TargetRecord(id=1, object_class="screwdriver", state="confirmed", x=1.0, y=0.0, observations=10),
    ]
    assert loc.match_target(targets, "eraser", true_xy=(1.0, 0.0)) is None


# --------------------------------------------------------------------------- metrics & failure diagnostics


def _make_frames(target_class: str, hits: int, total: int, *, other_class: str | None = None) -> list:
    frames = []
    for i in range(total):
        dets = []
        if i < hits:
            dets.append(loc.DetectionObservation(object_class=target_class, score=0.80 + 0.02 * (i % 5)))
        elif other_class is not None:
            dets.append(loc.DetectionObservation(object_class=other_class, score=0.77))
        frames.append(
            loc.DetectionFrame(
                received_s=i * 0.1,
                stamp_s=100.0 + i * 0.1,
                model="yolo11n-seg onnx",
                inference_ms=35.0,
                detections=tuple(dets),
            )
        )
    return frames


def test_evaluate_pass_with_ground_truth_and_robot_pose():
    frames = _make_frames("glue_stick", hits=8, total=10)
    target = loc.TargetRecord(
        id=7,
        object_class="glue_stick",
        state="confirmed",
        x=3.26,
        y=-0.32,
        observations=8,
        position_std_m=0.014,
        size_mm=110.0,
    )
    pose = loc.RobotPose(x=2.26, y=-0.32, yaw_rad=0.0, cov_xx=0.0004, cov_yy=0.0009, source="/amcl_pose")
    capture = loc.ObservationCapture(
        frames=frames,
        targets=[target],
        target_messages_received=4,
        elapsed_s=1.0,
        robot_pose=pose,
    )
    report = loc.evaluate_sample(
        capture,
        target_class="glue_stick",
        box=3,
        true_xy=(3.20, -0.40),
        tolerance_cm=20.0,
    )
    assert report["passed"] is True
    assert report["verdict"] == "PASS"
    assert report["diagnostics"] == []
    assert report["yolo"]["total_frames"] == 10
    assert report["yolo"]["frames_with_target"] == 8
    assert report["yolo"]["detection_rate_pct"] == pytest.approx(80.0)
    assert report["yolo"]["detection_fps"] == pytest.approx(10.0)
    assert report["yolo"]["max_confidence"] == pytest.approx(0.88)
    assert report["localization"]["matched_target"]["distance_from_robot_m"] == pytest.approx(1.0)
    assert report["localization"]["matched_target"]["position_std_cm"] == pytest.approx(1.4)
    assert report["accuracy"]["dx_cm"] == pytest.approx(6.0)
    assert report["accuracy"]["dy_cm"] == pytest.approx(8.0)
    assert report["accuracy"]["euclidean_error_cm"] == pytest.approx(10.0)
    assert report["accuracy"]["within_tolerance"] is True


def test_evaluate_pass_without_true_xy():
    capture = loc.ObservationCapture(
        frames=_make_frames("eraser", hits=5, total=5),
        targets=[
            loc.TargetRecord(
                id=2,
                object_class="eraser",
                state="confirmed",
                x=2.10,
                y=0.35,
                observations=5,
                position_std_m=None,
            )
        ],
        target_messages_received=2,
        elapsed_s=0.5,
        robot_pose=loc.RobotPose(x=1.10, y=0.35, yaw_rad=0.0),
    )
    report = loc.evaluate_sample(capture, target_class="eraser", box=2, true_xy=None)
    assert report["passed"] is True
    assert report["accuracy"] is None
    assert report["localization"]["matched_target"]["confirmed"] is True


def test_diagnostic_failure_zero_yolo_frames():
    capture = loc.ObservationCapture(
        frames=[],
        targets=[],
        target_messages_received=1,
        elapsed_s=5.0,
        robot_pose=loc.RobotPose(x=0.5, y=0.5),
    )
    report = loc.evaluate_sample(capture, target_class="glue_stick", true_xy=(2.0, 0.5))
    assert report["passed"] is False
    assert report["verdict"] == "FAIL"
    joined = " ".join(report["diagnostics"]).lower()
    assert "0 yolo" in joined
    assert "yolo_seg" in joined
    assert "depth" not in joined  # Should not blame depth/TF when 0 detections arrived.


def test_diagnostic_failure_zero_detections_of_target_class_with_misclassification():
    capture = loc.ObservationCapture(
        frames=_make_frames("small_block", hits=0, total=6, other_class="eraser"),
        targets=[loc.TargetRecord(id=1, object_class="eraser", state="confirmed", x=2.0, y=0.0, observations=6)],
        target_messages_received=3,
        elapsed_s=0.6,
        robot_pose=loc.RobotPose(x=1.0, y=0.0),
    )
    report = loc.evaluate_sample(capture, target_class="small_block", true_xy=(2.0, 0.0))
    assert report["passed"] is False
    assert report["yolo"]["other_classes_detected"] == {"eraser": 6}
    joined = " ".join(report["diagnostics"]).lower()
    assert "0 yolo detections of 'small_block'" in joined
    assert "eraser=6" in joined


def test_diagnostic_failure_detections_seen_but_zero_targets_depth_tf():
    capture = loc.ObservationCapture(
        frames=_make_frames("screwdriver", hits=10, total=10),
        targets=[],
        target_messages_received=1,
        elapsed_s=1.0,
        robot_pose=loc.RobotPose(x=1.0, y=0.0),
    )
    report = loc.evaluate_sample(capture, target_class="screwdriver", true_xy=(2.0, 0.0))
    assert report["passed"] is False
    joined = " ".join(report["diagnostics"]).lower()
    assert "depth" in joined
    assert "base_link->camera_link" in joined


def test_diagnostic_failure_detections_seen_but_no_target_memory_messages():
    capture = loc.ObservationCapture(
        frames=_make_frames("screwdriver", hits=4, total=5),
        targets=[],
        target_messages_received=0,
        elapsed_s=0.5,
        robot_pose=loc.RobotPose(x=1.0, y=0.0),
    )
    report = loc.evaluate_sample(capture, target_class="screwdriver")
    assert report["passed"] is False
    joined = " ".join(report["diagnostics"]).lower()
    assert "target_memory" in joined
    assert "0 targetarray" in joined


def test_diagnostic_failure_unconfirmed_candidate_target():
    capture = loc.ObservationCapture(
        frames=_make_frames("small_block", hits=2, total=10),
        targets=[
            loc.TargetRecord(id=4, object_class="small_block", state="candidate", x=2.0, y=0.0, observations=2)
        ],
        target_messages_received=2,
        elapsed_s=1.0,
        robot_pose=loc.RobotPose(x=1.0, y=0.0),
    )
    report = loc.evaluate_sample(capture, target_class="small_block", true_xy=(2.0, 0.0))
    assert report["passed"] is False
    assert report["localization"]["matched_target"]["confirmed"] is False
    joined = " ".join(report["diagnostics"]).lower()
    assert "candidate" in joined
    assert "not confirmed" in joined


def test_diagnostic_failure_high_localization_error():
    capture = loc.ObservationCapture(
        frames=_make_frames("glue_stick", hits=10, total=10),
        targets=[
            loc.TargetRecord(id=1, object_class="glue_stick", state="confirmed", x=3.50, y=-0.40, observations=10)
        ],
        target_messages_received=3,
        elapsed_s=1.0,
        robot_pose=loc.RobotPose(x=2.0, y=-0.40),
    )
    report = loc.evaluate_sample(
        capture,
        target_class="glue_stick",
        true_xy=(3.20, -0.40),
        tolerance_cm=20.0,
    )
    assert report["passed"] is False
    assert report["accuracy"]["euclidean_error_cm"] == pytest.approx(30.0)
    assert report["accuracy"]["within_tolerance"] is False
    joined = " ".join(report["diagnostics"]).lower()
    assert "30.0 cm > 20.0 cm" in joined
    assert "amcl" in joined
    assert "camera extrinsics" in joined


def test_stale_target_without_live_yolo_detections_fails():
    capture = loc.ObservationCapture(
        frames=_make_frames("eraser", hits=0, total=5),
        targets=[
            loc.TargetRecord(id=1, object_class="eraser", state="confirmed", x=2.0, y=0.0, observations=12)
        ],
        target_messages_received=1,
        elapsed_s=0.5,
        robot_pose=loc.RobotPose(x=1.0, y=0.0),
    )
    report = loc.evaluate_sample(capture, target_class="eraser", true_xy=(2.0, 0.0))
    assert report["passed"] is False
    assert any("0 YOLO detections" in d for d in report["diagnostics"])


# --------------------------------------------------------------------------- --mock CLI & report files


def test_mock_cli_with_alias_and_true_xy_writes_reports(tmp_path: Path, capsys):
    rc = loc.main([
        "--class", "cube",
        "--true-xy", "3.20,-0.40",
        "--tolerance-cm", "20.0",
        "--timeout", "5.0",
        "--out", str(tmp_path),
        "--mock",
    ])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "LOCALIZATION SAMPLE TEST: PASS" in out_text
    assert "small_block" in out_text

    json_path = tmp_path / "localization_sample.json"
    md_path = tmp_path / "localization_sample.md"
    assert json_path.is_file()
    assert md_path.is_file()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["verdict"] == "PASS"
    assert data["passed"] is True
    assert data["mode"] == "mock"
    assert data["config"]["requested_class"] == "cube"
    assert data["config"]["target_class"] == "small_block"
    assert data["config"]["box"] == 4
    assert data["yolo"]["total_frames"] == 20
    assert data["yolo"]["frames_with_target"] == 18
    assert data["yolo"]["detection_rate_pct"] == pytest.approx(90.0)
    assert data["yolo"]["detection_fps"] == pytest.approx(10.0)
    assert data["localization"]["matched_target"]["confirmed"] is True
    assert data["localization"]["matched_target"]["distance_from_robot_m"] == pytest.approx(1.2)
    assert data["accuracy"]["dx_cm"] == pytest.approx(3.0)
    assert data["accuracy"]["dy_cm"] == pytest.approx(-4.0)
    assert data["accuracy"]["euclidean_error_cm"] == pytest.approx(5.0)
    assert data["accuracy"]["within_tolerance"] is True

    md = md_path.read_text(encoding="utf-8")
    assert "# Single-Sample Object Localization Check" in md
    assert "**Verdict:** **PASS**" in md
    assert "small_block (from `cube`) -> box 4" in md
    assert "## YOLO Detection Statistics" in md
    assert "## Map Localization Statistics" in md
    assert "## Accuracy vs Ground Truth" in md
    assert "5.00 cm" in md


def test_mock_cli_without_true_xy_and_with_negative_true_xy(tmp_path: Path):
    out_no_gt = tmp_path / "no_gt"
    rc = loc.main(["--class", "glue_stick", "--out", str(out_no_gt), "--mock"])
    assert rc == 0
    data = json.loads((out_no_gt / "localization_sample.json").read_text(encoding="utf-8"))
    assert data["passed"] is True
    assert data["accuracy"] is None
    assert data["localization"]["matched_target"]["confirmed"] is True
    md = (out_no_gt / "localization_sample.md").read_text(encoding="utf-8")
    assert "## Accuracy vs Ground Truth" not in md

    # Negative X passed as separate token after --true-xy (without '=') must parse cleanly.
    out_neg = tmp_path / "neg_gt"
    rc_neg = loc.main(["--class", "eraser", "--true-xy", "-0.50,-1.25", "--out", str(out_neg), "--mock"])
    assert rc_neg == 0
    data_neg = json.loads((out_neg / "localization_sample.json").read_text(encoding="utf-8"))
    assert data_neg["accuracy"]["true_x_m"] == pytest.approx(-0.5)
    assert data_neg["accuracy"]["true_y_m"] == pytest.approx(-1.25)
    assert data_neg["accuracy"]["euclidean_error_cm"] == pytest.approx(5.0)


def test_mock_cli_fails_when_tolerance_tighter_than_error(tmp_path: Path):
    rc = loc.main([
        "--class", "screwdriver",
        "--true-xy", "1.0,2.0",
        "--tolerance-cm", "2.0",
        "--out", str(tmp_path),
        "--mock",
    ])
    assert rc == 1
    data = json.loads((tmp_path / "localization_sample.json").read_text(encoding="utf-8"))
    assert data["verdict"] == "FAIL"
    assert data["accuracy"]["within_tolerance"] is False
    assert data["diagnostics"]


def test_cli_validation_errors_return_exit_2(tmp_path: Path):
    assert loc.main(["--class", "unknown_item", "--out", str(tmp_path), "--mock"]) == 2
    assert loc.main(["--class", "eraser", "--true-xy", "bad", "--out", str(tmp_path), "--mock"]) == 2
    assert loc.main(["--class", "eraser", "--tolerance-cm", "0", "--out", str(tmp_path), "--mock"]) == 2
    assert loc.main(["--class", "eraser", "--timeout", "-1", "--out", str(tmp_path), "--mock"]) == 2


def test_standalone_subprocess_mock_execution(tmp_path: Path):
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--class", "glue stick",
            "--true-xy", "2.40,-0.15",
            "--out", str(tmp_path),
            "--mock",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert (tmp_path / "localization_sample.json").is_file()
    assert (tmp_path / "localization_sample.md").is_file()
    data = json.loads((tmp_path / "localization_sample.json").read_text(encoding="utf-8"))
    assert data["config"]["target_class"] == "glue_stick"
    assert data["verdict"] == "PASS"
