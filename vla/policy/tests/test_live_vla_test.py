"""Pure-Python unit tests for vla/policy/live_vla_test.py (DEC-010, SYS-03)."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

_POLICY_DIR = Path(__file__).resolve().parents[1]
if str(_POLICY_DIR) not in sys.path:
    sys.path.insert(0, str(_POLICY_DIR))

import live_vla_test as lvt  # noqa: E402
from numbat_vla_policy.smolvla_trt import SmolVlaTrtPolicy  # noqa: E402


# --------------------------------------------------------------------------- import safety (SYS-03)


def test_top_level_imports_stdlib_and_numpy_only():
    """SYS-03: live_vla_test.py must lazy-import ROS, hardware, YAML, and ML dependencies."""
    forbidden = {
        "rclpy",
        "sensor_msgs",
        "pymycobot",
        "onnxruntime",
        "tensorrt",
        "torch",
        "PIL",
        "yaml",
        "cv2",
        "lerobot",
        "transformers",
        "peft",
    }
    source = Path(lvt.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_imports.add(node.module.split(".")[0])

    assert not (top_imports & forbidden), f"Forbidden top-level imports found: {sorted(top_imports & forbidden)}"
    if hasattr(sys, "stdlib_module_names"):
        allowed = set(sys.stdlib_module_names) | {"numpy", "numbat_vla_policy"}
        unexpected = top_imports - allowed
        assert not unexpected, f"Unexpected non-stdlib/numpy top-level imports: {sorted(unexpected)}"


# --------------------------------------------------------------------------- model-dir & policy detection


def test_resolve_model_dir_variants_override_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert lvt.DEFAULT_ROBOT_MODELS_ROOT == Path.home() / "numbat_models" / "vla"

    # Default models root + standard variants
    assert lvt.resolve_model_dir("smolvla_1cam", None, None) == lvt.DEFAULT_ROBOT_MODELS_ROOT / "smolvla_1cam"
    assert lvt.resolve_model_dir("smolvla_2cam", None, tmp_path) == tmp_path / "smolvla_2cam"
    assert lvt.resolve_model_dir("act", None, tmp_path) == tmp_path / "act"

    # Explicit --model-dir overrides --variant and --models-root
    explicit = tmp_path / "custom_bundle"
    assert lvt.resolve_model_dir("smolvla_1cam", explicit, tmp_path) == explicit
    assert lvt.resolve_model_dir(None, str(explicit), None) == explicit

    # Unknown variant raises ValueError
    with pytest.raises(ValueError, match="Unknown variant"):
        lvt.resolve_model_dir("unknown_model", None, tmp_path)

    # Env fallback when both variant and model_dir are None
    monkeypatch.setenv("NUMBAT_VLA_MODEL_DIR", str(explicit))
    assert lvt.resolve_model_dir(None, None, None) == explicit

    monkeypatch.delenv("NUMBAT_VLA_MODEL_DIR", raising=False)
    with pytest.raises(ValueError, match="Provide --model-dir or --variant"):
        lvt.resolve_model_dir(None, None, None)


def test_detect_policy_type_and_loader_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    smol_dir = tmp_path / "smol"
    smol_dir.mkdir()
    (smol_dir / "export_meta.json").write_text(json.dumps({"policy_type": "smolvla"}), encoding="utf-8")

    act_dir = tmp_path / "act"
    act_dir.mkdir()
    (act_dir / "export_meta.json").write_text(json.dumps({"policy_type": "act"}), encoding="utf-8")

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "export_meta.json").write_text(json.dumps({"policy_type": "diffusion"}), encoding="utf-8")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    assert lvt.detect_policy_type(smol_dir) == "smolvla"
    assert lvt.detect_policy_type(act_dir) == "act"

    with pytest.raises(FileNotFoundError, match="export_meta.json"):
        lvt.detect_policy_type(empty_dir)
    with pytest.raises(ValueError, match="Unsupported policy_type"):
        lvt.detect_policy_type(bad_dir)

    # Mock backend works with model_dir=None (completely offline)
    mock_pol = lvt.load_vla_policy(None, backend="mock", chunk_size=8, camera_keys=("base", "wrist"))
    assert isinstance(mock_pol, lvt.MockVlaPolicy)
    assert mock_pol.info()["policy"] == "mock_vla"
    assert mock_pol.info()["chunk_size"] == 8

    # Verify dispatch to SmolVlaTrtPolicy vs ActTrtPolicy without needing onnxruntime/tensorrt
    captured: Dict[str, Any] = {}

    class _FakeSmol:
        def __init__(self, model_dir, **kwargs):
            captured["smol"] = (Path(model_dir), kwargs)

    class _FakeAct:
        def __init__(self, model_dir, **kwargs):
            captured["act"] = (Path(model_dir), kwargs)

    monkeypatch.setattr(lvt, "SmolVlaTrtPolicy", _FakeSmol)
    monkeypatch.setattr(lvt, "ActTrtPolicy", _FakeAct)

    pol_s = lvt.load_vla_policy(smol_dir, backend="onnx", num_steps=5, max_chunks=4, seed=42)
    assert isinstance(pol_s, _FakeSmol)
    assert captured["smol"][0] == smol_dir
    assert captured["smol"][1]["backend"] == "onnx"
    assert captured["smol"][1]["num_steps"] == 5
    assert captured["smol"][1]["max_chunks"] == 4
    assert captured["smol"][1]["seed"] == 42

    pol_a = lvt.load_vla_policy(act_dir, backend="trt", num_steps=5, max_chunks=7)
    assert isinstance(pol_a, _FakeAct)
    assert captured["act"][0] == act_dir
    assert captured["act"][1]["backend"] == "trt"
    assert captured["act"][1]["max_chunks"] == 7
    assert "num_steps" not in captured["act"][1]


# --------------------------------------------------------------------------- config & instruction lookup


def test_load_robot_safety_config_from_repo_and_fallbacks(tmp_path: Path):
    cfg = lvt.load_robot_safety_config()
    assert cfg["carry_pose_deg"] == pytest.approx([9.9, -15.0, -56.0, -10.0, 4.0, -126.7])
    assert cfg["joint_limits_deg"] == [
        (-165.0, 165.0),
        (-165.0, 165.0),
        (-165.0, 165.0),
        (-165.0, 165.0),
        (-165.0, 165.0),
        (-179.0, 179.0),
    ]
    assert cfg["serial_port"] == "/dev/ttyACM0"
    assert cfg["serial_baud"] == 115200

    # Verify stdlib fallback parser produces identical results on real config/robot.yaml
    repo_robot_text = Path(cfg["config_path"]).read_text(encoding="utf-8")
    stdlib_parsed = lvt._parse_robot_yaml_stdlib(repo_robot_text)
    assert stdlib_parsed["arm"]["carry_pose_deg"] == pytest.approx(cfg["carry_pose_deg"])
    assert lvt._parse_joint_limits_list(stdlib_parsed["arm"]["joint_limits_deg"]) == cfg["joint_limits_deg"]
    assert stdlib_parsed["arm"]["serial"] == {"port": "/dev/ttyACM0", "baud": 115200}

    # Missing joint_limits_deg key falls back to [-165, 165] for all 6 joints
    minimal_cfg = tmp_path / "cfg_no_limits"
    minimal_cfg.mkdir()
    (minimal_cfg / "robot.yaml").write_text(
        "arm:\n  carry_pose_deg: [0, -10, -20, -30, 0, 10]\n",
        encoding="utf-8",
    )
    loaded = lvt.load_robot_safety_config(minimal_cfg)
    assert loaded["carry_pose_deg"] == [0.0, -10.0, -20.0, -30.0, 0.0, 10.0]
    assert loaded["joint_limits_deg"] == [(-165.0, 165.0)] * 6

    # TBD carry_pose_deg is rejected (DEC-010)
    tbd_cfg = tmp_path / "cfg_tbd"
    tbd_cfg.mkdir()
    (tbd_cfg / "robot.yaml").write_text(
        "arm:\n  carry_pose_deg: [0, TBD, -20, -30, 0, 10]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="TBD"):
        lvt.load_robot_safety_config(tbd_cfg)


def test_resolve_instruction_pick_place_synonyms_and_errors():
    # Direct instruction overrides class_name
    assert lvt.resolve_instruction("  pick up the glue stick  ", "eraser", "pick", None) == "pick up the glue stick"

    # All 4 classes from config/objects.yaml for pick and place
    expected = {
        "screwdriver": ("pick up the screwdriver", "put the screwdriver in box 1"),
        "eraser": ("pick up the eraser", "put the eraser in box 2"),
        "glue_stick": ("pick up the glue stick", "put the glue stick in box 3"),
        "small_block": ("pick up the small block", "put the small block in box 4"),
    }
    for cls_name, (pick_text, place_text) in expected.items():
        assert lvt.resolve_instruction(None, cls_name, "pick", None) == pick_text
        assert lvt.resolve_instruction(None, cls_name, "place", None) == place_text

    # Synonyms and space-separated names from config/objects.yaml
    assert lvt.resolve_instruction(None, "glue stick", "pick", None) == "pick up the glue stick"
    assert lvt.resolve_instruction(None, "gluestick", "place", None) == "put the glue stick in box 3"
    assert lvt.resolve_instruction(None, "block", "pick", None) == "pick up the small block"

    # Verify stdlib fallback parser on real config/objects.yaml
    cfg_dir = lvt.find_config_dir()
    assert cfg_dir is not None
    obj_text = (cfg_dir / "objects.yaml").read_text(encoding="utf-8")
    parsed_classes = lvt._parse_objects_yaml_stdlib(obj_text)["classes"]
    assert {c["name"] for c in parsed_classes} == set(expected.keys())
    for c in parsed_classes:
        assert c["pick_instruction"] == expected[c["name"]][0]
        assert c["place_instruction"] == expected[c["name"]][1]

    # Error cases
    with pytest.raises(ValueError, match="Unknown class"):
        lvt.resolve_instruction(None, "banana", "pick", None)
    with pytest.raises(ValueError, match="Invalid task"):
        lvt.resolve_instruction(None, "eraser", "throw", None)
    with pytest.raises(ValueError, match="Either instruction or class_name"):
        lvt.resolve_instruction(None, None, "pick", None)


# --------------------------------------------------------------------------- safety clamping


def test_clamp_trajectory_deg_safe_rate_limit_and_joint_limits():
    limits = [(-165.0, 165.0)] * 5 + [(-179.0, 179.0)]

    # 1. Safe trajectory stays unmodified
    cur = [0.0, -10.0, -50.0, -10.0, 0.0, -120.0]
    safe_deg = [
        [5.0, -15.0, -45.0, -5.0, 5.0, -115.0],
        [10.0, -20.0, -40.0, 0.0, 10.0, -110.0],
    ]
    clamped, stats = lvt.clamp_trajectory_deg(cur, np.radians(safe_deg), limits, max_step_deg=15.0)
    assert np.allclose(clamped, safe_deg, atol=1e-6)
    assert stats["clamped_steps"] == 0
    assert stats["step_clamped_steps"] == 0
    assert stats["out_of_limits_count"] == 0
    assert stats["max_raw_step_deg"] == pytest.approx(5.0, abs=1e-6)

    # 2. Step-delta clamping ramps smoothly at 15 deg/step without snapping
    jump_deg = [
        [40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [40.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    clamped_j, stats_j = lvt.clamp_trajectory_deg([0.0] * 6, np.radians(jump_deg), limits, max_step_deg=15.0)
    assert [row[0] for row in clamped_j] == pytest.approx([15.0, 30.0, 40.0], abs=1e-6)
    assert stats_j["clamped_steps"] == 2
    assert stats_j["step_clamped_steps"] == 2
    assert stats_j["out_of_limits_count"] == 0
    assert stats_j["max_raw_step_deg"] == pytest.approx(40.0, abs=1e-6)
    assert stats_j["max_clamped_step_deg"] == pytest.approx(15.0, abs=1e-6)

    # 3. Joint-limit clamping enforces J1..J5 +-165 and J6 +-179 independently
    near_lim = [160.0, -160.0, 0.0, 0.0, 0.0, 170.0]
    oob_deg = [[175.0, -172.0, 0.0, 0.0, 0.0, 175.0]]  # J1 & J2 OOB; J6 (175) valid within +-179!
    clamped_o, stats_o = lvt.clamp_trajectory_deg(near_lim, np.radians(oob_deg), limits, max_step_deg=20.0)
    assert clamped_o[0] == pytest.approx([165.0, -165.0, 0.0, 0.0, 0.0, 175.0], abs=1e-6)
    assert stats_o["out_of_limits_count"] == 2
    assert stats_o["clamped_steps"] == 1
    assert stats_o["step_clamped_steps"] == 0

    # 4. Combined step-delta AND joint-limit violation: neither invariant is ever broken
    extreme_deg = [[250.0, -250.0, 0.0, 0.0, 0.0, -220.0]]
    clamped_e, stats_e = lvt.clamp_trajectory_deg([155.0, -100.0, 0.0, 0.0, 0.0, -170.0], np.radians(extreme_deg), limits, max_step_deg=15.0)
    # J1: 155 + 15 = 170 -> clipped to 165; J2: -100 - 15 = -115 (within limit); J6: -170 - 15 = -185 -> clipped to -179
    assert clamped_e[0] == pytest.approx([165.0, -115.0, 0.0, 0.0, 0.0, -179.0], abs=1e-6)
    assert stats_e["out_of_limits_count"] == 3
    assert stats_e["clamped_steps"] == 1
    assert stats_e["step_clamped_steps"] == 1

    # 5. Empty chunk & invalid input guards
    empty_out, empty_stats = lvt.clamp_trajectory_deg([0.0] * 6, [], limits, max_step_deg=15.0)
    assert empty_out == [] and empty_stats["total_steps"] == 0

    with pytest.raises(ValueError, match="finite"):
        lvt.clamp_trajectory_deg([0.0] * 6, [[float("nan")] * 6], limits, max_step_deg=15.0)
    with pytest.raises(ValueError, match="max_step_deg"):
        lvt.clamp_trajectory_deg([0.0] * 6, np.zeros((1, 6)), limits, max_step_deg=0.0)


# --------------------------------------------------------------------------- trial loop, dry-run, reports


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += ms / 1000.0


class _ScriptedPolicy:
    """Deterministic policy advancing a fake clock and returning scripted chunks."""

    def __init__(self, chunks_deg: List[List[List[float]]], latencies_ms: List[float], clock: _FakeClock) -> None:
        self._chunks_deg = chunks_deg
        self._latencies_ms = latencies_ms
        self._clock = clock
        self._idx = 0
        self.resets: List[tuple[str, str]] = []
        self.seen_obs: List[Dict[str, Any]] = []

    def info(self) -> Dict[str, Any]:
        return {"policy": "scripted_test", "chunk_size": len(self._chunks_deg[0]), "dt_s": 0.1, "units": "rad"}

    def reset(self, goal_id: str, instruction: str) -> None:
        self.resets.append((goal_id, instruction))

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        self.seen_obs.append(obs)
        lat = self._latencies_ms[self._idx % len(self._latencies_ms)]
        chunk = self._chunks_deg[self._idx % len(self._chunks_deg)]
        self._clock.advance_ms(lat)
        self._idx += 1
        done = (self._idx % len(self._chunks_deg)) == 0
        return {
            "positions": np.radians(np.asarray(chunk, dtype=np.float64)).tolist(),
            "gripper": [0.25] * len(chunk),
            "done": done,
            "outcome": "success" if done else "",
            "reason": f"chunk {self._idx}",
        }


def test_run_live_trials_dry_run_sends_zero_motor_commands(tmp_path: Path):
    carry = [9.9, -15.0, -56.0, -10.0, 4.0, -126.7]
    arm = lvt.MockArmIO(initial_deg=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], initial_gripper=0.8)
    cams = lvt.MockCamCache(camera_keys=("wrist",), shape=(48, 64, 3))
    clock = _FakeClock()

    # Deliberately unsafe chunk (200 deg jump & OOB) to verify clamping still runs in dry-run
    unsafe_chunk = [
        [200.0, -10.0, -50.0, -10.0, 4.0, -120.0],
        [200.0, -10.0, -50.0, -10.0, 4.0, -120.0],
    ]
    policy = _ScriptedPolicy([unsafe_chunk], latencies_ms=[42.5], clock=clock)

    report = lvt.run_live_trials(
        arm=arm,
        camera=cams,
        policy=policy,
        instruction="pick up the glue stick",
        task="pick",
        trials=1,
        max_chunks=3,
        exec_steps=2,
        carry_pose_deg=carry,
        max_step_deg=15.0,
        dry_run=True,
        out_dir=tmp_path / "dry_run_out",
        sleep_fn=lambda _: None,
        clock_fn=clock,
        verbose=False,
    )

    # Zero motor commands sent in dry-run mode
    assert arm.sent_angles == []
    assert arm.sent_gripper == []

    # Observation, inference, and clamping stats were recorded
    assert len(policy.seen_obs) == 1
    assert report["config"]["dry_run"] is True
    assert report["safety"]["total_chunks"] == 1
    assert report["safety"]["total_planned_steps"] == 2
    assert report["safety"]["total_executed_steps"] == 0
    assert report["safety"]["total_clamped_steps"] == 2
    assert report["safety"]["total_out_of_limits"] == 2
    assert report["safety"]["max_raw_step_deg"] == pytest.approx(200.0, abs=1e-3)
    assert report["latency_ms"]["p50_ms"] == pytest.approx(42.5, abs=1e-3)

    # Reports exist on disk
    assert Path(report["report_files"]["json"]).is_file()
    assert Path(report["report_files"]["markdown"]).is_file()
    md_text = Path(report["report_files"]["markdown"]).read_text(encoding="utf-8")
    assert "DRY-RUN" in md_text
    assert "pick up the glue stick" in md_text


def test_run_live_trials_full_loop_safety_latency_scorer_and_reports(tmp_path: Path):
    carry = [9.9, -15.0, -56.0, -10.0, 4.0, -126.7]
    limits = [(-165.0, 165.0)] * 5 + [(-179.0, 179.0)]
    # Start arm away from carry pose so pre-trial carry move is exercised
    arm = lvt.MockArmIO(initial_deg=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], initial_gripper=0.2)
    cams = lvt.MockCamCache(camera_keys=("base", "wrist"), shape=(48, 64, 3))
    clock = _FakeClock()

    # 2 chunks per trial x 2 trials = 4 chunks with known latencies [10, 20, 40, 100] ms
    c1 = [
        [50.0, -15.0, -56.0, -10.0, 4.0, -126.7],  # big step from 9.9 -> must clamp to 24.9
        [50.0, -15.0, -56.0, -10.0, 4.0, -126.7],  # ramps to 39.9
    ]
    c2 = [
        [20.0, -15.0, -56.0, -10.0, 4.0, -126.7],
        [9.9, -15.0, -56.0, -10.0, 4.0, -126.7],
    ]
    latencies = [10.0, 20.0, 40.0, 100.0]
    policy = _ScriptedPolicy([c1, c2], latencies_ms=latencies, clock=clock)

    scorer_calls: List[int] = []

    def scorer(trial_idx: int, trial_record: Dict[str, Any]) -> Any:
        scorer_calls.append(trial_idx)
        if trial_idx == 1:
            return True
        return {"success": False, "label": "partial", "notes": "slipped on lift"}

    out_dir = tmp_path / "live_report"
    report = lvt.run_live_trials(
        arm=arm,
        camera=cams,
        policy=policy,
        instruction="pick up the eraser",
        task="pick",
        trials=2,
        max_chunks=6,
        exec_steps=2,
        speed=35,
        max_step_deg=15.0,
        carry_pose_deg=carry,
        joint_limits_deg=limits,
        dry_run=False,
        scorer=scorer,
        out_dir=out_dir,
        metadata={"backend": "mock", "variant": "smolvla_2cam", "mock": True},
        sleep_fn=lambda _: None,
        clock_fn=clock,
        verbose=False,
    )

    # Pre-trial carry move + 4 chunk steps + post-trial carry move = 6 send_angles per trial (12 total)
    assert len(arm.sent_angles) == 12
    assert arm.sent_angles[0] == (carry, 35)
    assert arm.sent_angles[5] == (carry, 35)
    assert arm.sent_angles[6] == (carry, 35)
    assert arm.sent_angles[11] == (carry, 35)
    # Gripper opened (95) before each trial
    assert arm.sent_gripper[0][0] == 95
    assert any(g == 25 for g, _ in arm.sent_gripper)

    # First executed step after carry pose clamped to 9.9 + 15.0 = 24.9 deg (never snapped to 50 deg!)
    assert arm.sent_angles[1][0][0] == pytest.approx(24.9, abs=1e-6)
    assert arm.sent_angles[2][0][0] == pytest.approx(39.9, abs=1e-6)

    # All executed commands respect joint limits
    for cmd_deg, spd in arm.sent_angles:
        assert spd == 35
        for j_val, (lo, hi) in zip(cmd_deg, limits):
            assert lo - 1e-6 <= j_val <= hi + 1e-6

    # Latency statistics match exact percentiles of [10, 20, 40, 100]
    expected_p50 = float(np.percentile(latencies, 50))
    expected_p95 = float(np.percentile(latencies, 95))
    assert report["latency_ms"]["count"] == 4
    assert report["latency_ms"]["min_ms"] == pytest.approx(10.0)
    assert report["latency_ms"]["p50_ms"] == pytest.approx(expected_p50)
    assert report["latency_ms"]["p95_ms"] == pytest.approx(expected_p95)
    assert report["latency_ms"]["max_ms"] == pytest.approx(100.0)

    # Scorer summary
    assert scorer_calls == [1, 2]
    assert report["scoring"] == {"scored_trials": 2, "success_count": 1, "success_rate": 0.5}

    # JSON & Markdown reports written and valid
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    assert json_path.is_file() and md_path.is_file()

    disk_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert disk_json["schema_version"] == 1
    assert len(disk_json["trials"]) == 2
    assert disk_json["latency_ms"]["p95_ms"] == pytest.approx(expected_p95)
    assert disk_json["trials"][1]["score"]["notes"] == "slipped on lift"

    md_text = md_path.read_text(encoding="utf-8")
    assert "# Numbat Live VLA Trial Report" in md_text
    assert "## Inference Latency (ms)" in md_text
    assert "## Safety Summary" in md_text
    assert "slipped on lift" in md_text
    assert "50.0%" in md_text


def test_integration_with_smolvla_trt_policy_callable(tmp_path: Path):
    """Verify run_live_trials observation dict integrates cleanly with SmolVlaTrtPolicy."""
    carry_deg = [9.9, -15.0, -56.0, -10.0, 4.0, -126.7]
    carry_rad = np.radians(carry_deg)

    model_dir = tmp_path / "smolvla_1cam"
    model_dir.mkdir()
    meta = {
        "policy_type": "smolvla",
        "num_cams": 3,
        "camera_keys": ["wrist"],
        "empty_cameras": 2,
        "image_size": [64, 64],
        "num_layers": 1,
        "num_steps": 4,
        "chunk_size": 10,
        "state_dim": 7,
        "max_state_dim": 32,
        "state_scale": [1.0] * 7,
        "state_bias": [0.0] * 7,
        "action_dim": 7,
        "max_action_dim": 32,
        "action_scale": [0.0] * 7,
        "action_bias": [*carry_rad.tolist(), 0.4],
        "prompts_file": "prompts.json",
    }
    prompts = {
        "schema_version": 1,
        "prompts": {
            "pick up the glue stick": {
                "lang_tokens": [1, 2, 3, 4, 0, 0],
                "lang_masks": [True, True, True, True, False, False],
            }
        },
    }
    (model_dir / "export_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (model_dir / "prompts.json").write_text(json.dumps(prompts), encoding="utf-8")

    policy = SmolVlaTrtPolicy(
        model_dir,
        engines=(
            lambda img: np.zeros((1, 4, 8), dtype=np.float32),
            lambda embs, masks, tok, lmask, st: (
                np.ones((1, 16), dtype=np.bool_),
                [np.zeros((1, 1, 16, 4), dtype=np.float32)] * 2,
            ),
            lambda x_t, t, pmask, kv: np.zeros_like(x_t),
        ),
        num_steps=3,
        hold_steps=2,
        seed=0,
        carry_pose_rad=carry_rad,
    )

    arm = lvt.MockArmIO(carry_deg, initial_gripper=0.4)
    cams = lvt.MockCamCache(camera_keys=lvt.required_camera_keys(policy), shape=(48, 64, 3))
    assert cams.camera_keys == ("wrist",)

    report = lvt.run_live_trials(
        arm=arm,
        camera=cams,
        policy=policy,
        instruction=lvt.resolve_instruction(None, "glue_stick", "pick", None),
        task="pick",
        trials=1,
        max_chunks=4,
        exec_steps=5,
        dry_run=True,
        sleep_fn=lambda _: None,
        verbose=False,
    )
    assert report["trials"][0]["chunks_run"] == 2
    assert report["trials"][0]["policy_done"] is True
    assert report["trials"][0]["policy_outcome"] == "success"
    assert report["safety"]["total_out_of_limits"] == 0
    assert report["safety"]["total_clamped_steps"] == 0
    assert arm.sent_angles == []


def test_cli_main_mock_and_dry_run_end_to_end(tmp_path: Path):
    out_live_mock = tmp_path / "cli_mock"
    rc1 = lvt.main(
        [
            "--mock",
            "--variant",
            "smolvla_1cam",
            "--class",
            "glue_stick",
            "--task",
            "pick",
            "--trials",
            "1",
            "--max-chunks",
            "2",
            "--exec-steps",
            "5",
            "--out",
            str(out_live_mock),
            "--quiet",
        ]
    )
    assert rc1 == 0
    rep1 = json.loads((out_live_mock / "report.json").read_text(encoding="utf-8"))
    assert rep1["config"]["instruction"] == "pick up the glue stick"
    assert rep1["config"]["dry_run"] is False
    assert rep1["config"]["mock"] is True
    assert rep1["safety"]["total_executed_steps"] == 10
    assert (out_live_mock / "report.md").is_file()

    out_dry_mock = tmp_path / "cli_dry_mock"
    rc2 = lvt.main(
        [
            "--mock",
            "--dry-run",
            "--variant",
            "smolvla_2cam",
            "--class",
            "small_block",
            "--task",
            "place",
            "--trials",
            "1",
            "--max-chunks",
            "2",
            "--exec-steps",
            "4",
            "--out",
            str(out_dry_mock),
            "--quiet",
        ]
    )
    assert rc2 == 0
    rep2 = json.loads((out_dry_mock / "report.json").read_text(encoding="utf-8"))
    assert rep2["config"]["instruction"] == "put the small block in box 4"
    assert rep2["config"]["task"] == "place"
    assert rep2["config"]["dry_run"] is True
    assert rep2["safety"]["total_executed_steps"] == 0
    assert rep2["safety"]["total_planned_steps"] == 8
    assert (out_dry_mock / "report.md").is_file()
