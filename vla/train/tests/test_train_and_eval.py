"""Unit tests for multi-model pick training, offline eval, prompt probe, and export check upgrades."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

TRAIN_DIR = Path(__file__).resolve().parents[1]
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

import eval_offline  # noqa: E402
import prompt_probe  # noqa: E402
import train_models  # noqa: E402


def _arg_value(cmd: list[str], prefix: str) -> str:
    matches = [tok[len(prefix) :] for tok in cmd if tok.startswith(prefix)]
    assert len(matches) == 1, f"Expected single {prefix}* arg in {cmd}, got {matches}"
    return matches[0]


# --------------------------------------------------------------------------- train_models.py


def test_build_cmd_smolvla_1cam(tmp_path):
    cmd = train_models.build_lerobot_train_cmd(
        "smolvla_1cam",
        tmp_path / "train",
        tmp_path / "out",
        steps=2000,
        device="cuda",
        num_workers=0,
    )
    assert cmd[0] == "lerobot-train"
    assert _arg_value(cmd, "--policy.path=") == train_models.SMOLVLA_REPO
    assert _arg_value(cmd, "--policy.load_vlm_weights=") == "false"
    assert _arg_value(cmd, "--policy.empty_cameras=") == "2"
    rename_map = json.loads(_arg_value(cmd, "--rename_map="))
    assert rename_map == {"observation.images.wrist": "observation.images.camera1"}
    assert _arg_value(cmd, "--peft.method_type=") == "LORA"
    assert _arg_value(cmd, "--peft.r=") == "16"
    assert _arg_value(cmd, "--peft.lora_alpha=") == "16"
    assert _arg_value(cmd, "--batch_size=") == "16"
    assert _arg_value(cmd, "--steps=") == "2000"
    assert _arg_value(cmd, "--accelerator.mixed_precision=") == "bf16"
    assert _arg_value(cmd, "--dataset.video_backend=") == "pyav"
    assert _arg_value(cmd, "--dataset.eval_split=") == "0.0"
    assert not any(tok.startswith("--eval_steps=") for tok in cmd)


def test_build_cmd_smolvla_2cam(tmp_path):
    cmd = train_models.build_lerobot_train_cmd(
        "smolvla_2cam",
        tmp_path / "train",
        tmp_path / "out",
        num_workers=0,
    )
    assert _arg_value(cmd, "--policy.path=") == train_models.SMOLVLA_REPO
    assert _arg_value(cmd, "--policy.empty_cameras=") == "1"
    assert _arg_value(cmd, "--policy.load_vlm_weights=") == "false"
    rename_map = json.loads(_arg_value(cmd, "--rename_map="))
    assert rename_map == {
        "observation.images.base": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
    }
    assert _arg_value(cmd, "--peft.method_type=") == "LORA"
    assert _arg_value(cmd, "--batch_size=") == "16"
    assert _arg_value(cmd, "--accelerator.mixed_precision=") == "bf16"


@pytest.mark.parametrize("preset", ["act", "act_1cam", "act_2cam"])
def test_build_cmd_act_presets(tmp_path, preset):
    cmd = train_models.build_lerobot_train_cmd(
        preset,
        tmp_path / "train",
        tmp_path / "out",
        num_workers=0,
    )
    assert _arg_value(cmd, "--policy.type=") == "act"
    assert _arg_value(cmd, "--policy.chunk_size=") == "50"
    assert _arg_value(cmd, "--policy.n_action_steps=") == "50"
    assert _arg_value(cmd, "--policy.dim_model=") == "512"
    assert _arg_value(cmd, "--policy.vision_backbone=") == "resnet18"
    assert _arg_value(cmd, "--batch_size=") == "16"
    assert not any(tok.startswith("--policy.path=") for tok in cmd)
    assert not any(tok.startswith("--policy.empty_cameras=") for tok in cmd)
    assert not any(tok.startswith("--peft.") for tok in cmd)


def test_build_cmd_xvla_and_overrides(tmp_path):
    cmd = train_models.build_lerobot_train_cmd(
        "xvla",
        tmp_path / "train",
        tmp_path / "out",
        num_workers=0,
    )
    assert _arg_value(cmd, "--policy.path=") == train_models.DEFAULT_XVLA_PATH
    assert _arg_value(cmd, "--policy.action_mode=") == "auto"
    assert _arg_value(cmd, "--policy.freeze_vision_encoder=") == "true"
    assert _arg_value(cmd, "--peft.method_type=") == "LORA"
    assert _arg_value(cmd, "--peft.r=") == "16"
    assert _arg_value(cmd, "--batch_size=") == "4"
    assert _arg_value(cmd, "--accelerator.mixed_precision=") == "bf16"
    rename_map = json.loads(_arg_value(cmd, "--rename_map="))
    assert rename_map == {
        "observation.images.base": "observation.images.image",
        "observation.images.wrist": "observation.images.image2",
    }

    # Override to custom HF checkpoint
    cmd_custom = train_models.build_lerobot_train_cmd(
        "xvla",
        tmp_path / "train",
        tmp_path / "out",
        policy_path="2toINF/X-VLA-SoftFold",
        num_workers=0,
    )
    assert _arg_value(cmd_custom, "--policy.path=") == "2toINF/X-VLA-SoftFold"

    # Empty policy_path switches cleanly to --policy.type=xvla
    cmd_scratch = train_models.build_lerobot_train_cmd(
        "xvla",
        tmp_path / "train",
        tmp_path / "out",
        policy_path="",
        num_workers=0,
    )
    assert _arg_value(cmd_scratch, "--policy.type=") == "xvla"
    assert not any(tok.startswith("--policy.path=") for tok in cmd_scratch)
    assert not any(tok.startswith("--rename_map=") for tok in cmd_scratch)
    assert not any(tok.startswith("--peft.") for tok in cmd_scratch)


def test_eval_split_and_strict_val_root(tmp_path):
    cmd_with_eval = train_models.build_lerobot_train_cmd(
        "smolvla_1cam",
        tmp_path / "train",
        tmp_path / "out",
        eval_split=0.2,
        num_workers=0,
    )
    assert _arg_value(cmd_with_eval, "--dataset.eval_split=") == "0.2"
    assert _arg_value(cmd_with_eval, "--eval_steps=") == "100"

    # When strict --val-root is provided, eval_split MUST be forced to 0.0
    summary = train_models.train_model(
        "smolvla_1cam",
        tmp_path / "train",
        tmp_path / "out_val",
        val_root=tmp_path / "val",
        eval_split=0.2,
        dry_run=True,
    )
    assert summary["hyperparams"]["eval_split"] == 0.0
    assert _arg_value(summary["command"], "--dataset.eval_split=") == "0.0"
    assert not any(tok.startswith("--eval_steps=") for tok in summary["command"])


def test_num_workers_windows_vs_linux(tmp_path, monkeypatch):
    assert train_models.default_num_workers("win32") == 0
    assert train_models.default_num_workers("linux") == 4

    monkeypatch.setattr(sys, "platform", "win32")
    cmd_win = train_models.build_lerobot_train_cmd("smolvla_1cam", tmp_path / "d", tmp_path / "o")
    assert _arg_value(cmd_win, "--num_workers=") == "0"

    monkeypatch.setattr(sys, "platform", "linux")
    cmd_lin = train_models.build_lerobot_train_cmd("smolvla_1cam", tmp_path / "d", tmp_path / "o")
    assert _arg_value(cmd_lin, "--num_workers=") == "4"

    # Explicit override always wins
    cmd_override = train_models.build_lerobot_train_cmd("smolvla_1cam", tmp_path / "d", tmp_path / "o", num_workers=2)
    assert _arg_value(cmd_override, "--num_workers=") == "2"


def test_check_policy_support_and_log_parser():
    for name in ("smolvla_1cam", "act", "xvla", "unknown_model"):
        info = train_models.check_policy_support(name)
        assert info["policy_name"] == name
        assert isinstance(info["supported"], bool)
        assert isinstance(info["requirements"], list)
        if name == "unknown_model":
            assert info["supported"] is False
            assert info["error"] is not None

    sample_log = (
        "INFO step:50 smpl:800 ep:3 loss:0.215 grdn:0.91 lr:1.0e-04 updt_s:1.20 data_s:0.02\n"
        "INFO step:100 smpl:1600 ep:6 loss:0.082 grdn:0.44 lr:8.0e-05 updt_s:1.10 data_s:0.01\n"
    )
    parsed = train_models.parse_lerobot_train_log(sample_log)
    assert parsed["logged_points"] == 2
    assert parsed["final_step"] == 100
    assert parsed["final_loss"] == pytest.approx(0.082)
    assert parsed["min_loss"] == pytest.approx(0.082)
    assert parsed["mean_step_s"] == pytest.approx(1.15)


def test_run_training_suite_all_four_dry_run(tmp_path):
    data_root = tmp_path / "pick-train"
    data_root.mkdir()
    (data_root / "numbat-manifest.json").write_text(
        json.dumps({"dataset_sha256": "deadbeef1234"}), encoding="utf-8"
    )
    models = train_models.parse_models_arg("all")
    assert models == ["smolvla_1cam", "smolvla_2cam", "act", "xvla"]

    suite = train_models.run_training_suite(
        models,
        data_root,
        tmp_path / "suite_out",
        val_root=tmp_path / "pick-val",
        steps=500,
        device="cpu",
        quantize_xvla_bits=4,
        dry_run=True,
    )
    assert suite["dataset_sha256"] == "deadbeef1234"
    assert len(suite["models"]) == 4
    assert (tmp_path / "suite_out" / "suite_train_summary.json").is_file()
    md = (tmp_path / "suite_out" / "suite_train_summary.md").read_text(encoding="utf-8")
    for m in models:
        assert f"`{m}`" in md
        assert (tmp_path / "suite_out" / m / "train_summary.json").is_file()
    xvla_entry = next(m for m in suite["models"] if m["model_name"] == "xvla")
    assert xvla_entry["quantization_handoff"]["bits"] == 4
    assert xvla_entry["quantization_handoff"]["dry_run"] is True


# --------------------------------------------------------------------------- ACT class-conditioned helper


def _make_synthetic_lerobot_dataset(root: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)

    states = [[0.1 * i] * 6 + [0.2] for i in range(6)]
    actions = [[0.1 * i + 0.05] * 6 + [0.8] for i in range(6)]
    ep_idx = [0, 0, 0, 1, 1, 1]
    frame_idx = [0, 1, 2, 0, 1, 2]
    glob_idx = list(range(6))
    ts = [f / 10.0 for f in frame_idx]

    data_table = pa.table({
        "observation.state": pa.array(states, type=pa.list_(pa.float32(), 7)),
        "action": pa.array(actions, type=pa.list_(pa.float32(), 7)),
        "observation.images.base": pa.array([b"base"] * 6, type=pa.binary()),
        "observation.images.wrist": pa.array([b"wrist"] * 6, type=pa.binary()),
        "episode_index": pa.array(ep_idx, type=pa.int64()),
        "frame_index": pa.array(frame_idx, type=pa.int64()),
        "index": pa.array(glob_idx, type=pa.int64()),
        "timestamp": pa.array(ts, type=pa.float32()),
    })
    pq.write_table(data_table, root / "data" / "chunk-000" / "file-000.parquet")

    ep_table = pa.table({
        "episode_index": pa.array([0, 1], type=pa.int64()),
        "dataset_from_index": pa.array([0, 3], type=pa.int64()),
        "dataset_to_index": pa.array([3, 6], type=pa.int64()),
        "stats/observation.state/mean": pa.array([[0.1] * 7, [0.4] * 7], type=pa.list_(pa.float64())),
        "stats/observation.state/min": pa.array([[0.0] * 7, [0.3] * 7], type=pa.list_(pa.float64())),
        "stats/observation.state/max": pa.array([[0.2] * 7, [0.5] * 7], type=pa.list_(pa.float64())),
        "stats/observation.state/std": pa.array([[0.05] * 7, [0.05] * 7], type=pa.list_(pa.float64())),
        "stats/observation.state/count": pa.array([[3], [3]], type=pa.list_(pa.int64())),
        "stats/observation.images.base/mean": pa.array([[0.5, 0.5, 0.5]] * 2, type=pa.list_(pa.float64())),
    })
    pq.write_table(ep_table, root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    info = {
        "fps": 10,
        "robot_type": "numbat_mycobot280",
        "features": {
            "observation.state": {
                "dtype": "float32",
                "shape": [7],
                "names": [f"joint{i}" for i in range(1, 7)] + ["gripper"],
            },
            "action": {
                "dtype": "float32",
                "shape": [7],
                "names": [f"joint{i}" for i in range(1, 7)] + ["gripper"],
            },
            "observation.images.base": {"dtype": "image", "shape": [480, 640, 3], "names": ["height", "width", "channels"]},
            "observation.images.wrist": {"dtype": "image", "shape": [480, 640, 3], "names": ["height", "width", "channels"]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    stats = {
        "observation.state": {"min": [0.0] * 7, "max": [0.5] * 7, "mean": [0.25] * 7, "std": [0.1] * 7, "count": [6]},
        "action": {"min": [0.0] * 7, "max": [0.8] * 7, "mean": [0.3] * 7, "std": [0.1] * 7, "count": [6]},
        "observation.images.base": {"min": [0.0] * 3, "max": [1.0] * 3, "mean": [0.5] * 3, "std": [0.2] * 3, "count": [6]},
        "observation.images.wrist": {"min": [0.0] * 3, "max": [1.0] * 3, "mean": [0.5] * 3, "std": [0.2] * 3, "count": [6]},
    }
    (root / "meta" / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    provenance = [
        {"episode_index": 0, "source_episode": "episode-000", "metadata": {"class_id": "glue_stick", "specimen_id": "glue_stick_01", "instruction": "pick up the glue stick"}},
        {"episode_index": 1, "source_episode": "episode-001", "metadata": {"class_id": "small_block", "specimen_id": "small_block_01", "instruction": "pick up the small block"}},
    ]
    (root / "numbat-episodes.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def test_prepare_class_conditioned_dataset_for_act(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    src = tmp_path / "src_ds"
    dst = tmp_path / "act_ds"
    _make_synthetic_lerobot_dataset(src)

    report = train_models.prepare_class_conditioned_dataset(
        src,
        dst,
        ["glue_stick", "small_block"],
        keep_cameras=("wrist",),
    )
    assert report["base_state_dim"] == 7
    assert report["state_dim"] == 9
    assert report["action_dim"] == 7
    assert report["cameras"] == ["observation.images.wrist"]

    # Check parquet columns and values
    table = pq.read_table(dst / "data" / "chunk-000" / "file-000.parquet")
    assert table.schema.field("observation.state").type == pa.list_(pa.float32(), 9)
    assert table.schema.field("action").type == pa.list_(pa.float32(), 7)
    assert "observation.images.wrist" in table.column_names
    assert "observation.images.base" not in table.column_names

    states = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32)
    actions = np.asarray(table.column("action").to_pylist(), dtype=np.float32)
    assert states.shape == (6, 9)
    assert actions.shape == (6, 7)
    np.testing.assert_allclose(states[:3, 7:], np.tile([1.0, 0.0], (3, 1)))
    np.testing.assert_allclose(states[3:, 7:], np.tile([0.0, 1.0], (3, 1)))

    # Check metadata & stats updated cleanly and provenance kept intact
    info = json.loads((dst / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["features"]["observation.state"]["shape"] == [9]
    assert info["features"]["observation.state"]["names"][-2:] == ["class.glue_stick", "class.small_block"]
    assert info["features"]["action"]["shape"] == [7]
    assert "observation.images.base" not in info["features"]

    stats = json.loads((dst / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert len(stats["observation.state"]["mean"]) == 9
    assert "observation.images.base" not in stats

    ep_tbl = pq.read_table(dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    assert "stats/observation.images.base/mean" not in ep_tbl.column_names
    assert len(ep_tbl.column("stats/observation.state/mean").to_pylist()[0]) == 9

    assert (dst / "numbat-episodes.json").read_text(encoding="utf-8") == (src / "numbat-episodes.json").read_text(encoding="utf-8")
    cond_meta = json.loads((dst / "numbat-class-conditioning.json").read_text(encoding="utf-8"))
    assert cond_meta["class_names"] == ["glue_stick", "small_block"]

    # Unknown class must raise cleanly and leave no partial destination
    bad_dst = tmp_path / "act_bad"
    with pytest.raises(ValueError, match="not in class_names"):
        train_models.prepare_class_conditioned_dataset(src, bad_dst, ["screwdriver"])
    assert not bad_dst.exists()


# --------------------------------------------------------------------------- eval_offline.py


def test_compute_action_metrics_overall_horizons_and_groups():
    # 4 samples, 50-step chunks, 7-D action (6 joints rad + 1 gripper [0, 1])
    target = np.zeros((4, 50, 7), dtype=np.float64)
    target[:, :, 6] = 0.0  # closed gripper
    target[2:, :, 6] = 1.0  # open gripper for small_block

    pred = target.copy()
    # Sample 0 & 1 (glue_stick): joint error = 0.1 rad across all joints, gripper = 0.1 (matches <0.5)
    pred[0:2, :, :6] += 0.1
    pred[0:2, :, 6] = 0.1
    # Sample 2 & 3 (small_block): joint error grows with horizon step
    for h in range(50):
        pred[2:4, h, :6] += 0.02 * (h + 1)
    # Flip sample 3 gripper to 0.2 (wrong side of 0.5 threshold)
    pred[2, :, 6] = 0.9
    pred[3, :, 6] = 0.2

    meta_rows = [
        {"class_id": "glue_stick", "specimen_id": "glue_stick_03"},
        {"class_id": "glue_stick", "specimen_id": "glue_stick_03"},
        {"class_id": "small_block", "specimen_id": "small_block_03"},
        {"class_id": "small_block", "specimen_id": "small_block_04"},
    ]

    metrics = eval_offline.compute_action_metrics(pred, target, meta_rows=meta_rows, fps=10.0)
    assert metrics["finite_all"] is True
    assert metrics["non_finite_pred_count"] == 0

    # Check glue_stick group exact values
    gs = metrics["by_class"]["glue_stick"]
    assert gs["num_samples"] == 2
    assert gs["joint_rmse_rad"] == pytest.approx(0.1, abs=1e-6)
    assert gs["joint_rmse_deg"] == pytest.approx(math.degrees(0.1), abs=1e-5)
    assert gs["joint_mae_deg"] == pytest.approx(math.degrees(0.1), abs=1e-5)
    assert gs["joint_max_abs_deg"] == pytest.approx(math.degrees(0.1), abs=1e-5)
    assert gs["gripper_mae"] == pytest.approx(0.1, abs=1e-6)
    assert gs["gripper_rmse"] == pytest.approx(0.1, abs=1e-6)
    assert gs["gripper_binary_acc"] == pytest.approx(1.0)

    # Check overall gripper binary acc: 3 of 4 samples match threshold 0.5 -> 0.75
    assert metrics["overall"]["gripper_binary_acc"] == pytest.approx(0.75)

    # Check horizons (0, 9, 24, 49 -> 0.1 s, 1.0 s, 2.5 s, 5.0 s)
    assert set(metrics["by_horizon"].keys()) == {"step_0", "step_9", "step_24", "step_49"}
    assert metrics["by_horizon"]["step_0"]["time_s"] == pytest.approx(0.1)
    assert metrics["by_horizon"]["step_9"]["time_s"] == pytest.approx(1.0)
    assert metrics["by_horizon"]["step_24"]["time_s"] == pytest.approx(2.5)
    assert metrics["by_horizon"]["step_49"]["time_s"] == pytest.approx(5.0)
    assert metrics["by_horizon"]["step_49"]["joint_rmse_deg"] > metrics["by_horizon"]["step_0"]["joint_rmse_deg"]

    # Check specimen grouping
    assert set(metrics["by_specimen"].keys()) == {"glue_stick_03", "small_block_03", "small_block_04"}
    assert metrics["by_specimen"]["small_block_03"]["gripper_binary_acc"] == pytest.approx(1.0)
    assert metrics["by_specimen"]["small_block_04"]["gripper_binary_acc"] == pytest.approx(0.0)

    md = eval_offline.render_eval_markdown(metrics)
    assert "PASS" in md
    assert "`glue_stick`" in md
    assert "`small_block_04`" in md


def test_compute_action_metrics_detects_nan_and_inf():
    target = np.zeros((2, 10, 7), dtype=np.float64)
    pred = np.zeros((2, 10, 7), dtype=np.float64)
    pred[0, 3, 2] = np.nan
    pred[1, 7, 6] = np.inf

    metrics = eval_offline.compute_action_metrics(pred, target)
    assert metrics["finite_all"] is False
    assert metrics["non_finite_pred_count"] == 2
    # Must remain strictly JSON-compliant (no bare NaN/Infinity tokens)
    serialized = json.dumps(metrics, allow_nan=False)
    assert '"finite_all": false' in serialized
    assert "FAIL" in eval_offline.render_eval_markdown(metrics)


def test_eval_offline_map_observation_for_policy():
    item = {
        "observation.state": np.zeros(7, dtype=np.float32),
        "observation.images.base": np.full((3, 8, 8), 0.25, dtype=np.float32),
        "observation.images.wrist": np.full((3, 8, 8), 0.75, dtype=np.float32),
        "task": "pick up the glue stick",
    }

    # 1-cam SmolVLA -> wrist mapped to camera1
    b1 = eval_offline.map_observation_for_policy(
        item,
        {"observation.state": {"shape": [7]}, "observation.images.camera1": {"shape": [3, 8, 8]}},
        empty_cameras=2,
    )
    assert list(k for k in b1 if k.startswith("observation.images.")) == ["observation.images.camera1"]
    np.testing.assert_allclose(b1["observation.images.camera1"], item["observation.images.wrist"])

    # 2-cam SmolVLA -> base -> camera1, wrist -> camera2
    b2 = eval_offline.map_observation_for_policy(
        item,
        {
            "observation.state": {"shape": [7]},
            "observation.images.camera1": {"shape": [3, 8, 8]},
            "observation.images.camera2": {"shape": [3, 8, 8]},
        },
        empty_cameras=1,
    )
    np.testing.assert_allclose(b2["observation.images.camera1"], item["observation.images.base"])
    np.testing.assert_allclose(b2["observation.images.camera2"], item["observation.images.wrist"])

    # ACT native wrist + class one-hot state expansion (7 -> 9)
    b_act = eval_offline.map_observation_for_policy(
        item,
        {"observation.state": {"shape": [9]}, "observation.images.wrist": {"shape": [3, 8, 8]}},
        episode_meta={"metadata": {"class_id": "small_block"}},
        class_names=["glue_stick", "small_block"],
    )
    assert b_act["observation.state"].shape == (9,)
    np.testing.assert_allclose(b_act["observation.state"][7:], [0.0, 1.0])
    np.testing.assert_allclose(b_act["observation.images.wrist"], item["observation.images.wrist"])

    # X-VLA image / image2
    b_xvla = eval_offline.map_observation_for_policy(
        item,
        {
            "observation.state": {"shape": [7]},
            "observation.images.image": {"shape": [3, 8, 8]},
            "observation.images.image2": {"shape": [3, 8, 8]},
        },
    )
    np.testing.assert_allclose(b_xvla["observation.images.image"], item["observation.images.base"])
    np.testing.assert_allclose(b_xvla["observation.images.image2"], item["observation.images.wrist"])


# --------------------------------------------------------------------------- prompt_probe.py


def test_prompt_probe_stack_alignment_and_ranking(tmp_path):
    objects_cfg = prompt_probe.load_objects_yaml()

    gs_exact = prompt_probe.score_stack_alignment("pick up the glue stick", "glue_stick", objects_cfg)
    assert gs_exact["exact_pick_instruction_match"] is True
    assert gs_exact["matches_parser_synonym"] is True
    assert gs_exact["requires_config_change"] is False
    assert gs_exact["alignment_score"] == 1.0

    gs_grab = prompt_probe.score_stack_alignment("grab the glue stick", "glue_stick", objects_cfg)
    assert gs_grab["exact_pick_instruction_match"] is False
    assert gs_grab["matches_parser_synonym"] is True
    assert gs_grab["requires_config_change"] is True
    assert 0.5 <= gs_grab["alignment_score"] < 1.0

    sb_exact = prompt_probe.score_stack_alignment("pick up the small block", "small_block", objects_cfg)
    assert sb_exact["exact_pick_instruction_match"] is True
    assert sb_exact["matches_parser_synonym"] is True
    assert sb_exact["requires_config_change"] is False
    assert sb_exact["alignment_score"] == 1.0

    sb_block = prompt_probe.score_stack_alignment("pick up the block", "small_block", objects_cfg)
    assert sb_block["exact_pick_instruction_match"] is False
    assert sb_block["matches_parser_synonym"] is True
    assert sb_block["requires_config_change"] is True

    sb_cube = prompt_probe.score_stack_alignment("pick up the cube", "small_block", objects_cfg)
    assert sb_cube["exact_pick_instruction_match"] is False
    assert sb_cube["matches_parser_synonym"] is False
    assert sb_cube["requires_config_change"] is True
    assert sb_cube["alignment_score"] < sb_block["alignment_score"]

    collision = prompt_probe.score_stack_alignment("pick up the eraser", "glue_stick", objects_cfg)
    assert collision["matches_other_class"] == "eraser"
    assert collision["alignment_score"] == 0.0

    # End-to-end offline probe (--no-model)
    report = prompt_probe.run_prompt_probe(tmp_path / "probe", use_model=False)
    assert (tmp_path / "probe" / "prompt_probe.json").is_file()
    assert (tmp_path / "probe" / "prompt_probe.md").is_file()
    rec = report["recommendation"]
    assert rec["glue_prompt"] == "pick up the glue stick"
    assert rec["block_prompt"] == "pick up the small block"
    assert rec["zero_config_changes"] is True


def test_prompt_probe_tokenization_helper():
    class MockTokenizer:
        def __call__(self, text: str, add_special_tokens: bool = False):
            # Split "gluestick" / "wooden" into 2 subwords, keep simple words as 1 token
            toks = []
            for word in text.split():
                if word in ("wooden", "gluestick"):
                    toks.extend([10, 11])
                else:
                    toks.append(abs(hash(word)) % 1000 + 20)
            return {"input_ids": toks}

        def convert_ids_to_tokens(self, ids):
            return [f"tok_{i}" for i in ids]

    tok_report = prompt_probe.analyze_tokenization(
        ["pick up the small block", "pick up the wooden cube"],
        MockTokenizer(),
    )
    assert tok_report["pick up the small block"]["fragmented_words"] == {}
    assert tok_report["pick up the small block"]["subword_ratio"] == 1.0
    assert tok_report["pick up the wooden cube"]["fragmented_words"] == {"wooden": 2}
    assert tok_report["pick up the wooden cube"]["subword_ratio"] > 1.0


# --------------------------------------------------------------------------- export_check.py


def test_export_check_feature_mapping_and_repo_detection(tmp_path):
    pytest.importorskip("torch")
    import export_check  # noqa: E402

    # 1. Auto-detect Numbat vs public dry-run repo_id
    numbat_ds = tmp_path / "numbat_ds"
    (numbat_ds / "meta").mkdir(parents=True)
    (numbat_ds / "meta" / "info.json").write_text(
        json.dumps({
            "robot_type": "numbat_mycobot280",
            "features": {
                "observation.images.base": {"dtype": "image", "shape": [480, 640, 3]},
                "observation.images.wrist": {"dtype": "image", "shape": [480, 640, 3]},
            },
        }),
        encoding="utf-8",
    )
    assert export_check.detect_dataset_repo_id(numbat_ds) == "numbat/local-demonstrations"
    assert export_check.detect_dataset_repo_id(numbat_ds, "custom/repo") == "custom/repo"

    public_ds = tmp_path / "public_ds"
    (public_ds / "meta").mkdir(parents=True)
    (public_ds / "meta" / "info.json").write_text(
        json.dumps({"features": {"observation.images.front": {"dtype": "video", "shape": [240, 424, 3]}}}),
        encoding="utf-8",
    )
    assert export_check.detect_dataset_repo_id(public_ds) == "isYes/mycobot280-pick-place"

    # 2. Public front camera -> camera1 (backward compatibility)
    pub_item = {
        "observation.state": np.zeros(7, dtype=np.float32),
        "task": "pick",
        "observation.images.front": np.ones((3, 8, 8), dtype=np.float32),
    }
    pub_batch = export_check.map_dataset_item_to_batch(
        pub_item,
        {"observation.state": {}, "observation.images.camera1": {}},
    )
    assert "observation.images.camera1" in pub_batch
    np.testing.assert_allclose(pub_batch["observation.images.camera1"], pub_item["observation.images.front"])

    # 3. Numbat 1-cam SmolVLA (camera1 <- wrist)
    numbat_item = {
        "observation.state": np.zeros(7, dtype=np.float32),
        "task": "pick up the glue stick",
        "observation.images.base": np.full((3, 8, 8), 0.2, dtype=np.float32),
        "observation.images.wrist": np.full((3, 8, 8), 0.8, dtype=np.float32),
    }
    b_1cam = export_check.map_dataset_item_to_batch(
        numbat_item,
        {"observation.state": {}, "observation.images.camera1": {}},
    )
    assert sorted(k for k in b_1cam if k.startswith("observation.images.")) == ["observation.images.camera1"]
    np.testing.assert_allclose(b_1cam["observation.images.camera1"], numbat_item["observation.images.wrist"])

    # 4. Numbat 2-cam SmolVLA (camera1 <- base, camera2 <- wrist)
    b_2cam = export_check.map_dataset_item_to_batch(
        numbat_item,
        {"observation.state": {}, "observation.images.camera1": {}, "observation.images.camera2": {}},
    )
    np.testing.assert_allclose(b_2cam["observation.images.camera1"], numbat_item["observation.images.base"])
    np.testing.assert_allclose(b_2cam["observation.images.camera2"], numbat_item["observation.images.wrist"])

    # 5. Incompatible empty camera set fails loudly with clear KeyError
    with pytest.raises(KeyError, match="Could not map dataset cameras"):
        export_check.map_dataset_item_to_batch(
            {"observation.state": np.zeros(7), "task": "pick"},
            {"observation.state": {}, "observation.images.camera1": {}},
        )
