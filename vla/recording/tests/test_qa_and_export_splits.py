"""Unit and integration tests for dataset QA, shorthand resolution, split-safe export, and LeRobot loading."""
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


qa_demos = _load_module("numbat_recording_qa_demos", ROOT / "vla/recording/qa_demos.py")
export_mod = _load_module("numbat_recording_export_splits", ROOT / "vla/recording/export.py")


def _write_kinesthetic_episode(
    raw_root: Path,
    name: str,
    *,
    class_id: str,
    specimen_id: str,
    split: str,
    instruction: str,
    n_frames: int = 10,
    fps: int = 10,
    leading_idle: int = 0,
    freeze_camera: str | None = None,
    joint1_override_rad: float | None = None,
    gripper_range: tuple[float, float] = (0.95, 0.05),
    exportable: bool = True,
    image_size: tuple[int, int] = (24, 18),
) -> Path:
    ep_dir = raw_root / name
    ep_dir.mkdir(parents=True, exist_ok=True)
    w, h = image_size

    states = []
    start_q = [0.1, -0.25, -0.9, -0.2, 0.05, -1.8]
    g_start, g_end = gripper_range
    for i in range(n_frames):
        if i <= leading_idle:
            q = list(start_q)
            g = g_start
        else:
            step = (i - leading_idle) / max(1, n_frames - 1 - leading_idle)
            q = [
                start_q[0] + 0.35 * step,
                start_q[1] - 0.30 * step,
                start_q[2] + 0.25 * step,
                start_q[3] - 0.25 * step,
                start_q[4] + 0.15 * step,
                start_q[5] + 0.40 * step,
            ]
            g = g_start + (g_end - g_start) * step
        if joint1_override_rad is not None and i == n_frames - 1:
            q[0] = joint1_override_rad
        states.append(q + [max(0.0, min(1.0, g))])

    rows = []
    for i, s7 in enumerate(states):
        next_s7 = states[i + 1] if i + 1 < n_frames else s7
        for cam in ("base", "wrist"):
            val = 80 if freeze_camera == cam else int((25 + i * 21 + (0 if cam == "base" else 70)) % 256)
            arr = np.full((h, w, 3), val, dtype=np.uint8)
            if freeze_camera != cam:
                arr[:, : max(1, (i * 2) % w), 0] = (val + 90) % 256
            Image.fromarray(arr, mode="RGB").save(ep_dir / f"{cam}_{i:06d}.jpg", format="JPEG", quality=95)
        rows.append({
            "frame_index": i,
            "timestamp": round(i / fps, 6),
            "observation.state": [round(v, 6) for v in s7],
            "action": [round(v, 6) for v in next_s7],
            "base": f"base_{i:06d}.jpg",
            "wrist": f"wrist_{i:06d}.jpg",
        })

    episode = {
        "schema_version": 1,
        "exportable": exportable,
        "fps": fps,
        "joint_names": [f"joint{j}" for j in range(1, 7)],
        "units": {"positions": "rad", "gripper": "normalized_open_0_to_1"},
        "frames_recorded": n_frames,
        "scheduled_slots": n_frames,
        "dropped_frames": 0,
        "motion_failures": 0,
        "metadata": {
            "instruction": instruction,
            "class_id": class_id,
            "box_id": "box 4" if class_id in ("cube", "small_block") else "box 3",
            "specimen_id": specimen_id,
            "position_cell": "kinesthetic",
            "session_id": "test-session",
            "distractor": False,
            "episode_id": f"ep-{name}",
            "split": split,
            "task_type": "pick",
            "collection_method": "kinesthetic_hybrid",
        },
        "frames": rows,
    }
    (ep_dir / "episode.json").write_text(json.dumps(episode, indent=2) + "\n", encoding="utf-8")
    return ep_dir


def test_shorthand_and_registry_specimen_resolution():
    # Direct registry IDs
    gs_train = qa_demos.resolve_specimen("glue_stick", "glue_stick_01")
    assert gs_train["match_kind"] == "registry_id"
    assert gs_train["matched_ids"] == ["glue_stick_01"]
    assert gs_train["matched_splits"] == ["train"]
    assert not gs_train["definite_test_specimen"]
    assert not gs_train["ambiguous_with_test"]

    gs_test = qa_demos.resolve_specimen("glue_stick", "glue_stick_02")
    assert gs_test["match_kind"] == "registry_id"
    assert gs_test["matched_ids"] == ["glue_stick_02"]
    assert gs_test["definite_test_specimen"] is True
    assert gs_test["ambiguous_with_test"] is False

    # Shorthand glue_stick big / small
    gs_big = qa_demos.resolve_specimen("glue_stick", "big")
    assert gs_big["match_kind"] == "shorthand"
    assert set(gs_big["matched_ids"]) == {"glue_stick_01", "glue_stick_03"}
    assert gs_big["definite_test_specimen"] is False
    assert gs_big["ambiguous_with_test"] is False

    gs_small = qa_demos.resolve_specimen("glue_stick", "small")
    assert gs_small["match_kind"] == "shorthand"
    assert set(gs_small["matched_ids"]) == {"glue_stick_02", "glue_stick_04"}
    assert gs_small["definite_test_specimen"] is False
    assert gs_small["ambiguous_with_test"] is True
    assert "glue_stick_02" in gs_small["warning"] and "glue_stick_04" in gs_small["warning"]

    # Shorthand cube (alias -> small_block): purple / cyan / wood / green
    cube_purple = qa_demos.resolve_specimen("cube", "purple")
    assert cube_purple["canonical_class"] == "small_block"
    assert cube_purple["matched_ids"] == ["small_block_04"]
    assert cube_purple["definite_test_specimen"] is True
    assert cube_purple["ambiguous_with_test"] is False

    cube_cyan = qa_demos.resolve_specimen("cube", "cyan")
    assert cube_cyan["canonical_class"] == "small_block"
    assert cube_cyan["matched_ids"] == ["small_block_03"]
    assert cube_cyan["matched_splits"] == ["val"]
    assert cube_cyan["definite_test_specimen"] is False
    assert cube_cyan["ambiguous_with_test"] is False

    cube_wood = qa_demos.resolve_specimen("cube", "wood")
    assert cube_wood["canonical_class"] == "small_block"
    assert set(cube_wood["matched_ids"]) == {"small_block_01", "small_block_05", "small_block_06"}
    assert cube_wood["definite_test_specimen"] is False
    assert cube_wood["ambiguous_with_test"] is True
    assert "small_block_06" in cube_wood["warning"]

    cube_green = qa_demos.resolve_specimen("small_block", "green")
    assert cube_green["matched_ids"] == ["small_block_02"]
    assert cube_green["definite_test_specimen"] is False
    assert cube_green["ambiguous_with_test"] is False

    # Shorthand eraser & screwdriver
    eraser_pink = qa_demos.resolve_specimen("eraser", "pink")
    assert eraser_pink["matched_ids"] == ["eraser_03"]
    assert eraser_pink["definite_test_specimen"] is True

    sd_big = qa_demos.resolve_specimen("screwdriver", "big")
    assert set(sd_big["matched_ids"]) == {"screwdriver_02", "screwdriver_04"}
    assert sd_big["ambiguous_with_test"] is True
    assert sd_big["definite_test_specimen"] is False

    sd_small = qa_demos.resolve_specimen("screwdriver", "small")
    assert set(sd_small["matched_ids"]) == {"screwdriver_01", "screwdriver_03"}
    assert sd_small["ambiguous_with_test"] is False
    assert sd_small["definite_test_specimen"] is False


def test_instruction_and_class_canonicalization():
    assert qa_demos.CLASS_ALIASES == {"cube": "small_block"}
    assert qa_demos.canonical_class_name("cube") == "small_block"
    assert qa_demos.canonical_class_name("glue_stick") == "glue_stick"
    assert qa_demos.canonical_instruction("cube", "pick") == "pick up the small block"
    assert qa_demos.canonical_instruction("cube", "place") == "put the small block in box 4"
    assert qa_demos.canonical_instruction("glue_stick", "pick") == "pick up the glue stick"
    assert qa_demos.canonical_instruction("screwdriver", "place") == "put the screwdriver in box 1"
    assert qa_demos.canonical_instruction("mock_class", "pick", fallback="fallback text") == "fallback text"


def test_audit_detects_leakage_freeze_limits_motion_and_markdown(tmp_path):
    raw = tmp_path / "raw"
    # 1. Definite test specimen (purple cube) + cube instruction mismatch
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-120001-00000001",
        class_id="cube",
        specimen_id="purple",
        split="train",
        instruction="pick up the cube",
    )
    # 2. Definite test specimen (pink eraser)
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-120002-00000002",
        class_id="eraser",
        specimen_id="pink",
        split="val",
        instruction="pick up the eraser",
    )
    # 3 & 4. Same exact registry specimen ID in both train and val
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-120003-00000003",
        class_id="glue_stick",
        specimen_id="glue_stick_01",
        split="train",
        instruction="pick up the glue stick",
    )
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-120004-00000004",
        class_id="glue_stick",
        specimen_id="glue_stick_01",
        split="val",
        instruction="pick up the glue stick",
    )
    # 5. Ambiguous shorthand + frozen wrist camera + leading idle + joint limit violation + gripper never closed
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-120005-00000005",
        class_id="glue_stick",
        specimen_id="small",
        split="train",
        instruction="pick up the glue stick",
        n_frames=12,
        leading_idle=4,
        freeze_camera="wrist",
        joint1_override_rad=math.radians(172.0),  # J1 limit is +-165 deg
        gripper_range=(0.95, 0.85),  # never closed < 0.5
    )
    # 6. Invalid unexportable episode
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-120006-00000006",
        class_id="screwdriver",
        specimen_id="screwdriver_01",
        split="train",
        instruction="pick up the screwdriver",
        exportable=False,
    )

    report = qa_demos.audit_raw_episodes(raw)
    assert report["total_episodes"] == 6
    assert report["exportable_episodes"] == 5
    assert len(report["invalid_episodes"]) == 1
    assert report["invalid_episodes"][0]["episode"] == "episode-20261212-120006-00000006"

    # Instruction mismatch caught for cube
    assert len(report["instruction_mismatches"]) == 1
    mismatch = report["instruction_mismatches"][0]
    assert mismatch["raw_instruction"] == "pick up the cube"
    assert mismatch["canonical_instruction"] == "pick up the small block"

    # Leakage issues: 2 definite test specimens, 1 train/val overlap, 1 ambiguous shorthand warning
    kinds = [item["kind"] for item in report["leakage_issues"]]
    assert kinds.count("definite_test_specimen") == 2
    assert kinds.count("train_val_specimen_overlap") == 1
    assert kinds.count("ambiguous_test_shorthand") == 1

    # Frozen camera caught on wrist only for episode 5
    assert len(report["camera_freeze_issues"]) == 1
    freeze = report["camera_freeze_issues"][0]
    assert freeze["episode"] == "episode-20261212-120005-00000005"
    assert freeze["camera"] == "wrist"
    assert freeze["frozen_ratio"] == 1.0

    # Joint limit violation caught on joint1
    assert any(
        v["episode"] == "episode-20261212-120005-00000005" and v["joint_index"] == 0
        for v in report["joint_limit_violations"]
    )

    # Motion & gripper checks
    idle_map = {e["episode"]: e["leading_idle_frames"] for e in report["motion_checks"]["episodes_with_leading_idle"]}
    assert idle_map["episode-20261212-120005-00000005"] == 4
    grip_issues = report["motion_checks"]["gripper_range_issues"]
    assert len(grip_issues) == 1
    assert grip_issues[0]["episode"] == "episode-20261212-120005-00000005"
    assert grip_issues[0]["never_closed"] is True
    assert grip_issues[0]["never_opened"] is False

    md = qa_demos.format_qa_markdown(report)
    assert "# Dataset QA Report" in md
    assert report["dataset_sha256"] in md
    assert "definite_test_specimen" in md
    assert "pick up the small block" in md
    assert "Camera Freeze Issues" in md
    assert "Joint Limit Violations" in md


def test_leading_idle_trimming_reindexes_and_preserves_minimum_two_frames(tmp_path):
    raw = tmp_path / "raw"
    # Episode with 4 leading idle frames + 9 active frames = 13 frames -> trims 4 -> 9 frames left.
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-120010-00000010",
        class_id="glue_stick",
        specimen_id="glue_stick_01",
        split="train",
        instruction="pick up the glue stick",
        n_frames=13,
        leading_idle=4,
    )
    # Episode with ALL frames motionless (5 frames) -> keeps at least 2 frames (trims 3).
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-120011-00000011",
        class_id="eraser",
        specimen_id="eraser_01",
        split="train",
        instruction="pick up the eraser",
        n_frames=5,
        leading_idle=5,
        gripper_range=(0.9, 0.9),
    )

    out = tmp_path / "trimmed_ds"
    report = export_mod.export(raw, out, trim_idle_rad=0.005)
    assert report["episodes"] == 2
    assert report["frames"] == 9 + 2
    assert report["trimmed_frames_total"] == 4 + 3

    provenance = json.loads((out / "numbat-episodes.json").read_text(encoding="utf-8"))
    assert provenance[0]["frames_recorded"] == 9
    assert provenance[0]["trimmed_leading_frames"] == 4
    assert [r["frame_index"] for r in provenance[0]["frames"]] == list(range(9))
    assert [r["timestamp"] for r in provenance[0]["frames"]] == [round(i / 10, 6) for i in range(9)]

    assert provenance[1]["frames_recorded"] == 2
    assert provenance[1]["trimmed_leading_frames"] == 3
    assert [r["frame_index"] for r in provenance[1]["frames"]] == [0, 1]
    assert [r["timestamp"] for r in provenance[1]["frames"]] == [0.0, 0.1]

    manifest = json.loads((out / "numbat-manifest.json").read_text(encoding="utf-8"))
    assert manifest["trimmed_frames_total"] == 7
    assert manifest["trim_idle_rad"] == 0.005


def test_split_safe_export_2cam_and_1cam_wrist_only_load_in_lerobot(tmp_path):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from torch.utils.data import DataLoader

    raw = tmp_path / "synth_raw"
    synth = qa_demos.generate_synthetic_kinesthetic_dataset(
        raw,
        episodes_per_class_train=1,
        episodes_per_class_val=1,
        frames_per_episode=10,
        image_size=(32, 24),
        seed=7,
        include_cube_alias=True,
    )
    assert synth["episodes_created"] == 8

    # Clean synthetic fixture should pass all QA checks except the intentional cube alias mismatch.
    clean_audit = qa_demos.audit_raw_episodes(raw)
    assert clean_audit["exportable_episodes"] == 8
    assert clean_audit["invalid_episodes"] == []
    assert clean_audit["leakage_issues"] == []
    assert clean_audit["camera_freeze_issues"] == []
    assert clean_audit["joint_limit_violations"] == []
    assert clean_audit["motion_checks"]["gripper_range_issues"] == []
    assert clean_audit["motion_checks"]["total_leading_idle_frames"] == 0
    assert len(clean_audit["instruction_mismatches"]) == 2

    # Inject definite test specimens into both train and val to verify exclude_test_specimens=True blocks them.
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-130001-deadbeef",
        class_id="cube",
        specimen_id="purple",
        split="train",
        instruction="pick up the cube",
        n_frames=10,
        image_size=(32, 24),
    )
    _write_kinesthetic_episode(
        raw,
        "episode-20261212-130002-feedface",
        class_id="glue_stick",
        specimen_id="glue_stick_02",
        split="val",
        instruction="pick up the glue stick",
        n_frames=10,
        image_size=(32, 24),
    )

    # 2-camera split-safe export
    out_2cam = tmp_path / "exported_2cam"
    summary_2cam = export_mod.export_train_val_splits(
        raw,
        out_2cam,
        cameras=("base", "wrist"),
        normalize_instructions=True,
        exclude_test_specimens=True,
    )
    assert (out_2cam / "qa_report.json").is_file()
    assert (out_2cam / "qa_report.md").is_file()
    assert set(summary_2cam["splits"].keys()) == {"train", "val"}

    for split_name in ("train", "val"):
        split_report = summary_2cam["splits"][split_name]
        assert split_report["episodes"] == 4
        assert split_report["frames"] == 40
        assert split_report["excluded_episodes"] == 1

        manifest = json.loads((out_2cam / split_name / "numbat-manifest.json").read_text(encoding="utf-8"))
        assert manifest["cameras"] == ["base", "wrist"]
        assert manifest["splits"] == [split_name]
        assert manifest["normalize_instructions"] is True
        assert "pick up the small block" in manifest["instructions"]
        assert "pick up the cube" not in manifest["instructions"]
        assert "small_block" in manifest["counts_by_class"]
        assert "cube" not in manifest["counts_by_class"]
        assert len(manifest["excluded_episodes"]) == 1

        cfg = TrainPipelineConfig(
            dataset=DatasetConfig(repo_id=split_report["repo_id"], root=str(out_2cam / split_name)),
            policy=SmolVLAConfig(device="cpu", push_to_hub=False),
        )
        ds = make_dataset(cfg)
        assert len(ds) == 40
        batch = next(iter(DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)))
        assert tuple(batch["observation.images.base"].shape) == (2, 1, 3, 24, 32)
        assert tuple(batch["observation.images.wrist"].shape) == (2, 1, 3, 24, 32)
        assert batch["action"].shape[-1] == 7
        tasks = {ds[i]["task"] for i in range(0, len(ds), 10)}
        assert "pick up the small block" in tasks
        assert "pick up the cube" not in tasks

    # 1-camera wrist-only split-safe export
    out_1cam = tmp_path / "exported_1cam"
    summary_1cam = export_mod.export_train_val_splits(
        raw,
        out_1cam,
        cameras=("wrist",),
        normalize_instructions=True,
        exclude_test_specimens=True,
    )
    train_1cam_report = summary_1cam["splits"]["train"]
    assert train_1cam_report["episodes"] == 4
    assert train_1cam_report["cameras"] == ["wrist"]
    assert train_1cam_report["dataset_sha256"] != summary_2cam["splits"]["train"]["dataset_sha256"]

    cfg_1cam = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id=train_1cam_report["repo_id"], root=str(out_1cam / "train")),
        policy=SmolVLAConfig(device="cpu", push_to_hub=False),
    )
    ds_1cam = make_dataset(cfg_1cam)
    assert "observation.images.wrist" in ds_1cam.meta.features
    assert "observation.images.base" not in ds_1cam.meta.features
    batch_1cam = next(iter(DataLoader(ds_1cam, batch_size=2, shuffle=False, num_workers=0)))
    assert tuple(batch_1cam["observation.images.wrist"].shape) == (2, 1, 3, 24, 32)
    assert "observation.images.base" not in batch_1cam

    # Invalid camera validation
    with pytest.raises(ValueError, match="non-empty subset"):
        export_mod.export(raw, tmp_path / "bad_cam_empty", cameras=())
    with pytest.raises(ValueError, match="non-empty subset"):
        export_mod.export(raw, tmp_path / "bad_cam_name", cameras=("overhead",))
    with pytest.raises(ValueError, match="non-empty subset"):
        export_mod.export(raw, tmp_path / "bad_cam_dup", cameras=("wrist", "wrist"))


def test_manifest_sha256_determinism_and_change_sensitivity(tmp_path):
    raw = tmp_path / "raw"
    qa_demos.generate_synthetic_kinesthetic_dataset(
        raw,
        episodes_per_class_train=1,
        episodes_per_class_val=0,
        frames_per_episode=8,
        image_size=(24, 18),
        seed=42,
        include_cube_alias=False,
    )
    audit_1 = qa_demos.audit_raw_episodes(raw)
    audit_2 = qa_demos.audit_raw_episodes(raw)
    assert audit_1["dataset_sha256"] == audit_2["dataset_sha256"]

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    rep_a = export_mod.export(raw, out_a)
    rep_b = export_mod.export(raw, out_b)
    man_a = json.loads((out_a / "numbat-manifest.json").read_text(encoding="utf-8"))
    man_b = json.loads((out_b / "numbat-manifest.json").read_text(encoding="utf-8"))
    assert rep_a["dataset_sha256"] == rep_b["dataset_sha256"] == audit_1["dataset_sha256"]
    assert man_a["dataset_sha256"] == man_b["dataset_sha256"]

    # Mutating one frame image changes the deterministic SHA-256.
    first_ep = sorted(raw.glob("episode-*"))[0]
    img_path = first_ep / "wrist_000000.jpg"
    with Image.open(img_path) as im:
        arr = np.asarray(im.convert("RGB")).copy()
    arr[:4, :4] = (arr[:4, :4].astype(np.int16) + 60) % 256
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(img_path, format="JPEG", quality=92)

    audit_mutated = qa_demos.audit_raw_episodes(raw)
    out_c = tmp_path / "out_c"
    rep_c = export_mod.export(raw, out_c)
    assert audit_mutated["dataset_sha256"] == rep_c["dataset_sha256"]
    assert rep_c["dataset_sha256"] != rep_a["dataset_sha256"]


def test_export_train_val_splits_handles_single_split_and_cli(tmp_path):
    raw = tmp_path / "cli_raw"
    qa_json = tmp_path / "qa.json"
    qa_md = tmp_path / "qa.md"
    rc = qa_demos.main([
        "--generate-synthetic", str(raw),
        "--episodes-per-class-train", "1",
        "--episodes-per-class-val", "0",
        "--frames-per-episode", "8",
        "--seed", "3",
        "--out-json", str(qa_json),
        "--out-md", str(qa_md),
    ])
    assert rc == 0
    assert qa_json.is_file() and qa_md.is_file()

    out_root = tmp_path / "cli_exported"
    export_mod.main([
        "--source", str(raw),
        "--output", str(out_root),
        "--split", "train_val",
        "--cameras", "wrist",
        "--normalize-instructions",
        "--exclude-test-specimens",
    ])
    assert (out_root / "train").is_dir()
    assert not (out_root / "val").exists()
    assert (out_root / "qa_report.json").is_file()
    assert (out_root / "qa_report.md").is_file()
    manifest = json.loads((out_root / "train" / "numbat-manifest.json").read_text(encoding="utf-8"))
    assert manifest["cameras"] == ["wrist"]
    assert manifest["splits"] == ["train"]
    assert manifest["episodes"] == 4
    assert "pick up the small block" in manifest["instructions"]
