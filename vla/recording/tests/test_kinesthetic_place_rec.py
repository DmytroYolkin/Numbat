"""Pure-Python unit tests for vla/recording/kinesthetic_place_rec.py (#62 / #141)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "config"
PLACE_REC_PATH = ROOT / "vla" / "recording" / "kinesthetic_place_rec.py"
QA_DEMOS_PATH = ROOT / "vla" / "recording" / "qa_demos.py"
EXPORT_PATH = ROOT / "vla" / "recording" / "export.py"


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


place_rec = _load_module("numbat_kinesthetic_place_rec", PLACE_REC_PATH)
qa_demos = _load_module("numbat_recording_qa_demos", QA_DEMOS_PATH)


class _MockArm:
    """In-memory mock matching ArmIO interface with smooth joint and gripper motion."""

    def __init__(self, init_deg: list[float], init_grip_0_100: float = 100.0) -> None:
        self.deg = [float(a) for a in init_deg]
        self.grip = float(init_grip_0_100)
        self.target_deg = list(self.deg)
        self.target_grip = float(self.grip)
        self.released = False
        self.commands: list[tuple[str, Any]] = []

    def read_state(self) -> tuple[list[float], float]:
        return list(self.deg), max(0.0, min(1.0, self.grip / 100.0))

    def release(self) -> None:
        self.released = True
        self.commands.append(("release", None))

    def send_angles(self, deg: list[float], speed: int = 45) -> None:
        self.released = False
        self.target_deg = [float(a) for a in deg]
        self.commands.append(("send_angles", (list(self.target_deg), int(speed))))

    def set_gripper(self, val_0_100: int, speed: int = 60) -> None:
        self.target_grip = float(max(0, min(100, val_0_100)))
        self.commands.append(("set_gripper", (int(val_0_100), int(speed))))

    def step(self, dt_s: float, *, joint_rate_deg_s: float = 120.0, grip_rate_s: float = 400.0) -> None:
        if not self.released:
            max_dq = joint_rate_deg_s * dt_s
            for i in range(6):
                diff = self.target_deg[i] - self.deg[i]
                if abs(diff) <= max_dq:
                    self.deg[i] = self.target_deg[i]
                else:
                    self.deg[i] += math.copysign(max_dq, diff)
        max_dg = grip_rate_s * dt_s
        gdiff = self.target_grip - self.grip
        if abs(gdiff) <= max_dg:
            self.grip = self.target_grip
        else:
            self.grip += math.copysign(max_dg, gdiff)


class _MockCams:
    """In-memory camera cache rendering smoothly varying synthetic RGB images."""

    def __init__(self, width: int = 64, height: int = 48) -> None:
        self.width = width
        self.height = height
        self.cache = place_rec.CamCache(connect_ros=False)
        self.lock = self.cache.lock
        self.counts = self.cache.counts
        self._tick = 0
        self.render([0.0] * 6, 1.0, 0.0)

    def render(self, deg: list[float], grip: float, t_s: float) -> None:
        self._tick += 1
        ys = np.linspace(0.0, 1.0, self.height, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, self.width, dtype=np.float32)[None, :]
        phase = 0.45 * self._tick + 0.15 * t_s
        wave = 40.0 * np.sin(2.0 * math.pi * (xs + ys) + phase)
        shift = (deg[0] % 90.0) / 90.0

        base = np.stack([
            80.0 + 70.0 * xs + wave + 20.0 * shift,
            75.0 + 65.0 * ys + 0.7 * wave + 30.0 * grip,
            90.0 + 50.0 * (1.0 - xs) - 0.8 * wave,
        ], axis=-1)
        wrist = np.stack([
            70.0 + 60.0 * ys - wave + 35.0 * grip,
            85.0 + 60.0 * xs + 0.9 * wave,
            75.0 + 55.0 * (1.0 - ys) + 0.6 * wave + 25.0 * shift,
        ], axis=-1)
        self.cache.update_frame("base", np.clip(base, 0.0, 255.0).astype(np.uint8))
        self.cache.update_frame("wrist", np.clip(wrist, 0.0, 255.0).astype(np.uint8))

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return self.cache.snapshot()

    def snapshot_one(self, key: str) -> np.ndarray | None:
        return self.cache.snapshot_one(key)


class _DeterministicClock:
    """Simulated clock advancing mock arm & cameras and triggering 10 Hz captures."""

    def __init__(self, arm: _MockArm, cams: _MockCams) -> None:
        self.arm = arm
        self.cams = cams
        self.now = 0.0
        self.last_capture = -1.0
        self.app: Any = None

    def monotonic(self) -> float:
        return self.now

    def sleep(self, dt_s: float) -> None:
        remaining = float(dt_s)
        while remaining > 1e-9:
            step = min(0.1, remaining)
            self.now += step
            remaining -= step
            self.arm.step(step)
            self.cams.render(self.arm.deg, self.arm.grip / 100.0, self.now)
            if self.app is not None and self.app.state in ("recording", "dropping"):
                if self.now - self.last_capture >= self.app.dt - 1e-6:
                    self.app.capture_sample()
                    self.last_capture = self.now


def _record_synthetic_place_episode(
    app: Any,
    arm: _MockArm,
    cams: _MockCams,
    clock: _DeterministicClock,
    *,
    class_id: str,
    specimen_id: str,
    split: str,
    hold_grip: int = 20,
    drop_deg: list[float] | None = None,
) -> Path:
    """Run full 0. HOLD OBJECT -> 1. START PLACE -> hand-guide -> 2. DROP & RETURN cycle."""
    # Step 0: Prep hold object at carry pose.
    ok, msg = app.prep_hold_object({"class_id": class_id, "hold_grip": hold_grip}, blocking=True)
    assert ok, f"prep_hold_object failed: {msg}"
    assert app.state == "idle"
    assert app.holding_object is True
    assert max(abs(a - b) for a, b in zip(arm.deg, app.carry_deg)) <= app.pose_tol_deg
    assert abs(arm.grip - hold_grip) <= 1.0

    # Step 1: Start Place (relax servos while keeping gripper closed).
    ok, msg = app.start_episode({
        "class_id": class_id,
        "specimen_id": specimen_id,
        "split": split,
        "hold_grip": hold_grip,
    })
    assert ok, f"start_episode failed: {msg}"
    assert app.state == "recording"
    assert arm.released is True
    assert abs(arm.grip - hold_grip) <= 1.0

    # Hand-guide arm smoothly from carry_pose_deg to box drop pose while gripper stays closed.
    target_drop = drop_deg or [28.0, -45.0, -28.0, -35.0, 12.0, -100.0]
    start_deg = list(arm.deg)
    cams.render(arm.deg, arm.grip / 100.0, clock.now)
    app.capture_sample()
    clock.last_capture = clock.now

    guide_steps = 10
    for step_idx in range(1, guide_steps + 1):
        u = step_idx / guide_steps
        arm.deg = [a + u * (b - a) for a, b in zip(start_deg, target_drop)]
        clock.now += app.dt
        cams.render(arm.deg, arm.grip / 100.0, clock.now)
        app.capture_sample()
        clock.last_capture = clock.now

    # Step 2: Drop & Return (lock arm -> open gripper 100 -> hold 0.6s -> return carry_pose -> save).
    ok, msg = app.drop_and_return(blocking=True)
    assert ok, f"drop_and_return failed: {msg}"
    assert app.state == "idle"
    assert app.holding_object is False
    assert app.last_ep
    return app.raw_root / app.last_ep


def test_lazy_imports_without_ros_or_pymycobot(monkeypatch):
    """Module must import cleanly without ROS, pymycobot, torch, or lerobot installed."""
    for blocked in ("rclpy", "rclpy.node", "rclpy.qos", "sensor_msgs", "sensor_msgs.msg", "pymycobot", "torch", "lerobot"):
        monkeypatch.setitem(sys.modules, blocked, None)
    try:
        fresh = _load_module("numbat_kinesthetic_place_rec_isolated", PLACE_REC_PATH)
        assert fresh.DEFAULT_PORT == 8092
        assert fresh.RAW_ROOT == Path("/home/agilex/recordings/place-raw")
        assert fresh.ARCHIVE_ROOT == Path("/home/agilex/recordings/place-rejected")
        args = fresh.build_arg_parser().parse_args([])
        assert args.port == 8092
        assert args.raw_root == Path("/home/agilex/recordings/place-raw")
        assert args.hold_grip == 20
        assert args.drop_hold_s == pytest.approx(0.6)
    finally:
        sys.modules.pop("numbat_kinesthetic_place_rec_isolated", None)


def test_load_place_config_all_classes_instructions_boxes_and_specimens():
    cfg = place_rec.load_place_config(CONFIG_DIR, default_hold_grip=20)
    catalog = cfg["catalog"]
    specimens_by_class = cfg["specimens_by_class"]

    expected_classes = {
        "screwdriver": (1, "box_1", "put the screwdriver in box 1"),
        "eraser": (2, "box_2", "put the eraser in box 2"),
        "glue_stick": (3, "box_3", "put the glue stick in box 3"),
        "small_block": (4, "box_4", "put the small block in box 4"),
    }
    assert set(catalog.keys()) == set(expected_classes.keys())
    for cls, (box_id, box_station, place_instr) in expected_classes.items():
        info = catalog[cls]
        assert info["box_id"] == box_id
        assert info["box_station"] == box_station
        assert info["place_instruction"] == place_instr
        assert info["hold_grip"] == 20

        specs = specimens_by_class[cls]
        assert len(specs) >= 4
        splits = {s["split"] for s in specs}
        assert splits == {"train", "val", "test"}

        train_ids = {s["id"] for s in specs if s["split"] == "train"}
        val_ids = {s["id"] for s in specs if s["split"] == "val"}
        test_ids = {s["id"] for s in specs if s["split"] == "test"}
        assert train_ids and val_ids and test_ids
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

    assert len(cfg["carry_pose_deg"]) == 6
    assert cfg["carry_pose_deg"] == pytest.approx([9.9, -15.0, -56.0, -10.0, 4.0, -126.7])
    assert len(cfg["joint_limits_deg"]) == 6
    assert cfg["serial"]["port"] == "/dev/ttyACM0"
    assert cfg["serial"]["baud"] == 115200


def test_specimen_split_isolation_and_test_specimen_guard(tmp_path):
    cfg = place_rec.load_place_config(CONFIG_DIR)
    arm = _MockArm(cfg["carry_pose_deg"])
    cams = _MockCams()
    app = place_rec.PlaceRecorderApp(
        arm=arm,
        cams=cams,
        carry_deg=cfg["carry_pose_deg"],
        catalog=cfg["catalog"],
        specimens_by_id=cfg["specimens_by_id"],
        session_id="test-split-guard",
        raw_root=tmp_path / "place-raw",
        start_loop=False,
    )

    # Reject unknown class or cross-class specimen mismatch.
    ok, msg = app.start_episode({"class_id": "unknown", "specimen_id": "glue_stick_01"})
    assert not ok and "unknown" in msg.lower()
    ok, msg = app.start_episode({"class_id": "eraser", "specimen_id": "screwdriver_01"})
    assert not ok and "belongs to class" in msg

    # Reject split isolation violation (val specimen tagged as train).
    ok, msg = app.start_episode({"class_id": "glue_stick", "specimen_id": "glue_stick_03", "split": "train"})
    assert not ok and "split isolation" in msg.lower()

    # Held-out test specimens are blocked by default.
    for test_cls, test_spec in (
        ("screwdriver", "screwdriver_02"),
        ("eraser", "eraser_03"),
        ("glue_stick", "glue_stick_02"),
        ("small_block", "small_block_04"),
    ):
        ok, msg = app.start_episode({"class_id": test_cls, "specimen_id": test_spec, "split": "test"})
        assert not ok and "test specimen" in msg.lower()
        assert app.state == "idle"

    # Explicit confirmation allows recording a test specimen with warning flag & test split.
    ok, msg = app.start_episode({
        "class_id": "glue_stick",
        "specimen_id": "glue_stick_02",
        "split": "test",
        "confirm_test_specimen": True,
    })
    assert ok and msg == "started"
    assert app.meta["split"] == "test"
    assert app.meta["test_specimen_warning"] is True
    assert "[TEST SPECIMEN]" in app.msg
    app.discard()
    assert app.state == "idle"


def test_full_synthetic_place_episode_and_qa_export_compatibility(tmp_path, monkeypatch):
    cfg = place_rec.load_place_config(CONFIG_DIR, default_hold_grip=20)
    raw_root = tmp_path / "place-raw"
    arm = _MockArm([0.0, -30.0, -30.0, -20.0, 0.0, -90.0], init_grip_0_100=100.0)
    cams = _MockCams(width=64, height=48)
    clock = _DeterministicClock(arm, cams)

    app = place_rec.PlaceRecorderApp(
        arm=arm,
        cams=cams,
        carry_deg=cfg["carry_pose_deg"],
        catalog=cfg["catalog"],
        specimens_by_id=cfg["specimens_by_id"],
        session_id="place-synth-01",
        raw_root=raw_root,
        default_hold_grip=20,
        drop_hold_s=0.6,
        start_loop=False,
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    )
    clock.app = app

    scenarios = [
        ("screwdriver", "screwdriver_01", "train", 1, "put the screwdriver in box 1", [25.0, -42.0, -30.0, -30.0, 10.0, -95.0]),
        ("eraser", "eraser_01", "train", 2, "put the eraser in box 2", [18.0, -48.0, -24.0, -36.0, 8.0, -105.0]),
        ("glue_stick", "glue_stick_01", "train", 3, "put the glue stick in box 3", [-15.0, -46.0, -26.0, -38.0, 6.0, -110.0]),
        ("small_block", "small_block_03", "val", 4, "put the small block in box 4", [-28.0, -40.0, -32.0, -32.0, 12.0, -90.0]),
    ]

    saved_dirs: list[Path] = []
    for cls, spec_id, split, expected_box, expected_instr, drop_deg in scenarios:
        arm.commands.clear()
        ep_dir = _record_synthetic_place_episode(
            app,
            arm,
            cams,
            clock,
            class_id=cls,
            specimen_id=spec_id,
            split=split,
            hold_grip=20,
            drop_deg=drop_deg,
        )
        saved_dirs.append(ep_dir)

        # Verify hardware command sequence: carry -> hold grip -> release -> lock -> open(100) -> carry.
        cmd_names = [name for name, _ in arm.commands]
        assert cmd_names[:3] == ["send_angles", "set_gripper", "release"]
        assert arm.commands[0][1][0] == pytest.approx(cfg["carry_pose_deg"])
        assert arm.commands[1][1][0] == 20
        assert cmd_names[3:] == ["send_angles", "set_gripper", "send_angles"]
        assert arm.commands[4][1][0] == 100
        assert arm.commands[5][1][0] == pytest.approx(cfg["carry_pose_deg"])

        # Verify directory layout, JPEGs, and episode.json schema.
        assert place_rec.EPISODE_NAME.fullmatch(ep_dir.name)
        assert not list(raw_root.glob(".pending-*"))
        ep = json.loads((ep_dir / "episode.json").read_text(encoding="utf-8"))
        assert ep["schema_version"] == 1
        assert ep["exportable"] is True
        assert ep["fps"] == 10
        assert ep["joint_names"] == ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
        assert ep["units"] == {"positions": "rad", "gripper": "normalized_open_0_to_1"}
        assert ep["frames_recorded"] == ep["scheduled_slots"] == len(ep["frames"])
        assert ep["dropped_frames"] == 0
        assert ep["motion_failures"] == 0

        meta = ep["metadata"]
        assert meta["task"] == "place"
        assert meta["task_type"] == "place"
        assert meta["class_id"] == cls
        assert meta["box_id"] == expected_box
        assert meta["box_station"] == f"box_{expected_box}"
        assert meta["instruction"] == expected_instr
        assert meta["specimen_id"] == spec_id
        assert meta["split"] == split
        assert meta["session_id"] == "place-synth-01"
        assert meta["method"] == "kinesthetic_place"
        assert meta["hold_grip"] == 20

        rows = ep["frames"]
        assert len(rows) >= 20
        for i, row in enumerate(rows):
            assert row["frame_index"] == i
            assert row["timestamp"] == pytest.approx(i / 10.0, abs=1e-6)
            assert (ep_dir / row["base"]).is_file()
            assert (ep_dir / row["wrist"]).is_file()
            expected_action = rows[i + 1]["observation.state"] if i + 1 < len(rows) else row["observation.state"]
            assert row["action"] == expected_action

        # Verify gripper closed -> open transition and return to carry pose with gripper open.
        grips = [row["observation.state"][6] for row in rows]
        assert grips[0] <= 0.25
        assert max(grips) >= 0.99
        assert grips[-1] >= 0.99
        open_frames = sum(1 for g in grips if g >= 0.95)
        assert open_frames >= 6

        final_deg = [math.degrees(v) for v in rows[-1]["observation.state"][:6]]
        assert max(abs(a - b) for a, b in zip(final_deg, cfg["carry_pose_deg"])) <= 3.5

        # Direct qa_demos.validate_raw_episode compatibility check.
        validated = qa_demos.validate_raw_episode(ep_dir)
        assert validated["frames_recorded"] == len(rows)

    # Full dataset audit via vla/recording/qa_demos.py.
    qa_report = qa_demos.audit_raw_episodes(raw_root, config_dir=CONFIG_DIR)
    assert qa_report["total_episodes"] == 4
    assert qa_report["exportable_episodes"] == 4
    assert qa_report["invalid_episodes"] == []
    assert qa_report["instruction_mismatches"] == []
    assert qa_report["leakage_issues"] == []
    assert qa_report["camera_freeze_issues"] == []
    assert qa_report["joint_limit_violations"] == []
    assert qa_report["motion_checks"]["gripper_range_issues"] == []
    assert qa_report["motion_checks"]["total_leading_idle_frames"] == 0
    assert all(ep["task_type"] == "place" for ep in qa_report["episodes"])

    # Full compatibility with vla/recording/export.py (using real LeRobot or pure-Python stub).
    created_datasets: list[Any] = []
    try:
        import lerobot.datasets.lerobot_dataset  # noqa: F401
        use_stub = False
    except ImportError:
        use_stub = True

    if use_stub:
        class _FakeLeRobotDataset:
            def __init__(self, repo_id: str, root: Path, fps: int, robot_type: str, features: dict, use_videos: bool):
                self.repo_id = repo_id
                self.root = Path(root)
                self.fps = fps
                self.robot_type = robot_type
                self.features = features
                self.use_videos = use_videos
                self.root.mkdir(parents=True, exist_ok=True)
                self.frames: list[dict[str, Any]] = []
                self.episodes_saved = 0
                self.finalized = False

            @classmethod
            def create(cls, **kwargs: Any) -> "_FakeLeRobotDataset":
                ds = cls(**kwargs)
                created_datasets.append(ds)
                return ds

            def add_frame(self, frame: dict[str, Any]) -> None:
                self.frames.append(frame)

            def save_episode(self) -> None:
                self.episodes_saved += 1

            def finalize(self) -> None:
                self.finalized = True

        lerobot_pkg = types.ModuleType("lerobot")
        datasets_pkg = types.ModuleType("lerobot.datasets")
        ld_mod = types.ModuleType("lerobot.datasets.lerobot_dataset")
        ld_mod.LeRobotDataset = _FakeLeRobotDataset  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "lerobot", lerobot_pkg)
        monkeypatch.setitem(sys.modules, "lerobot.datasets", datasets_pkg)
        monkeypatch.setitem(sys.modules, "lerobot.datasets.lerobot_dataset", ld_mod)

    export_mod = _load_module("numbat_recording_export_place_test", EXPORT_PATH)
    for ep_dir in saved_dirs:
        loaded = export_mod.load_episode(ep_dir)
        assert loaded["exportable"] is True

    out_dir = tmp_path / "exported-place"
    export_report = export_mod.export(
        raw_root,
        out_dir,
        repo_id="numbat/place-test",
        normalize_instructions=True,
        exclude_test_specimens=True,
        config_dir=CONFIG_DIR,
    )
    assert export_report["episodes"] == 4
    assert export_report["fps"] == 10
    assert export_report["excluded_episodes"] == 0
    manifest = json.loads((out_dir / "numbat-manifest.json").read_text(encoding="utf-8"))
    assert manifest["instructions"] == sorted(s[4] for s in scenarios)
    assert manifest["counts_by_class"] == {
        "eraser": 1,
        "glue_stick": 1,
        "screwdriver": 1,
        "small_block": 1,
    }
    provenance = json.loads((out_dir / "numbat-episodes.json").read_text(encoding="utf-8"))
    assert len(provenance) == 4
    if use_stub:
        assert len(created_datasets) == 1
        assert created_datasets[0].episodes_saved == 4
        assert created_datasets[0].finalized is True
        assert created_datasets[0].frames[0]["observation.images.base"].shape == (48, 64, 3)
        assert created_datasets[0].frames[0]["observation.images.wrist"].shape == (48, 64, 3)


def test_review_numbering_monotonic_and_archive_to_place_rejected(tmp_path):
    cfg = place_rec.load_place_config(CONFIG_DIR)
    raw_root = tmp_path / "place-raw"
    archive_root = raw_root.with_name("place-rejected")
    arm = _MockArm(cfg["carry_pose_deg"], init_grip_0_100=20.0)
    cams = _MockCams(width=32, height=24)
    clock = _DeterministicClock(arm, cams)

    app = place_rec.PlaceRecorderApp(
        arm=arm,
        cams=cams,
        carry_deg=cfg["carry_pose_deg"],
        catalog=cfg["catalog"],
        specimens_by_id=cfg["specimens_by_id"],
        session_id="place-rev-01",
        raw_root=raw_root,
        start_loop=False,
        sleep_fn=clock.sleep,
        monotonic_fn=clock.monotonic,
    )
    clock.app = app

    ep1 = _record_synthetic_place_episode(
        app, arm, cams, clock, class_id="screwdriver", specimen_id="screwdriver_01", split="train"
    )
    ep2 = _record_synthetic_place_episode(
        app, arm, cams, clock, class_id="eraser", specimen_id="eraser_01", split="train"
    )
    ep3 = _record_synthetic_place_episode(
        app, arm, cams, clock, class_id="glue_stick", specimen_id="glue_stick_03", split="val"
    )

    entries = app.review_episodes()
    assert len(entries) == 3
    assert [e["number"] for e in entries] == [3, 2, 1]
    assert {e["name"] for e in entries} == {ep1.name, ep2.name, ep3.name}
    assert (raw_root / ".review-numbers.json").is_file()

    # Path traversal and bad names must be rejected.
    for bad_name in ("../escape", "episode-bad", "", None, 123):
        ok, _ = app.archive_episode(bad_name)
        assert not ok

    # Archive middle episode (#2) to place-rejected.
    entry_2 = next(e for e in entries if e["number"] == 2)
    ok, msg = app.archive_episode(entry_2["name"])
    assert ok and "Archived episode 2" in msg
    assert not (raw_root / entry_2["name"]).exists()
    assert (archive_root / entry_2["name"] / "episode.json").is_file()
    assert app.episodes == 2

    remaining = app.review_episodes()
    assert [e["number"] for e in remaining] == [3, 1]

    # Recording another episode must get number 4 (never reuse archived #2).
    ep4 = _record_synthetic_place_episode(
        app, arm, cams, clock, class_id="small_block", specimen_id="small_block_01", split="train"
    )
    after = app.review_episodes()
    assert [e["number"] for e in after] == [4, 3, 1]
    assert after[0]["name"] == ep4.name
    assert after[0]["box_id"] == 4

    # Even if .review-numbers.json is removed, archived same-session episodes preserve monotonic numbering.
    (raw_root / ".review-numbers.json").unlink()
    rebuilt = app.review_episodes()
    assert len(rebuilt) == 3
    nums = json.loads((raw_root / ".review-numbers.json").read_text(encoding="utf-8"))
    assert entry_2["name"] in nums
    assert set(nums.values()) == {1, 2, 3, 4}

    # Archiving while recording must be refused.
    ok, _ = app.start_episode({"class_id": "eraser", "specimen_id": "eraser_01", "split": "train"})
    assert ok
    ok, msg = app.archive_episode(ep4.name)
    assert not ok and "wait" in msg.lower()
    app.discard()


def test_background_loop_and_discard_behavior(tmp_path):
    cfg = place_rec.load_place_config(CONFIG_DIR)
    arm = _MockArm(cfg["carry_pose_deg"], init_grip_0_100=20.0)
    cams = _MockCams(width=32, height=24)

    app = place_rec.PlaceRecorderApp(
        arm=arm,
        cams=cams,
        carry_deg=cfg["carry_pose_deg"],
        catalog=cfg["catalog"],
        specimens_by_id=cfg["specimens_by_id"],
        session_id="place-bg-01",
        raw_root=tmp_path / "place-raw",
        fps=25,
        start_loop=True,
    )
    try:
        ok, _ = app.start_episode({"class_id": "glue_stick", "specimen_id": "glue_stick_01", "split": "train"})
        assert ok
        deadline = time.monotonic() + 1.5
        status = app.status_dict()
        while status["frames"] < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
            status = app.status_dict()
        assert status["state"] == "recording"
        assert status["frames"] >= 2
        assert status["task"] == "place"

        arm.commands.clear()
        ok, _ = app.discard()
        assert ok
        assert app.state == "idle"
        assert app.frames == []
        assert any(name == "send_angles" for name, _ in arm.commands)
        assert place_rec.active_episodes(tmp_path / "place-raw") == []
    finally:
        app.stop()


def test_web_ui_pages_and_wrappers():
    cfg = place_rec.load_place_config(CONFIG_DIR, default_hold_grip=20)
    page_html = place_rec.render_recorder_page(
        cfg["catalog"],
        cfg["specimens_by_class"],
        default_hold_grip=20,
    ).decode("utf-8")
    assert "0. HOLD OBJECT" in page_html
    assert "1. START PLACE" in page_html
    assert "2. DROP &amp; RETURN" in page_html
    assert "put the glue stick in box 3" in page_html
    assert "put the small block in box 4" in page_html
    assert "Held-out TEST specimen selected" in page_html
    assert "splitBadge" in page_html

    review_html = place_rec.render_review_page(cfg["specimens_by_class"]).decode("utf-8")
    assert "Review saved place episodes" in review_html
    assert "screwdriver_01" in review_html
    assert "small_block_06" in review_html

    # ArmIO wrapper with injected mock myCobot SDK object.
    class _FakeMC:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Any]] = []
            self.angle_reads = 0

        def get_angles(self):
            self.angle_reads += 1
            if self.angle_reads == 1:
                return None  # transient bad read triggers retry
            return [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

        def get_gripper_value(self):
            return 25

        def release_all_servos(self):
            self.calls.append(("release_all_servos", None))

        def send_angles(self, deg, speed):
            self.calls.append(("send_angles", (deg, speed)))

        def set_gripper_value(self, val, speed):
            self.calls.append(("set_gripper_value", (val, speed)))

    fake_mc = _FakeMC()
    arm_io = place_rec.ArmIO(mc=fake_mc)
    deg, grip = arm_io.read_state()
    assert deg == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert grip == pytest.approx(0.25)
    arm_io.set_gripper(150, 60)
    arm_io.release()
    assert fake_mc.calls[0] == ("set_gripper_value", (100, 60))
    assert fake_mc.calls[1] == ("release_all_servos", None)

    # CamCache BGR -> RGB callback conversion without ROS.
    cache = place_rec.CamCache(connect_ros=False)
    bgr_pixel = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    fake_msg = types.SimpleNamespace(data=bgr_pixel.tobytes(), height=1, width=2, encoding="bgr8")
    cache._cb("base", fake_msg)
    cache._cb("wrist", fake_msg)
    b, w = cache.snapshot()
    assert tuple(b[0, 0]) == (30, 20, 10)
    assert tuple(w[0, 1]) == (60, 50, 40)
