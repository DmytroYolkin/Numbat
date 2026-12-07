"""Unit tests and 55-episode mock session run for vla/recording/session_runner.py (#142)."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("numbat_session_runner", ROOT / "vla/recording/session_runner.py")
runner_mod = importlib.util.module_from_spec(spec)
sys.modules["numbat_session_runner"] = runner_mod
spec.loader.exec_module(runner_mod)

FeasibleZone = runner_mod.FeasibleZone
SessionConfig = runner_mod.SessionConfig
SessionRunner = runner_mod.SessionRunner
generate_schedule = runner_mod.generate_schedule
save_schedule = runner_mod.save_schedule


def test_split_rules_and_test_specimens_never_scheduled():
    registry = runner_mod.load_config()
    train_sched = generate_schedule(SessionConfig(session_id="s-train", split="train", seed=7))
    assert len(train_sched) == 150  # 3 classes * 50

    val_sched = generate_schedule(SessionConfig(session_id="s-val", split="val", seed=7))
    assert len(val_sched) == 15  # 3 classes * 5
    for split, schedule in (("train", train_sched), ("val", val_sched)):
        for cls in {ep.class_id for ep in schedule}:
            assert {ep.specimen_id for ep in schedule if ep.class_id == cls} == {
                specimen["id"] for specimen in registry.specimens_for_class(cls)
                if specimen["split"] == split
            }

    with pytest.raises(ValueError, match="never be scheduled"):
        generate_schedule(SessionConfig(session_id="s-test", split="test"))


def test_runner_has_no_legacy_specimen_number_rules():
    source = Path(runner_mod.__file__).read_text(encoding="utf-8")
    for legacy in ("TRAIN_SPECIMENS", "VAL_SPECIMENS", "TEST_SPECIMENS", "specimen_num"):
        assert legacy not in source


def test_coverage_histograms_and_ratios():
    zone = FeasibleZone(r_min_mm=140.0, r_max_mm=240.0, theta_min_deg=-45.0, theta_max_deg=45.0)
    cfg = SessionConfig(session_id="s-cov", split="train", seed=123, edge_fraction=0.20, distractor_rate=0.28, recovery_rate=0.12)
    sched = generate_schedule(cfg, episodes_per_class=55, zone=zone)
    assert len(sched) == 165

    # Position coverage: 4x4 grid bins all populated within tolerance
    r_vals = np.array([ep.r_mm for ep in sched])
    t_vals = np.array([ep.theta_deg for ep in sched])
    hist, _, _ = np.histogram2d(r_vals, t_vals, bins=[4, 4], range=[[140.0, 240.0], [-45.0, 45.0]])
    assert (hist >= 3).all(), f"Expected >= 3 samples per zone cell, got min={hist.min()}"

    # Edge extra fraction (~20%)
    edge_share = sum(1 for ep in sched if ep.is_edge) / len(sched)
    assert 0.17 <= edge_share <= 0.23

    # Yaw spread: screwdriver [0, 360), eraser/glue [0, 180)
    screw_yaws = np.array([ep.obj_yaw_deg for ep in sched if ep.class_id == "screwdriver"])
    sym_yaws = np.array([ep.obj_yaw_deg for ep in sched if ep.class_id in ("eraser", "glue_stick")])
    screw_hist, _ = np.histogram(screw_yaws, bins=6, range=(0.0, 360.0))
    sym_hist, _ = np.histogram(sym_yaws, bins=6, range=(0.0, 180.0))
    assert (screw_hist >= 6).all()
    assert (sym_hist >= 12).all()
    assert all(-90.0 <= ep.gripper_yaw_deg <= 90.0 for ep in sched)

    # Distractor (25-30%) and recovery (10-15%) shares
    dist_share = sum(1 for ep in sched if ep.distractor) / len(sched)
    rec_share = sum(1 for ep in sched if ep.recovery) / len(sched)
    assert 0.25 <= dist_share <= 0.30
    assert 0.10 <= rec_share <= 0.15
    assert all(ep.distractor_class != ep.class_id and "8 cm" in ep.distractor_zone for ep in sched if ep.distractor)

    # No long runs of one class
    max_run = 1
    run = 1
    for a, b in zip(sched, sched[1:]):
        run = run + 1 if a.class_id == b.class_id else 1
        max_run = max(max_run, run)
    assert max_run <= 3


def test_seeded_schedule_persistence(tmp_path):
    cfg = SessionConfig(session_id="s-seed", seed=99)
    s1 = generate_schedule(cfg, episodes_per_class=5)
    s2 = generate_schedule(cfg, episodes_per_class=5)
    assert s1 == s2
    out = tmp_path / "schedule.json"
    save_schedule(cfg, s1, out)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["config"]["seed"] == 99 and len(loaded["episodes"]) == 15


class _MockSessionArm:
    """Mock arm simulating 55-episode scripted execution, staging, and failure retry."""

    def __init__(self, root, *, fail_once_on=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fail_once_on = fail_once_on
        self._failed = set()
        self._pending = None
        self.resets = 0

    def reset_for_episode(self, ep):
        self.resets += 1

    def start_recording(self, metadata):
        self._pending = {"metadata": metadata, "frames": []}

    def execute_expert(self, ep):
        if self.fail_once_on == ep.episode_index and ep.episode_index not in self._failed:
            self._failed.add(ep.episode_index)
            return False, "synthetic grasp slip"
        for i in range(5):
            self._pending["frames"].append({
                "frame_index": i,
                "observation.state": [0.1] * 6 + [0.4],
                "action": [0.2] * 6 + [0.8],
            })
        return True, ""

    def stop_recording(self):
        idx = self._pending["metadata"]["episode_index"]
        ep_dir = self.root / f"episode-{idx:04d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "metadata": self._pending["metadata"],
            "frames_recorded": len(self._pending["frames"]),
            "exportable": True,
        }
        (ep_dir / "episode.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        self._pending = None
        return {"frames_recorded": report["frames_recorded"], "exportable": True}

    def discard_recording(self):
        self._pending = None


class _RecordingPrompter:
    def __init__(self):
        self.started = False
        self.swaps = []
        self.offsets = []
        self.prepared = []
        self.failures = []

    def on_start_session(self, config, total_episodes):
        self.started = (config.session_id, total_episodes)

    def on_specimen_swap(self, prev_specimen, next_specimen):
        self.swaps.append((prev_specimen, next_specimen))

    def on_base_offset(self, block_index, offset):
        self.offsets.append((block_index, offset))

    def on_prepare_episode(self, ep):
        self.prepared.append(ep.episode_index)
        return True

    def on_failure(self, ep, reason):
        self.failures.append((ep.episode_index, reason))
        return "retry"


def test_full_55_episode_mock_session_run(tmp_path):
    cfg = SessionConfig(
        session_id="mock-55",
        task_type="pick",
        split="train",
        seed=2026,
        light="overhead",
        code_commit="abc1234",
        calibration_version="cal-v1",
        focus_mark="mark-3",
        use_base_image=True,
        block_size=18,
    )
    # 18 + 18 + 19? Generate 55 episodes via 19/class truncated or 55 single/multi-class:
    sched = generate_schedule(cfg, episodes_per_class=19)[:55]
    assert len(sched) == 55

    arm = _MockSessionArm(tmp_path / "raw", fail_once_on=10)
    prompter = _RecordingPrompter()
    runner = SessionRunner(cfg, arm, prompter)
    log_path = tmp_path / "session_log.json"
    summary = runner.run(sched, log_path=log_path)

    assert not summary["aborted"]
    assert summary["completed"] == 55 and summary["total"] == 55
    assert all(r["success"] and r["report"]["exportable"] for r in summary["episodes"])
    assert len(prompter.failures) == 1 and prompter.failures[0][0] == 10
    assert arm.resets == 56  # 55 + 1 retry
    assert len(prompter.offsets) == 3  # 4 blocks (0..3) -> offsets for blocks 1, 2, 3
    assert len(prompter.swaps) >= 1
    assert len(list((tmp_path / "raw").glob("episode-*/episode.json"))) == 55
    registry = runner_mod.load_config()
    for path in (tmp_path / "raw").glob("episode-*/episode.json"):
        metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
        specimen = registry.specimen(metadata["specimen_id"])
        assert specimen["class"] == metadata["class_id"]
        assert specimen["split"] == metadata["split"] == "train"
    assert json.loads(log_path.read_text(encoding="utf-8"))["completed"] == 55
