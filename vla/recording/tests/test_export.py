"""Real LeRobot writer -> the same dataset factory used by lerobot-train; no model/network."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "ros2_ws/src/numbat_recording"))
from numbat_recording.session import Session

spec = importlib.util.spec_from_file_location("numbat_recording_export", ROOT / "vla/recording/export.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def mock_episode(root, index=0, failed=False):
    meta = dict(instruction=f"Put mock specimen {index} in mock box", class_id="mock", box_id="mock-box",
                specimen_id=f"MOCK-{index}", position_cell="mock-A1", session_id="mock-only", distractor=False)
    s = Session(root, meta, [f"joint{i}" for i in range(1, 7)])
    s.start(0)
    for i in range(12):
        t = i / 10
        s.update("base", t, (16, 12, bytes([i, 20, 30]) * 192))
        s.update("wrist", t, (16, 12, bytes([40, i, 60]) * 192))
        s.update("state", t, [i / 100] * 6 + [0.4])
        s.dispatched(t, [(i + 1) / 100] * 6 + [0.5])
        s.tick(t)
    if failed:
        s.invalidate("synthetic rejected jog")
    return s.stop(1.2)


def test_two_mock_episodes_load_in_training_factory(tmp_path):
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from torch.utils.data import DataLoader

    mock_episode(tmp_path / "raw", 0)
    mock_episode(tmp_path / "raw", 1)
    out = tmp_path / "dataset"
    report = module.export(tmp_path / "raw", out)
    assert report["episodes"] == 2 and report["frames"] == 24
    cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id=report["repo_id"], root=str(out)),
        policy=SmolVLAConfig(device="cpu", push_to_hub=False))
    dataset = make_dataset(cfg)
    assert len(dataset) == 24
    batch = next(iter(DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)))
    assert tuple(batch["observation.images.base"].shape) == (2, 1, 3, 12, 16)
    assert tuple(batch["observation.images.wrist"].shape) == (2, 1, 3, 12, 16)
    assert batch["action"].shape[-1] == 7
    assert batch["action"].shape[-2] == 50
    np.testing.assert_allclose(batch["observation.state"][0, 0].numpy(), [0] * 6 + [0.4], atol=1e-6)
    np.testing.assert_allclose(batch["observation.images.base"][0, 0, :, 0, 0].numpy(),
                               [0, 20 / 255, 30 / 255], atol=1e-6)
    np.testing.assert_allclose(batch["action"][0, 0].numpy(), [0.01] * 6 + [0.5], atol=1e-6)
    assert dataset[0]["task"].startswith("Put mock specimen")
    provenance = json.loads((out / "numbat-episodes.json").read_text())
    assert len({e["metadata"]["specimen_id"] for e in provenance}) == 2
    assert {dataset[i]["episode_index"].item() for i in (0, 23)} == {0, 1}
    with pytest.raises(ValueError, match="Output exists"):
        module.export(tmp_path / "raw", out)


def test_failed_episode_rejected_before_output_created(tmp_path):
    mock_episode(tmp_path / "raw", failed=True)
    with pytest.raises(ValueError, match="failed-motion"):
        module.export(tmp_path / "raw", tmp_path / "dataset")
    assert not (tmp_path / "dataset").exists()


def test_jpeg_staged_episode_exports_cleanly(tmp_path):
    meta = dict(instruction="Pick mock screwdriver", class_id="screwdriver", box_id="box-1",
                specimen_id="MOCK-JPG", position_cell="mock-A1", session_id="mock-only", distractor=False)
    s = Session(tmp_path / "raw", meta, [f"joint{i}" for i in range(1, 7)],
                action_source="label", image_format="jpeg")
    s.start(0)
    for i in range(6):
        t = i / 10
        s.update("base", t, (16, 12, bytes([10, 20, 30]) * 192))
        s.update("wrist", t, (16, 12, bytes([40, 50, 60]) * 192))
        s.update("state", t, [0.1] * 6 + [0.4])
        s.label(t, [0.2] * 6 + [0.5])
        s.tick(t)
    ep_dir, _ = s.stop(0.6)
    assert len(list(ep_dir.glob("*.jpg"))) == 12
    report = module.export(tmp_path / "raw", tmp_path / "dataset")
    assert report["episodes"] == 1 and report["frames"] == 6
