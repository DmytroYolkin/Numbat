"""Dummy policy for tests and mock runs (#55): deterministic chunks, no ML libraries.

Each chunk moves the joints a small step from the observed angles toward a fixed goal pose and closes
(pick) or opens (place) the gripper; after `episode_chunks` chunks it reports done with `outcome`.
It also checks the observation (image present, shape HxWx3 uint8, 6 joints) so tests catch adapter bugs.
"""
from __future__ import annotations

import time

import numpy as np

PICK, PLACE = 4, 5   # TaskStatus.PHASE_PICK / PHASE_PLACE


class DummyPolicy:
    def __init__(self, chunk_size: int = 10, dt_s: float = 0.05, episode_chunks: int = 3, delay_ms: float = 0.0,
                 outcome: str = "success", step_rad: float = 0.02, require_images: tuple = ("wrist",)) -> None:
        self.chunk_size, self.dt_s, self.episode_chunks = chunk_size, dt_s, episode_chunks
        self.delay_ms, self.outcome, self.step_rad = delay_ms, outcome, step_rad
        self.require_images = tuple(require_images)
        self.goal = np.array([0.0, -0.6, 0.6, 0.6, 0.0, 0.0])
        self.goal_id, self.count, self.instruction = "", 0, ""

    def info(self) -> dict:
        return {"policy": "dummy", "chunk_size": self.chunk_size, "dt_s": self.dt_s, "units": "rad"}

    def reset(self, goal_id: str, instruction: str) -> None:
        self.goal_id, self.instruction, self.count = goal_id, instruction, 0

    def infer(self, obs: dict) -> dict:
        if obs["goal_id"] != self.goal_id:
            self.reset(obs["goal_id"], obs.get("instruction", ""))
        for name in self.require_images:
            img = obs["images"].get(name)
            if img is None or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                raise ValueError(f"observation needs a {name} image HxWx3 uint8")
        joints = np.asarray(obs["joints"], dtype=float)
        if joints.shape != (6,):
            raise ValueError("observation needs 6 joint angles")
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)
        self.count += 1
        steps = np.arange(1, self.chunk_size + 1)[:, None] * self.step_rad
        direction = np.sign(self.goal - joints)
        positions = joints + np.minimum(steps, np.abs(self.goal - joints)) * direction
        grip = 0.0 if obs.get("phase") == PICK else 1.0
        done = self.count >= self.episode_chunks
        return {"positions": positions.tolist(), "gripper": [grip] * self.chunk_size, "done": done,
                "outcome": self.outcome if done else "", "reason": f"dummy {self.count}/{self.episode_chunks}"}
