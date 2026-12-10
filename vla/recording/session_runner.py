#!/usr/bin/env python3
"""Scripted demonstration session runner: schedule generator, operator prompts, and metadata (DEC-018, #142).

Uses the shared config loader. Schedule generation and mock runs require neither ML nor ROS.
"""
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import sys
from typing import Callable, Iterable, Protocol

import yaml


try:
    from numbat_config import load_config
except ModuleNotFoundError as error:
    if error.name != "numbat_config":
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "config"))
    from numbat_config import load_config


DISTRACTOR_ZONES = ("front-left (>= 8 cm clear)", "front-right (>= 8 cm clear)", "side-left (>= 8 cm clear)", "side-right (>= 8 cm clear)")
MIN_DISTRACTOR_CLEAR_CM = 8.0


@dataclass(frozen=True)
class FeasibleZone:
    """Polar pick zone in arm-base frame (mm, deg)."""

    r_min_mm: float = 140.0
    r_max_mm: float = 240.0
    theta_min_deg: float = -45.0
    theta_max_deg: float = 45.0

    def __post_init__(self):
        if not (0 < self.r_min_mm < self.r_max_mm):
            raise ValueError("Require 0 < r_min_mm < r_max_mm")
        if not (-165.0 <= self.theta_min_deg < self.theta_max_deg <= 165.0):
            raise ValueError("Require -165 <= theta_min_deg < theta_max_deg <= 165")


@dataclass(frozen=True)
class SessionConfig:
    """Static session-level configuration recorded into every episode."""

    session_id: str
    task_type: str = "pick"
    split: str = "train"
    seed: int = 42
    light: str = "overhead"
    code_commit: str = "unknown"
    calibration_version: str = "mock-cal-v1"
    focus_mark: str = "mark-0"
    use_base_image: bool = False
    block_size: int = 18
    edge_fraction: float = 0.20
    distractor_rate: float = 0.275
    recovery_rate: float = 0.125
    noise_rate: float = 0.20


@dataclass
class ScheduledEpisode:
    """One scheduled episode in a recording session."""

    episode_index: int
    block_index: int
    class_id: str
    box_id: str
    instruction: str
    specimen_id: str
    split: str
    task_type: str
    r_mm: float
    theta_deg: float
    obj_yaw_deg: float
    gripper_yaw_deg: float
    position_cell: str
    is_edge: bool
    look_pose_error_deg: float
    recovery: bool
    noise: bool
    distractor: bool
    distractor_class: str
    distractor_zone: str
    base_offset: dict = field(default_factory=lambda: {"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0})


def load_objects_catalog(path=None):
    """Load canonical object classes and instructions from config/objects.yaml."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "objects.yaml"
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {obj["name"]: obj for obj in data["classes"]}


def normalize_gripper_yaw_deg(obj_yaw_deg):
    """Normalize gripper yaw into [-90, +90] deg per DEC-018 §3."""
    return ((obj_yaw_deg + 90.0) % 180.0) - 90.0


def _yaw_range_deg(class_id):
    return 360.0 if class_id == "screwdriver" else 180.0


def _anti_clump_order(items, rng, max_run=2):
    """Reorder items randomly while limiting consecutive runs of the same class."""
    pool = list(items)
    rng.shuffle(pool)
    if len({x["class_id"] for x in pool}) <= 1:
        return pool
    ordered = []
    while pool:
        run_class = None
        if len(ordered) >= max_run and all(ordered[-i]["class_id"] == ordered[-1]["class_id"] for i in range(1, max_run + 1)):
            run_class = ordered[-1]["class_id"]
        idx = next((i for i, item in enumerate(pool) if item["class_id"] != run_class), 0)
        ordered.append(pool.pop(idx))
    return ordered


def _redraw_inside(contains, zone, rb, tb, r_step, t_step, rng, *, bin_tries=50, zone_tries=5000):
    """A pose inside ``contains``: first in bin (rb, tb), then anywhere in ``zone``; returns (r, theta, rb, tb)."""
    for _ in range(bin_tries):
        r_mm = round(zone.r_min_mm + (rb + rng.random()) * r_step, 2)
        theta_deg = round(zone.theta_min_deg + (tb + rng.random()) * t_step, 2)
        if contains(r_mm, theta_deg):
            return r_mm, theta_deg, rb, tb
    for _ in range(zone_tries):
        r_mm = round(rng.uniform(zone.r_min_mm, zone.r_max_mm), 2)
        theta_deg = round(rng.uniform(zone.theta_min_deg, zone.theta_max_deg), 2)
        if contains(r_mm, theta_deg):
            rb_new = min(int((r_mm - zone.r_min_mm) / r_step), round((zone.r_max_mm - zone.r_min_mm) / r_step) - 1)
            tb_new = min(int((theta_deg - zone.theta_min_deg) / t_step), round((zone.theta_max_deg - zone.theta_min_deg) / t_step) - 1)
            return r_mm, theta_deg, rb_new, tb_new
    raise ValueError("No pose inside the pick zone found; check pick_zone_polygon_m against the schedule zone")


def generate_schedule(
    config: SessionConfig,
    *,
    classes=("screwdriver", "eraser", "glue_stick"),
    episodes_per_class=None,
    zone: FeasibleZone = FeasibleZone(),
    objects_catalog=None,
    contains: Callable[[float, float], bool] | None = None,
):
    """Generate a seeded, stratified, anti-clumped episode schedule.

    ``contains(r_mm, theta_deg)`` (optional, #140) restricts poses to the measured pick zone: a pose outside it is
    re-drawn in its (r, theta) bin, then anywhere in ``zone``. Without it the schedule is unchanged.
    """
    if config.task_type not in ("pick", "place"):
        raise ValueError("task_type must be 'pick' or 'place'")
    if config.split == "test":
        raise ValueError("Test specimens must never be scheduled")
    if config.split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    if not 0.0 <= config.edge_fraction <= 0.5:
        raise ValueError("edge_fraction must be in [0, 0.5]")
    if not 0.25 <= config.distractor_rate <= 0.30:
        raise ValueError("distractor_rate must be in [0.25, 0.30]")

    per_class = episodes_per_class if episodes_per_class is not None else (50 if config.split == "train" else 5)
    if per_class <= 0:
        raise ValueError("episodes_per_class must be positive")

    registry = load_config()
    catalog = objects_catalog or {obj["name"]: obj for obj in registry.classes}
    specimens_by_class = {}
    for cls in classes:
        if cls not in catalog:
            raise ValueError(f"Unknown class_id: {cls}")
        specimens = [specimen["id"] for specimen in registry.specimens_for_class(cls)
                     if specimen["split"] == config.split]
        if not specimens:
            raise ValueError(f"No {config.split} specimens configured for {cls!r}")
        specimens_by_class[cls] = specimens

    rng = random.Random(config.seed)
    total = len(classes) * per_class

    # Stratified (r, theta) bins across the feasible zone.
    r_bins, t_bins = 4, 4
    n_edge = round(total * config.edge_fraction)
    n_core = total - n_edge
    core_slots = [(i % r_bins, (i // r_bins) % t_bins, False) for i in range(n_core)]
    edge_cells = [
        (rb, tb, True)
        for rb in range(r_bins)
        for tb in range(t_bins)
        if rb in (0, r_bins - 1) or tb in (0, t_bins - 1)
    ]
    edge_slots = [edge_cells[i % len(edge_cells)] for i in range(n_edge)]
    pose_slots = core_slots + edge_slots
    rng.shuffle(pose_slots)

    # Distractor & recovery flags spread evenly without long runs.
    n_dist = round(total * config.distractor_rate)
    n_rec = round(total * config.recovery_rate)
    n_noise = round(total * config.noise_rate)

    raw_items = []
    for cls in classes:
        specimens = specimens_by_class[cls]
        yaw_span = _yaw_range_deg(cls)
        yaw_bins = min(per_class, 12)
        for k in range(per_class):
            y_bin = k % yaw_bins
            yaw = ((y_bin + rng.random()) / yaw_bins) * yaw_span
            raw_items.append({
                "class_id": cls,
                "specimen_id": specimens[k % len(specimens)],
                "obj_yaw_deg": round(yaw, 2),
            })

    ordered_items = _anti_clump_order(raw_items, rng, max_run=2)
    dist_indices = set(rng.sample(range(total), n_dist))
    rec_indices = set(rng.sample(range(total), n_rec))
    noise_indices = set(rng.sample(range(total), n_noise))

    r_step = (zone.r_max_mm - zone.r_min_mm) / r_bins
    t_step = (zone.theta_max_deg - zone.theta_min_deg) / t_bins
    all_class_ids = list(catalog.keys())

    # Base offsets per block if use_base_image is enabled.
    n_blocks = max(1, math.ceil(total / max(1, config.block_size)))
    block_offsets = []
    for b in range(n_blocks):
        if config.use_base_image and b > 0:
            block_offsets.append({
                "dx_m": round(rng.uniform(-0.04, 0.04), 3),
                "dy_m": round(rng.uniform(-0.04, 0.04), 3),
                "dyaw_deg": round(rng.uniform(-5.0, 5.0), 2),
            })
        else:
            block_offsets.append({"dx_m": 0.0, "dy_m": 0.0, "dyaw_deg": 0.0})

    schedule = []
    for idx, item in enumerate(ordered_items):
        rb, tb, is_edge = pose_slots[idx]
        if is_edge:
            # Sample within outer 15% of an edge boundary bin.
            r_lo = zone.r_min_mm + (0.0 if rb == 0 else (r_bins - 0.6) * r_step) if rb in (0, r_bins - 1) else zone.r_min_mm + rb * r_step
            r_hi = zone.r_min_mm + (0.6 * r_step if rb == 0 else r_bins * r_step) if rb in (0, r_bins - 1) else zone.r_min_mm + (rb + 1) * r_step
            t_lo = zone.theta_min_deg + (0.0 if tb == 0 else (t_bins - 0.6) * t_step) if tb in (0, t_bins - 1) else zone.theta_min_deg + tb * t_step
            t_hi = zone.theta_min_deg + (0.6 * t_step if tb == 0 else t_bins * t_step) if tb in (0, t_bins - 1) else zone.theta_min_deg + (tb + 1) * t_step
            r_mm = round(rng.uniform(r_lo, r_hi), 2)
            theta_deg = round(rng.uniform(t_lo, t_hi), 2)
        else:
            r_mm = round(zone.r_min_mm + (rb + rng.random()) * r_step, 2)
            theta_deg = round(zone.theta_min_deg + (tb + rng.random()) * t_step, 2)
        if contains is not None and not contains(r_mm, theta_deg):
            r_mm, theta_deg, rb, tb = _redraw_inside(contains, zone, rb, tb, r_step, t_step, rng)
            is_edge = rb in (0, r_bins - 1) or tb in (0, t_bins - 1)

        cls = item["class_id"]
        obj_info = catalog[cls]
        instruction = obj_info[f"{config.task_type}_instruction"]
        rec = idx in rec_indices
        err_sign = rng.choice((-1.0, 1.0)) if rec else 0.0
        look_err_deg = round(err_sign * math.degrees(math.atan2(60.0, r_mm)), 2) if rec else 0.0

        dist = idx in dist_indices
        if dist:
            other_classes = [c for c in all_class_ids if c != cls]
            dist_cls = rng.choice(other_classes)
            dist_zone = rng.choice(DISTRACTOR_ZONES)
        else:
            dist_cls = ""
            dist_zone = ""

        block_idx = idx // max(1, config.block_size)
        schedule.append(ScheduledEpisode(
            episode_index=idx,
            block_index=block_idx,
            class_id=cls,
            box_id=f"box {obj_info['box']}",
            instruction=instruction,
            specimen_id=item["specimen_id"],
            split=config.split,
            task_type=config.task_type,
            r_mm=r_mm,
            theta_deg=theta_deg,
            obj_yaw_deg=item["obj_yaw_deg"],
            gripper_yaw_deg=round(normalize_gripper_yaw_deg(item["obj_yaw_deg"]), 2),
            position_cell=f"r{rb}_t{tb}_{'edge' if is_edge else 'core'}",
            is_edge=is_edge,
            look_pose_error_deg=look_err_deg,
            recovery=rec,
            noise=idx in noise_indices,
            distractor=dist,
            distractor_class=dist_cls,
            distractor_zone=dist_zone,
            base_offset=block_offsets[block_idx],
        ))
    return schedule


def build_episode_metadata(config: SessionConfig, ep: ScheduledEpisode, *, success=True, failure_reason=""):
    """Build complete DEC-018 §8 per-episode metadata dictionary."""
    return {
        "instruction": ep.instruction,
        "class_id": ep.class_id,
        "box_id": ep.box_id,
        "specimen_id": ep.specimen_id,
        "split": ep.split,
        "task_type": ep.task_type,
        "episode_index": ep.episode_index,
        "block_index": ep.block_index,
        "position_cell": ep.position_cell,
        "r_mm": ep.r_mm,
        "theta_deg": ep.theta_deg,
        "obj_yaw_deg": ep.obj_yaw_deg,
        "gripper_yaw_deg": ep.gripper_yaw_deg,
        "look_pose_error_deg": ep.look_pose_error_deg,
        "noise": ep.noise,
        "recovery": ep.recovery,
        "distractor": ep.distractor,
        "distractor_class": ep.distractor_class,
        "distractor_zone": ep.distractor_zone,
        "distractor_min_clear_cm": MIN_DISTRACTOR_CLEAR_CM if ep.distractor else 0.0,
        "base_offset": ep.base_offset,
        "success": success,
        "failure_reason": failure_reason,
        "session_id": config.session_id,
        "seed": config.seed,
        "light": config.light,
        "code_commit": config.code_commit,
        "calibration_version": config.calibration_version,
        "focus_mark": config.focus_mark,
    }


def save_schedule(config: SessionConfig, schedule: Iterable[ScheduledEpisode], path):
    """Persist seeded session config and episode schedule to JSON."""
    payload = {
        "config": asdict(config),
        "episodes": [asdict(ep) for ep in schedule],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class ArmBackend(Protocol):
    """Interface between SessionRunner and either ROS/hardware or a mock arm."""

    def reset_for_episode(self, ep: ScheduledEpisode) -> None: ...
    def start_recording(self, metadata: dict) -> None: ...
    def execute_expert(self, ep: ScheduledEpisode) -> tuple[bool, str]: ...
    def stop_recording(self) -> dict: ...
    def discard_recording(self) -> None: ...


class PromptHandler(Protocol):
    """Operator prompt callbacks for physical setup, specimen swaps, distractors, and failures."""

    def on_start_session(self, config: SessionConfig, total_episodes: int) -> None: ...
    def on_specimen_swap(self, prev_specimen: str, next_specimen: str) -> None: ...
    def on_base_offset(self, block_index: int, offset: dict) -> None: ...
    def on_prepare_episode(self, ep: ScheduledEpisode) -> bool: ...
    def on_failure(self, ep: ScheduledEpisode, reason: str) -> str:
        """Return 'retry', 'skip', or 'abort'."""


class CliPrompter:
    """Interactive terminal operator prompter."""

    def __init__(self, input_fn: Callable[[str], str] = input, output_fn: Callable[[str], None] = print):
        self._input = input_fn
        self._output = output_fn

    def on_start_session(self, config: SessionConfig, total_episodes: int):
        self._output(f"[SESSION {config.session_id}] split={config.split} task={config.task_type} episodes={total_episodes} light={config.light}")

    def on_specimen_swap(self, prev_specimen: str, next_specimen: str):
        self._output(f"  -> Swap specimen: {prev_specimen or 'none'} -> {next_specimen}")

    def on_base_offset(self, block_index: int, offset: dict):
        self._output(f"  -> Block {block_index}: apply base offset {offset}")

    def on_prepare_episode(self, ep: ScheduledEpisode) -> bool:
        if ep.task_type == "place":
            self._output(f"[{ep.episode_index}] {ep.box_id}: take the last object out of the box. Next: {ep.specimen_id}")
            resp = self._input("Box empty, robot not moved? [Enter] to continue (q to abort): ").strip().lower()
            return resp != "q"
        msg = f"[{ep.episode_index}] Place {ep.specimen_id} in gripper cradle"
        if ep.distractor:
            msg += f" + distractor '{ep.distractor_class}' in {ep.distractor_zone}"
        self._output(msg)
        resp = self._input("Step out of view and press [Enter] to close gripper & run (q to abort): ").strip().lower()
        return resp != "q"

    def on_handover(self, ep: ScheduledEpisode) -> None:
        """Place (#141): the arm waits in the carry pose with the gripper open."""
        self._input(f"  Put {ep.specimen_id} between the open fingers and hold it; [Enter] closes the gripper: ")
        self._output("  Gripper closing: take your hand out of view now (recording starts in ~2 s)")

    def on_episode_saved(self, ep: ScheduledEpisode, report: dict) -> bool:
        """Place (#141): the operator confirms the object is in the box; a 'no' rejects the saved episode."""
        if ep.task_type != "place":
            return True
        return self._input(f"  Object in {ep.box_id}? [Y/n]: ").strip().lower() not in ("n", "no")

    def on_failure(self, ep: ScheduledEpisode, reason: str) -> str:
        self._output(f"  ! Episode {ep.episode_index} failed: {reason}")
        choice = self._input("Action? [r]etry / [s]kip / [a]bort: ").strip().lower()
        return {"r": "retry", "s": "skip", "a": "abort"}.get(choice, "skip")


class SessionRunner:
    """Executes a scheduled session with operator prompts and per-episode recording metadata."""

    def __init__(self, config: SessionConfig, arm: ArmBackend, prompter: PromptHandler):
        self.config = config
        self.arm = arm
        self.prompter = prompter

    def run(self, schedule: list[ScheduledEpisode], *, log_path=None) -> dict:
        self.prompter.on_start_session(self.config, len(schedule))
        results = []
        prev_specimen = ""
        prev_block = -1
        for ep in schedule:
            if ep.block_index != prev_block:
                if self.config.use_base_image and ep.block_index > 0:
                    self.prompter.on_base_offset(ep.block_index, ep.base_offset)
                prev_block = ep.block_index
            if ep.specimen_id != prev_specimen:
                self.prompter.on_specimen_swap(prev_specimen, ep.specimen_id)
                prev_specimen = ep.specimen_id

            while True:
                if not self.prompter.on_prepare_episode(ep):
                    summary = {"completed": len(results), "total": len(schedule), "aborted": True, "episodes": results}
                    if log_path is not None:
                        Path(log_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    return summary
                self.arm.reset_for_episode(ep)
                meta = build_episode_metadata(self.config, ep, success=True)
                updates = getattr(self.arm, "episode_metadata_updates", None)
                if callable(updates):
                    meta.update(updates())   # values the arm actually used (#140: adjusted look pose)
                self.arm.start_recording(meta)
                ok, reason = self.arm.execute_expert(ep)
                if ok:
                    report = self.arm.stop_recording()
                    confirm = getattr(self.prompter, "on_episode_saved", None)
                    if callable(confirm) and not confirm(ep, report):
                        reject = getattr(self.arm, "reject_saved", None)
                        moved = reject(report) if callable(reject) else None
                        results.append({"episode_index": ep.episode_index, "success": False,
                                        "reason": "operator: not in the box", "rejected_to": moved})
                        break
                    results.append({"episode_index": ep.episode_index, "success": True, "report": report})
                    break
                self.arm.discard_recording()
                action = self.prompter.on_failure(ep, reason)
                if action == "retry":
                    continue
                results.append({"episode_index": ep.episode_index, "success": False, "reason": reason})
                if action == "abort":
                    summary = {"completed": len(results), "total": len(schedule), "aborted": True, "episodes": results}
                    if log_path is not None:
                        Path(log_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                    return summary
                break
        summary = {"completed": len(results), "total": len(schedule), "aborted": False, "episodes": results}
        if log_path is not None:
            Path(log_path).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
