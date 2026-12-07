"""Bounded, receive-time synchronized episode staging for offline ML export."""
from collections import Counter, deque
import json
import math
from pathlib import Path
import shutil
import threading
import uuid

from PIL import Image as PILImage


ACTION_SOURCES = ("dispatched", "label")
IMAGE_FORMATS = ("png", "jpeg", "ppm")


def _validate_metadata(metadata):
    if not isinstance(metadata, dict):
        raise ValueError("Episode metadata must be a mapping")
    required = ("instruction", "class_id", "box_id", "specimen_id", "position_cell", "session_id")
    if any(not isinstance(metadata.get(k), str) or not metadata[k].strip() for k in required):
        raise ValueError("Instruction and complete specimen/session metadata required")
    if type(metadata.get("distractor")) is not bool:
        raise ValueError("distractor must be boolean")
    return dict(metadata)


def vector(values):
    values = list(values)
    if len(values) != 7 or not all(math.isfinite(v) for v in values) or not 0 <= values[6] <= 1:
        raise ValueError("Expected six finite radians and gripper open fraction in [0,1]")
    return values


class Session:
    """Single writer, bounded input caches, atomic commit; unfinished episodes never export."""

    def __init__(self, root, metadata=None, joint_names=(), *, fps=10, max_age_s=0.15, max_skew_s=0.05,
                 action_source="dispatched", image_format="png", jpeg_quality=95):
        if not isinstance(fps, int) or not 1 <= fps <= 60:
            raise ValueError("fps must be an integer in 1..60")
        if not 0 < max_skew_s <= max_age_s <= 1:
            raise ValueError("Require 0 < max_skew_s <= max_age_s <= 1")
        if len(joint_names) != 6 or len(set(joint_names)) != 6:
            raise ValueError("Six unique ordered joint names required")
        if action_source not in ACTION_SOURCES:
            raise ValueError(f"action_source must be one of {ACTION_SOURCES}")
        if image_format not in IMAGE_FORMATS:
            raise ValueError(f"image_format must be one of {IMAGE_FORMATS}")
        if not 1 <= jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in 1..100")
        self.default_metadata = _validate_metadata(metadata) if metadata is not None else None
        self.metadata = self.default_metadata
        self.root, self.names = Path(root), list(joint_names)
        self.fps, self.max_age, self.max_skew = fps, max_age_s, max_skew_s
        self.action_source, self.image_format, self.jpeg_quality = action_source, image_format, jpeg_quality
        self.lock = threading.RLock()
        self.cache = {k: deque(maxlen=32) for k in ("base", "wrist", "state")}
        self.target = None
        self.label_target = None
        self.pending = None
        self.edges = set()

    def update(self, kind, now, value, source_stamp_s=None):
        if kind not in self.cache or not math.isfinite(now):
            raise ValueError("Invalid stream/time")
        if kind == "state":
            value = vector(value)
        else:
            width, height, rgb = value
            if not 0 < width <= 4096 or not 0 < height <= 4096 or len(rgb) != width * height * 3:
                raise ValueError("Expected packed RGB8 image")
            value = (width, height, bytes(rgb))
        with self.lock:
            queue = self.cache[kind]
            if queue and now < queue[-1][0]:
                raise ValueError("Receive time moved backwards")
            queue.append((now, source_stamp_s, value))

    def dispatched(self, now, target):
        with self.lock:
            self.target = (now, vector(target))

    def label(self, now, target):
        with self.lock:
            self.label_target = (now, vector(target))

    def invalidate(self, reason):
        with self.lock:
            self.target = None  # a failed dispatch must not seed a later episode
            self.label_target = None
            if self.pending:
                self.failures.append(str(reason))

    def start(self, now, metadata=None):
        resolved = _validate_metadata(metadata) if metadata is not None else self.default_metadata
        if resolved is None:
            raise ValueError("Episode metadata required to start recording")
        with self.lock:
            if self.pending:
                raise ValueError("An episode is already active")
            self.metadata = resolved
            self.root.mkdir(parents=True, exist_ok=True)
            self.pending = self.root / (".pending-" + uuid.uuid4().hex)
            self.pending.mkdir()
            self.request_start_s, self.start_s, self.next_slot = now, None, 0
            self.rows, self.drops, self.failures = [], Counter(), []
            self.shapes = {}

    def tick(self, now):
        with self.lock:
            if not self.pending:
                return
            if self.start_s is None:
                self.start_s = now
            # Nearest grid point tolerates ordinary sub-period timer jitter;
            # a delay of >= half a period is counted, never filled with duplicates.
            slot = int((now - self.start_s) * self.fps + 0.5)
            if slot < self.next_slot:
                return
            self.drops["scheduler"] += slot - self.next_slot
            self.next_slot = slot + 1
            samples = {}
            for kind, queue in self.cache.items():
                sample = next((v for v in reversed(queue) if v[0] <= now), None)
                if sample is None or now - sample[0] > self.max_age:
                    self.drops["missing_or_stale_" + kind] += 1
                    return
                samples[kind] = sample
            times = [s[0] for s in samples.values()]
            if max(times) - min(times) > self.max_skew:
                self.drops["receive_skew"] += 1
                return
            action_entry = self.label_target if self.action_source == "label" else self.target
            if action_entry is None or action_entry[0] > now:
                drop_key = "no_action_label" if self.action_source == "label" else "no_dispatched_action"
                self.drops[drop_key] += 1
                return
            row = {"frame_index": slot, "timestamp": slot / self.fps,
                   "capture_elapsed_s": now - self.start_s,
                   "observation.state": samples["state"][2], "action": list(action_entry[1]),
                   "action_elapsed_s": action_entry[0] - self.start_s,
                   "receive_elapsed_s": {k: s[0] - self.start_s for k, s in samples.items()},
                   "source_stamp_s": {k: s[1] for k, s in samples.items()}}
            ext = "jpg" if self.image_format == "jpeg" else self.image_format
            for camera in ("base", "wrist"):
                width, height, rgb = samples[camera][2]
                shape = (width, height)
                if camera in self.shapes and self.shapes[camera] != shape:
                    self.drops["image_shape_change"] += 1
                    return
                self.shapes[camera] = shape
                filename = f"{camera}-{slot:06d}.{ext}"
                out_path = self.pending / filename
                if self.image_format == "ppm":
                    out_path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + rgb)
                else:
                    img = PILImage.frombytes("RGB", (width, height), rgb)
                    if self.image_format == "png":
                        img.save(out_path, format="PNG", compress_level=3)
                    else:
                        img.save(out_path, format="JPEG", quality=self.jpeg_quality)
                row[camera] = filename
            self.rows.append(row)

    def stop(self, now):
        with self.lock:
            if not self.pending:
                raise ValueError("No active episode")
            elapsed = max(0.0, now - (self.start_s if self.start_s is not None else self.request_start_s))
            semantics = (
                "expert clean target label (six joint radians, gripper normalized open fraction)"
                if self.action_source == "label"
                else "last target successfully written by arm_driver backend; not measured state"
            )
            report = {"schema_version": 1, "fps": self.fps, "joint_names": self.names,
                      "metadata": self.metadata, "frames": self.rows,
                      "clock": "local monotonic receive time; source stamps preserved, not assumed synchronized",
                      "action_source": self.action_source, "image_format": self.image_format,
                      "action_semantics": semantics,
                      "units": "six joint radians, gripper normalized open fraction",
                      "max_age_s": self.max_age, "max_skew_s": self.max_skew,
                      "duration_s": elapsed, "frames_recorded": len(self.rows),
                      "scheduled_slots": self.next_slot, "dropped_frames": sum(self.drops.values()),
                      "drop_reasons": dict(self.drops), "motion_failures": self.failures,
                      "effective_rate_hz": len(self.rows) / elapsed if elapsed else 0,
                      "exportable": bool(self.rows) and not sum(self.drops.values()) and not self.failures}
            (self.pending / "episode.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            committed = self.root / ("episode-" + self.pending.name.removeprefix(".pending-"))
            self.pending.rename(committed)
            self.pending = None
            return committed, report

    def discard(self):
        with self.lock:
            if self.pending:
                shutil.rmtree(self.pending)
                self.pending = None

    def buttons(self, pressed, now, *, start=1, stop=2, discard=3):
        """Rising edges only; simultaneous controls fail closed by discarding."""
        with self.lock:
            pressed = set(pressed)
            edges, self.edges = pressed - self.edges, pressed
            controls = edges & {start, stop, discard}
            if discard in controls or len(controls) > 1:
                self.discard()
            elif stop in controls:
                return self.stop(now)
            elif start in controls:
                self.start(now)
            return None
