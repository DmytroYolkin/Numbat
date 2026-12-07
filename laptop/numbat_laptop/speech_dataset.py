"""Recording plan, dataset storage, validation, and dataset card for #52 (SPE-01)."""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from typing import Any
import wave

from numbat_laptop.parser import CommandParser, ParseError

SPEAKER_COUNT = 10
CLIPS_PER_SPEAKER = 25
COMMANDS_PER_SPEAKER = 15
NEGATIVES_PER_SPEAKER = 10
EXPECTED_TOTAL = SPEAKER_COUNT * CLIPS_PER_SPEAKER
EXPECTED_COMMANDS = SPEAKER_COUNT * COMMANDS_PER_SPEAKER
EXPECTED_NEGATIVES = SPEAKER_COUNT * NEGATIVES_PER_SPEAKER

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9._-]{1,32}$")
SAFE_DEVICE_RE = re.compile(r"^[a-zA-Z0-9._-]{1,40}$")
VALID_ACTIONS = ("collect", "sort", "pause", "continue", "stop")
VALID_NEGATIVE_CATEGORIES = ("question", "negation", "unknown_object", "unrelated")

DEFAULT_COLLECT_TEMPLATES = [
    ("screwdriver", ("Collect all screwdrivers", "Collect all screwdriver")),
    ("eraser", ("Collect all erasers", "Collect all eraser")),
    ("glue_stick", ("Collect all glue sticks", "Collect all gluesticks")),
    ("small_block", ("Collect all small blocks", "Collect all blocks")),
    ("screwdriver", ("Collect all screw drivers", "Collect all screwdrivers")),
    ("eraser", ("Collect all erasers", "Collect all erasers")),
]

QUESTION_POOL = [
    "Stop?",
    "Pause?",
    "Should we collect all screwdrivers?",
    "Can you collect all erasers?",
    "Are we supposed to sort everything?",
    "Did you say continue?",
    "Is the glue stick in box three?",
    "Could we pause now?",
]

NEGATION_POOL = [
    "Do not stop",
    "Don't stop now",
    "Do not pause",
    "Don't collect all screwdrivers",
    "Do not collect all erasers",
    "Never sort everything",
    "Do not continue",
    "Don't collect all glue sticks",
]

UNKNOWN_OBJECT_POOL = [
    "Collect all pencils",
    "Collect all scissors",
    "Collect all markers",
    "Collect all bottles",
    "Collect all hammers",
    "Collect all notebooks",
]

UNRELATED_POOL = [
    "Please could you pause later",
    "Pause and stop",
    "Testing the microphone in the room",
    "Hello robot can you hear me",
    "Move to the charging station",
    "The weather looks nice today",
]


def _target_device_for_speaker(speaker_idx: int) -> str:
    if speaker_idx < 4:
        return "laptop"
    if speaker_idx < 7:
        return "phone_1"
    return "phone_2"


def build_recording_plan(config_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Build a balanced 250-clip recording plan (150 commands + 100 negatives across 10 speakers)."""
    parser = CommandParser(config_dir)
    configured_classes = {c["name"]: c for c in parser.classes}

    collect_variants: list[tuple[str, str]] = []
    for cls_name, phrases in DEFAULT_COLLECT_TEMPLATES:
        if cls_name in configured_classes:
            collect_variants.append((cls_name, phrases[0]))
        else:
            fallback = parser.classes[0]["name"]
            collect_variants.append((fallback, f"Collect all {fallback.replace('_', ' ')}"))

    plan: list[dict[str, Any]] = []
    for spk_idx in range(SPEAKER_COUNT):
        speaker_id = f"spk{spk_idx + 1:02d}"
        target_device = _target_device_for_speaker(spk_idx)

        commands: list[tuple[str, str, str, str]] = []
        for idx, (cls_name, fallback_phrase) in enumerate(collect_variants):
            # Vary singular/plural synonyms across speakers when available.
            synonyms = configured_classes.get(cls_name, {}).get("synonyms") or []
            if len(synonyms) > 1 and (spk_idx + idx) % 2 == 1:
                phrase = f"Collect all {synonyms[min(1, len(synonyms) - 1)]}"
            else:
                phrase = fallback_phrase
            commands.append(("collect", cls_name, phrase, "collect"))

        commands.extend([
            ("sort", "", "Sort everything", "sort"),
            ("sort", "", "Sort everything", "sort"),
            ("sort", "", "Sort everything", "sort"),
            ("pause", "", "Pause", "pause"),
            ("pause", "", "Pause", "pause"),
            ("continue", "", "Continue" if spk_idx % 2 == 0 else "Resume", "continue"),
            ("continue", "", "Resume" if spk_idx % 2 == 0 else "Continue", "continue"),
            ("stop", "", "Stop" if spk_idx % 2 == 0 else "Cancel", "stop"),
            ("stop", "", "Cancel" if spk_idx % 2 == 0 else "Stop", "stop"),
        ])

        negatives: list[tuple[str, str]] = [
            ("question", QUESTION_POOL[(spk_idx * 3 + 0) % len(QUESTION_POOL)]),
            ("question", QUESTION_POOL[(spk_idx * 3 + 1) % len(QUESTION_POOL)]),
            ("question", QUESTION_POOL[(spk_idx * 3 + 2) % len(QUESTION_POOL)]),
            ("negation", NEGATION_POOL[(spk_idx * 3 + 0) % len(NEGATION_POOL)]),
            ("negation", NEGATION_POOL[(spk_idx * 3 + 1) % len(NEGATION_POOL)]),
            ("negation", NEGATION_POOL[(spk_idx * 3 + 2) % len(NEGATION_POOL)]),
            ("unknown_object", UNKNOWN_OBJECT_POOL[(spk_idx * 2 + 0) % len(UNKNOWN_OBJECT_POOL)]),
            ("unknown_object", UNKNOWN_OBJECT_POOL[(spk_idx * 2 + 1) % len(UNKNOWN_OBJECT_POOL)]),
            ("unrelated", UNRELATED_POOL[(spk_idx * 2 + 0) % len(UNRELATED_POOL)]),
            ("unrelated", UNRELATED_POOL[(spk_idx * 2 + 1) % len(UNRELATED_POOL)]),
        ]

        speaker_items: list[dict[str, Any]] = []
        for idx, (action, obj_cls, phrase, category) in enumerate(commands):
            speaker_items.append({
                "split_type": "command",
                "category": category,
                "reference_transcript": phrase,
                "expected_action": action,
                "expected_object_class": obj_cls,
                "expected_rejection": False,
                "target_device": target_device,
                "target_distance_m": 0.5 if (idx + spk_idx) % 2 == 0 else 1.0,
            })
        for idx, (category, phrase) in enumerate(negatives):
            speaker_items.append({
                "split_type": "negative",
                "category": category,
                "reference_transcript": phrase,
                "expected_action": "",
                "expected_object_class": "",
                "expected_rejection": True,
                "target_device": target_device,
                "target_distance_m": 0.5 if (idx + spk_idx) % 2 == 0 else 1.0,
            })

        for item_idx, item in enumerate(speaker_items, start=1):
            plan.append({
                "clip_id": f"{speaker_id}_{item_idx:03d}",
                "speaker_id": speaker_id,
                "index_in_speaker": item_idx,
                **item,
            })
    return plan


def verify_plan_against_parser(plan: list[dict[str, Any]], parser: CommandParser) -> list[str]:
    """Verify every prompt in the plan matches CommandParser ground truth."""
    errors: list[str] = []
    for item in plan:
        clip_id = item["clip_id"]
        phrase = item["reference_transcript"]
        if item["split_type"] == "command":
            task_id = "task-plan-check" if item["expected_action"] in ("pause", "continue", "stop") else ""
            try:
                cmd = parser.parse(phrase, task_id=task_id, source="voice")
            except ParseError as exc:
                errors.append(f"{clip_id}: command {phrase!r} failed parser: {exc}")
                continue
            if cmd.action != item["expected_action"] or cmd.object_class != item["expected_object_class"]:
                errors.append(
                    f"{clip_id}: parser gave ({cmd.action!r}, {cmd.object_class!r}), "
                    f"expected ({item['expected_action']!r}, {item['expected_object_class']!r})"
                )
        else:
            try:
                cmd = parser.parse(phrase, task_id="task-plan-check", source="voice")
                errors.append(f"{clip_id}: negative {phrase!r} unexpectedly parsed as {cmd.action!r}")
            except ParseError:
                pass
    return errors


def _read_pcm16_frames(wav_bytes: bytes) -> tuple[bytes, float, float, float]:
    """Read 16 kHz mono PCM16 WAV bytes using actual payload length (handles streamed 0xFFFFFFFF headers)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    if channels != 1 or sampwidth != 2 or rate != 16000:
        raise ValueError(f"Expected 16 kHz mono PCM16 WAV, got {rate} Hz, {channels} ch, {sampwidth * 8}-bit")
    nframes = len(raw) // 2
    raw = raw[: nframes * 2]
    if nframes == 0:
        return b"", 0.0, 0.0, 0.0
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    sq_sum = 0.0
    peak_int = 0
    for s in samples:
        a = -s if s < 0 else s
        if a > peak_int:
            peak_int = a
        sq_sum += float(s) * float(s)
    rms = math.sqrt(sq_sum / len(samples)) / 32768.0
    peak = peak_int / 32768.0
    return raw, nframes / float(rate), rms, peak


def inspect_pcm16_wav(wav_bytes: bytes) -> tuple[float, float, float]:
    """Return (duration_s, rms, peak) for 16 kHz mono PCM16 WAV bytes."""
    _, duration_s, rms, peak = _read_pcm16_frames(wav_bytes)
    return duration_s, rms, peak


def canonicalize_pcm16_wav(wav_bytes: bytes) -> tuple[bytes, float, float, float]:
    """Return (canonical_wav_bytes, duration_s, rms, peak) with exact RIFF header sizes."""
    raw, duration_s, rms, peak = _read_pcm16_frames(wav_bytes)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(raw)
    return out.getvalue(), duration_s, rms, peak


def _decode_to_canonical_wav(audio_bytes: bytes) -> tuple[bytes, float, float, float]:
    """Decode browser audio (webm/mp4/ogg/wav) to canonical 16 kHz mono PCM16 WAV."""
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            return canonicalize_pcm16_wav(audio_bytes)
        except (ValueError, wave.Error):
            pass

    with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp_in:
        tmp_in.write(audio_bytes)
        in_path = Path(tmp_in.name)
    out_path = in_path.with_suffix(".wav")
    try:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(in_path), "-ar", "16000", "-ac", "1", str(out_path)],
            capture_output=True,
            timeout=15.0,
            check=False,
        )
        if proc.returncode != 0 or not out_path.is_file():
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg decode failed (rc={proc.returncode}): {err}")
        return canonicalize_pcm16_wav(out_path.read_bytes())
    finally:
        in_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)


def _ext_from_mime(mime_type: str) -> str:
    low = mime_type.lower()
    if "mp4" in low or "m4a" in low:
        return "mp4"
    if "ogg" in low:
        return "ogg"
    if "wav" in low:
        return "wav"
    return "webm"


class SpeechDatasetRecorder:
    """Thread-safe disk store for #52 speech clips and manifest.jsonl."""

    def __init__(
        self,
        root: str | Path,
        parser: CommandParser | None = None,
        config_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.clips_dir = self.root / "clips"
        self.raw_dir = self.root / "raw"
        self.plan_path = self.root / "plan.json"
        self.manifest_path = self.root / "manifest.jsonl"
        self.parser = parser or CommandParser(config_dir)
        self._lock = threading.Lock()

        self.root.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        if self.plan_path.is_file():
            self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        else:
            self.plan = build_recording_plan(config_dir)
            self.plan_path.write_text(json.dumps(self.plan, indent=2) + "\n", encoding="utf-8")
        self.plan_by_id = {item["clip_id"]: item for item in self.plan}

    def latest_entries(self) -> dict[str, dict[str, Any]]:
        """Read manifest.jsonl keeping the latest take for each clip_id."""
        with self._lock:
            if not self.manifest_path.is_file():
                return {}
            entries: dict[str, dict[str, Any]] = {}
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                entries[rec["clip_id"]] = rec
            return entries

    def audio_path_for(self, clip_id: str) -> Path:
        if clip_id not in self.plan_by_id:
            raise KeyError(f"Unknown clip_id {clip_id!r}")
        path = (self.clips_dir / f"{clip_id}.wav").resolve()
        if path.parent != self.clips_dir.resolve() or not path.is_file():
            raise FileNotFoundError(f"No recorded WAV for {clip_id!r}")
        return path

    def save_clip(
        self,
        audio_bytes: bytes,
        *,
        clip_id: str,
        speaker_id: str,
        device: str,
        distance_m: float,
        consent: bool,
        room: str = "quiet",
        mime_type: str = "",
        user_agent: str = "",
        speech_end_ms: float | None = None,
        max_clip_s: float = 6.0,
    ) -> dict[str, Any]:
        """Decode, check, and persist one recorded clip + manifest entry."""
        if clip_id not in self.plan_by_id:
            raise ValueError(f"Unknown clip_id: {clip_id!r}")
        if not consent:
            raise PermissionError("Speaker consent is required before saving clips")
        if not SAFE_ID_RE.match(speaker_id):
            raise ValueError("speaker_id must be 1..32 safe characters [a-zA-Z0-9._-]")
        if not SAFE_DEVICE_RE.match(device):
            raise ValueError("device must be 1..40 safe characters [a-zA-Z0-9._-]")
        if distance_m <= 0:
            raise ValueError("distance_m must be > 0")

        wav_bytes, duration_s, rms, peak = _decode_to_canonical_wav(audio_bytes)
        if duration_s > max_clip_s + 0.05:
            raise OverflowError(f"clip {duration_s:.1f} s > {max_clip_s:.0f} s")

        warnings: list[str] = []
        if duration_s < 0.30:
            warnings.append("too_short")
        if rms < 0.005:
            warnings.append("near_silent")
        if peak >= 0.99:
            warnings.append("clipping")

        sha256 = hashlib.sha256(wav_bytes).hexdigest()
        wav_rel = f"clips/{clip_id}.wav"
        raw_ext = _ext_from_mime(mime_type)
        raw_rel = f"raw/{clip_id}.{raw_ext}"
        prompt = self.plan_by_id[clip_id]

        record = {
            "clip_id": clip_id,
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
            "speaker_id": speaker_id,
            "device": device,
            "distance_m": float(distance_m),
            "room": room or "quiet",
            "consent": True,
            "split_type": prompt["split_type"],
            "category": prompt["category"],
            "reference_transcript": prompt["reference_transcript"],
            "expected_action": prompt["expected_action"],
            "expected_object_class": prompt["expected_object_class"],
            "expected_rejection": prompt["expected_rejection"],
            "wav_path": wav_rel,
            "raw_path": raw_rel,
            "duration_s": round(duration_s, 3),
            "rms": round(rms, 5),
            "peak": round(peak, 4),
            "sha256": sha256,
            "mime_type": mime_type,
            "user_agent": user_agent[:200],
            "speech_end_ms": speech_end_ms,
            "warnings": warnings,
        }

        with self._lock:
            (self.root / wav_rel).write_bytes(wav_bytes)
            (self.root / raw_rel).write_bytes(audio_bytes)
            with self.manifest_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        return record

    def status_summary(self) -> dict[str, Any]:
        entries = self.latest_entries()
        by_split = Counter(e["split_type"] for e in entries.values())
        by_speaker = Counter(e["speaker_id"] for e in entries.values())
        by_device = Counter(e["device"] for e in entries.values())
        by_distance = Counter(str(e["distance_m"]) for e in entries.values())
        by_action = Counter(e["expected_action"] for e in entries.values() if e["split_type"] == "command")
        by_negative = Counter(e["category"] for e in entries.values() if e["split_type"] == "negative")
        return {
            "total_planned": len(self.plan),
            "recorded_total": len(entries),
            "commands": by_split.get("command", 0),
            "negatives": by_split.get("negative", 0),
            "speakers": dict(sorted(by_speaker.items())),
            "devices": dict(sorted(by_device.items())),
            "distances_m": dict(sorted(by_distance.items())),
            "actions": dict(sorted(by_action.items())),
            "negative_categories": dict(sorted(by_negative.items())),
        }


def validate_dataset(
    root: str | Path,
    config_dir: str | Path | None = None,
    *,
    min_speakers: int = SPEAKER_COUNT,
) -> dict[str, Any]:
    """Validate that a recorded #52 dataset meets all SPE-01 / #52 completeness rules."""
    root_path = Path(root)
    parser = CommandParser(config_dir)
    recorder = SpeechDatasetRecorder(root_path, parser=parser, config_dir=config_dir)
    entries = recorder.latest_entries()
    errors: list[str] = []
    warnings: list[str] = []

    if len(entries) != EXPECTED_TOTAL:
        errors.append(f"Expected {EXPECTED_TOTAL} recorded clips, found {len(entries)}")

    missing_ids = [cid for cid in recorder.plan_by_id if cid not in entries]
    if missing_ids:
        errors.append(f"Missing {len(missing_ids)} planned clip(s), first few: {missing_ids[:5]}")

    by_split = Counter(e["split_type"] for e in entries.values())
    if by_split.get("command", 0) != EXPECTED_COMMANDS:
        errors.append(f"Expected {EXPECTED_COMMANDS} command clips, found {by_split.get('command', 0)}")
    if by_split.get("negative", 0) != EXPECTED_NEGATIVES:
        errors.append(f"Expected {EXPECTED_NEGATIVES} negative clips, found {by_split.get('negative', 0)}")

    speakers = {e["speaker_id"] for e in entries.values()}
    if len(speakers) < min_speakers:
        errors.append(f"Expected >= {min_speakers} distinct speakers, found {len(speakers)}")
    elif len(speakers) < SPEAKER_COUNT:
        warnings.append(
            f"Recorded with {len(speakers)} distinct speakers (< {SPEAKER_COUNT} in context/01 §9.1); "
            "record the §9.1 adjustment and get team sign-off"
        )

    devices = {e["device"] for e in entries.values()}
    phone_devices = {d for d in devices if "laptop" not in d.lower()}
    if not any("laptop" in d.lower() for d in devices):
        errors.append("Expected at least one laptop recording device")
    if len(phone_devices) < 2:
        errors.append(f"Expected >= 2 distinct phone devices, found {sorted(phone_devices)}")

    distances = {round(float(e["distance_m"]), 2) for e in entries.values()}
    for req_d in (0.5, 1.0):
        if req_d not in distances:
            errors.append(f"Missing recordings at distance {req_d} m")

    actions = {e["expected_action"] for e in entries.values() if e["split_type"] == "command"}
    for act in VALID_ACTIONS:
        if act not in actions:
            errors.append(f"Missing command action {act!r}")

    neg_cats = {e["category"] for e in entries.values() if e["split_type"] == "negative"}
    for cat in VALID_NEGATIVE_CATEGORIES:
        if cat not in neg_cats:
            errors.append(f"Missing negative category {cat!r}")

    plan_errors = verify_plan_against_parser(list(entries.values()), parser)
    errors.extend(plan_errors)

    durations: list[float] = []
    for clip_id, rec in entries.items():
        if rec.get("consent") is not True:
            errors.append(f"{clip_id}: missing consent=true")
        wav_file = root_path / rec.get("wav_path", "")
        if not wav_file.is_file():
            errors.append(f"{clip_id}: missing WAV file {wav_file}")
            continue
        wav_bytes = wav_file.read_bytes()
        digest = hashlib.sha256(wav_bytes).hexdigest()
        if digest != rec.get("sha256"):
            errors.append(f"{clip_id}: sha256 mismatch")
        try:
            dur, _, _ = inspect_pcm16_wav(wav_bytes)
            durations.append(dur)
            if not (0.20 <= dur <= 6.05):
                errors.append(f"{clip_id}: duration {dur:.2f} s outside [0.20, 6.05] s")
        except ValueError as exc:
            errors.append(f"{clip_id}: invalid WAV format ({exc})")
        if rec.get("warnings"):
            warnings.append(f"{clip_id}: {', '.join(rec['warnings'])}")

    summary = recorder.status_summary()
    if durations:
        durations_sorted = sorted(durations)
        summary["duration_min_s"] = round(durations_sorted[0], 3)
        summary["duration_median_s"] = round(durations_sorted[len(durations_sorted) // 2], 3)
        summary["duration_max_s"] = round(durations_sorted[-1], 3)
        summary["duration_total_s"] = round(sum(durations), 2)

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
    }


def render_dataset_card(
    root: str | Path,
    config_dir: str | Path | None = None,
    *,
    min_speakers: int = SPEAKER_COUNT,
) -> str:
    """Render a Markdown dataset card summarizing the recorded #52 speech dataset."""
    root_path = Path(root)
    report = validate_dataset(root_path, config_dir=config_dir, min_speakers=min_speakers)
    recorder = SpeechDatasetRecorder(root_path, config_dir=config_dir)
    entries = recorder.latest_entries()
    s = report["summary"]

    by_class = Counter(
        e["expected_object_class"]
        for e in entries.values()
        if e["split_type"] == "command" and e["expected_action"] == "collect"
    )
    manifest_bytes = recorder.manifest_path.read_bytes() if recorder.manifest_path.is_file() else b""
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()[:16] if manifest_bytes else "none"
    status_str = "VALID (pass)" if report["ok"] else f"INCOMPLETE ({len(report['errors'])} error(s))"

    lines = [
        "### Dataset Card — Numbat Voice Command Test Set (#52)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Status | {status_str} |",
        f"| Total clips | {s['recorded_total']} / {s['total_planned']} ({s['commands']} commands + {s['negatives']} negatives) |",
        f"| Distinct speakers | {len(s['speakers'])} |",
        f"| Devices | {', '.join(f'{k} ({v})' for k, v in s['devices'].items()) or 'none'} |",
        f"| Distances | {', '.join(f'{k} m ({v})' for k, v in s['distances_m'].items()) or 'none'} |",
        f"| Audio format | 16 kHz mono PCM16 WAV |",
        f"| Duration (min / med / max / total) | {s.get('duration_min_s', 0)} s / {s.get('duration_median_s', 0)} s / {s.get('duration_max_s', 0)} s / {s.get('duration_total_s', 0)} s |",
        f"| Manifest SHA-256 (prefix) | `{manifest_sha}` |",
        "",
        "#### Counts by Command Action & Object Class",
        "| Action / Class | Count |",
        "|---|---:|",
    ]
    for act, cnt in s["actions"].items():
        lines.append(f"| `{act}` | {cnt} |")
    for cls_name, cnt in sorted(by_class.items()):
        lines.append(f"| `collect` → `{cls_name}` | {cnt} |")

    lines.extend([
        "",
        "#### Counts by Negative Category",
        "| Category | Count |",
        "|---|---:|",
    ])
    for cat, cnt in s["negative_categories"].items():
        lines.append(f"| `{cat}` | {cnt} |")

    lines.extend([
        "",
        "#### Counts by Speaker",
        "| Speaker | Clips |",
        "|---|---:|",
    ])
    for spk, cnt in s["speakers"].items():
        lines.append(f"| `{spk}` | {cnt} |")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numbat-speech-dataset", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("init-plan", "status", "validate", "card"):
        p = sub.add_parser(name)
        p.add_argument("--dataset-dir", type=Path, required=True, help="External directory storing clips & manifest.jsonl")
        p.add_argument("--config-dir", default=None)
        if name in ("validate", "card"):
            p.add_argument(
                "--min-speakers",
                type=int,
                default=SPEAKER_COUNT,
                help=f"Minimum distinct speakers required (default {SPEAKER_COUNT} per §9.1)",
            )

    args = ap.parse_args(argv)
    if args.cmd == "init-plan":
        rec = SpeechDatasetRecorder(args.dataset_dir, config_dir=args.config_dir)
        print(json.dumps({"ok": True, "plan_path": str(rec.plan_path), "total_planned": len(rec.plan)}, indent=2))
        return 0
    if args.cmd == "status":
        rec = SpeechDatasetRecorder(args.dataset_dir, config_dir=args.config_dir)
        print(json.dumps(rec.status_summary(), indent=2))
        return 0
    if args.cmd == "validate":
        res = validate_dataset(args.dataset_dir, config_dir=args.config_dir, min_speakers=args.min_speakers)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "card":
        print(render_dataset_card(args.dataset_dir, config_dir=args.config_dir, min_speakers=args.min_speakers), end="")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
