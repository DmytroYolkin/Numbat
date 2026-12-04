"""numbat_bench ModelPlugin for faster-whisper (EC-10, #18)."""
from __future__ import annotations

import importlib
import importlib.metadata
import io
from pathlib import Path
from typing import Any
import wave

import numpy as np

try:
    from numbat_bench.plugin import ModelPlugin as _BasePlugin
except ImportError:  # pragma: no cover - allows standalone import without bench installed

    class _BasePlugin:  # type: ignore[no-redef]
        name: str = "unnamed"

        def __init__(self, **options: Any) -> None:
            self.options = options


def pcm16_wav_to_float32(source: Path | bytes) -> tuple[np.ndarray, float]:
    """Load a 16 kHz mono 16-bit PCM WAV file/bytes into float32 [-1, 1] and duration_s."""
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    else:
        raw_bytes = source

    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        frames = wf.readframes(nframes)

    if channels != 1:
        raise ValueError(f"Expected mono WAV (1 channel), got {channels}")
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sampwidth}")
    if rate != 16000:
        raise ValueError(f"Expected 16000 Hz WAV, got {rate} Hz")

    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    duration_s = len(pcm) / float(rate)
    return pcm, duration_s


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class WhisperPlugin(_BasePlugin):
    """Benchmark faster-whisper transcription latency via numbat_bench.

    Options:
      model:        tiny.en | base.en | small.en (default: base.en)
      compute_type: int8 | float32 | float16 (default: int8)
      device:       cpu | cuda | auto (default: cpu)
      cpu_threads:  int (default: 0 = ctranslate2 auto)
      audio_path:   path to 16 kHz mono 16-bit PCM WAV clip (required)
      beam_size:    int (default: 1)
      vad_filter:   bool/str (default: false)
    """

    name = "faster-whisper"

    def load(self) -> None:
        audio_path = self.options.get("audio_path")
        if not audio_path:
            raise ValueError("WhisperPlugin requires --option audio_path=<16khz_mono.wav>")
        self.audio_path = Path(str(audio_path))
        self.raw_wav_bytes = self.audio_path.read_bytes()
        _, self.duration_s = pcm16_wav_to_float32(self.raw_wav_bytes)

        self.model_name = str(self.options.get("model", "base.en"))
        self.compute_type = str(self.options.get("compute_type", "int8"))
        self.device = str(self.options.get("device", "cpu"))
        self.cpu_threads = int(self.options.get("cpu_threads", 0))
        self.beam_size = int(self.options.get("beam_size", 1))
        vad_raw = str(self.options.get("vad_filter", "false")).strip().lower()
        self.vad_filter = vad_raw in ("1", "true", "yes")
        self.name = f"whisper-{self.model_name}"
        self.last_transcript = ""

        fw = importlib.import_module("faster_whisper")
        self._model = fw.WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
        )

    def sample_input(self, index: int) -> bytes:
        return self.raw_wav_bytes

    def preprocess(self, raw: bytes) -> np.ndarray:
        pcm, _ = pcm16_wav_to_float32(raw)
        return pcm

    def infer(self, x: np.ndarray) -> list[Any]:
        # Materialize the lazy generator inside infer() so full decoding is timed.
        segments, _info = self._model.transcribe(
            x,
            language="en",
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
        )
        return list(segments)

    def postprocess(self, y: list[Any]) -> str:
        text = " ".join(getattr(seg, "text", "").strip() for seg in y).strip()
        self.last_transcript = text
        return text

    def setup(self) -> dict[str, Any]:
        fw_ver = _pkg_version("faster-whisper")
        ct2_ver = _pkg_version("ctranslate2")
        return {
            "model_variant": self.model_name,
            "input_size": f"{self.duration_s:.2f}s @ 16kHz mono",
            "precision": self.compute_type,
            "runtime": f"faster-whisper {fw_ver} / ctranslate2 {ct2_ver}",
            "beam_size": self.beam_size,
            "vad_filter": self.vad_filter,
            "last_transcript": self.last_transcript,
        }
