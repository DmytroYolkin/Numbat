"""Offline neural TTS helper using Piper ONNX voices (lazy-imported)."""
from __future__ import annotations

import io
from pathlib import Path
import threading
from typing import Callable
import wave


def make_piper_synthesizer(model_path: Path, *, max_cache: int = 64) -> Callable[[str], bytes]:
    """Load a Piper ``.onnx`` voice and return a thread-safe, cached ``text -> wav_bytes`` callable."""
    multi = make_multi_voice_synthesizer({"default": model_path}, default_voice="default", max_cache=max_cache)
    return lambda text: multi(text, "default")


def make_multi_voice_synthesizer(
    voices: dict[str, Path],
    *,
    default_voice: str = "female",
    max_cache: int = 128,
) -> Callable[[str, str], bytes]:
    """Load named Piper ``.onnx`` voices and return ``(text, voice_name) -> wav_bytes``."""
    from piper import PiperVoice  # noqa: PLC0415

    if not voices:
        raise ValueError("voices mapping must not be empty")
    fallback = default_voice if default_voice in voices else next(iter(voices))
    loaded = {name: PiperVoice.load(str(path)) for name, path in voices.items()}
    lock = threading.Lock()
    cache: dict[tuple[str, str], bytes] = {}

    def _synthesize(text: str, voice_name: str = "") -> bytes:
        phrase = " ".join(text.split())
        if not phrase:
            raise ValueError("TTS text must not be empty")
        key_voice = voice_name if voice_name in loaded else fallback
        key = (key_voice, phrase)
        with lock:
            cached = cache.get(key)
            if cached is not None:
                return cached
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                loaded[key_voice].synthesize_wav(phrase, wf)
            wav_bytes = buf.getvalue()
            if len(cache) >= max_cache:
                cache.pop(next(iter(cache)))
            cache[key] = wav_bytes
            return wav_bytes

    return _synthesize
