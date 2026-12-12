"""Offline speech-to-text with faster-whisper.

faster-whisper decodes media through PyAV. Some PyAV builds reject the
``metadata_errors`` keyword that faster-whisper passes; the shim below strips it
so transcription works on those builds instead of crashing.
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
import sys

_MODEL = None
_MODEL_KEY = None


def _patch_av_metadata() -> None:
    try:
        import av

        original = av.open

        def open_compat(*args, **kwargs):
            kwargs.pop("metadata_errors", None)
            return original(*args, **kwargs)

        av.open = open_compat
    except Exception:
        # Not fatal: if PyAV is fine, leave it alone.
        pass


def _load_model(model_size: str, model_dir: str | None):
    global _MODEL, _MODEL_KEY
    key = (model_size, model_dir)
    if _MODEL is not None and _MODEL_KEY == key:
        return _MODEL

    from faster_whisper import WhisperModel

    device = "cpu"
    compute_type = "int8"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16"
    except Exception:
        pass

    if model_dir and os.path.isdir(model_dir):
        _MODEL = WhisperModel(model_dir, device=device, compute_type=compute_type)
    else:
        _MODEL = WhisperModel(model_size, device=device, compute_type=compute_type)
    _MODEL_KEY = key
    return _MODEL


def release_model():
    """Free the cached Whisper model to reclaim RAM (call between stages)."""
    global _MODEL, _MODEL_KEY
    try:
        del _MODEL
    except Exception:
        pass
    _MODEL = None
    _MODEL_KEY = None
    try:
        import gc
        gc.collect()
    except Exception:
        pass


def transcribe(video_path: str, model_size: str = "small",
               model_dir: str | None = None, language: str | None = None,
               on_progress=None) -> dict:
    """Return ``{"segments": [{"start","end","text"}], "language": "xx"}``."""
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    _patch_av_metadata()
    model = _load_model(model_size, model_dir)

    segments_iter, info = model.transcribe(
        video_path,
        language=language or None,
        vad_filter=True,
        beam_size=1,
        condition_on_previous_text=False,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    total_duration = float(getattr(info, "duration", 0.0) or 0.0)
    segments = []
    last_emit = 0.0
    import time as _time
    for seg in segments_iter:
        text = (seg.text or "").strip()
        if not text:
            continue
        segments.append({
            "start": float(seg.start),
            "end": float(seg.end),
            "text": text,
        })
        if on_progress is not None and total_duration > 0:
            now = _time.monotonic()
            if now - last_emit >= 2.0:
                last_emit = now
                pct = 5 + int(35 * min(1.0, float(seg.end) / total_duration))
                try:
                    on_progress(pct, float(seg.end), total_duration)
                except Exception:
                    pass

    return {"segments": segments, "language": getattr(info, "language", language or "en")}
