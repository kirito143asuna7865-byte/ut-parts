"""Subtitle and audio helpers (no external media libraries required)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import wave

import numpy as np

TARGET_RATE = 24000

# Offline "emotional narration" shaping. Each filter deepens/warms the voice,
# evens out the level and adds presence, so a flat TTS voice reads like a
# storyteller. All processing is local FFmpeg — no cloud.
NARRATION_FILTERS = {
    "storyteller": (
        "asetrate=24000*0.92,aresample=24000,atempo=1.0870,"
        "highpass=f=75,bass=g=5,"
        "acompressor=threshold=0.12:ratio=3:attack=15:release=200:makeup=2,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    ),
    "warm": (
        "asetrate=24000*0.97,aresample=24000,atempo=1.0309,"
        "bass=g=3,loudnorm=I=-16:TP=-1.5"
    ),
    "dramatic": (
        "asetrate=24000*0.90,aresample=24000,atempo=1.1111,"
        "highpass=f=60,bass=g=6,"
        "acompressor=threshold=0.10:ratio=4:attack=10:release=150:makeup=3,"
        "loudnorm=I=-15:TP=-1.0:LRA=9"
    ),
    "flirty": (
        # Soft, low, close voice: pitch down a little, warm chest tone,
        # gentle tremble, light room, then an even level.
        # "{r}" is replaced by the real sample rate of the file.
        "asetrate={r}*0.92,aresample={r},atempo=1.0870,"
        "highpass=f=90,bass=g=4:f=190,treble=g=2:f=4200,"
        "vibrato=f=4.0:d=0.02,"
        "acompressor=threshold=0.12:ratio=3:attack=12:release=180:makeup=3,"
        "aecho=0.9:0.5:9:0.04,"
        "loudnorm=I=-17:TP=-1.5:LRA=9"
    ),
    "tempting": (
        # Low, slow and close: pitch down, soft chest tone, slow sway,
        # a short room echo, then an even level.
        "asetrate={r}*0.90,aresample={r},atempo=1.1111,"
        "highpass=f=85,bass=g=5:f=180,treble=g=1:f=4500,"
        "vibrato=f=4.0:d=0.02,"
        "acompressor=threshold=0.12:ratio=3:attack=15:release=200:makeup=3,"
        "aecho=0.9:0.55:12:0.05,"
        "loudnorm=I=-17:TP=-1.5:LRA=9"
    ),
    "seducing": (
        # Softest and slowest: deeper pitch, warm lows, slow tremble,
        # longer echo, quiet and even.
        "asetrate={r}*0.88,aresample={r},atempo=1.1364,"
        "highpass=f=80,bass=g=6:f=170,treble=g=1:f=4000,"
        "vibrato=f=3.5:d=0.02,"
        "acompressor=threshold=0.10:ratio=3:attack=18:release=220:makeup=3,"
        "aecho=0.9:0.6:16:0.05,"
        "loudnorm=I=-17:TP=-1.5:LRA=8"
    ),
    "cute": (
        # Higher and brighter: pitch up a little, light treble, no bass,
        # then an even level.
        "asetrate={r}*1.10,aresample={r},atempo=0.9091,"
        "highpass=f=110,treble=g=4:f=3500,"
        "acompressor=threshold=0.15:ratio=2:attack=10:release=150:makeup=2,"
        "loudnorm=I=-16:TP=-1.5:LRA=9"
    ),
    "chilling": (
        # Dark and slow: low pitch, soft highs, slow tremble,
        # a long room echo, quiet and even.
        "asetrate={r}*0.93,aresample={r},atempo=1.0753,"
        "highpass=f=70,lowpass=f=7000,bass=g=4:f=160,"
        "vibrato=f=3.0:d=0.02,"
        "acompressor=threshold=0.14:ratio=3:attack=25:release=300:makeup=2,"
        "aecho=0.9:0.65:25:0.06,"
        "loudnorm=I=-18:TP=-2:LRA=8"
    ),
    "calm": (
        "highpass=f=70,lowpass=f=8000,"
        "acompressor=threshold=0.20:ratio=2:attack=20:release=250,"
        "loudnorm=I=-18:TP=-2"
    ),
    # --- extra base shapes used by the emotion names below -----------------
    "bright": (
        "asetrate={r}*1.04,aresample={r},atempo=0.9615,"
        "highpass=f=100,treble=g=3:f=4000,"
        "acompressor=threshold=0.15:ratio=2.5:attack=10:release=150:makeup=2,"
        "loudnorm=I=-16:TP=-1.5:LRA=9"
    ),
    "soft": (
        "asetrate={r}*0.97,aresample={r},atempo=1.0309,"
        "highpass=f=80,lowpass=f=7500,bass=g=2:f=200,"
        "acompressor=threshold=0.18:ratio=2:attack=25:release=280,"
        "loudnorm=I=-19:TP=-2"
    ),
    "aggressive": (
        "asetrate={r}*0.88,aresample={r},atempo=1.1364,"
        "highpass=f=110,bass=g=6:f=170,treble=g=3:f=3800,"
        "acompressor=threshold=0.08:ratio=5:attack=5:release=90:makeup=4,"
        "loudnorm=I=-14:TP=-1.0:LRA=8"
    ),
    "tense": (
        "asetrate={r}*0.95,aresample={r},atempo=1.0526,"
        "highpass=f=95,bass=g=2:f=190,"
        "vibrato=f=6.0:d=0.02,"
        "acompressor=threshold=0.10:ratio=4:attack=8:release=120:makeup=3,"
        "loudnorm=I=-15:TP=-1.0:LRA=8"
    ),
    "whisper": (
        "asetrate={r}*0.96,aresample={r},atempo=1.0417,"
        "highpass=f=200,lowpass=f=6500,treble=g=2:f=3000,"
        "acompressor=threshold=0.08:ratio=6:attack=5:release=120:makeup=2,"
        "aecho=0.95:0.5:7:0.03,"
        "loudnorm=I=-20:TP=-2"
    ),
}


# Emotion names, grouped by the base shape above. The GUI shows these names
# in the Emotional voice list; each name uses its base shape at runtime.
EMOTION_MAP = {
    # anger
    "anger": "aggressive", "rage": "aggressive", "fury": "aggressive",
    "wrath": "aggressive", "annoyance": "tense", "irritation": "tense",
    "frustration": "tense", "hatred": "aggressive", "disgust": "aggressive",
    "contempt": "dramatic",
    # happiness
    "happiness": "bright", "joy": "bright", "delight": "bright",
    "cheerfulness": "bright", "excitement": "bright", "euphoria": "bright",
    "bliss": "warm", "contentment": "warm", "satisfaction": "warm",
    # sadness
    "sadness": "soft", "sorrow": "soft", "grief": "soft",
    "melancholy": "soft", "misery": "soft", "heartbreak": "soft",
    "despair": "whisper", "depression": "whisper", "loneliness": "whisper",
    # fear
    "fear": "tense", "terror": "tense", "horror": "chilling",
    "panic": "tense", "anxiety": "tense", "nervousness": "tense",
    "worry": "tense", "unease": "tense", "dread": "chilling",
    "foreboding": "chilling",
    # surprise
    "surprise": "bright", "shock": "dramatic", "amazement": "bright",
    "astonishment": "bright", "wonder": "bright", "bewilderment": "tense",
    # love
    "love": "warm", "affection": "warm", "passion": "seducing",
    "romance": "flirty", "adoration": "warm", "devotion": "warm",
    "tenderness": "soft", "yearning": "soft", "longing": "soft",
    # confidence
    "confidence": "dramatic", "determination": "dramatic",
    "resolve": "dramatic", "conviction": "dramatic", "authority": "dramatic",
    "dominance": "aggressive", "boldness": "dramatic", "courage": "dramatic",
    "bravery": "dramatic",
    # embarrassment
    "embarrassment": "cute", "shame": "soft", "guilt": "soft",
    "regret": "soft", "remorse": "soft", "humiliation": "soft",
    # curiosity
    "curiosity": "bright", "suspicion": "tense", "distrust": "tense",
    "doubt": "tense", "confusion": "tense", "interest": "bright",
    "fascination": "bright",
    # jealousy
    "jealousy": "tense", "envy": "tense", "greed": "aggressive",
    "possessiveness": "aggressive", "obsession": "tense",
    "desire": "seducing", "craving": "seducing", "temptation": "tempting",
    # compassion
    "compassion": "warm", "empathy": "warm", "sympathy": "warm",
    "kindness": "warm", "mercy": "soft", "forgiveness": "soft",
    # pride
    "pride": "dramatic", "arrogance": "dramatic", "ego": "dramatic",
    "boastfulness": "dramatic", "superiority": "dramatic",
    # calmness
    "calmness": "calm", "peacefulness": "calm", "serenity": "calm",
    "tranquility": "calm", "relaxation": "calm", "relief": "calm",
    # drive
    "perseverance": "dramatic", "persistence": "dramatic",
    "resilience": "dramatic", "motivation": "bright", "ambition": "dramatic",
    # admiration
    "admiration": "warm", "respect": "warm", "reverence": "warm",
    "awe": "bright", "inspiration": "bright",
    # humour
    "playfulness": "cute", "humor": "bright", "comedy": "bright",
    "amusement": "bright", "mischief": "cute", "sarcasm": "tense",
    "mockery": "tense", "irony": "tense", "wit": "bright",
    # hostility
    "vengeance": "aggressive", "malice": "aggressive",
    "cruelty": "aggressive", "hostility": "aggressive",
    "aggression": "aggressive", "ruthlessness": "aggressive",
    # defeat
    "hopelessness": "whisper", "helplessness": "whisper",
    "powerlessness": "whisper", "defeat": "whisper",
    "exhaustion": "whisper", "burnout": "whisper",
    # victory
    "triumph": "dramatic", "victory": "dramatic", "glory": "dramatic",
    "fulfillment": "warm", "achievement": "dramatic",
    # suspense
    "suspense": "chilling", "tension": "tense", "anticipation": "bright",
    "expectation": "bright",
    # named voices
    "neutral": "normal", "happy": "bright", "sad": "soft",
    "angry": "aggressive", "fearful": "tense", "excited": "bright",
    "surprised": "bright", "confident": "dramatic", "determined": "dramatic",
    "romantic": "flirty", "embarrassed": "cute", "proud": "dramatic",
    "evil": "chilling", "menacing": "chilling", "mischievous": "cute",
    "sarcastic": "tense", "desperate": "whisper", "hopeful": "bright",
    "heartbroken": "soft", "mysterious": "chilling", "energetic": "bright",
    "gentle": "soft", "caring": "warm", "commanding": "dramatic",
    "shy": "cute", "playful": "cute", "arrogant": "dramatic",
    "frustrated": "tense",
}

# Register every emotion name as a usable style name.
for _name, _base in EMOTION_MAP.items():
    if _name not in NARRATION_FILTERS and _base in NARRATION_FILTERS:
        NARRATION_FILTERS[_name] = NARRATION_FILTERS[_base]


# ------------------------------------------------------------------ subtitles

def _fmt_srt(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_ass(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6_000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def write_srt(segments, path: str) -> None:
    lines = []
    for i, seg in enumerate(segments, start=1):
        text = (seg.get("text_translated") or seg.get("text") or "").strip()
        lines.append(str(i))
        lines.append(f"{_fmt_srt(seg['start'])} --> {_fmt_srt(seg['end'])}")
        lines.append(text)
        lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def _ass_colour(hex_colour: str) -> str:
    value = (hex_colour or "#FFFFFF").strip().lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    if len(value) != 6:
        value = "FFFFFF"
    r, g, b = value[0:2], value[2:4], value[4:6]
    return f"&H00{b}{g}{r}".upper()


def write_ass(segments, path: str, width: int = 1920, height: int = 1080,
              style: dict | None = None) -> None:
    style = style or {}
    font = style.get("font") or "Segoe UI"
    size = int(style.get("size") or 22)
    colour = _ass_colour(style.get("color") or "#FFFFFF")
    outline = int(style.get("border") or 2)
    shadow = int(style.get("shadow") or 1)
    position = (style.get("position") or "bottom").lower()
    align = {"top": 8, "middle": 5, "bottom": 2}.get(position, 2)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {int(width)}
PlayResY: {int(height)}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{size},{colour},&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,{outline},{shadow},{align},20,20,24,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []
    for seg in segments:
        text = (seg.get("text_translated") or seg.get("text") or "").strip()
        text = text.replace("\r", "").replace("\n", "\\N")
        events.append(
            f"Dialogue: 0,{_fmt_ass(seg['start'])},{_fmt_ass(seg['end'])},Default,,0,0,0,,{text}"
        )

    with open(path, "w", encoding="utf-8") as fh:
        fh.write(header + "\n".join(events) + "\n")


# --------------------------------------------------------------------- audio

def _read_wav(path: str):
    with wave.open(path, "rb") as wav:
        channels = wav.getnchannels()
        rate = wav.getframerate()
        width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if width == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return None, rate

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def _resample(data, rate, target):
    if rate == target or len(data) == 0:
        return data
    count = int(round(len(data) * target / rate))
    if count <= 0:
        return data
    src = np.arange(len(data), dtype=np.float64)
    dst = np.linspace(0, len(data) - 1, count)
    return np.interp(dst, src, data).astype(np.float32)


def _wav_frames(path: str):
    """Frame count and rate from a WAV header, without reading the samples."""
    try:
        with wave.open(path, "rb") as wav:
            return int(wav.getnframes()), int(wav.getframerate())
    except Exception:  # noqa: BLE001
        return 0, TARGET_RATE


def _trim_silence(data, rate: int, threshold: float = 0.01,
                  pad: float = 0.05):
    """Drop the silent head and tail of a clip, keep a short pad."""
    if len(data) == 0:
        return data
    loud = np.flatnonzero(np.abs(data) > threshold)
    if len(loud) == 0:
        return data[:0]
    keep = int(pad * rate)
    start = max(0, int(loud[0]) - keep)
    end = min(len(data), int(loud[-1]) + keep + 1)
    return data[start:end]


def _write_wav(path: str, data, rate: int) -> str:
    """Write mono float samples to a 16-bit WAV file."""
    pcm = np.clip(np.asarray(data, dtype=np.float32), -1.0, 1.0)
    with wave.open(path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((pcm * 32767.0).astype(np.int16).tobytes())
    return path


def _time_stretch(ffmpeg: str, wav_path: str, speed: float, out_path: str) -> str:
    """Speed a clip up without changing its pitch (FFmpeg atempo).

    Returns ``wav_path`` unchanged when no stretch is needed or FFmpeg fails."""
    if speed <= 1.005 or not ffmpeg or not os.path.isfile(ffmpeg):
        return wav_path
    chain = []
    left = float(speed)
    while left > 2.0:
        chain.append("atempo=2.0")
        left /= 2.0
    chain.append("atempo=%.4f" % left)
    try:
        done = subprocess.run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
             "-i", wav_path, "-af", ",".join(chain),
             "-ar", str(TARGET_RATE), "-ac", "1", out_path],
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if done.returncode == 0 and os.path.isfile(out_path) and os.path.getsize(out_path) > 44:
            return out_path
    except Exception:  # noqa: BLE001
        pass
    try:
        if os.path.isfile(out_path):
            os.remove(out_path)
    except OSError:
        pass
    return wav_path


def prepare_clips(starts, ends, wavs, duration: float, ffmpeg: str | None = None,
                  max_speed: float = 1.6, rate: int = TARGET_RATE,
                  on_progress=None, max_gap: float = 0.6) -> list:
    """Fit every spoken clip into the time slot of its segment.

    A translated line is often longer than the original line. Placed as-is, it
    runs into the next line and both become hard to follow. This trims the
    silence at both ends, speeds the clip up a little when needed, and cuts the
    tail as a last resort, so no two lines overlap.

    Returns ``[(start_seconds, wav_path)]`` in time order.
    """
    total = len([w for w in wavs if w and os.path.isfile(w)])
    items = []
    done = 0
    prev_end = None
    for i, (start, end, wav) in enumerate(zip(starts, ends, wavs)):
        done += 1
        if on_progress and total and done % 20 == 0:
            on_progress(done, total)
        if not wav or not os.path.isfile(wav):
            continue
        data, clip_rate = _read_wav(wav)
        if data is None or len(data) == 0:
            continue
        data = _trim_silence(_resample(data, clip_rate, rate), rate)
        if len(data) == 0:
            continue

        start = max(0.0, float(start))
        slot_end = float(end) if end and float(end) > start else float(duration or start)
        slot = max(0.3, slot_end - start)
        length = len(data) / rate

        path = wav
        if length > slot + 0.02:
            # Speed up the trimmed clip (not the raw one) so it fits its slot.
            folder = os.path.dirname(wav)
            trimmed = os.path.join(folder, "trim_%05d.wav" % i)
            fitted = os.path.join(folder, "fit_%05d.wav" % i)
            _write_wav(trimmed, data, rate)
            speed = min(max_speed, length / slot)
            path = _time_stretch(ffmpeg or "", trimmed, speed, fitted)
            if path != fitted:
                # FFmpeg failed: cut the tail as a last resort.
                keep = max(1, int(slot * rate))
                _write_wav(fitted, data[:keep], rate)
                path = fitted
            else:
                frames, fitted_rate = _wav_frames(fitted)
                if frames and frames / float(fitted_rate or rate) > slot + 0.02:
                    cut = _read_wav(fitted)
                    if cut[0] is not None:
                        _write_wav(fitted, cut[0][:max(1, int(slot * rate))], rate)
            try:
                os.remove(trimmed)
            except OSError:
                pass

        # Long dead air between two lines sounds broken. Pull the line
        # earlier when the pause is longer than max_gap seconds.
        clip_len = 0.0
        frames, fitted_rate = _wav_frames(path)
        if frames > 0:
            clip_len = frames / float(fitted_rate or rate)
        if max_gap and prev_end is not None:
            gap = start - prev_end
            if gap > max_gap:
                start = max(0.0, prev_end + max_gap)
        if clip_len <= 0:
            clip_len = length

        items.append((start, path))
        prev_end = start + clip_len
    return items


def build_track(items, duration: float, out_path: str, rate: int = TARGET_RATE,
                chunk_seconds: float = 10.0) -> str:
    """Mix ``items`` = [(start_seconds, wav_path)] onto a silent track.

    Streams the output in fixed-size chunks and loads each clip only while it
    plays, so a 10-hour video needs little memory. Every clip gets a 10 ms fade
    in and out, which removes the click at the splice points."""
    clips = []
    for start, wav_path in items:
        if not wav_path or not os.path.isfile(wav_path):
            continue
        frames, clip_rate = _wav_frames(wav_path)
        if frames <= 0:
            continue
        length = int(round(frames * rate / float(clip_rate or rate)))
        if length <= 0:
            continue
        clips.append((max(0.0, float(start)), wav_path, length))

    clips.sort(key=lambda c: c[0])

    end = float(duration or 0.0)
    for start, _path, length in clips:
        end = max(end, start + length / rate)
    total = int(end * rate) + rate  # one second of tail padding

    chunk = max(1, int(chunk_seconds * rate))
    fade = max(1, int(0.01 * rate))

    with wave.open(out_path, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)

        ci = 0
        n_clips = len(clips)
        cache_index = -1
        cache = None
        for chunk_start in range(0, total, chunk):
            chunk_end = min(chunk_start + chunk, total)
            acc = np.zeros(chunk_end - chunk_start, dtype=np.float32)

            # Skip clips that end before this chunk starts.
            while ci < n_clips and (int(clips[ci][0] * rate) + clips[ci][2]) <= chunk_start:
                ci += 1

            j = ci
            while j < n_clips and int(clips[j][0] * rate) < chunk_end:
                start, path, length = clips[j]
                cs = int(start * rate)
                if j != cache_index:
                    data, clip_rate = _read_wav(path)
                    if data is None or len(data) == 0:
                        j += 1
                        continue
                    data = _resample(data, clip_rate, rate)
                    data = _trim_silence(data, rate)
                    # Leave headroom: a TTS clip can peak at full scale, and
                    # clipping sounds like a torn, buzzing voice.
                    peak = float(np.max(np.abs(data))) if len(data) else 0.0
                    if peak > 0.89:
                        data = data * (0.89 / peak)
                    if len(data) > 2 * fade:
                        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                        data[:fade] *= ramp
                        data[-fade:] *= ramp[::-1]
                    cache = data
                    cache_index = j
                data = cache
                if data is None:
                    j += 1
                    continue
                o0 = max(cs, chunk_start)
                o1 = min(cs + len(data), chunk_end)
                if o1 > o0:
                    acc[o0 - chunk_start:o1 - chunk_start] += data[o0 - cs:o1 - cs]
                j += 1

            pcm = np.clip(acc, -1.0, 1.0)
            out.writeframes((pcm * 32767.0).astype(np.int16).tobytes())
    return out_path


def apply_narration_style(ffmpeg: str | None, wav_path: str, style: str | None) -> str:
    """Apply an offline "narration" filter to ``wav_path`` in place."""
    name = (style or "normal").strip().lower()
    filt = NARRATION_FILTERS.get(name)
    if not filt or not ffmpeg or not os.path.isfile(ffmpeg) or not os.path.isfile(wav_path):
        return wav_path

    rate = TARGET_RATE
    try:
        with wave.open(wav_path, "rb") as src_wav:
            rate = int(src_wav.getframerate()) or TARGET_RATE
    except Exception:  # noqa: BLE001
        pass
    filt = filt.replace("{r}", str(rate))

    styled = os.path.abspath(wav_path) + ".styled.wav"
    try:
        completed = subprocess.run(
            [os.path.abspath(ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
             "-i", os.path.abspath(wav_path), "-af", filt,
             "-ar", str(rate), "-ac", "1", styled],
            check=False, capture_output=True, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0:
            sys.stderr.write("style ffmpeg failed (%s): %s\n" % (
                completed.returncode, (completed.stderr or "")[-400:]))
        elif os.path.isfile(styled) and os.path.getsize(styled) > 0:
            # Windows can hold the file for a moment (virus scan); retry.
            for attempt in range(6):
                try:
                    os.replace(styled, wav_path)
                    break
                except OSError as exc:
                    if attempt == 5:
                        sys.stderr.write("style replace failed: %s\n" % exc)
                    else:
                        time.sleep(1.0)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write("style error: %s\n" % exc)
    finally:
        try:
            if os.path.isfile(styled):
                os.remove(styled)
        except Exception:
            pass
    return wav_path
