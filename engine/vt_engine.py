#!/usr/bin/env python3
"""Universal Offline Video Translator — AI engine.

A long-lived sidecar. Reads one JSON request per stdin line and writes one JSON
event per stdout line. Protocol:

  hello:    {"type":"hello","engineVersion":"1.0","ffmpeg":"bundled","voices":[...]}
  progress: {"type":"progress","stage":"transcribing","percent":5}
  done:     {"type":"done","detectedLanguage":"es","segmentCount":123,
             "srtPath":"...","assPath":"...","audioPath":"..."}
  error:    {"type":"error","message":"..."}

Operations: "subtitles" (ASR + translate → SRT/ASS) and "translate"
(ASR + translate + TTS → SRT/ASS + WAV). "bye" exits.
"""

from __future__ import annotations

import json
import os
import sys
import traceback

ENGINE_VERSION = "1.0"

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
PROJECT_DIR = os.path.dirname(HERE)


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log(message: str) -> None:
    sys.stderr.write(str(message).rstrip() + "\n")
    sys.stderr.flush()


def _voices():
    return [
        {"id": "female-1", "display": "Female 1 (warm)", "gender": "female", "language": "multi"},
        {"id": "female-2", "display": "Female 2 (bright)", "gender": "female", "language": "multi"},
        {"id": "female-3", "display": "Female 3 (calm)", "gender": "female", "language": "multi"},
        {"id": "male-1", "display": "Male 1 (deep)", "gender": "male", "language": "multi"},
        {"id": "male-2", "display": "Male 2 (clear)", "gender": "male", "language": "multi"},
        {"id": "male-3", "display": "Male 3 (young)", "gender": "male", "language": "multi"},
        {"id": "clone", "display": "Cloned voice (reference WAV)", "gender": "clone", "language": "multi"},
    ]


def _model_dir(model_name: str) -> str | None:
    # Candidate roots: walk up from PROJECT_DIR so the model is found both in the
    # source tree and when running from a build output directory.
    roots = []
    cur = PROJECT_DIR
    for _ in range(12):
        roots.append(cur)
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    roots.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))

    for root in roots:
        # 1. Direct folder layout (legacy / manually placed).
        candidate = os.path.join(root, "models", "whisper", f"faster-whisper-{model_name}")
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "model.bin")):
            return candidate
        # 2. HuggingFace hub cache layout.
        for base in (os.path.join(root, "models", "whisper"),
                     os.path.join(root, "hub")):
            hub = os.path.join(base, f"models--Systran--faster-whisper-{model_name}")
            snap_root = os.path.join(hub, "snapshots")
            if os.path.isdir(snap_root):
                try:
                    snaps = sorted(
                        (os.path.join(snap_root, d) for d in os.listdir(snap_root)
                         if os.path.isdir(os.path.join(snap_root, d))),
                        key=lambda p: os.path.getmtime(p),
                    )
                except OSError:
                    snaps = []
                for snap in reversed(snaps):
                    if os.path.isfile(os.path.join(snap, "model.bin")):
                        return snap
    return None


def _load_transcript(path: str):
    """(language, segments) from a saved transcript, or (None, []).

    The file holds {"language": ..., "segments": [...]}. A missing or
    broken file is not an error: the caller simply transcribes again.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return None, []
    except Exception as exc:  # noqa: BLE001
        log("transcript cache ignored: %s" % exc)
        return None, []
    if not isinstance(data, dict):
        return None, []
    segments = [s for s in data.get("segments") or []
                if isinstance(s, dict) and s.get("text")
                and "start" in s and "end" in s]
    return data.get("language") or None, segments


def _save_transcript(path: str, language, segments) -> None:
    # Write to a unique temp file, then rename. With parallel language jobs
    # for one part, two engines can save at the same time; a direct write
    # could leave a broken file that the next job then reads. On Windows a
    # rename can fail while another job reads the file, so retry for a few
    # seconds. The temp name carries the pid and thread id, so two engine
    # processes never share one temp file.
    import threading
    import time
    tmp = "%s.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())
    last_exc = None
    for _attempt in range(40):
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"language": language, "segments": segments},
                          fh, ensure_ascii=False)
            os.replace(tmp, path)
            return
        except OSError as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(0.1)
    log("cannot save transcript %s: %s" % (path, last_exc))


def handle_job(req: dict, want_tts: bool) -> None:
    import asr
    import media
    import translate
    import tts

    video = req["video"]
    out_dir = req["outDir"]
    base = req.get("base") or "output"
    target = req.get("target") or "en"
    source = req.get("source") or "auto"
    duration = float(req.get("duration") or 0.0)
    width = int(req.get("videoWidth") or 1920)
    height = int(req.get("videoHeight") or 1080)
    model_name = req.get("whisperModel") or "small"
    seg_path = req.get("segmentsPath") or ""
    src_lang = None if source in ("", "auto", None) else source

    os.makedirs(out_dir, exist_ok=True)

    # Transcript cache: one transcript per video, reused by every language
    # pass. The words are the same; only the transcribe step is skipped.
    # No segmentsPath (the app never sends one) means a fresh transcribe.
    # The saved language lets a reuse pass translate from the right source
    # language even when the request asks for auto detection.
    language, segments = _load_transcript(seg_path) if seg_path else (None, [])
    if segments:
        log("reusing transcript %s (%d segments, %s)"
            % (seg_path, len(segments), language))
    else:
        emit({"type": "progress", "stage": "transcribing", "percent": 5})

        def _asr_progress(pct, pos, total):
            emit({"type": "progress", "stage": "transcribing", "percent": pct})

        result = asr.transcribe(
            video,
            model_size=model_name,
            model_dir=_model_dir(model_name),
            language=src_lang,
            on_progress=_asr_progress,
        )
        segments = result["segments"]
        language = result.get("language") or src_lang
        if seg_path and segments:
            _save_transcript(seg_path, language, segments)
    if not segments:
        raise RuntimeError("No speech was detected in the video.")
    language = src_lang or language or ""

    emit({"type": "progress", "stage": "translating", "percent": 40})
    texts = [seg["text"] for seg in segments]

    def _tr_progress(pct, done, total):
        emit({"type": "progress", "stage": "translating", "percent": pct})

    translated = translate.translate_many(
        texts,
        language,
        target,
        on_progress=_tr_progress,
    )
    for seg, text in zip(segments, translated):
        seg["text_translated"] = text

    want_subs = bool(req.get("wantSubtitles", True))
    srt_path = ""
    ass_path = ""
    if want_subs:
        srt_path = os.path.join(out_dir, f"{base}.{target}.srt")
        ass_path = os.path.join(out_dir, f"{base}.{target}.ass")
        media.write_srt(segments, srt_path)
        media.write_ass(segments, ass_path, width=width, height=height,
                        style=req.get("subtitle"))

    audio_path = ""
    if want_tts:
        emit({"type": "progress", "stage": "synthesizing", "percent": 60})
        wavs = tts.synthesize(
            [seg["text_translated"] for seg in segments],
            target,
            req.get("voice"),
            out_dir,
            model=req.get("voiceModel") or "xtts-v2",
            clone_ref=req.get("cloneReference"),
        )
        emit({"type": "progress", "stage": "mixing", "percent": 85})
        audio_path = os.path.join(out_dir, f"{base}.{target}.wav")
        def _fit_progress(done, total):
            emit({"type": "progress", "stage": "fitting", "percent": 85})

        items = media.prepare_clips(
            [seg["start"] for seg in segments],
            [seg["end"] for seg in segments],
            wavs,
            duration,
            req.get("ffmpeg"),
            on_progress=_fit_progress,
        )
        media.build_track(items, duration, audio_path)

        style = req.get("narrationStyle")
        if style and style.lower() != "normal":
            emit({"type": "progress", "stage": "narration", "percent": 92})
            media.apply_narration_style(req.get("ffmpeg"), audio_path, style)

    emit({"type": "progress", "stage": "done", "percent": 100})
    emit({
        "type": "done",
        "detectedLanguage": language,
        "segmentCount": len(segments),
        "srtPath": srt_path,
        "assPath": ass_path,
        "audioPath": audio_path,
    })


def main() -> int:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    emit({
        "type": "hello",
        "engineVersion": ENGINE_VERSION,
        "ffmpeg": "bundled",
        "voices": _voices(),
    })

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:  # noqa: BLE001
            emit({"type": "error", "message": f"bad request: {exc}"})
            continue

        op = req.get("op")
        if op == "bye":
            break
        try:
            if op == "subtitles":
                handle_job(req, want_tts=False)
            elif op == "translate":
                handle_job(req, want_tts=True)
            else:
                emit({"type": "error", "message": f"unknown op: {op}"})
        except Exception as exc:  # noqa: BLE001
            log(traceback.format_exc())
            emit({"type": "error", "message": str(exc)})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
