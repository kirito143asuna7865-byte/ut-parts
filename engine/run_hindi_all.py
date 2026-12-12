#!/usr/bin/env python3
"""Batch-translate all Tras18 watermarked parts to Hindi (replace audio).

Optimized for speed: tiny Whisper model, greedy decoding (beam=1), VAD,
large translation batches, parallel TTS, and 2-way parallel part processing.
"""
import os, re, subprocess, sys, time, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
PROJECT_DIR = os.path.dirname(HERE)

PARTS_DIR = r"C:\Users\55h2k\Videos\Tras18_parts"
LOG = os.path.join(PARTS_DIR, "hindi_run.log")
FFMPEG = os.path.join(PROJECT_DIR, "ffmpeg", "ffmpeg.exe")
WORKERS = 1


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def probe(video):
    out = subprocess.run([FFMPEG, "-i", video], capture_output=True, text=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    txt = out.stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", txt)
    dur = 0.0
    if m:
        h, mm, s = m.groups()
        dur = int(h)*3600 + int(mm)*60 + float(s)
    m2 = re.search(r"Video:.*?,\s*(\d+)x(\d+)", txt)
    w, h = (1920, 1080)
    if m2:
        w, h = int(m2.group(1)), int(m2.group(2))
    return dur, w, h


def model_dir(name):
    import vt_engine
    return vt_engine._model_dir(name)


def feasibility():
    ok = True
    if not os.path.isfile(FFMPEG):
        log(f"FEASIBILITY FAIL: ffmpeg missing at {FFMPEG}"); ok = False
    import asr
    md = model_dir("tiny")
    if not (md and os.path.isdir(md)):
        log("FEASIBILITY WARN: tiny whisper model not found locally; will download")
    free = shutil.disk_usage(PARTS_DIR).free
    if free < 20 * 1024**3:
        log(f"FEASIBILITY WARN: low disk space ({free/1024**3:.1f} GB free)")
    try:
        import winrt  # noqa
    except Exception as e:
        log(f"FEASIBILITY WARN: winrt import issue: {e}")
    log(f"Feasibility check done (disk free {free/1024**3:.1f} GB)")
    return ok


def process_one(video, out_dir):
    import asr, media, translate, tts
    base = os.path.splitext(os.path.basename(video))[0]
    os.makedirs(out_dir, exist_ok=True)
    dur, w, h = probe(video)
    log(f"  [{base}] duration={dur:.1f}s size={w}x{h}")

    log(f"  [{base}] [1/4] transcribing (tiny, beam=1, VAD)")
    _last = {"p": -1}
    def _prog(pct, pos, tot):
        if pct - _last["p"] >= 10:
            _last["p"] = pct
            log(f"  [{base}] transcribe {pct}% ({pos:.0f}/{tot:.0f}s)")
    result = asr.transcribe(
        video,
        model_size="tiny",
        model_dir=model_dir("tiny"),
        language=None,
        on_progress=_prog,
    )
    segments = result["segments"]
    detected = result.get("language") or "en"
    log(f"  [{base}] detected={detected} segments={len(segments)}")
    if not segments:
        raise RuntimeError("No speech detected")

    asr.release_model()
    log(f"  [{base}] [2/4] translating to hi (batch=64)")
    texts = [s["text"] for s in segments]
    def _trprog(pct, done, total):
        log(f"  [{base}] translate {pct}% ({done}/{total})")
    translated = translate.translate_many(
        texts, detected if detected not in ("", "auto", None) else "en", "hi",
        on_progress=_trprog,
    )
    for seg, t in zip(segments, translated):
        seg["text_translated"] = t

    log(f"  [{base}] [3/4] synthesizing Hindi TTS (parallel)")
    wavs = tts.synthesize(
        [s["text_translated"] for s in segments],
        "hi", None, out_dir, model="windows", clone_ref=None,
    )
    log(f"  [{base}] synthesized {len(wavs)} wavs")

    log(f"  [{base}] [4/4] mixing audio track")
    audio_path = os.path.join(out_dir, f"{base}.hi.wav")
    items = list(zip([s["start"] for s in segments], wavs))
    media.build_track(items, dur, audio_path)
    log(f"  [{base}] audio ready")

    final_path = os.path.join(PARTS_DIR, f"{base}_hi.mp4")
    log(f"  [{base}] merging -> {final_path}")
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
           "-i", video, "-i", audio_path,
           "-map", "0:v:0", "-map", "1:a:0",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
           "-shortest", final_path]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg merge failed: {r.stderr[:500]}")
    log(f"  [{base}] DONE: {final_path}")
    return final_path


def main():
    if not feasibility():
        log("Feasibility failed; aborting")
        return
    parts = sorted(f for f in os.listdir(PARTS_DIR)
                   if f.startswith("part_") and f.endswith("_wm.mp4"))
    log(f"Found {len(parts)} parts to translate; workers={WORKERS}")

    jobs = []
    for name in parts:
        video = os.path.join(PARTS_DIR, name)
        out_dir = os.path.join(PARTS_DIR, "hindi_work", name.replace(".mp4", ""))
        final = os.path.join(PARTS_DIR, name.replace("_wm.mp4", "_wm_hi.mp4"))
        if os.path.isfile(final) and os.path.getsize(final) > 1_000_000:
            log(f"SKIP (already done): {name}")
            continue
        jobs.append((video, out_dir, name))

    if not jobs:
        log("Nothing to do.")
        return

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        fut_map = {ex.submit(process_one, v, d): n for (v, d, n) in jobs}
        for fut in as_completed(fut_map):
            name = fut_map[fut]
            try:
                res = fut.result()
                log(f"COMPLETED: {name} -> {res}")
            except Exception as e:
                log(f"FAILED: {name}: {e}")
    log(f"ALL DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
