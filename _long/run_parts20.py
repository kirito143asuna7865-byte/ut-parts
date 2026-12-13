"""Translate the long merged Spanish video into Hindi, in 20 parts.

One folder holds the result: "Hindi Parts20/Part 01.mp4" ... "Part 20.mp4",
each with a .srt next to it. Each part gets the fixed end clip and a new
random end clip (endings20.py). The script can be stopped and started again:
a part that is already finished is skipped.

Parallel: every part and every language is one job in one queue. All jobs
queue up together, and up to JOBS engine jobs run at the same time
(default 4, measured safe for this PC: 16 GB RAM). English, Telugu and
Hindi for the same part therefore run together, and different parts run
together too. A RAM guard waits before a new engine starts if free RAM
is low, so the job does not crash. Each language job writes into its own
subfolder, so the per-sentence tts_*.wav files never clash. One
transcript per part is saved and reused by the three language jobs.
Each engine gets 3 CPU threads (UT_THREADS), so engines share CPU fairly.

Test overrides: UT_PARTS=1 UT_SRC=... UT_OUT=... UT_JOBS=2 (limit the pool).
UT_RAM_FLOOR_MB=3000 (RAM guard floor).
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import endings20  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

SRC = (
    "C:/Users/55h2k/Videos/4K Video Downloader+/"
    "✨ Reencarnación Oscura Despierta y su Hermana lo Amenaza con un Cuchillo - Resumen Manhwa_merged.mp4"
)
OUT_DIR = os.path.join("C:/Users/55h2k/Videos/4K Video Downloader+", "Hindi Parts20")
CUT_DIR = os.path.join(HERE, "cut20")
WORK_DIR = os.path.join(HERE, "work20")
WM1 = os.path.join(HERE, "wm1.jpeg")
WM2 = os.path.join(HERE, "wm2.png")
LOG = os.path.join(HERE, "run20.log")
STATUS = os.path.join(HERE, "status20.txt")

# Tools can be replaced with UT_PYTHON, UT_ENGINE, UT_FFMPEG, UT_FFPROBE.
# Defaults are the Windows files of this PC. A Linux server sets its own.
PY = os.environ.get("UT_PYTHON") or os.path.join(PROJECT, ".venv", "Scripts", "python.exe")
ENGINE = os.environ.get("UT_ENGINE") or os.path.join(PROJECT, "engine", "vt_engine.py")
FFMPEG = os.environ.get("UT_FFMPEG") or os.path.join(PROJECT, "ffmpeg", "ffmpeg.exe")
FFPROBE = os.environ.get("UT_FFPROBE") or os.path.join(PROJECT, "ffmpeg", "ffprobe.exe")
# Video encoder for the mux. h264_qsv is the Intel chip on this PC.
# A Linux server has no Intel chip, so it sets UT_VENC=libx264.
VENC = os.environ.get("UT_VENC") or "h264_qsv"

# Test overrides: UT_PARTS=1 UT_SRC=... UT_OUT=... runs a short check.
PARTS = int(os.environ.get("UT_PARTS") or 20)
# UT_ONLY_PARTS="3" or "3,5,7": make only these parts, but keep the part
# numbers and their place in the source video. Used by one-job-per-part runs.
ONLY_PARTS = set()
for _p in (os.environ.get("UT_ONLY_PARTS") or "").replace(";", ",").split(","):
    _p = _p.strip()
    if _p.isdigit():
        ONLY_PARTS.add(int(_p))
if os.environ.get("UT_SRC"):
    SRC = os.environ["UT_SRC"]
if os.environ.get("UT_OUT"):
    OUT_DIR = os.environ["UT_OUT"]
if os.environ.get("UT_CUT"):
    CUT_DIR = os.path.join(HERE, os.environ["UT_CUT"])
if os.environ.get("UT_WORK"):
    WORK_DIR = os.path.join(HERE, os.environ["UT_WORK"])
# The engine picks the Piper voice; priyamvada is the soft female Hindi voice.
os.environ.setdefault("UT_PIPER_VOICE", "priyamvada")
WHISPER = os.environ.get("UT_WHISPER") or "small"
# Parallel jobs (parts x languages in one queue).
# Measured on this PC (16 GB RAM, 18 threads), 12 Dec 2026:
#   3 engines on a 30 s clip: +4.8 GB system RAM at peak
#   6 engines on a 30 s clip: free RAM 6.1 GB -> 1.2 GB in 33 s
#   9 engines on a 120 s clip: free RAM 6.0 GB -> 1.0 GB in 20 s
#   8 engines on a 120 s clip: +5.0 GB system RAM (~620 MB per engine)
# A real part is 1971 s long and peaks higher than a 120 s test clip, and
# the runner also needs RAM for mux (ffmpeg). Safe limit: 4 engines at
# once, 3 CPU threads per engine. The RAM guard below also waits if
# free RAM is low, so a spike cannot crash the job.
JOBS = max(1, int(os.environ.get("UT_JOBS") or 4))
UT_THREADS = max(1, int(os.environ.get("UT_THREADS") or 3))
os.environ.setdefault("OMP_NUM_THREADS", str(UT_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(UT_THREADS))
RAM_FLOOR_MB = max(500, int(os.environ.get("UT_RAM_FLOOR_MB") or 3000))

_LOG_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_RAM_WAIT_LAST = [0.0]
DONE_TIMES = []       # wall seconds per part finished in THIS run
SKIPPED = 0           # parts already written before this run started
RUN_START = None


def log(msg: str) -> None:
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    with _LOG_LOCK:
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def status(msg: str) -> None:
    tmp = STATUS + ".%d.tmp" % os.getpid()
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(msg + "\n")
        os.replace(tmp, STATUS)
    except OSError:
        pass


def free_ram_mb() -> float:
    """Available physical RAM in MB, or a large number if the call fails."""
    try:
        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = _MS()
        ms.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return ms.ullAvailPhys / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001
        pass
    return 999999.0


def wait_for_ram() -> None:
    """Block until free RAM is at or above the floor. Log at most one line
    per 30 s (per process) while waiting, so the log does not flood."""
    waited = False
    while free_ram_mb() < RAM_FLOOR_MB:
        if not waited:
            waited = True
            now = time.time()
            if now - _RAM_WAIT_LAST[0] >= 30:
                _RAM_WAIT_LAST[0] = now
                log("RAM guard: free %.0f MB < %.0f MB, waiting"
                    % (free_ram_mb(), RAM_FLOOR_MB))
        time.sleep(2)


def fmt_dur(sec: float) -> str:
    if sec < 60:
        return "%ds" % sec
    if sec < 3600:
        return "%dm %02ds" % (sec // 60, sec % 60)
    return "%dh %02dm" % (sec // 3600, (sec % 3600) // 60)


def done_count() -> int:
    with _STATE_LOCK:
        return len(DONE_TIMES) + SKIPPED


def eta_text() -> str:
    """Finish estimate from finished parts (wall clock)."""
    with _STATE_LOCK:
        n = len(DONE_TIMES)
        times = list(DONE_TIMES)
        skipped = SKIPPED
    if not times:
        return "est. finish: unknown (no part done yet)"
    avg = sum(times) / len(times)
    left = PARTS - skipped - n
    when = time.strftime("%d %b %H:%M", time.localtime(time.time() + avg * max(left, 0)))
    return ("avg %s/part, %d left, est. finish %s" % (fmt_dur(avg), left, when))


def run(cmd) -> int:
    # stdin is closed, else FFmpeg waits for a key press when it starts.
    proc = subprocess.run(cmd, check=False,
                          stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL)
    return proc.returncode


def probe_duration(path: str) -> float:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path],
        capture_output=True, text=True,
    ).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


STYLE = (os.environ.get("UT_STYLE") or "flirty").lower()


def part_name(i: int) -> str:
    return "Part %02d" % i


def transcript_path(i: int) -> str:
    """Saved transcript for part i, reused by all three language jobs."""
    return os.path.join(WORK_DIR, part_name(i), "part%02d.segments.json" % i)


def lang_dir(i: int, lang: str) -> str:
    """Own folder per language job, so tts_*.wav files never clash."""
    if lang == "hi":
        return os.path.join(WORK_DIR, part_name(i))
    return os.path.join(WORK_DIR, part_name(i), lang)


def base_name(i: int, lang: str) -> str:
    return ("part%02d" % i) if lang == "hi" else ("part%02d.%s" % (i, lang))


# Every part gets one voice track per language: English, Telugu, Hindi.
ALL_LANGS = [("en", "English"), ("te", "Telugu"), ("hi", "Hindi")]
LANG_TAG = {"en": "eng", "hi": "hin", "te": "tel"}
LANGS = list(ALL_LANGS)


class PartState:
    """Shared state for one part while its language jobs run."""

    def __init__(self, i: int, cut_path: str, dur: float):
        self.i = i
        self.cut_path = cut_path
        self.dur = dur
        self.started = time.time()
        self.audios = {}          # lang -> wav path
        self.srts = {}            # lang -> srt path
        self.pending = len(LANGS)
        self.lock = threading.Lock()
        self.muxed = False


def engine_env() -> dict:
    """Env for one engine child: limit its CPU threads so engines share."""
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = str(UT_THREADS)
    return env


def translate_job(state: PartState, lang: str, lang_name: str) -> str:
    """One engine job: one part in one language. Runs in a pool thread."""
    wait_for_ram()
    i = state.i
    out_dir = lang_dir(i, lang)
    os.makedirs(out_dir, exist_ok=True)
    req = {
        "op": "translate",
        "video": state.cut_path,
        "outDir": out_dir,
        "base": base_name(i, lang),
        "target": lang,
        "source": "es",
        "duration": state.dur,
        "videoWidth": 1920,
        "videoHeight": 1080,
        "whisperModel": WHISPER,
        "wantSubtitles": True,
        "voiceModel": "piper",
        "narrationStyle": STYLE,
        "ffmpeg": FFMPEG,
        "segmentsPath": transcript_path(i),
    }
    log("%s: %s job start" % (part_name(i), lang_name))
    status("%s: %s voice" % (part_name(i), lang_name))

    proc = subprocess.Popen(
        [PY, ENGINE],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        cwd=PROJECT, text=True, encoding="utf-8", bufsize=1, env=engine_env(),
    )
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()

    audio = srt = ""
    stage = ""
    last_pct = -5
    part_started = state.started
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        kind = ev.get("type")
        if kind == "progress":
            name = ev.get("stage", "")
            pct = int(ev.get("percent") or 0)
            # A new step, or 5 percent more inside the same step.
            if name != stage or pct >= last_pct + 5:
                stage = name
                last_pct = pct
                now = time.time()
                pr = ("%s %s: %s %s%% | part %s | job %s | done %d/%d | %s"
                      % (part_name(i), lang_name, name, pct,
                         fmt_dur(now - part_started),
                         fmt_dur(now - RUN_START) if RUN_START else "0s",
                         done_count(), PARTS, eta_text()))
                log(pr)
                status(pr)
        elif kind == "done":
            audio = ev.get("audioPath") or ""
            srt = ev.get("srtPath") or ""
            log("%s: %s engine done, %s segments"
                % (part_name(i), lang_name, ev.get("segmentCount")))
            break
        elif kind == "error":
            log("%s: %s engine error: %s" % (part_name(i), lang_name, ev.get("message")))
            break

    try:
        proc.stdin.write(json.dumps({"op": "bye"}) + "\n")
        proc.stdin.flush()
        proc.stdin.close()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=30)
    except Exception:  # noqa: BLE001
        proc.kill()
    err = proc.stderr.read()
    if err.strip():
        err_lines = [ln.strip() for ln in err.strip().splitlines() if ln.strip()]
        if err_lines:
            # Stanza repeats the same warning for every sentence. Log it once.
            deduped = list(dict.fromkeys(err_lines))
            log("%s: %s stderr: %s"
                % (part_name(i), lang_name, " | ".join(deduped)[:800]))

    with state.lock:
        state.audios[lang] = audio
        state.srts[lang] = srt
        state.pending -= 1
        last = state.pending == 0
    if audio:
        log("%s: %s voice %s" % (part_name(i), lang_name, os.path.basename(audio)))
    else:
        log("%s: no %s audio, that track keeps the original sound"
            % (part_name(i), lang_name))
    return "last" if last else lang


def mux(i: int, cut_path: str, audios, srts=None) -> str:
    """Picture + one voice track per language + watermarks + end clips.

    audios is a list of (language code, wav path). A single wav path is also
    accepted, for old callers. srts is a dict of language code -> .srt path.
    UT_BURN_SUBS=hi burns that language onto the picture. UT_SOFT_SUBS=en,te
    adds soft subtitle tracks, one per language.
    """
    target = os.path.join(OUT_DIR, part_name(i) + ".mp4")
    try:
        second = endings20.pick_clip(i)
    except Exception as exc:  # noqa: BLE001
        log("%s: no end clip (%s)" % (part_name(i), exc))
        return ""
    second_path = endings20.second_path(second)
    log("%s: end clips %s + %s" % (part_name(i), os.path.basename(endings20.FIRST_CLIP), second))

    # Watermark size and place, as set in the app preview on a 1280-wide video.
    # The output frame is 1920 wide, so scale every value by the same factor.
    # Then the watermarks look the same as in the app preview.
    # UT_WM1_BOX / UT_WM2_BOX ("w,h,x,y" at 1920) override one watermark,
    # for a test that must cover a mark already in the picture.
    if isinstance(audios, str):
        audios = [(LANGS[-1][0], audios)]
    tracks = list(audios) or [("hi", "")]

    PREVIEW_W = 1280
    OUT_W, OUT_H = 1920, 1080
    f = OUT_W / float(PREVIEW_W)

    def _s(v):
        return int(round(v * f))

    def _box(env_name, a, b, c, d):
        raw = os.environ.get(env_name) or ""
        vals = [v.strip() for v in raw.split(",")]
        if len(vals) == 4 and all(v.lstrip("-").isdigit() for v in vals):
            return tuple(int(v) for v in vals)
        return (_s(a), _s(b), _s(c), _s(d))

    wm1_w, wm1_h, wm1_x, wm1_y = _box("UT_WM1_BOX", 120, 150, 0, 0)
    wm2_w, wm2_h, wm2_x, wm2_y = _box("UT_WM2_BOX", 251, 65, 892, 11)
    log("%s: watermark 1 %dx%d at %d,%d ; watermark 2 %dx%d at %d,%d"
        % (part_name(i), wm1_w, wm1_h, wm1_x, wm1_y,
           wm2_w, wm2_h, wm2_x, wm2_y))
    base = ("scale=%d:%d:force_original_aspect_ratio=decrease," % (OUT_W, OUT_H)
            + "pad=%d:%d:(ow-ih)/2:(oh-ih)/2:black,setsar=1" % (OUT_W, OUT_H))

    # Subtitles. The burned one sits in a dark bar under the words, so the old
    # words in the source picture are hidden. Soft tracks let a viewer switch.
    srt_paths = dict(srts or {})
    burn_lang = (os.environ.get("UT_BURN_SUBS") or "").strip()
    soft = [c.strip() for c in (os.environ.get("UT_SOFT_SUBS") or "").split(",")
            if c.strip()]
    sub_files = [(c, srt_paths[c]) for c in soft
                 if srt_paths.get(c) and os.path.isfile(srt_paths[c])]

    def _esc(path):
        return path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")

    burn = ""
    burn_path = srt_paths.get(burn_lang) or ""
    if burn_lang and burn_path and os.path.isfile(burn_path):
        font = os.environ.get("UT_SUB_FONT") or "Noto Sans Devanagari"
        style = ("FontName=%s,FontSize=21,PrimaryColour=&H00FFFFFF,"
                 "BorderStyle=1,OutlineColour=&H00000000,Outline=2,Shadow=0,"
                 "MarginV=34,WrapStyle=0" % font)
        # A solid bar hides the old words in the source picture.
        burn = (",drawbox=x=0:y=ih-168:w=iw:h=168:color=black@0.9:t=fill"
                + ",subtitles=filename='%s':force_style='%s'"
                % (_esc(burn_path), style))
        log("%s: subtitles burned in: %s (font %s)"
            % (part_name(i), os.path.basename(burn_path), font))
    if sub_files:
        log("%s: soft subtitles: %s"
            % (part_name(i), ", ".join(c for c, _p in sub_files)))

    n = len(tracks)
    w1_in, w2_in = n + 1, n + 2
    e1_in, e2_in = n + 3, n + 4
    afmt = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=mono"
    parts = [
        "[%d:v]scale=%d:%d[w1]" % (w1_in, wm1_w, wm1_h),
        "[%d:v]scale=%d:%d[w2]" % (w2_in, wm2_w, wm2_h),
        "[0:v]" + base + burn + "[braw]",
        "[braw][w1]overlay=%d:%d[v1]" % (wm1_x, wm1_y),
        "[v1][w2]overlay=%d:%d,fps=30,format=yuv420p[b0]" % (wm2_x, wm2_y),
        "[%d:v]%s,fps=30,format=yuv420p[e1]" % (e1_in, base),
        "[%d:v]%s,fps=30,format=yuv420p[e2]" % (e2_in, base),
        "[b0][e1][e2]concat=n=3:v=1:a=0[v]",
        "[%d:a]%s[e1all]" % (e1_in, afmt),
        "[e1all]asplit=%d%s" % (n, "".join("[e1_%d]" % j for j in range(n))),
        "[%d:a]%s[e2all]" % (e2_in, afmt),
        "[e2all]asplit=%d%s" % (n, "".join("[e2_%d]" % j for j in range(n))),
    ]
    for j in range(n):
        k = j + 1
        parts.append("[%d:a]%s[n%d]" % (k, afmt, k))
        parts.append("[n%d][e1_%d][e2_%d]concat=n=3:v=0:a=1[trk%d]" % (k, j, j, k))
    filters = ";".join(parts)

    cmd = [FFMPEG, "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
           "-i", cut_path]
    for _code, path in tracks:
        cmd += ["-i", path if path else cut_path]
    cmd += [            "-i", WM1, "-i", WM2,
            "-i", endings20.FIRST_CLIP, "-i", second_path]
    sub_base = n + 5    # inputs used: video 0, voices 1..n, then 4 more
    for _code, path in sub_files:
        cmd += ["-i", path]
    cmd += ["-filter_complex", filters,
            "-map", "[v]"]
    for j in range(n):
        cmd += ["-map", "[trk%d]" % (j + 1)]
    for j in range(len(sub_files)):
        cmd += ["-map", "%d:s:0" % (sub_base + j)]
    if VENC == "h264_qsv":
        venc_opts = ["-preset", "medium", "-global_quality", "22"]
    elif VENC == "h264_nvenc":
        venc_opts = ["-preset", "p4", "-cq", "22"]
    else:
        # libx264 and other software encoders use -crf.
        venc_opts = ["-preset", "medium", "-crf", "22"]
    cmd += ["-c:v", VENC] + venc_opts + [
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "1"]
    hi_index = 0
    for j, (code, _name) in enumerate(tracks):
        tag = LANG_TAG.get(code)
        if tag:
            cmd += ["-metadata:s:a:%d" % j, "language=" + tag]
        if code == "hi":
            hi_index = j
    for j in range(n):
        cmd += ["-disposition:a:%d" % j, "default" if j == hi_index else "0"]
    if sub_files:
        cmd += ["-c:s", "mov_text"]
        for j, (code, _path) in enumerate(sub_files):
            tag = LANG_TAG.get(code)
            if tag:
                cmd += ["-metadata:s:s:%d" % j, "language=" + tag]
            cmd += ["-disposition:s:%d" % j, "default" if j == 0 else "0"]
    cmd += ["-movflags", "+faststart+use_metadata_tags",
            target]
    code = run(cmd)
    if code != 0:
        log("%s: mux failed (%s)" % (part_name(i), code))
        return ""
    return target


def finish_part(state: PartState, mux_pool: ThreadPoolExecutor) -> None:
    """All language jobs of a part are done: mux it in the mux pool."""
    i = state.i
    name = part_name(i)
    with state.lock:
        if state.muxed:
            return
        state.muxed = True
        audios = [(code, state.audios.get(code, "")) for code, _ in LANGS]
        hi_srt = state.srts.get("hi", "")
        srts = dict(state.srts)

    def _do_mux():
        status("%s: joining" % name)
        log("%s: all voices done, joining" % name)
        made = mux(i, state.cut_path, audios, srts)
        if made:
            elapsed = time.time() - state.started
            with _STATE_LOCK:
                DONE_TIMES.append(elapsed)
                done_n = len(DONE_TIMES) + SKIPPED
                avg = sum(DONE_TIMES) / len(DONE_TIMES)
            if hi_srt and os.path.isfile(hi_srt):
                shutil.copyfile(hi_srt, os.path.join(OUT_DIR, name + ".srt"))
            left_n = PARTS - done_n
            when = time.strftime("%d %b %H:%M", time.localtime(time.time() + avg * left_n))
            log("%s: written %s (%.0f MB) | part time %s | job %s | done %d/%d | "
                "avg %s/part, %d left, est. finish %s"
                % (name, made, os.path.getsize(made) / 1048576.0,
                   fmt_dur(elapsed), fmt_dur(time.time() - RUN_START),
                   done_n, PARTS, fmt_dur(avg), left_n, when))
            try:
                os.remove(state.cut_path)
            except OSError:
                pass
        else:
            log("%s: mux failed, part not written" % name)

    mux_pool.submit(_do_mux)


def ensure_cut(i: int, start: float, seg: float) -> tuple:
    """(cut_path, duration). Cuts the clip only if it is not already there."""
    name = part_name(i)
    cut_path = os.path.join(CUT_DIR, "part%02d.mp4" % i)
    if not (os.path.isfile(cut_path) and os.path.getsize(cut_path) > 1024 * 1024):
        log("%s: cutting %.0f-%.0f s" % (name, start, start + seg))
        status("%s: cutting" % name)
        run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
             "-ss", "%.3f" % start, "-i", SRC, "-t", "%.3f" % seg,
             "-c", "copy", "-avoid_negative_ts", "make_zero", cut_path])
        # A new cut gets a new transcript; never reuse the old words.
        try:
            os.remove(transcript_path(i))
        except OSError:
            pass
    dur = probe_duration(cut_path)
    return cut_path, dur


def translate_part(i: int, cut_path: str, duration: float, lang: str = "hi") -> tuple:
    """Old single-language entry point, for tests. Returns (audio, srt)."""
    lang_name = dict(ALL_LANGS).get(lang, lang)
    state = PartState(i, cut_path, duration)
    # Pretend the other languages are done so this one job returns at once.
    state.pending = 1
    translate_job(state, lang, lang_name)
    return state.audios.get(lang, ""), state.srts.get(lang, "")


def main() -> int:
    global RUN_START, SKIPPED
    RUN_START = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CUT_DIR, exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)

    total = probe_duration(SRC)
    if total <= 0:
        log("cannot read source video: %s" % SRC)
        return 1
    log("source: %.0f s (%.2f h), %d parts" % (total, total / 3600.0, PARTS))
    log("parallel: %d engine jobs, %d mux jobs at once, %d threads per engine, "
        "RAM floor %.0f MB; parts and languages together (whisper %s)"
        % (JOBS, 2, UT_THREADS, RAM_FLOOR_MB, WHISPER))
    status("starting")

    seg = total / PARTS
    states = {}
    todo = []
    skipped = 0
    for i in range(1, PARTS + 1):
        target = os.path.join(OUT_DIR, part_name(i) + ".mp4")
        if os.path.isfile(target) and os.path.getsize(target) > 50 * 1024 * 1024:
            log("%s: already done, skip" % part_name(i))
            skipped += 1
        else:
            todo.append(i)
    if ONLY_PARTS:
        todo = [i for i in todo if i in ONLY_PARTS]
        log("only parts: %s" % ", ".join(str(i) for i in sorted(ONLY_PARTS)))
    with _STATE_LOCK:
        SKIPPED = skipped

    # Cut all clips first (fast, sequential reads of the big source file).
    cuts = {}
    for i in todo:
        # Start offset matches the part number, skipped parts included.
        cut_path, dur = ensure_cut(i, (i - 1) * seg, seg)
        if dur <= 0:
            log("%s: cut failed" % part_name(i))
            continue
        log("%s: clip %.1f s" % (part_name(i), dur))
        cuts[i] = (cut_path, dur)
        states[i] = PartState(i, cut_path, dur)
        states[i].started = time.time()

    errors = []
    with ThreadPoolExecutor(max_workers=JOBS) as pool, \
         ThreadPoolExecutor(max_workers=2) as mux_pool:
        futures = {}
        for i in cuts:
            state = states[i]
            for code, lang_name in LANGS:
                fut = pool.submit(translate_job, state, code, lang_name)
                futures[fut] = (state, code, lang_name)
                # Stagger engine starts so model loads do not hit disk and
                # RAM at the exact same moment.
                time.sleep(1.5)
        for fut in as_completed(futures):
            state, code, lang_name = futures[fut]
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                errors.append("%s %s: %s" % (part_name(state.i), lang_name, exc))
                log("%s: %s job crashed: %s" % (part_name(state.i), lang_name, exc))
                with state.lock:
                    state.audios.setdefault(code, "")
                    state.pending -= 1
                    last = state.pending == 0
                if last:
                    finish_part(state, mux_pool)
                continue
            with state.lock:
                last = state.pending == 0
            if last:
                finish_part(state, mux_pool)
        mux_pool.shutdown(wait=True)

    status("finished | job %s | done %d/%d"
           % (fmt_dur(time.time() - RUN_START), done_count(), PARTS))
    log("all parts finished | job %s | errors %d"
        % (fmt_dur(time.time() - RUN_START), len(errors)))
    for err in errors:
        log("error: %s" % err)
    return 0


if __name__ == "__main__":
    sys.exit(main())
