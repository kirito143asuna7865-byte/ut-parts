"""End clips for the 20-part run.

Each part gets:
  1. the fixed clip 000000.mp4,
  2. one random short clip at the end.

The random clip is never the same as a clip used in an old part
(_long/endings.json) or in this run (_long/endings20.json). This run does
not use the old 01..15 pool at all.

Random pool: the 151 short clips in the kirito-wide-pack folder.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import threading
import time

_PICK_LOCK = threading.Lock()

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

# A cloud job has no J: or Downloads folder, so it replaces these paths
# with UT_END_FIRST, UT_END_PACK, UT_END_USED and UT_END_OLD_USED.
OLD_END_DIR = r"C:/Users/55h2k/Downloads/Telegram Desktop/video end"
PACK_DIR = r"C:/Users/55h2k/Downloads/Telegram Desktop/YT SHORTS TO UPLOAD/kirito-wide-pack (3)"
FIRST_CLIP = os.environ.get("UT_END_FIRST") or os.path.join(OLD_END_DIR, "000000.mp4")
OLD_USED_FILE = os.environ.get("UT_END_OLD_USED") or os.path.join(HERE, "endings.json")
USED_FILE = os.environ.get("UT_END_USED") or os.path.join(HERE, "endings20.json")
PACK_DIR = os.environ.get("UT_END_PACK") or PACK_DIR

FFMPEG = os.environ.get("UT_FFMPEG") or os.path.join(PROJECT, "ffmpeg", "ffmpeg.exe")
FFPROBE = os.environ.get("UT_FFPROBE") or os.path.join(PROJECT, "ffmpeg", "ffprobe.exe")


def pool() -> list:
    names = [n for n in sorted(os.listdir(PACK_DIR))
             if n.endswith(".mp4") and n.split("-", 1)[0].isdigit()]
    return [os.path.join(PACK_DIR, n) for n in names]


def _load(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return {}


def _save_used(used: dict) -> None:
    # Unique temp file + rename, so parallel mux jobs cannot corrupt it.
    tmp = "%s.%d.%d.tmp" % (USED_FILE, os.getpid(), threading.get_ident())
    last_exc = None
    for _attempt in range(40):
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(used, fh, indent=2)
            os.replace(tmp, USED_FILE)
            return
        except OSError as exc:
            last_exc = exc
            time.sleep(0.05)
    raise last_exc


def _old_used_basenames() -> set:
    return set(_load(OLD_USED_FILE).values())


def pick_clip(part: int) -> str:
    """Random pack clip for this part. Never repeats old or new parts.

    Thread-safe, and safe across processes: the used file is guarded by a
    lock file, because the parallel runner can pick clips at the same time.
    """
    with _PICK_LOCK:
        lock_path = USED_FILE + ".lock"
        deadline = time.time() + 60
        while True:
            try:
                fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                break
            except FileExistsError:
                if time.time() > deadline:
                    raise RuntimeError("end-clip lock timeout")
                time.sleep(0.05)
        try:
            used = _load(USED_FILE)
            key = "Part %02d" % part
            if key in used:
                return used[key]
            taken_names = _old_used_basenames()
            taken_names |= {os.path.basename(os.path.join(PACK_DIR, v)) for v in used.values()}
            left = [p for p in pool() if os.path.basename(p) not in taken_names]
            if not left:
                # The pack is smaller than the number of parts. Reuse the clip
                # that is used least often, so no part is left without an end.
                counts = {}
                for v in used.values():
                    b = os.path.basename(os.path.join(PACK_DIR, v))
                    counts[b] = counts.get(b, 0) + 1
                for p in pool():
                    b = os.path.basename(p)
                    counts.setdefault(b, 0)
                least = min(counts.values())
                left = [p for p in pool()
                        if counts.get(os.path.basename(p), 0) == least]
            choice = os.path.basename(random.choice(left))
            used[key] = choice
            _save_used(used)
            return choice
        finally:
            try:
                os.remove(lock_path)
            except OSError:
                pass


def second_path(second_name: str) -> str:
    return os.path.join(PACK_DIR, second_name)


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
