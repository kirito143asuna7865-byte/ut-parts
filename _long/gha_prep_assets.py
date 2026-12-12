"""Prepare the small files that the cloud job needs.

It does three things:
  1. Picks one end clip for each part 3-15. The pick never repeats a clip of
     endings.json (old parts) or endings20.json (this PC run).
  2. Writes the picks to _long/gha_ends.json.
  3. Prints the Piper voice files for English, Telugu and Hindi, so the
     same voices are used in the cloud.

Run: .venv/Scripts/python.exe _long/gha_prep_assets.py
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJECT, "engine"))

import endings20  # noqa: E402

PARTS = [3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
PARTS = list(range(3, 16))


def load(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return {}


def main() -> int:
    old = set(load(endings20.OLD_USED_FILE).values())
    used = load(endings20.USED_FILE)
    taken = old | set(used.values())
    pool = [os.path.basename(p) for p in endings20.pool()]
    left = [n for n in pool if n not in taken]
    print("pool %d clips, %d free" % (len(pool), len(left)))
    if len(left) < len(PARTS):
        print("not enough free end clips")
        return 1

    random.seed(20261212)
    picks = {}
    for i in PARTS:
        name = left.pop(random.randrange(len(left)))
        picks["Part %02d" % i] = name
    out = os.path.join(HERE, "gha_ends.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(picks, fh, indent=2)
        fh.write("\n")
    print("wrote %s" % out)
    for k in sorted(picks):
        print("  %s -> %s" % (k, picks[k]))

    missing = [n for n in picks.values()
               if not os.path.isfile(os.path.join(endings20.PACK_DIR, n))]
    print("missing end clip files: %s" % (missing or "none"))
    print("fixed end clip: %s (%s)"
          % (endings20.FIRST_CLIP, os.path.isfile(endings20.FIRST_CLIP)))

    os.environ.setdefault("UT_PIPER_VOICE", "priyamvada")
    import tts  # noqa: E402
    for lang in ("en", "te", "hi"):
        p = tts.find_piper_voice(lang)
        print("voice %s: %s" % (lang, p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
