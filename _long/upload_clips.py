"""Send the 15 cut clips to the GitHub release.

Why this is faster and safer than one `gh release upload` after another:
  * three clips go up at the same time, so the line is used fully
  * every clip is retried for as long as it takes, also after a name lookup
    error ("no such host"), which `gh` does not retry
  * a clip that is already there is skipped, so a break costs nothing
  * a stalled transfer is cut after 2 minutes and sent again

Usage:  python _long/upload_clips.py [count]
"""

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

REPO = "kirito143asuna7865-byte/ut-parts"
TAG = "ut-assets"
GH = r"C:\Program Files\GitHub CLI\gh.exe"
HERE = os.path.dirname(os.path.abspath(__file__))
CLIP_DIR = os.path.join(HERE, "gha_stage")
WORKERS = 3
LOCK = threading.Lock()


def log(msg):
    with LOCK:
        print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def token():
    out = subprocess.run([GH, "auth", "token"], capture_output=True, text=True,
                         check=True)
    return out.stdout.strip()


def assets(tok):
    for _ in range(10):
        out = subprocess.run(
            ["curl", "-sS", "--max-time", "60",
             "-H", "Authorization: token " + tok,
             "https://api.github.com/repos/%s/releases/tags/%s" % (REPO, TAG)],
            capture_output=True, text=True)
        try:
            data = json.loads(out.stdout)
            return data["id"], {a["name"] for a in data.get("assets", [])}
        except Exception:  # noqa: BLE001
            time.sleep(10)
    raise SystemExit("cannot read the release: %s" % out.stdout[:200])


def send(tok, rel_id, name, path):
    """Upload one file. Try until it is on GitHub."""
    url = ("https://uploads.github.com/repos/%s/releases/%s/assets?name=%s"
           % (REPO, rel_id, name))
    tries = 0
    while True:
        tries += 1
        start = time.time()
        out = subprocess.run(
            ["curl", "-sS", "-X", "POST", url,
             "-H", "Authorization: token " + tok,
             "-H", "Content-Type: video/mp4",
             "-H", "Accept: application/vnd.github+json",
             "--data-binary", "@" + path,
             "--retry", "6", "--retry-delay", "5", "--retry-all-errors",
             "--speed-limit", "20000", "--speed-time", "120",
             "--max-time", "2400"],
            capture_output=True, text=True)
        took = time.time() - start
        blob = (out.stdout or "").replace(" ", "")
        if '"state":"uploaded"' in blob:
            mb = os.path.getsize(path) / 1048576.0
            log("OK   %s %.0f MB in %.0f s (%.1f MB/s) try %d"
                % (name, mb, took, mb / max(took, 1), tries))
            return True
        msg = (out.stdout or out.stderr).strip().replace("\n", " ")[:140]
        log("FAIL %s try %d after %.0f s: %s" % (name, tries, took, msg))
        time.sleep(10 * min(tries, 6))


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    tok = token()
    rel_id, have = assets(tok)
    log("release %s has %d assets" % (rel_id, len(have)))
    todo = []
    for i in range(1, count + 1):
        name = "clip-%02d.mp4" % i
        path = os.path.join(CLIP_DIR, name)
        if name in have:
            log("SKIP %s" % name)
            continue
        if not os.path.isfile(path):
            log("MISSING %s" % path)
            continue
        todo.append((name, path))
    log("%d clips to send, %d at a time" % (len(todo), WORKERS))
    if not todo:
        log("nothing to do")
        return
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        list(pool.map(lambda a: send(tok, rel_id, a[0], a[1]), todo))
    _, have2 = assets(tok)
    left = [a for a, _p in todo if a not in have2]
    log("done. missing: %s" % (", ".join(left) if left else "none"))


if __name__ == "__main__":
    main()
