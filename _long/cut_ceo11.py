"""Cut the CEO video into 11 equal clips (stream copy, no re-encode).

Total 43069.306767 s / 11 = 3915.39 s per part (~65 min).
Output: _long/cut_ceo11/clip-01.mp4 .. clip-11.mp4
Fast: stream copy, about a minute per clip.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = ("C:/Users/55h2k/Videos/4K Video Downloader+/"
       "✨ CEO Millonaria Adopta Huérfano con Poder Secreto de las Plantas - Resumen Manhwa.mp4")
TOTAL = 43069.306767
PARTS = 11
D = TOTAL / PARTS
OUT = os.path.join(HERE, "cut_ceo11")
FF = os.path.join(HERE, "..", "ffmpeg", "ffmpeg.exe")
os.makedirs(OUT, exist_ok=True)
print(f"part length {D:.4f} s ({D/60:.2f} min)", flush=True)
for i in range(1, PARTS + 1):
    dest = os.path.join(OUT, f"clip-{i:02d}.mp4")
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000_000:
        print(f"skip clip-{i:02d} exists", flush=True)
        continue
    start = (i - 1) * D
    cmd = [FF, "-y", "-ss", f"{start:.3f}", "-i", SRC,
           "-t", f"{D:.3f}", "-c", "copy", dest]
    print(f"clip-{i:02d} start {start:.1f}s ...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dest):
        print(r.stderr[-2000:])
        sys.exit(1)
    print(f"  done {os.path.getsize(dest)/1e6:.0f} MB", flush=True)
print("ALL CLIPS CUT")
