"""One part on a cloud runner (GitHub Actions).

The workflow sets these values, then runs this file:

  UT_ONLY_PARTS   the one part to make, for example 3
  UT_PARTS        total parts of the video, 15
  UT_SRC          the cut clip of this part (part 03.mp4)
  UT_CUT          folder that holds the clip (it must be named part03.mp4)
  UT_OUT          output folder
  UT_WORK         work folder
  UT_END_FIRST    the fixed end clip
  UT_END_PACK     folder of the random end clips
  UT_END_USED     json file with part -> end clip
  UT_WM1, UT_WM2  the two watermark pictures
  UT_VENC         libx264 on a cloud runner
  UT_PIPER_DIR    folder with the Piper voice files

Same pictures, watermarks and 3 voice tracks (English, Telugu, Hindi with
Hindi as the default track) as the PC run, because it uses run_parts20.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if not os.environ.get("UT_ONLY_PARTS"):
    sys.stderr.write("UT_ONLY_PARTS is not set: say which part to make\n")
    sys.exit(2)

import run_parts20 as rp  # noqa: E402

out = os.environ.get("UT_OUT") or os.path.join(HERE, "gha_out")
os.makedirs(out, exist_ok=True)
rp.LOG = os.path.join(out, "run.log")
rp.STATUS = os.path.join(out, "status.txt")
if os.environ.get("UT_WM1"):
    rp.WM1 = os.environ["UT_WM1"]
if os.environ.get("UT_WM2"):
    rp.WM2 = os.environ["UT_WM2"]

if __name__ == "__main__":
    code = rp.main()
    print(rp.LOG)
    sys.exit(code)
