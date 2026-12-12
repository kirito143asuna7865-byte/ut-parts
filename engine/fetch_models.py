#!/usr/bin/env python3
"""Download the offline models this app needs. Run once; then the app works
with no internet.

  python fetch_models.py                      # default set (see DEFAULT_LANGS)
  python fetch_models.py --langs hi te ta     # only these languages
  python fetch_models.py --list               # show what is already installed
  python fetch_models.py --piper-only
  python fetch_models.py --argos-only

Piper voices go to  <project>/models/piper/<lang>_<REGION>-<name>-<quality>.onnx
Argos packages go to the normal argostranslate data folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
PIPER_DIR = os.path.join(PROJECT, "models", "piper")
INDEX_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json"
VOICE_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"

# One default voice per language. Male where possible, else the first known good.
DEFAULT_VOICES = {
    "en": "en_US-lessac-medium",
    "hi": "hi_IN-pratham-medium",
    "te": "te_IN-venkatesh-medium",
    "ta": "ta_IN-google-medium",
    "bn": "bn_BD-google-medium",
    "mr": "mr_IN-google-medium",
    "ur": "ur_PK-fasih-medium",
    "ja": "ja_JP-hi_fi_captain-medium",
    "ko": "ko_KR-kss-medium",
    "zh": "zh_CN-huayan-medium",
    "ar": "ar_JO-kareem-medium",
    "fr": "fr_FR-mls-medium",
    "de": "de_DE-karlsson-low",
    "es": "es_ES-davefx-medium",
    "pt": "pt_BR-faber-medium",
    "ru": "ru_RU-denis-medium",
    "it": "it_IT-paola-medium",
    "tr": "tr_TR-dfki-medium",
    "id": "id_ID-news_tts-medium",
    "vi": "vi_VN-vais1000-medium",
    "th": "th_TH-tsync2-medium",
    "nl": "nl_NL-mls-medium",
    "pl": "pl_PL-darkman-medium",
}

# Argos needs one package per direction. These cover "any Indian language,
# Japanese, Korean, Chinese, Arabic and the big European languages" -> English
# and back, which is enough for the app's language list.
DEFAULT_PAIRS = [
    ("en", "hi"), ("hi", "en"),
    ("en", "te"), ("te", "en"),
    ("en", "ta"), ("ta", "en"),
    ("en", "bn"), ("bn", "en"),
    ("en", "ja"), ("ja", "en"),
    ("en", "ko"), ("ko", "en"),
    ("en", "zh"), ("zh", "en"),
    ("en", "ar"), ("ar", "en"),
    ("en", "fr"), ("fr", "en"),
    ("en", "de"), ("de", "en"),
    ("en", "es"), ("es", "en"),
    ("en", "ru"), ("ru", "en"),
]


def _download(url: str, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path) and os.path.getsize(path) > 1024:
        print("  have    " + os.path.basename(path))
        return
    tmp = path + ".part"
    print("  get     " + os.path.basename(path))
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, path)


def _index() -> dict:
    cache = os.path.join(PROJECT, "models", "piper_voices.json")
    if not os.path.isfile(cache):
        print("Fetching voice index...")
        _download(INDEX_URL, cache)
    with open(cache, encoding="utf-8") as fh:
        return json.load(fh)


def fetch_piper(langs):
    index = _index()
    # Voices are keyed by "<lang>_<REGION>-<name>-<quality>".
    selected = [k for k in index if k.split("_")[0] in langs]
    by_lang = {}
    for key in selected:
        for lang, chosen in DEFAULT_VOICES.items():
            if lang in langs and key.startswith(lang + "_"):
                by_lang.setdefault(lang, chosen if chosen in index else key)
    if not by_lang:
        print("No Piper voice found for: " + ", ".join(sorted(langs)))
        return
    for lang, voice in sorted(by_lang.items()):
        entry = index.get(voice)
        if entry is None:
            print("  skip    " + voice + " (not in index)")
            continue
        print(voice + "  ->  " + lang)
        for rel in entry["files"]:
            dest = os.path.join(PIPER_DIR, os.path.basename(rel))
            _download(VOICE_BASE + rel, dest)


def fetch_argos(pairs):
    try:
        import argostranslate.package as ap
    except Exception as exc:  # noqa: BLE001
        print("argostranslate is not installed in this Python: " + str(exc))
        return
    print("Updating Argos package index...")
    ap.update_package_index()
    available = ap.get_available_packages()
    have = {(p.from_code, p.to_code) for p in ap.get_installed_packages()}
    for src, tgt in pairs:
        if (src, tgt) in have:
            print("  have    " + src + "->" + tgt)
            continue
        match = next((p for p in available
                      if p.from_code == src and p.to_code == tgt), None)
        if match is None:
            print("  MISSING " + src + "->" + tgt + " (not in Argos index)")
            continue
        print("  get     " + src + "->" + tgt)
        try:
            path = match.download()
            ap.install_from_path(path)
        except Exception as exc:  # noqa: BLE001
            print("  FAILED  " + src + "->" + tgt + ": " + str(exc))


def show():
    print("Piper voices in " + PIPER_DIR + ":")
    if os.path.isdir(PIPER_DIR):
        for name in sorted(os.listdir(PIPER_DIR)):
            if name.endswith(".onnx"):
                size = os.path.getsize(os.path.join(PIPER_DIR, name)) // (1024 * 1024)
                print("  %-42s %4d MB" % (name, size))
    try:
        import argostranslate.package as ap
        installed = ap.get_installed_packages()
        print("\nArgos packages installed: %d" % len(installed))
        for p in sorted(installed, key=lambda x: (x.from_code, x.to_code)):
            print("  " + p.from_code + "->" + p.to_code)
    except Exception as exc:  # noqa: BLE001
        print("Argos not available: " + str(exc))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="*", default=sorted(DEFAULT_VOICES))
    ap.add_argument("--pairs", nargs="*", default=None,
                    help="extra pairs like en->ta")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--piper-only", action="store_true")
    ap.add_argument("--argos-only", action="store_true")
    args = ap.parse_args()

    if args.list:
        show()
        return 0

    langs = [x.lower()[:2] for x in args.langs]
    if not args.argos_only:
        print("== Piper voices ==")
        fetch_piper(langs)
    if not args.piper_only:
        print("\n== Argos translation packages ==")
        pairs = [tuple(p.split("->")) for p in (args.pairs or [])]
        pairs = [p for p in pairs if len(p) == 2]
        fetch_argos(DEFAULT_PAIRS + pairs)

    print("\n== Result ==")
    show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
