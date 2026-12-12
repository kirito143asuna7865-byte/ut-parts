"""Offline text-to-speech.

Backends, in order of preference:
  * XTTS-v2 (Coqui TTS) — multilingual, optional voice cloning.
  * F5-TTS — high quality, optional voice cloning.
  * Windows OneCore (WinRT) — any installed language voice pack.
  * Windows SAPI (System.Speech) — legacy fallback.

Every backend writes one WAV per text and returns the list of paths in order.

Piper runs first because it is fast on a CPU and covers languages that have no
Windows voice pack (Telugu, Tamil, Bengali, Japanese, Korean, Chinese, ...).
Set UT_TTS=windows to skip it, or UT_TTS=piper to use Piper only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)


def _piper_folder() -> str:
    """Find the voice folder. The app runs the engine from build output, so the
    models live several folders up from here; walk up and take the first hit."""
    override = os.environ.get("UT_PIPER_DIR")
    if override:
        return override
    cur = HERE
    for _ in range(9):
        candidate = os.path.join(cur, "models", "piper")
        if os.path.isdir(candidate):
            try:
                if any(n.endswith(".onnx") for n in os.listdir(candidate)):
                    return candidate
            except OSError:
                pass
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.join(PROJECT, "models", "piper")


def find_piper_voice(lang: str) -> str | None:
    """Return the .onnx path of the Piper voice for this language, if any."""
    folder = _piper_folder()
    if not lang or not os.path.isdir(folder):
        return None
    prefix = lang.lower()[:2] + "_"
    names = [n for n in os.listdir(folder)
             if n.endswith(".onnx") and n.startswith(prefix)]
    if not names:
        return None
    # A named voice wins: UT_PIPER_VOICE=priyamvada. Then a soft female voice.
    want = (os.environ.get("UT_PIPER_VOICE") or "").strip().lower()
    if want:
        for name in names:
            if want in name.lower():
                return os.path.join(folder, name)

    # Female voices first, then medium/high quality, then alphabetical.
    female = ("priyamvada", "kalpana", "female", "zira", "jenny", "aria",
              "sonia", "natasha", "elsa", "neerja", "ananya", "swara")

    def rank(name: str) -> tuple:
        low = name.lower()
        fem = 0 if any(w in low for w in female) else 1
        for i, quality in enumerate(("high", "medium", "low", "x_low")):
            if quality in low:
                return (fem, i, name)
        return (fem, 9, name)
    return os.path.join(folder, sorted(names, key=rank)[0])


_PIPER_CACHE: dict = {}


def _piper(texts, lang, out_dir):
    model_path = find_piper_voice(lang)
    if model_path is None:
        raise RuntimeError("no Piper voice for '%s' in %s" % (lang, _piper_folder()))
    voice = _PIPER_CACHE.get(model_path)
    if voice is None:
        from piper import PiperVoice
        voice = PiperVoice.load(model_path, config_path=model_path + ".json")
        _PIPER_CACHE[model_path] = voice
    paths = []
    for i, text in enumerate(texts):
        path = os.path.join(out_dir, "tts_%05d.wav" % i)
        with wave.open(path, "wb") as wf:
            voice.synthesize_wav(text, wf)
        paths.append(path)
    return paths

XTTS_LANGS = {
    "en": "en", "es": "es", "fr": "fr", "de": "de", "it": "it", "pt": "pt",
    "pl": "pl", "tr": "tr", "ru": "ru", "nl": "nl", "cs": "cs", "ar": "ar",
    "zh": "zh-cn", "ja": "ja", "hu": "hu", "ko": "ko", "hi": "hi",
}


def synthesize(texts, lang: str, voice: str | None, out_dir: str,
               model: str = "xtts-v2", clone_ref: str | None = None) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    if not texts:
        return []

    mode = (os.environ.get("UT_TTS") or "auto").lower()

    # Piper first: fast on a CPU and covers more languages than Windows voices.
    if mode in ("auto", "piper"):
        if find_piper_voice(lang) is not None or mode == "piper":
            try:
                return _piper(texts, lang, out_dir)
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write("Piper unavailable (%s).\n" % exc)
                if mode == "piper":
                    raise

    if model == "xtts-v2":
        try:
            return _xtts(texts, lang, out_dir, clone_ref)
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"XTTS unavailable ({exc}); falling back to Windows voices.\n")
    elif model == "f5-tts":
        try:
            return _f5(texts, out_dir, clone_ref)
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"F5-TTS unavailable ({exc}); falling back to Windows voices.\n")

    try:
        return _onecore(texts, lang, out_dir)
    except Exception as exc:
        sys.stderr.write("OneCore unavailable (%s); falling back to SAPI5.\n" % exc)

    if lang not in ("en", "hi"):
        raise RuntimeError(
            "No voice for '%s'. Add one with: .venv\\Scripts\\python.exe "
            "engine\\fetch_models.py --langs %s" % (lang, lang)
        )
    return _windows(texts, out_dir, lang)


def _xtts(texts, lang, out_dir, clone_ref):
    from TTS.api import TTS

    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    language = XTTS_LANGS.get(lang, "en")
    speakers = getattr(tts, "speakers", None) or []
    speaker = speakers[0] if speakers and not clone_ref else None

    paths = []
    for i, text in enumerate(texts):
        path = os.path.join(out_dir, f"tts_{i:05d}.wav")
        if clone_ref and os.path.isfile(clone_ref):
            tts.tts_to_file(text=text, speaker_wav=clone_ref, language=language, file_path=path)
        elif speaker:
            tts.tts_to_file(text=text, speaker=speaker, language=language, file_path=path)
        else:
            tts.tts_to_file(text=text, language=language, file_path=path)
        paths.append(path)
    return paths


def _f5(texts, out_dir, clone_ref):
    if not clone_ref or not os.path.isfile(clone_ref):
        raise RuntimeError("F5-TTS needs a reference WAV for voice cloning")
    from f5_tts.api import F5TTS

    tts = F5TTS()
    paths = []
    for i, text in enumerate(texts):
        path = os.path.join(out_dir, f"tts_{i:05d}.wav")
        tts.infer(ref_file=clone_ref, ref_text="", gen_text=text, file_wave=path)
        paths.append(path)
    return paths


_WINDOWS_PS = r"""
param([string]$JsonPath, [string]$Lang = "en")
$items = Get-Content -Raw -LiteralPath $JsonPath | ConvertFrom-Json
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
# Pick a voice matching the requested language (legacy SAPI5 fallback).
$prefix = $Lang.ToLower()
$voice = $synth.GetInstalledVoices() | Where-Object {
    $_.VoiceInfo.Culture.Name.ToLower().StartsWith($prefix)
} | Select-Object -First 1
if ($voice) { $synth.SelectVoice($voice.VoiceInfo.Name) }
foreach ($it in $items) {
    try {
        $synth.SetOutputToWaveFile([string]$it.path)
        $synth.Speak([string]$it.text)
    } catch { }
}
$synth.Dispose()
"""


def _onecore(texts, lang, out_dir):
    """Use Windows OneCore (WinRT) speech synthesis directly. Works for any
    language whose OneCore voice pack is installed (no SAPI5/registry hack)."""
    try:
        import asyncio
        from winrt.windows.media.speechsynthesis import SpeechSynthesizer
        from winrt.windows.storage.streams import DataReader
    except Exception as exc:
        raise RuntimeError("winrt unavailable: %s" % exc)

    voices = SpeechSynthesizer.all_voices
    prefix = (lang or "en").lower()
    voice = None
    for v in voices:
        if (v.language or "").lower().startswith(prefix):
            voice = v
            break
    if voice is None:
        avail = ", ".join(sorted(set((v.language or "") for v in voices)))
        raise RuntimeError(
            "No OneCore voice for language '%s'. Available: %s. "
            "Install the language pack via Windows Settings -> Time & Language -> Language."
            % (lang, avail)
        )

    async def _synth_one(text, path):
        synth = SpeechSynthesizer()
        synth.voice = voice
        stream = await synth.synthesize_text_to_stream_async(text)
        reader = DataReader(stream)
        await reader.load_async(stream.size)
        buf = bytearray(stream.size)
        reader.read_bytes(buf)
        with open(path, "wb") as fh:
            fh.write(buf)

    paths = [os.path.join(out_dir, "tts_%05d.wav" % i) for i in range(len(texts))]

    # Synthesize with bounded concurrency for speed; fall back to sequential
    # if the OneCore runtime rejects concurrent calls.
    async def _run_all():
        sem = asyncio.Semaphore(4)

        async def _guarded(i, text):
            async with sem:
                await _synth_one(text, paths[i])

        await asyncio.gather(*[_guarded(i, t) for i, t in enumerate(texts)])

    try:
        asyncio.run(_run_all())
    except Exception:
        for i, text in enumerate(texts):
            asyncio.run(_synth_one(text, paths[i]))
    return paths
def _windows(texts, out_dir, lang="en"):
    paths = []
    items = []
    for i, text in enumerate(texts):
        path = os.path.join(out_dir, f"tts_{i:05d}.wav")
        paths.append(path)
        items.append({"text": text, "path": path})

    tmp = tempfile.mkdtemp(prefix="ut_tts_")
    json_path = os.path.join(tmp, "items.json")
    ps_path = os.path.join(tmp, "speak.ps1")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(items, fh, ensure_ascii=False)
    with open(ps_path, "w", encoding="utf-8") as fh:
        fh.write(_WINDOWS_PS)

    subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
         "-File", ps_path, "-JsonPath", json_path, "-Lang", lang],
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return paths
