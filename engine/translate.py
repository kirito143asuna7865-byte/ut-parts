"""Offline text translation.

Primary backend: Argos Translate (CTranslate2, small, fast on a CPU).
Fallback: NLLB-200 through transformers, if it is installed.
Set UT_TRANSLATOR=nllb to prefer NLLB. Everything is local: no API key,
no cloud.
"""

from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
# Windows has no symlinks for the cache: hide the warning, keep progress bars off.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import sys

# Stanza (inside Argos) prints a "Language ... expects mwt" warning for every
# sentence. It is harmless and looks like an error, so keep it out of the log.
try:
    import logging
    logging.getLogger("stanza").setLevel(logging.ERROR)
    logging.getLogger().setLevel(logging.ERROR)
except Exception:  # noqa: BLE001
    pass

# Our UI language codes -> NLLB (flores-200) codes.
FLORES = {
    "en": "eng_Latn", "hi": "hin_Deva", "te": "tel_Telu", "ta": "tam_Taml",
    "bn": "ben_Beng", "ja": "jpn_Jpan", "ko": "kor_Hang", "zh": "zho_Hans",
    "ar": "arb_Arab", "fr": "fra_Latn", "de": "deu_Latn", "es": "spa_Latn",
    "pt": "por_Latn", "ru": "rus_Cyrl", "it": "ita_Latn", "id": "ind_Latn",
    "tr": "tur_Latn", "vi": "vie_Latn", "th": "tha_Thai", "ur": "urd_Arab",
    "nl": "nld_Latn", "pl": "pol_Latn", "uk": "ukr_Cyrl", "fa": "pes_Arab",
}

_NLLB = None
_NLLB_NAME = "facebook/nllb-200-distilled-600M"


def _load_nllb():
    global _NLLB
    if _NLLB is not None:
        return _NLLB
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(_NLLB_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(_NLLB_NAME)
    _NLLB = (tokenizer, model)
    return _NLLB


def _chunks(texts, size=64):
    for i in range(0, len(texts), size):
        yield texts[i:i + size]


def _nllb(texts, src, tgt, on_progress=None):
    tokenizer, model = _load_nllb()
    src_code = FLORES.get(src, "eng_Latn")
    tgt_code = FLORES.get(tgt, "hin_Deva")
    tokenizer.src_lang = src_code
    out = []
    total = len(texts)
    done = 0
    for batch in _chunks(texts):
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=512)
        generated = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_code),
            max_length=512,
        )
        out.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        done += len(batch)
        if on_progress is not None and total > 0:
            pct = 40 + int(20 * min(1.0, done / total))
            try:
                on_progress(pct, done, total)
            except Exception:
                pass
    return out


def _argos(texts, src, tgt, on_progress=None):
    import argostranslate.translate as at

    translation = at.get_translation_from_codes(src, tgt)
    if translation is None:
        raise RuntimeError(f"No Argos package for {src}->{tgt}")
    out = [translation.translate(t) for t in texts]
    if on_progress is not None:
        try:
            on_progress(60, len(texts), len(texts))
        except Exception:
            pass
    return out



def _argos_pivot(texts, src, tgt, on_progress=None):
    """Argos has no direct package for most pairs; go through English."""
    if src == "en" or tgt == "en":
        raise RuntimeError("no straight or English route for %s->%s" % (src, tgt))
    middle = _argos(texts, src, "en")
    return _argos(middle, "en", tgt, on_progress)


def _try_argos(texts, src, tgt, on_progress=None):
    try:
        return _argos(texts, src, tgt, on_progress)
    except Exception as direct_exc:  # noqa: BLE001
        sys.stderr.write("Argos %s->%s unavailable (%s); trying English pivot.\n"
                         % (src, tgt, direct_exc))
        return _argos_pivot(texts, src, tgt, on_progress)


_HINT = (
    "No translation model for %s->%s is installed. Run: "
    "engine\\..\\.venv\\Scripts\\python.exe engine\\fetch_models.py --langs %s"
)


def installed_pairs() -> set:
    """(from, to) language pairs that Argos can translate right now."""
    try:
        import argostranslate.package as ap
        return {(p.from_code, p.to_code) for p in ap.get_installed_packages()}
    except Exception:  # noqa: BLE001
        return set()


def translate_many(texts, src, tgt, on_progress=None):
    if not texts:
        return []
    if src == tgt:
        return list(texts)

    prefer = (os.environ.get("UT_TRANSLATOR") or "argos").lower()

    if prefer != "nllb":
        pairs = installed_pairs()
        if (src, tgt) in pairs:
            try:
                return _argos(texts, src, tgt, on_progress)
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write("Argos %s->%s failed (%s).\n" % (src, tgt, exc))
        elif src != "en" and tgt != "en" and (src, "en") in pairs and ("en", tgt) in pairs:
            try:
                return _argos_pivot(texts, src, tgt, on_progress)
            except Exception as exc:  # noqa: BLE001
                sys.stderr.write("Argos %s->en->%s failed (%s).\n" % (src, tgt, exc))
        else:
            sys.stderr.write("No Argos package for %s->%s; using the local NLLB model.\n"
                             % (src, tgt))

        try:
            return _nllb(texts, src, tgt, on_progress)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(_HINT % (src, tgt, tgt)) from exc

    try:
        return _nllb(texts, src, tgt, on_progress)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write("NLLB unavailable (%s); trying Argos.\n" % exc)
        try:
            return _try_argos(texts, src, tgt, on_progress)
        except Exception as exc2:  # noqa: BLE001
            raise RuntimeError(_HINT % (src, tgt, tgt)) from exc2
