from __future__ import annotations

import re
from dataclasses import replace

from app.models.base import WordTiming

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Pure grapheme/phonetic Devanagari -> Roman mapping tables (no lexical word overrides or dictionaries)
_VOWELS: dict[str, str] = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ee",
    "उ": "u",
    "ऊ": "oo",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ॲ": "a",
    "अॅ": "a",
    "ऑ": "o",
}

_MATRAS: dict[str, str] = {
    "ा": "aa",
    "ि": "i",
    "ी": "i",
    "ु": "u",
    "ू": "u",
    "ृ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॅ": "a",
    "ॉ": "o",
    "ॆ": "e",
    "ॊ": "o",
}

_CONSONANTS: dict[str, str] = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ऱ": "r",
    "ल": "l",
    "ळ": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    "क़": "q",
    "ख़": "kh",
    "ग़": "gh",
    "ज़": "z",
    "ड़": "d",
    "ढ़": "dh",
    "फ़": "f",
    "य़": "y",
}

_NUKTA_MAP: dict[str, str] = {
    "क": "q",
    "ख": "kh",
    "ग": "gh",
    "ज": "z",
    "ड": "d",
    "ढ": "dh",
    "फ": "f",
    "य": "y",
}

_DIGITS: dict[str, str] = {
    "०": "0",
    "१": "1",
    "२": "2",
    "३": "3",
    "४": "4",
    "५": "5",
    "६": "6",
    "७": "7",
    "८": "8",
    "९": "9",
}

_LABIAL_CONSONANTS = set("पफबभम")
_HALANT = "्"
_NUKTA = "़"
_ANUSVARA = "ं"
_CHANDRABINDU = "ँ"
_VISARGA = "ः"


def contains_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text or ""))


def devanagari_word_to_roman(word: str, *, language: str | None = None) -> str:
    """Convert a single Devanagari token to clean phonetic Roman script strictly via grapheme rules.

    No dictionary overrides or phrase rewriting are ever applied.
    """
    if not word or not contains_devanagari(word):
        return word

    m = re.match(r"^([^\w\u0900-\u097F]*)(.*?)([^\w\u0900-\u097F]*)$", word)
    if not m:
        return word
    prefix, core, suffix = m.groups()
    if not core or not contains_devanagari(core):
        return word

    suffix = suffix.replace("।", ".").replace("॥", ".")
    is_marathi = (language or "").lower().strip() in ("mr", "marathi")

    out: list[str] = []
    i = 0
    n = len(core)
    while i < n:
        ch = core[i]
        if ch in _DIGITS:
            out.append(_DIGITS[ch])
            i += 1
            continue

        if ch in _VOWELS:
            if i + 1 < n and core[i + 1] in ("ॅ", "ॉ") and ch == "अ":
                out.append("a" if core[i + 1] == "ॅ" else "o")
                i += 2
            else:
                out.append(_VOWELS[ch])
                i += 1
            if i < n and core[i] in (_ANUSVARA, _CHANDRABINDU):
                nxt = core[i + 1] if i + 1 < n else ""
                out.append("m" if nxt in _LABIAL_CONSONANTS else "n")
                i += 1
            continue

        if ch in _CONSONANTS:
            cons = _CONSONANTS[ch]
            if i + 1 < n and core[i + 1] == _NUKTA:
                cons = _NUKTA_MAP.get(ch, cons)
                i += 1

            if ch == "ज" and i + 2 < n and core[i + 1] == _HALANT and core[i + 2] == "ञ":
                cons = "dny" if is_marathi else "gy"
                i += 2
            elif ch == "क" and i + 2 < n and core[i + 1] == _HALANT and core[i + 2] == "ष":
                cons = "ksh"
                i += 2

            i += 1

            if i < n and core[i] == _HALANT:
                out.append(cons)
                i += 1
                continue

            if i < n and core[i] in _MATRAS:
                matra = _MATRAS[core[i]]
                # Final '-ा' sounds shorter ('a') than medial '-ा-' ('aa') in casual captions
                if core[i] == "ा" and (i == n - 1 or (i + 1 == n - 1 and core[i + 1] in (_ANUSVARA, _CHANDRABINDU))):
                    matra = "a"
                out.append(cons + matra)
                i += 1
            else:
                is_word_end = i >= n
                prev_was_halant = len(out) > 0 and i >= 2 and core[i - 2] == _HALANT
                is_medial_schwa_drop = False
                if (
                    not is_word_end
                    and len(out) > 0
                    and not prev_was_halant
                    and out[-1]
                    and out[-1][-1] in "aeiou"
                ):
                    nxt_c = core[i]
                    if ("\u0915" <= nxt_c <= "\u0939") or ("\u0958" <= nxt_c <= "\u095f"):
                        matra_idx = i + 1
                        if matra_idx < n and core[matra_idx] == _NUKTA:
                            matra_idx += 1
                        if matra_idx < n and (core[matra_idx] in _MATRAS or core[matra_idx] in (_ANUSVARA, _CHANDRABINDU)):
                            is_medial_schwa_drop = True

                # Note: word-final anusvara after a bare consonant (e.g. माझं, लग्नं, तुमचं) keeps light 'a';
                # pure consonant end drops final inherent schwa cleanly.
                if (is_word_end or is_medial_schwa_drop) and len(out) > 0 and not prev_was_halant:
                    out.append(cons)
                else:
                    out.append(cons + "a")

            if i < n and core[i] in (_ANUSVARA, _CHANDRABINDU):
                nxt = core[i + 1] if i + 1 < n else ""
                if nxt == "न":
                    out.append("n")
                elif nxt in _LABIAL_CONSONANTS:
                    out.append("m")
                elif i == n - 1 and is_marathi and len(core) >= 2 and core[i - 1] not in _MATRAS and core[i - 1] not in _VOWELS:
                    # Inherent 'a' on the preceding consonant already represents Marathi neuter '-ं' (तुमचं -> tumcha)
                    pass
                else:
                    out.append("n")
                i += 1
            elif i < n and core[i] == _VISARGA:
                out.append("h")
                i += 1
            continue

        if ch not in (_HALANT, _NUKTA):
            out.append(ch)
        i += 1

    roman = "".join(out)
    return f"{prefix}{roman}{suffix}"


def resolve_script_mode(script_mode: str | None, language: str | None = None) -> str:
    """Resolve explicit script and mixed-script selectors plus legacy aliases."""
    mode = (script_mode or "").lower().strip()
    lang = (language or "").lower().strip()
    if mode in (
        "marathi_native",
        "marathi_roman",
        "marathi_english",
        "marathi_roman_mixed",
        "hindi_native",
        "hindi_roman",
        "hindi_english",
        "english",
        "hinglish",
    ):
        return mode
    if mode in ("preserve_mixed", "mixed"):
        if lang in ("mr", "marathi", "marathi_english"):
            return "marathi_english"
        if lang in ("hi", "hindi", "hindi_english"):
            return "hindi_english"
        if lang in ("en", "english"):
            return "english"
        if lang == "hinglish":
            return "hinglish"
        return "marathi_english"
    if mode in ("roman", "roman_hinglish"):
        return "marathi_roman" if lang in ("mr", "marathi", "marathi_english") else "hinglish"
    if mode == "native":
        if lang in ("hi", "hindi", "hindi_english"):
            return "hindi_native"
        if lang in ("en", "english"):
            return "english"
        return "marathi_native"
    if lang == "marathi_english":
        return "marathi_english"
    if lang == "hindi_english":
        return "hindi_english"
    if lang in ("hi", "hindi"):
        return "hindi_native"
    if lang in ("en", "english"):
        return "english"
    if lang == "hinglish":
        return "hinglish"
    return "marathi_native"


def apply_script_and_correction(
    words: list[WordTiming],
    *,
    script_mode: str = "marathi_native",
    language: str | None = None,
    use_correction: bool = False,
) -> list[WordTiming]:
    """Convert recognized words into the requested script mode without altering timestamps.

    Preserves spoken English words across mixed-script modes; never performs dictionary
    word replacement, translation, or ASR re-decoding.
    """
    _ = use_correction  # Retained in signature only if callers pass keyword; no word replacement occurs.
    resolved = resolve_script_mode(script_mode, language)
    romanize = resolved in ("marathi_roman", "marathi_roman_mixed", "hindi_roman", "hinglish")
    translit_lang = (
        "mr"
        if resolved in ("marathi_roman", "marathi_roman_mixed")
        else ("hi" if resolved in ("hindi_roman", "hinglish") else language)
    )

    processed: list[WordTiming] = []
    sentence_start = True

    for w in words:
        txt = (w.text or "").strip()
        if not txt:
            continue

        if romanize:
            if contains_devanagari(txt):
                txt = devanagari_word_to_roman(txt, language=translit_lang)
            txt = txt.replace("।", ".").replace("॥", ".")
            if sentence_start and txt and txt[0].isalpha() and txt[0].islower():
                txt = txt[0].upper() + txt[1:]
            processed.append(
                replace(
                    w,
                    text=txt,
                    raw_text=w.raw_text if w.raw_text is not None else w.text,
                    output_script="Latin",
                )
            )
        else:
            processed.append(replace(w, text=txt))
        sentence_start = txt.rstrip("\"'”’)]").endswith((".", "?", "!", "।"))

    return processed
