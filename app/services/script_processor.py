from __future__ import annotations

import re
from dataclasses import replace

from app.models.base import WordTiming

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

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
    "ऑ": "o",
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
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}

_LABIAL_CONSONANTS = set("पफबभम")
_HALANT = "्"
_NUKTA = "़"
_ANUSVARA = "ं"
_CHANDRABINDU = "ँ"
_VISARGA = "ः"

# High-confidence Devanagari->Roman English technical/loanword dictionary for optional safe spelling fix.
# Only contains unambiguous transliterated English words; never translates native Marathi/Hindi words.
_SAFE_ENGLISH_LOANWORDS: dict[str, str] = {
    "विटामिन": "vitamin",
    "कोलेजन": "collagen",
    "सप्लिमेंट": "supplement",
    "सप्लिमेंट्स": "supplements",
    "सप्लीमेंट": "supplement",
    "सप्लीमेंट्स": "supplements",
    "स्किन": "skin",
    "स्कीन": "skin",
    "स्किनकेअर": "skincare",
    "सनस्क्रीन": "sunscreen",
    "मॉइश्चरायझर": "moisturizer",
    "मॉइस्चराइजर": "moisturizer",
    "सीरम": "serum",
    "ग्लो": "glow",
    "ओमेगा": "omega",
    "फैटी": "fatty",
    "असिड": "acid",
    "अॅसिड": "acid",
    "ग्लुटाथिओन": "glutathione",
    "लूटाथ्यौन": "glutathione",
    "हेअर": "hair",
    "हेर": "hair",
    "हेर्स": "hairs",
    "कलर": "color",
    "टचप": "touch-up",
    "टचअप": "touch-up",
    "हाईलाइट": "highlight",
    "हायलाइट": "highlight",
    "हायलाइट्स": "highlights",
    "स्ट्रीक्स": "streaks",
    "स्ट्रिक्स": "streaks",
    "ब्लीच": "bleach",
    "ब्रिटल": "brittle",
    "चांसिस": "chances",
    "चान्सेस": "chances",
    "अलर्जी": "allergy",
    "ॲलर्जी": "allergy",
    "वीडियो": "video",
    "व्हिडिओ": "video",
    "डिटेल्स": "details",
    "कैप्शन": "caption",
    "कॅप्शन": "caption",
    "फॉलो": "follow",
    "सेव": "save",
    "सेव्ह": "save",
    "रील": "reel",
    "वेडिंग": "wedding",
    "प्लान": "plan",
    "प्लॅन": "plan",
    "कोड": "code",
    "ऑयली": "oily",
    "मन्स": "months",
    "फाइव": "five",
    "थ्री": "three",
    "डी": "D",
}

# Unambiguous Marathi orthography fixes when Hindi bleed-through occurs in Marathi mode.
_SAFE_MARATHI_SPELLING: dict[str, str] = {
    "नहीं": "नाही",
    "हैं": "आहेत",
    "अपन": "आपण",
    "आनी": "आणि",
    "अणि": "आणि",
    "तुमाला": "तुम्हाला",
    "तुम्छ": "तुमचं",
    "तुम्छे": "तुमचे",
    "तुम्झा": "तुमच्या",
    "तामदे": "त्यामध्ये",
    "त्यामण": "त्यामुळे",
    "पाईचे": "पाहिजे",
    "मदी": "मध्ये",
    "मादे": "मध्ये",
    "कीमा": "किंवा",
    "किमा": "किंवा",
    "तकीमान": "तर किमान",
    "सगले": "सगळे",
}

# Exact natural Roman overrides for common high-frequency Hinglish/Marathi function words
_ROMAN_WORD_OVERRIDES: dict[str, str] = {
    "मित्रांनो": "mitranno",
    "आज": "aaj",
    "आपण": "apan",
    "एक": "ek",
    "करणार": "karnaar",
    "आहोत": "aahot",
    "आहे": "aahe",
    "आहेत": "aahet",
    "आणि": "aani",
    "नाही": "naahi",
    "नहीं": "nahi",
    "तुम्हाला": "tumhala",
    "तुमचं": "tumcha",
    "तुमचे": "tumche",
    "तुमच्या": "tumchya",
    "माझा": "majha",
    "माझी": "majhi",
    "माझे": "majhe",
    "माझं": "majha",
    "बद्दल": "baddal",
    "मध्ये": "madhye",
    "त्यामध्ये": "tyamadhye",
    "त्यामुळे": "tyamule",
    "पाहिजे": "pahije",
    "करा": "kara",
    "हैं": "hain",
    "है": "hai",
    "मैं": "main",
    "मैंने": "maine",
    "हूँ": "hoon",
    "हूं": "hoon",
    "और": "aur",
    "नही": "nahi",
    "नहीं": "nahi",
    "किंवा": "kinva",
    "कि": "ki",
    "की": "ki",
    "के": "ke",
    "का": "ka",
    "को": "ko",
    "में": "mein",
    "मे": "mein",
    "पे": "pe",
    "पर": "par",
    "से": "se",
    "तो": "toh",
    "ही": "hi",
    "हे": "he",
    "हा": "ha",
    "ते": "te",
    "तर": "tar",
    "पण": "pan",
    "जर": "jar",
    # High-frequency Hindi & Hinglish words for consistent natural Romanization
    "क्या": "kya",
    "हुआ": "hua",
    "सच": "sach",
    "बोलना": "bolna",
    "बोला": "bola",
    "था": "tha",
    "थी": "thi",
    "थे": "the",
    "लेकिन": "lekin",
    "अभी": "abhi",
    "बना": "bana",
    "दिया": "diya",
    "देखो": "dekho",
    "यह": "yeh",
    "ये": "ye",
    "वो": "wo",
    "वह": "woh",
    "भी": "bhi",
    "जब": "jab",
    "आप": "aap",
    "आपको": "aapko",
    "आपमें": "aapmein",
    "आपने": "aapne",
    "आपके": "aapke",
    "पढ़ने": "padhne",
    "जाते": "jaate",
    "हो": "ho",
    "करो": "karo",
    "या": "ya",
    "कोई": "koi",
    "इस": "is",
    "उस": "us",
    "अगर": "agar",
    "करते": "karte",
    "होती": "hoti",
    "होता": "hota",
    "होते": "hote",
    "जो": "jo",
    "बहुत": "bahut",
    "अच्छा": "achha",
    "पढ़ाती": "padhati",
    "करती": "karti",
    "थोड़ा": "thoda",
    "बाकी": "baaki",
    "बार": "baar",
    "आते": "aate",
    "फिर": "phir",
    "देते": "dete",
    "इसी": "isi",
    "वजह": "wajah",
    "हमेशा": "hamesha",
    "बोलता": "bolta",
    "सिर्फ": "sirf",
    "सिर्फ़": "sirf",
    "मत": "mat",
    "रहिए": "rahiye",
    "कैसे": "kaise",
    "कभी": "kabhi",
    "आ": "aa",
    "जाएगी": "jaayegi",
    "जाएगा": "jaayega",
    "जाएं": "jaaye",
    "जाए": "jaaye",
    "पाएगी": "paayegi",
    "पाईगी": "paayegi",
    "हाँ": "haan",
    "करोगे": "karoge",
    "मतलब": "matlab",
    "बिना": "bina",
    "लोगों": "logon",
    "पास": "paas",
    "कुछ": "kuch",
    "काम": "kaam",
    "ना": "na",
    "लास्ट": "last",
    "लग": "lag",
    "यार": "yaar",
    "हो": "ho",
    "गई": "gayi",
    "गए": "gaye",
    "गया": "gaya",
    "मुझे": "mujhe",
    "मिल": "mil",
    "रही": "rahi",
    "रहे": "rahe",
    "रहा": "raha",
    "बढ़ने": "badhne",
    "लगता": "lagta",
    "कहीं": "kahin",
    "न": "na",
    "भेड़": "bhed",
    "भेड": "bhed",
    "चाल": "chaal",
    "निकल": "nikal",
    "सा": "sa",
    "लेने": "lene",
    "लिए": "liye",
    "खुद": "khud",
    "ताकि": "taaki",
    "जहां": "jahan",
    "जहाँ": "jahan",
    "सारी": "saari",
    "सारे": "saare",
    "दी": "di",
    "अब": "ab",
    "करने": "karne",
    "आएंगे": "aayenge",
    "सर": "sir",
    "दो": "do",
    "साल": "saal",
    "रखा": "rakha",
    "चाहते": "chahte",
    "इसमें": "ismein",
    "करना": "karna",
    "करनी": "karni",
    "लेनी": "leni",
    "शुरुवात": "shuruat",
    "शुरुआत": "shuruat",
    "होना": "hona",
    "चाहिए": "chahiye",
    "ऐसे": "aise",
    "तो": "toh",
    "जल्दी": "jaldi",
    "नीचे": "niche",
    "दिए": "diye",
    "करके": "karke",
    "अपना": "apna",
    "काफी": "kaafi",
    "काफ़ी": "kaafi",
    "बारे": "baare",
    "इसलिए": "isliye",
    "ताकि": "taaki",
    "बिना": "bina",
    "बताए": "bataye",
    "बताये": "bataye",
    "जाएं": "jaayein",
    "जाएँ": "jaayein",
    "पाएं": "paayein",
    "आएं": "aayein",
}


def contains_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text or ""))


def devanagari_word_to_roman(word: str) -> str:
    """Convert a single Devanagari word into readable natural Roman Hinglish/Marathi.

    Preserves leading/trailing punctuation and skips non-Devanagari tokens (e.g., English words).
    """
    if not word or not contains_devanagari(word):
        return word

    # Preserve outer punctuation (excluding । U+0964 and ॥ U+0965 from word range so dandas normalize cleanly)
    m = re.match(r"^([^\w\u0900-\u0963\u0966-\u097F]*)(.*?)([^\w\u0900-\u0963\u0966-\u097F]*)$", word)
    if not m:
        return word
    prefix, core, suffix = m.groups()
    if not core or not contains_devanagari(core):
        return word

    # Normalize danda punctuation in suffix
    suffix = suffix.replace("।", ".").replace("॥", ".")

    override = _ROMAN_WORD_OVERRIDES.get(core)
    if override:
        return f"{prefix}{override}{suffix}"

    # Tokenize core into syllabic units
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
            # Handle ॲ / ऑ composite
            if i + 1 < n and core[i + 1] in ("ॅ", "ॉ") and ch == "अ":
                out.append("a" if core[i + 1] == "ॅ" else "o")
                i += 2
            else:
                out.append(_VOWELS[ch])
                i += 1
            # Check nasalization right after vowel
            if i < n and core[i] in (_ANUSVARA, _CHANDRABINDU):
                nxt = core[i + 1] if i + 1 < n else ""
                out.append("m" if nxt in _LABIAL_CONSONANTS else "n")
                i += 1
            continue

        if ch in _CONSONANTS:
            # Check nukta
            cons = _CONSONANTS[ch]
            if i + 1 < n and core[i + 1] == _NUKTA:
                cons = _NUKTA_MAP.get(ch, cons)
                i += 1

            # Special conjuncts ज्ञ -> dny (Marathi) / gy, क्ष -> ksh
            if ch == "ज" and i + 2 < n and core[i + 1] == _HALANT and core[i + 2] == "ञ":
                cons = "gy"
                i += 2
            elif ch == "क" and i + 2 < n and core[i + 1] == _HALANT and core[i + 2] == "ष":
                cons = "ksh"
                i += 2

            i += 1

            # Check halant (virama): suppresses inherent 'a'
            if i < n and core[i] == _HALANT:
                out.append(cons)
                i += 1
                continue

            # Check explicit vowel matra
            if i < n and core[i] in _MATRAS:
                matra = _MATRAS[core[i]]
                # Distinguish word-final 'ा' -> 'a' vs medial 'ा' -> 'aa' for cleaner Hinglish
                if core[i] == "ा" and (i == n - 1 or (i + 1 == n - 1 and core[i + 1] in (_ANUSVARA, _CHANDRABINDU))):
                    matra = "a"
                out.append(cons + matra)
                i += 1
            else:
                # Inherent schwa 'a': drop at word end or in Ohala's VC_CV medial schwa context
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
                        if matra_idx < n and core[matra_idx] == "\u093c":
                            matra_idx += 1
                        if matra_idx < n and core[matra_idx] in _MATRAS:
                            is_medial_schwa_drop = True

                if (is_word_end or is_medial_schwa_drop) and len(out) > 0 and not prev_was_halant:
                    out.append(cons)
                else:
                    out.append(cons + "a")

            # Check anusvara / chandrabindu / visarga after syllable
            if i < n and core[i] in (_ANUSVARA, _CHANDRABINDU):
                nxt = core[i + 1] if i + 1 < n else ""
                # Doubled consonant nasalization (like मित्रा + ं + नो)
                if nxt == "न":
                    out.append("n")
                elif nxt in _LABIAL_CONSONANTS:
                    out.append("m")
                else:
                    out.append("n")
                i += 1
            elif i < n and core[i] == _VISARGA:
                out.append("h")
                i += 1
            continue

        # Fallback for any other character
        if ch not in (_HALANT, _NUKTA):
            out.append(ch)
        i += 1

    roman = "".join(out)
    return f"{prefix}{roman}{suffix}"


def _apply_safe_correction_to_word(text: str, language: str | None) -> str:
    """Safe, non-rewriting spelling/script normalization on a single recognized word.

    Preserves spoken words, never translates, never invents or removes words.
    """
    m = re.match(r"^([^\w\u0900-\u097F]*)(.*?)([^\w\u0900-\u097F]*)$", text)
    if not m:
        return text
    prefix, core, suffix = m.groups()
    if not core:
        return text

    if core in _SAFE_ENGLISH_LOANWORDS:
        return f"{prefix}{_SAFE_ENGLISH_LOANWORDS[core]}{suffix}"

    if language in ("mr", "marathi") and core in _SAFE_MARATHI_SPELLING:
        return f"{prefix}{_SAFE_MARATHI_SPELLING[core]}{suffix}"

    return text


def resolve_script_mode(script_mode: str | None, language: str | None) -> str:
    """Normalize script mode across the 3 explicit modes and legacy aliases."""
    mode = (script_mode or "marathi_native").lower().strip()
    if mode in ("marathi_native", "hindi_native", "roman_hinglish"):
        return mode
    if mode == "roman":
        return "roman_hinglish"
    if language in ("hindi", "hi"):
        return "hindi_native"
    return "marathi_native"


def apply_script_and_correction(
    words: list[WordTiming],
    *,
    script_mode: str = "marathi_native",
    language: str | None = None,
    use_correction: bool = False,
) -> list[WordTiming]:
    """Transform word tokens according to the 3 script modes without altering timestamps.

    Modes:
    - marathi_native: Marathi in Devanagari, English terminology preserved in Roman script.
    - hindi_native: Hindi in Devanagari, English terminology preserved in Roman script.
    - roman_hinglish: Spoken Hindi/Marathi represented in Roman script, English preserved.
    - use_correction: apply conservative dictionary spelling fixes ONLY when explicitly requested.
    """
    resolved = resolve_script_mode(script_mode, language)
    processed: list[WordTiming] = []
    sentence_start = True

    for w in words:
        txt = w.text.strip()
        if not txt:
            continue

        if use_correction:
            eff_lang = "mr" if resolved == "marathi_native" else ("hi" if resolved == "hindi_native" else language)
            txt = _apply_safe_correction_to_word(txt, eff_lang)

        if resolved == "roman_hinglish":
            if contains_devanagari(txt):
                txt = devanagari_word_to_roman(txt)
            # Clean Devanagari danda
            txt = txt.replace("।", ".").replace("॥", ".")
            if sentence_start and txt and txt[0].isalpha() and txt[0].islower():
                txt = txt[0].upper() + txt[1:]

        processed.append(replace(w, text=txt))
        sentence_start = txt.rstrip("\"'”’)]").endswith((".", "?", "!", "।"))

    return processed
