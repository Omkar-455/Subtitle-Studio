from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from app.config import STORAGE_DIR
from app.models.base import WordTiming
from app.services.script_processor import contains_devanagari, devanagari_word_to_roman

TERMINOLOGY_PATH = STORAGE_DIR / "terminology.json"

# Default extensible Devanagari-phonetic -> Roman English terminology dictionary.
# Each entry maps canonical Roman English term -> list of known Devanagari phonetic spellings.
# Never includes native Marathi/Hindi words; never blindly replaces short ambiguous tokens.
DEFAULT_TERMINOLOGY: list[dict[str, Any]] = [
    {"roman": "basic skincare routine", "variants": ["बेसिक स्किन के रुटीन", "बेसिक स्किनकेअर रुटीन", "बेसिक स्किन केअर रुटीन", "बेसिक स्किन केयर रुटीन"]},
    {"roman": "skincare routine", "variants": ["स्किन के रुटीन", "स्किनकेअर रुटीन", "स्किन केअर रुटीन", "स्किन केयर रुटीन"]},
    {"roman": "deep pigmentation serum", "variants": ["डीप पिगमेंटेशन सीरम", "डीप पिग्मेंटेशन सीरम", "डी पिग्मेंटिंग सीरम"]},
    {"roman": "depigmenting serum", "variants": ["डीपिगमेंटिंग सीरम", "डीपिग्मेंटिंग सीरम", "नाईटलाडीपिगमेंटिंग सीरम"]},
    {"roman": "omega-3 fatty acid", "variants": ["ओमेगा थ्री फैटी असिड", "ओमेगा थ्री पॅटी सिड", "ओमेगा थ्री फॅटी ॲसिड", "ओमेगा 3 फैटी असीड", "ओमेगा थ्री पॅटी असिड", "ओमेगाथ्री पॅटीसिड", "ओमेगाथ्री फैटी असिड"]},
    {"roman": "lot of amount of", "variants": ["लॉटऑफ अमाऊंट ऑफ", "लॉटऑफ अमाऊंटऑफ", "लॉट ऑफ अमाउंट ऑफ"]},
    {"roman": "face wash", "variants": ["फेसवॉश", "फेस वॉश", "फेस वाश"]},
    {"roman": "moisturizer", "variants": ["मॉइश्चरायझर", "मॉइस्चराइजर", "मॉइश्चरायजर", "वॉशरायजर"]},
    {"roman": "sunscreen", "variants": ["सनस्क्रीन", "सन स्क्रीन"]},
    {"roman": "vitamin C", "variants": ["विटामिन सी", "व्हिटॅमिन सी", "वटॅमिन सी", "विटॅमिन सी"]},
    {"roman": "vitamin D3", "variants": ["विटामिन डी थ्री", "व्हिटॅमिन डी थ्री", "वटॅमिन डी थ्री", "वटॅमिनडीथ्री", "विटामिन डी 3", "वीटेमिं डी 3"]},
    {"roman": "glutathione", "variants": ["क् लुटाथिऑॉन", "ग्लुटाथिओन", "ग्लूटातियों", "ग्लूटाथियॉन", "लुटाथिऑॉन", "लूटा थ्यौन", "लूटाथ्यौन"]},
    {"roman": "collagen", "variants": ["कोलॅजन", "कोलेजन", "कोलाजन"]},
    {"roman": "microneedling", "variants": ["मायक्रो नडलिंग", "मायक्रोनडलिंग", "मायक्रोनीडलिंग", "माइक्रो नीडलिंग", "माइक्रो नेडलिंग"]},
    {"roman": "HydraFacial", "variants": ["हायड्राफिशियल", "हायड्रा फेशियल", "हायड्राफेशियल", "हाइड्रा फिशियल", "हाईड्राफिशियल", "हइड्राफिशियल", "हइड्राफेशियल", "हाइड्राफिशियल", "हाड्राफिशियल"]},
    {"roman": "carbon peel", "variants": ["कार्बन पिल", "कार्बन पील"]},
    {"roman": "chemical peel", "variants": ["केमिकल पिल", "केमिकल पील"]},
    {"roman": "chemical", "variants": ["केमिकल"]},
    {"roman": "peel", "variants": ["पिल", "पील"]},
    {"roman": "chemical peeling", "variants": ["केमिकल पिलिंग", "केमिकल पीलिंग"]},
    {"roman": "laser hair reduction", "variants": ["लेसर हेयर रेडक्शन", "लेसर हेयर रडक्शन", "लेझर हेअर रिडक्शन", "लेसर हेअर रिडक्शन", "लेसर hair रेडक्शन"]},
    {"roman": "laser", "variants": ["लेसर", "लेझर"]},
    {"roman": "reduction", "variants": ["रेडक्शन", "रिडक्शन", "रडक्शन"]},
    {"roman": "microneedling", "variants": ["मायक्रो नडलिंग", "मायक्रोनडलिंग", "मायक्रोनीडलिंग", "माइक्रो नीडलिंग", "माइक्रो नेडलिंग", "मायक्रो नीडलिंग"]},
    {"roman": "Wedding Glow", "variants": ["वेडिंग ग्लो"]},
    {"roman": "skin treatments", "variants": ["स्किन ट्रीटमेंट्स", "स्किन ट्रेटमेंट्स"]},
    {"roman": "skin treatment", "variants": ["स्किन ट्रीटमेंट"]},
    {"roman": "tanning", "variants": ["टॅनिंग", "टनिंग", "टैनिंग"]},
    {"roman": "dullness", "variants": ["डलनेस"]},
    {"roman": "brightness", "variants": ["ब्राइटनेस", "ब्राईटनेस"]},
    {"roman": "redness", "variants": ["रेडनेस"]},
    {"roman": "acne-prone", "variants": ["ॲकने प्रोन", "अॅकने प्रोन", "एकने प्रोन", "अकने प्रोन"]},
    {"roman": "acne", "variants": ["ॲकने", "ऍकने", "अॅकने", "एकने", "अकने", "ॅकने"]},
    {"roman": "breakouts", "variants": ["ब्रेकआउट्स", "ब्रेकाउट्स"]},
    {"roman": "Dermatologist", "variants": ["डर्मॅटोलॉजिस्ट", "डरमॅटोलॉजिस्ट", "डर्मेटोलॉजिस्ट", "डर्मेटलॉजिस्ट"]},
    {"roman": "waxing", "variants": ["वॅक्सिंग", "वैक्सिंग"]},
    {"roman": "instant glow", "variants": ["इंस्टंट ग्लो", "इनस्टेंट ग्लो", "इन्स्टंट ग्लो"]},
    {"roman": "best investment", "variants": ["बेस्ट इन्वेस्टमेंट", "बेस्ट इन्वे्स्टमेंट", "बेस्ट इन्व्हेस्टमेंट"]},
    {"roman": "investment", "variants": ["इन्वेस्टमेंट", "इन्वे्स्टमेंट", "इन्व्हेस्टमेंट"]},
    {"roman": "best", "variants": ["बेस्ट"]},
    {"roman": "remove", "variants": ["रिमूव्ह", "रेमूव", "रिमूव"]},
    {"roman": "avoid", "variants": ["अवॉईड", "अवॉइड", "अव्हॉईड"]},
    {"roman": "products", "variants": ["प्रोडक्ट्स", "प्रॉडक्ट्स", "प्रोडक्त्स"]},
    {"roman": "product", "variants": ["प्रॉडक्ट", "प्रोडक्ट"]},
    {"roman": "visit", "variants": ["विझिट", "विसिट", "विजिट"]},
    {"roman": "at least", "variants": ["ॲट लीस्ट", "अॅट लीस्ट", "एट लीस्ट", "एट लिस्ट", "एटलीस्ट"]},
    {"roman": "First one is", "variants": ["फर्स्ट वन इज", "फर्स्ट ओन इस", "फर्स्ट वन इस"]},
    {"roman": "Number two", "variants": ["नंबर टू"]},
    {"roman": "Number three", "variants": ["नंबर थ्री"]},
    {"roman": "Fourth one is", "variants": ["फोर्थ वन इज"]},
    {"roman": "Fifth one", "variants": ["फिफ्थ वन", "फिफ् वन"]},
    {"roman": "seven on ten", "variants": ["सेवन ऑन टेन", "सेवन ओं टेन"]},
    {"roman": "zero on ten", "variants": ["झीरो ऑन टेन", "झीरो आंटेन"]},
    {"roman": "eight on ten", "variants": ["एट ऑन टेन"]},
    {"roman": "part", "variants": ["पार्ट"]},
    {"roman": "two", "variants": ["टू"]},
    {"roman": "three", "variants": ["थ्री"]},
    {"roman": "six", "variants": ["सिक्स"]},
    {"roman": "time", "variants": ["टाईम", "टाइम"]},
    {"roman": "Dr. Shweta", "variants": ["डॉक्टर श्वेता", "डॉट श्वेता"]},
    {"roman": "skincare", "variants": ["स्किनकेअर", "स्किन केअर", "स्किन केयर"]},
    {"roman": "skin", "variants": ["स्किन", "स्कीन"]},
    {"roman": "routine", "variants": ["रुटीन", "रूटिन"]},
    {"roman": "basic", "variants": ["बेसिक"]},
    {"roman": "serum", "variants": ["सीरम", "सिरम"]},
    {"roman": "supplements", "variants": ["सप्लिमेंट्स", "सप्लीमेंट्स", "सप्लीिमेंट्स", "सप्लीमेंट"]},
    {"roman": "supplement", "variants": ["सप्लिमेंट", "सप्लीमेंट"]},
    {"roman": "oily skin", "variants": ["ऑईली स्किन", "ऑयली स्किन", "ओयली स्कीन"]},
    {"roman": "oily", "variants": ["ऑईली", "ऑयली", "ओयली"]},
    {"roman": "congratulations", "variants": ["कँग्रॅच्युलेशन्स", "काँग्रॅच्युलेशन्स", "कांग्रेचुलेशन्स"]},
    {"roman": "Ma'am", "variants": ["मॅम", "माम"]},
    {"roman": "photos", "variants": ["फोटोज", "फोटोच"]},
    {"roman": "skip", "variants": ["स्किप"]},
    {"roman": "concern", "variants": ["कन्सन", "कन्सर्न"]},
    {"roman": "specific", "variants": ["स्पेसिफिक"]},
    {"roman": "wedding", "variants": ["वेडिंग"]},
    {"roman": "three months", "variants": ["थ्री मनथ्स", "थ्री मन्स", "थ्री मंथ्स"]},
    {"roman": "five", "variants": ["फाईव", "फाइव"]},
    {"roman": "start", "variants": ["स्टार्ट"]},
    {"roman": "glow", "variants": ["ग्लो"]},
    {"roman": "night", "variants": ["नाईट", "नाइट"]},
    {"roman": "hair color", "variants": ["हेअर कलर", "हेर कलर", "हेयर कलर"]},
    {"roman": "hair", "variants": ["हेअर", "हेयर"]},
    {"roman": "hairs", "variants": ["हेअरस", "हेअर्स", "हेर्स"]},
    {"roman": "touch-up", "variants": ["टचअप", "टचप"]},
    {"roman": "highlight", "variants": ["हायलाइट", "हायलाईट", "हाईलाइट"]},
    {"roman": "streaks", "variants": ["स्ट्रीक्स", "स्ट्रिक्स"]},
    {"roman": "bleach", "variants": ["ब्लीच", "ब्रीिज"]},
    {"roman": "brittle", "variants": ["ब्रिटल"]},
    {"roman": "chances", "variants": ["चान्सेस", "चांसिस"]},
    {"roman": "allergy", "variants": ["ॲलर्जी", "अलर्जी", "एलर्जी"]},
    {"roman": "video", "variants": ["व्हिडिओ", "वीडियो"]},
    {"roman": "videos", "variants": ["व्हिडिओज", "वीडियोज"]},
    {"roman": "details", "variants": ["डिटेल्स"]},
    {"roman": "caption", "variants": ["कॅप्शन", "कैप्शन"]},
    {"roman": "follow", "variants": ["फॉलो"]},
    {"roman": "save", "variants": ["सेव्ह", "सेव"]},
    {"roman": "plan", "variants": ["प्लॅन", "प्लान"]},
    {"roman": "code", "variants": ["कोड"]},
    {"roman": "welcome back", "variants": ["वेलकम बॅक"]},
    {"roman": "part four", "variants": ["पार्ट फोर"]},
    {"roman": "Dr.", "variants": ["डॉक्टर"]},
    {"roman": "important", "variants": ["इम्पॉर्टंट", "इंपॉर्टेंट"]},
    {"roman": "topic", "variants": ["टॉपिक"]},
    {"roman": "discuss", "variants": ["डिस्कस"]},
    # Educational, technical, and career terminology
    {"roman": "general college", "variants": ["जनरल कॉलेज", "जनरल कोलेज"]},
    {"roman": "generally", "variants": ["जनरली"]},
    {"roman": "college", "variants": ["कॉलेज", "कोलेज"]},
    {"roman": "engineering", "variants": ["इंजीनियरिंग", "इंजीनेरिंग", "इंजिनीअरिंग", "इंजिनिअरिंग"]},
    {"roman": "BCA", "variants": ["बीसीए"]},
    {"roman": "computer science", "variants": ["कंप्यूटर साइंस", "कम्प्यूटर साइंस"]},
    {"roman": "related", "variants": ["रिलेटेड", "रेटेड"]},
    {"roman": "degree", "variants": ["डिग्री"]},
    {"roman": "specifically", "variants": ["स्पेसिफिकली"]},
    {"roman": "faculties", "variants": ["फैकल्टीज"]},
    {"roman": "faculty", "variants": ["फैकल्टी"]},
    {"roman": "notes", "variants": ["नोट्स"]},
    {"roman": "reason", "variants": ["रीजन"]},
    {"roman": "students", "variants": ["स्टूडेंट्स", "स्ट्रोंड्स"]},
    {"roman": "depend", "variants": ["डिपेंड"]},
    {"roman": "otherwise", "variants": ["अदरवाइज", "अदरवाइस"]},
    {"roman": "skills", "variants": ["स्किल्स"]},
    {"roman": "skill", "variants": ["स्किल"]},
    {"roman": "problem solving", "variants": ["प्रॉब्लम सॉल्विंग"]},
    {"roman": "ability", "variants": ["एबिलिटी"]},
    {"roman": "market", "variants": ["मार्केट"]},
    {"roman": "job", "variants": ["जॉब"]},
    {"roman": "technical", "variants": ["टेक्निकल"]},
    {"roman": "communication", "variants": ["कम्युनिकेशन"]},
    {"roman": "burden", "variants": ["बर्डन"]},
    {"roman": "peer pressure", "variants": ["पियर प्रेशर", "पीयर प्रेशर"]},
    {"roman": "career", "variants": ["करियर", "कैरियर"]},
    {"roman": "focus", "variants": ["फोकस"]},
    {"roman": "actually", "variants": ["एक्चुअली"]},
    {"roman": "prepare", "variants": ["प्रिपेयर", "प्रिपेर"]},
    {"roman": "workshop", "variants": ["वर्कशॉप"]},
    {"roman": "arrange", "variants": ["अरेंज"]},
    {"roman": "data science", "variants": ["डेटा साइंस", "डाटा साइंस"]},
    {"roman": "data analytics", "variants": ["डेटा एनालिटिक्स", "डाटा एनालिटिक्स"]},
    {"roman": "data analyst", "variants": ["डेटा एनालिस्ट", "डाटा एनालिस्ट"]},
    {"roman": "guidance", "variants": ["गाइडेंस", "गाइडांस"]},
    {"roman": "guide", "variants": ["गाइड"]},
    {"roman": "AI engineer", "variants": ["एआई इंजीनियर"]},
    {"roman": "roadmap", "variants": ["रोडमैप", "रोड मैप"]},
    {"roman": "confusion", "variants": ["कन्फ्यूजन", "कॉन्फ्यूजन"]},
    {"roman": "clear", "variants": ["क्लियर"]},
    {"roman": "click", "variants": ["क्लिक"]},
    {"roman": "link", "variants": ["लिंक"]},
    {"roman": "free slot", "variants": ["फ्री स्लॉट", "फ़्री स्लॉट"]},
    {"roman": "book", "variants": ["बुक"]},
    {"roman": "offline", "variants": ["ऑफलाइन", "आफलाइन", "ऑफ़लाइन"]},
    {"roman": "seats", "variants": ["सीट्स"]},
    {"roman": "limited", "variants": ["लिमिटेड"]},
    {"roman": "right", "variants": ["राइट"]},
    {"roman": "okay", "variants": ["ओके"]},
    {"roman": "Parbhani", "variants": ["परभणी", "परभनी", "पर भनीन", "पर भनी", "परभनीन"]},
    {"roman": "Nanded", "variants": ["नांदेड", "आंदेड"]},
    {"roman": "Hingoli", "variants": ["हिंगोली"]},
    {"roman": "area", "variants": ["एरिया"]},
    {"roman": "Mumbai", "variants": ["मुंबई"]},
    {"roman": "Deep", "variants": ["दीप"]},
]

# Marathi inflections/postpositions commonly attached directly to English words in IndicConformer output
# e.g. "वेडिंगच्या" -> "wedding च्या", "नाईटला" -> "night ला", "कॅप्शनमध्ये" -> "caption मध्ये", "सप्लिमेंट्ससोबतच"
_ATTACHED_SUFFIXES = [
    ("वाल्यांनी", "वाल्यांनी"),
    ("वाल्यानी", "वाल्यानी"),
    ("सोबतच", "सोबतच"),
    ("पासून", "पासून"),
    ("पर्यंत", "पर्यंत"),
    ("मधील", "मधील"),
    ("मध्ये", "मध्ये"),
    ("साठी", "साठी"),
    ("मुळे", "मुळे"),
    ("सारखे", "सारखे"),
    ("च्या", "च्या"),
    ("ला", "ला"),
    ("वर", "वर"),
    ("चा", "चा"),
    ("ची", "ची"),
    ("चे", "चे"),
    ("ने", "ने"),
    ("ना", "ना"),
]

_KNOWN_MARATHI_PREFIXES = ("नाईटला", "तुमचा", "तुम्हाला", "आपण", "वेडिंगच्या", "त्याच्यामुळे", "आणि")
_DERMATOLOGY_CONTEXT_WORDS = frozenset(
    {
        "पुरळं", "पुरळ", "रेडनेस", "redness", "केसांच्या", "skin", "स्किन",
        "laser", "लेसर", "hair", "हेयर", "हेअर", "waxing", "वॅक्सिंग", "अवॉईड", "avoid",
    }
)
_NUMBER_CONTEXT_WORDS = frozenset({"ट", "टू", "थ्री", "फोर", "फाईव", "सिक्स", "तीन", "चार", "two", "three", "four", "five", "six"})
_TEMPORAL_RIGHT_WORDS = frozenset({"आधी", "नंतर", "पहले", "बाद", "टो", "टू", "ते"})
_UNCERTAIN_FRAGMENT_TOKENS = frozenset({"लीस्", "ट", "ऑ", "सा", "अज"})


def load_terminology() -> list[dict[str, Any]]:
    if TERMINOLOGY_PATH.exists():
        try:
            data = json.loads(TERMINOLOGY_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                merged: list[dict[str, Any]] = []
                by_key: dict[str, dict[str, Any]] = {}
                for item in data:
                    roman = str(item.get("roman", "")).strip()
                    variants = [str(v).strip() for v in item.get("variants", []) if str(v).strip()]
                    if roman:
                        entry = {"roman": roman, "variants": list(dict.fromkeys(variants))}
                        merged.append(entry)
                        by_key[roman.lower()] = entry

                changed = False
                for default_item in DEFAULT_TERMINOLOGY:
                    d_roman = str(default_item["roman"]).strip()
                    d_variants = [str(v).strip() for v in default_item.get("variants", []) if str(v).strip()]
                    key = d_roman.lower()
                    if key not in by_key:
                        entry = {"roman": d_roman, "variants": list(dict.fromkeys(d_variants))}
                        merged.append(entry)
                        by_key[key] = entry
                        changed = True
                    else:
                        existing_vars = by_key[key]["variants"]
                        existing_set = set(existing_vars)
                        for var in d_variants:
                            if var not in existing_set:
                                existing_vars.append(var)
                                existing_set.add(var)
                                changed = True

                if changed:
                    save_terminology(merged)
                return merged
        except Exception:
            pass
    save_terminology(DEFAULT_TERMINOLOGY)
    return list(DEFAULT_TERMINOLOGY)


def save_terminology(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for item in entries:
        roman = str(item.get("roman", "")).strip()
        variants = [str(v).strip() for v in item.get("variants", []) if str(v).strip()]
        if roman:
            cleaned.append({"roman": roman, "variants": variants})
    TERMINOLOGY_PATH.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cleaned


def parse_custom_vocab(raw_vocab: str | None) -> list[str]:
    if not raw_vocab:
        return []
    parts = re.split(r"[,;\n]+", raw_vocab)
    return [p.strip() for p in parts if p.strip()]


@dataclass
class TerminologyChange:
    original: str
    normalized: str
    start: float
    end: float
    reason: str  # "terminology_dict" | "custom_vocab" | "whisper_evidence"

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original,
            "normalized": self.normalized,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "reason": self.reason,
        }


def _strip_punct(text: str) -> tuple[str, str, str]:
    m = re.match(r"^([^\w\u0900-\u097F]*)(.*?)([^\w\u0900-\u097F]*)$", text)
    if not m:
        return "", text, ""
    return m.groups()


def _phonetic_similarity(devanagari_text: str, english_term: str) -> float:
    """Compare phonetic Romanization of a Devanagari span against a target English term."""
    roman_hyp = re.sub(r"[^a-z0-9]", "", devanagari_word_to_roman(devanagari_text).lower())
    roman_ref = re.sub(r"[^a-z0-9]", "", english_term.lower())
    if not roman_hyp or not roman_ref:
        return 0.0
    return SequenceMatcher(None, roman_hyp, roman_ref).ratio()


def _split_attached_marathi_suffix(core: str) -> tuple[str, str]:
    for suf, out_suf in _ATTACHED_SUFFIXES:
        if core.endswith(suf) and len(core) > len(suf) + 2:
            return core[: -len(suf)], out_suf
    return core, ""


def apply_mixed_script_normalization(
    words: list[WordTiming],
    *,
    custom_vocab: list[str] | None = None,
    terminology: list[dict[str, Any]] | None = None,
    uncertain_out: list[dict[str, Any]] | None = None,
) -> tuple[list[WordTiming], list[TerminologyChange]]:
    """Convert recognized Devanagari phonetic spellings of English technical terms into Roman script.

    Safety guarantees:
    - Never alters native Marathi/Hindi words.
    - Never invents missing words or alters total spoken timing boundaries.
    - Uses surrounding-word context for ambiguous tokens (never blind global replacement).
    - Multi-word phrases preserve span [first.start -> last.end] across resulting tokens.
    - Flags uncertain phonetic/contextual fixes and truncated CTC tokens in ``uncertain_out``.
    """
    entries = terminology if terminology is not None else load_terminology()
    custom_terms = [t.strip() for t in (custom_vocab or []) if t.strip()]

    # Build lookup from exact Devanagari variant (space-normalized) -> canonical Roman text
    phrase_map: list[tuple[list[str], str]] = []
    single_map: dict[str, str] = {}

    for entry in entries:
        roman = entry["roman"]
        for var in entry.get("variants", []):
            toks = var.strip().split()
            if len(toks) > 1:
                phrase_map.append((toks, roman))
            elif len(toks) == 1:
                single_map[toks[0]] = roman

    # Sort multi-word phrases longest-first so "basic skincare routine" matches before "skincare routine".
    phrase_map.sort(key=lambda item: len(item[0]), reverse=True)

    # Known contextually resolvable roots whose attached Marathi suffixes can be split safely
    split_ready_roots = set(single_map.keys()) | {"वॅक्सिन", "ट्रेटमेट", "ट्रीटमेट", "टाईम", "लीस्", "विथ"}

    # First pass: split CTC concatenated boundary words and Marathi postpositions attached to English stems
    expanded: list[WordTiming] = []
    for w in words:
        txt = w.text.strip()
        if not txt:
            continue
        if txt == "सप्लीिमेंट्":
            expanded.append(WordTiming(start=w.start, end=w.end, text="सप्लिमेंट", probability=w.probability, source=w.source))
            continue

        prefix_w, core_w, suffix_w = _strip_punct(txt)
        did_split = False

        # 0) Invalid Devanagari phonotactic boundary: anusvara/chandrabindu immediately followed by vowel matra
        # e.g. "वापरणंीरो" (CTC dropped 'झ' in "वापरणं झीरो")
        m_phono = re.search(r"([ंँ])([\u093E-\u094C])", core_w) if core_w else None
        if m_phono and m_phono.start() >= 2:
            left = core_w[: m_phono.start() + 1]
            right = core_w[m_phono.start() + 1 :]
            mid = round(w.start + (w.end - w.start) * 0.72, 3)
            expanded.append(WordTiming(start=w.start, end=mid, text=f"{prefix_w}{left}", probability=w.probability, source=w.source))
            expanded.append(WordTiming(start=mid, end=w.end, text=f"{right}{suffix_w}", probability=w.probability, source=w.source))
            continue

        # 1) Marathi function prefix + attached stem (e.g. "नाईटलाडीपिगमेंटिंग", "आणिलीस्", "त्याच्यामुळेॅकने")
        if core_w and core_w not in single_map:
            for mar_pref in _KNOWN_MARATHI_PREFIXES:
                if core_w.startswith(mar_pref) and len(core_w) > len(mar_pref) + 2:
                    rest = core_w[len(mar_pref) :]
                    if rest in split_ready_roots or (
                        custom_terms and any(_phonetic_similarity(rest, t) >= 0.80 for t in custom_terms if " " not in t)
                    ):
                        mid = round((w.start + w.end) / 2.0, 3)
                        expanded.append(WordTiming(start=w.start, end=mid, text=f"{prefix_w}{mar_pref}", probability=w.probability, source=w.source))
                        expanded.append(WordTiming(start=mid, end=w.end, text=f"{rest}{suffix_w}", probability=w.probability, source=w.source))
                        did_split = True
                        break
            if did_split:
                continue

        # 2) Known Devanagari dual-word concatenation (e.g. "लॉटऑफ", "टनिंगडलनेस", "आपनचालू", "ग्लोविथ")
        if core_w and core_w not in single_map and len(core_w) >= 6:
            split_done = False
            for split_idx in range(3, len(core_w) - 2):
                left, right = core_w[:split_idx], core_w[split_idx:]
                if (left in single_map or left in ("आपण", "लॉट", "अमाऊंट")) and (
                    right in single_map or right in ("चालू", "ऑफ", "विथ")
                ):
                    mid = round((w.start + w.end) / 2.0, 3)
                    expanded.append(WordTiming(start=w.start, end=mid, text=f"{prefix_w}{left}", probability=w.probability, source=w.source))
                    expanded.append(WordTiming(start=mid, end=w.end, text=f"{right}{suffix_w}", probability=w.probability, source=w.source))
                    split_done = True
                    break
            if split_done:
                continue

        # 3) Attached Marathi postposition on English/clinical root (e.g. "वॅक्सिनमुळे", "स्किनवाल्यानी", "टाईमला", "डरमॅटोलॉजिस्टला")
        if core_w and core_w not in single_map:
            stem, attached_suf = _split_attached_marathi_suffix(core_w)
            if attached_suf and (
                stem in split_ready_roots
                or (custom_terms and any(_phonetic_similarity(stem, t) >= 0.85 for t in custom_terms if " " not in t))
            ):
                mid = round(w.start + (w.end - w.start) * 0.72, 3)
                expanded.append(WordTiming(start=w.start, end=mid, text=f"{prefix_w}{stem}", probability=w.probability, source=w.source))
                expanded.append(WordTiming(start=mid, end=w.end, text=f"{attached_suf}{suffix_w}", probability=w.probability, source=w.source))
                continue

        expanded.append(w)

    def _flag_uncertain(start: float, end: float, orig: str, note: str, sim: float = 0.65) -> None:
        if uncertain_out is not None:
            uncertain_out.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "indic_text": orig,
                    "whisper_text": note,
                    "reason": "uncertain_terminology",
                    "similarity": round(sim, 3),
                }
            )

    def _emit_span(
        window: list[WordTiming],
        roman: str,
        reason: str,
        out_list: list[WordTiming],
        chg_list: list[TerminologyChange],
    ) -> None:
        prefix = _strip_punct(window[0].text)[0]
        suffix = _strip_punct(window[-1].text)[2]
        span_start = window[0].start
        span_end = window[-1].end
        orig_phrase = " ".join(tok.text for tok in window)
        roman_parts = roman.split()
        if len(roman_parts) == len(window):
            for idx, (rp, orig_w) in enumerate(zip(roman_parts, window)):
                tok_txt = f"{prefix if idx == 0 else ''}{rp}{suffix if idx == len(roman_parts) - 1 else ''}"
                out_list.append(
                    WordTiming(
                        start=orig_w.start,
                        end=orig_w.end,
                        text=tok_txt,
                        probability=orig_w.probability,
                        source=orig_w.source,
                    )
                )
        else:
            total_chars = max(1, sum(len(rp) for rp in roman_parts))
            cursor = span_start
            total_span = max(0.05 * len(roman_parts), span_end - span_start)
            for idx, rp in enumerate(roman_parts):
                tok_txt = f"{prefix if idx == 0 else ''}{rp}{suffix if idx == len(roman_parts) - 1 else ''}"
                part_dur = total_span * (len(rp) / total_chars)
                nxt_t = span_end if idx == len(roman_parts) - 1 else round(cursor + part_dur, 3)
                out_list.append(
                    WordTiming(
                        start=round(cursor, 3),
                        end=max(round(cursor + 0.04, 3), nxt_t),
                        text=tok_txt,
                        probability=window[0].probability,
                        source=window[0].source,
                    )
                )
                cursor = nxt_t
        chg_list.append(
            TerminologyChange(
                original=orig_phrase,
                normalized=roman,
                start=span_start,
                end=span_end,
                reason=reason,
            )
        )

    out: list[WordTiming] = []
    changes: list[TerminologyChange] = []
    i = 0
    n = len(expanded)

    while i < n:
        w = expanded[i]
        prefix, core, suffix = _strip_punct(w.text)
        prev_core = _strip_punct(expanded[i - 1].text)[1] if i > 0 else ""
        next_core = _strip_punct(expanded[i + 1].text)[1] if i + 1 < n else ""
        next2_core = _strip_punct(expanded[i + 2].text)[1] if i + 2 < n else ""

        # 0. Contextual disambiguation rules (surrounding-word evidence; never blind standalone replacement)
        # 0a. "एनलॉजड पोर्स" / "एनलॉचड फोर्स" -> "enlarged pores" (flag uncertain on distorted variant)
        if i + 1 < n and core in ("एनलॉजड", "एनलॉचड", "एनलाज्ड", "एंलाज्ड", "एनलार्ज्ड", "enlarged") and next_core in ("फोर्स", "पोर्स"):
            _emit_span(expanded[i : i + 2], "enlarged pores", "contextual_terminology", out, changes)
            if core in ("एनलॉचड", "एनलॉजड") or next_core == "फोर्स":
                _flag_uncertain(expanded[i].start, expanded[i + 1].end, f"{w.text} {expanded[i + 1].text}", "contextual -> enlarged pores", 0.74)
            i += 2
            continue

        # 0b. "कनेस प्रोन" / "कनेस प्रोड" before "स्किन" -> "acne-prone"
        if i + 2 < n and core == "कनेस" and next_core in ("प्रोड", "प्रोन") and next2_core in ("स्किन", "स्कीन", "skin"):
            _emit_span(expanded[i : i + 2], "acne-prone", "contextual_terminology", out, changes)
            _flag_uncertain(expanded[i].start, expanded[i + 1].end, f"{w.text} {expanded[i + 1].text}", "contextual -> acne-prone", 0.68)
            i += 2
            continue

        # 0b2. "कने" (dropped leading vowel from "अॅकने") ONLY before dermatology words
        if core == "कने" and (
            next_core in ("ब्रेकआउट्स", "ब्रेकाउट्स", "breakouts", "स्किन", "स्कीन", "skin", "लालसरपणा")
            or prev_core in ("त्याच्यामुळे",)
        ):
            _emit_span([w], "acne", "contextual_terminology", out, changes)
            _flag_uncertain(w.start, w.end, w.text, "contextual -> acne", 0.72)
            i += 1
            continue

        # 0c. Score patterns with ambiguous short numbers: "न ऑन टेन" -> "nine on ten", "टेन ऑन टन" -> "ten on ten", "ीरो ऑन टेन" -> "zero on ten"
        if i + 2 < n and core in ("न", "नाइन") and next_core in ("ऑन", "ओं") and next2_core in ("टेन", "टन"):
            _emit_span(expanded[i : i + 3], "nine on ten", "contextual_terminology", out, changes)
            _flag_uncertain(expanded[i].start, expanded[i + 2].end, f"{w.text} {expanded[i+1].text} {expanded[i+2].text}", "contextual -> nine on ten", 0.72)
            i += 3
            continue

        if i + 2 < n and core == "नाइन" and next_core in ("ऑन", "ओं") and next2_core == "ट":
            _emit_span(expanded[i : i + 2], "nine on", "contextual_terminology", out, changes)
            out.append(expanded[i + 2])
            _flag_uncertain(expanded[i + 2].start, expanded[i + 2].end, expanded[i + 2].text, "truncated -> ten?", 0.50)
            i += 3
            continue

        if i + 2 < n and core == "टेन" and next_core in ("ऑन", "ओं") and next2_core in ("टन", "टेन"):
            _emit_span(expanded[i : i + 3], "ten on ten", "contextual_terminology", out, changes)
            i += 3
            continue

        if i + 2 < n and core in ("झीरो", "ीरो") and next_core in ("ऑन", "ओं") and next2_core in ("टेन", "टन"):
            _emit_span(expanded[i : i + 3], "zero on ten", "contextual_terminology", out, changes)
            if core == "ीरो":
                _flag_uncertain(expanded[i].start, expanded[i + 2].end, f"{w.text} {expanded[i+1].text} {expanded[i+2].text}", "contextual -> zero on ten", 0.70)
            i += 3
            continue

        # 0d. "फर्स्ट इ" right before a treatment/noun ("First is HydraFacial")
        if i + 2 < n and core == "फर्स्ट" and next_core in ("इ", "इज") and (
            next2_core in single_map or any(ch.isalpha() for ch in next2_core)
        ):
            _emit_span(expanded[i : i + 2], "First is", "contextual_terminology", out, changes)
            i += 2
            continue

        # 0e. "प टू" before "मध्ये" or after "श्वेता" -> "part two"
        if i + 1 < n and core == "प" and next_core in ("टू", "two") and (
            prev_core in ("श्वेता", "Shweta") or next2_core in ("मध्ये", "मधून")
        ):
            _emit_span(expanded[i : i + 2], "part two", "contextual_terminology", out, changes)
            _flag_uncertain(expanded[i].start, expanded[i + 1].end, f"{w.text} {expanded[i+1].text}", "contextual -> part two", 0.65)
            i += 2
            continue

        # 0f. "इनस्टेंटलो" or "इनस्टेनट क्लो" (CTC dropped ग in "instant glow")
        if core == "इनस्टेंटलो":
            _emit_span([w], "instant glow", "contextual_terminology", out, changes)
            _flag_uncertain(w.start, w.end, w.text, "contextual -> instant glow", 0.72)
            i += 1
            continue

        if i + 1 < n and core in ("इनस्टेनट", "इनस्टंट", "इंस्टंट", "इंस्टेंट") and next_core in ("क्लो", "ग्लो"):
            _emit_span(expanded[i : i + 2], "instant glow", "contextual_terminology", out, changes)
            if next_core == "क्लो" or core == "इनस्टेनट":
                _flag_uncertain(expanded[i].start, expanded[i + 1].end, f"{w.text} {expanded[i+1].text}", "contextual -> instant glow", 0.74)
            i += 2
            continue

        # 0g. "मों"/"मं्स"/"मंथ्" ("months") ONLY in numeric-temporal context ("थ्री मों आधी", "थ्री मं्स आधी", "सिक्स मंथ् आधी")
        if core in ("मों", "मं्स", "मंथ्", "मंथ्स") and (prev_core in _NUMBER_CONTEXT_WORDS) and (
            next_core in _TEMPORAL_RIGHT_WORDS or (i >= 2 and _strip_punct(expanded[i - 2].text)[1] in ("टो", "टू", "to"))
        ):
            _emit_span([w], "months", "contextual_terminology", out, changes)
            if core != "मंथ्स":
                _flag_uncertain(w.start, w.end, w.text, "contextual -> months", 0.74)
            i += 1
            continue

        # 0h. "टो" -> "to" near numbers, or "टू" -> "to" strictly between two numbers (e.g. "टू टू थ्री", "थ्री टू सिक्स")
        if (core == "टो" and (prev_core in _NUMBER_CONTEXT_WORDS or next_core in _NUMBER_CONTEXT_WORDS)) or (
            core == "टू" and prev_core in _NUMBER_CONTEXT_WORDS and next_core in _NUMBER_CONTEXT_WORDS
        ):
            _emit_span([w], "to", "contextual_terminology", out, changes)
            i += 1
            continue

        # 0i. "विथ" before Dr./title or after glow
        if core == "विथ" and (
            next_core in ("डॉक्टर", "डॉट", "Dr.", "Dr") or prev_core in ("ग्लो", "glow", "Glow")
        ):
            _emit_span([w], "with", "contextual_terminology", out, changes)
            i += 1
            continue

        # 0j. "ट्रेटमेट" / "ट्रीटमेट" -> "treatment" when adjacent to "स्किन"/"skin"/"रेट"/"rate"
        if core in ("ट्रेटमेट", "ट्रीटमेट") and (
            prev_core in ("स्किन", "स्कीन", "skin") or next_core in ("रेट", "rate", "करणार")
        ):
            _emit_span([w], "treatment", "contextual_terminology", out, changes)
            _flag_uncertain(w.start, w.end, w.text, "check singular/plural -> treatment(s)", 0.78)
            i += 1
            continue

        # 0k. "रेट" -> "rate" when adjacent to treatment/"करणार"
        if core == "रेट" and (
            prev_core in ("ट्रेटमेट", "ट्रीटमेट", "ट्रीटमेंट", "ट्रीटमेंट्स", "treatment", "treatments") or next_core == "करणार"
        ):
            _emit_span([w], "rate", "contextual_terminology", out, changes)
            i += 1
            continue

        # 0l. "वॅक्सिन" -> "waxing" ONLY inside skin/hair/redness dermatology window
        if core == "वॅक्सिन":
            win_cores = {
                _strip_punct(expanded[k].text)[1]
                for k in range(max(0, i - 5), min(n, i + 6))
                if k != i
            }
            if win_cores & _DERMATOLOGY_CONTEXT_WORDS:
                _emit_span([w], "waxing", "contextual_terminology", out, changes)
                _flag_uncertain(w.start, w.end, w.text, "contextual -> waxing (verify vs vaccine)", 0.78)
                i += 1
                continue

        # 1. Try multi-word exact phrase match
        matched_phrase = False
        for toks, roman in phrase_map:
            m_len = len(toks)
            if i + m_len <= n:
                window = expanded[i : i + m_len]
                cores = [_strip_punct(tok.text)[1] for tok in window]
                if cores == toks:
                    _emit_span(window, roman, "terminology_dict", out, changes)
                    if roman == "Dr. Shweta" and "डॉट" in cores:
                        _flag_uncertain(window[0].start, window[-1].end, " ".join(t.text for t in window), "contextual -> Dr. Shweta", 0.72)
                    i += m_len
                    matched_phrase = True
                    break

        if matched_phrase:
            continue

        # 2. Single-word exact dictionary match
        if core in single_map:
            _emit_span([w], single_map[core], "terminology_dict", out, changes)
            i += 1
            continue

        # 3. Custom vocabulary phonetic match (multi-word or single-word, threshold >= 0.82)
        matched_custom = False
        if custom_terms and contains_devanagari(core):
            for term in custom_terms:
                if " " in term:
                    t_words = term.split()
                    if i + len(t_words) <= n:
                        window = expanded[i : i + len(t_words)]
                        win_str = " ".join(_strip_punct(tok.text)[1] for tok in window)
                        if all(contains_devanagari(_strip_punct(tok.text)[1]) for tok in window):
                            score = _phonetic_similarity(win_str, term)
                            if score >= 0.82:
                                _emit_span(window, term, "custom_vocab", out, changes)
                                if score < 0.88:
                                    _flag_uncertain(window[0].start, window[-1].end, " ".join(t.text for t in window), f"custom_vocab -> {term}", score)
                                i += len(t_words)
                                matched_custom = True
                                break
            if matched_custom:
                continue

            if len(core) >= 4:
                best_term = None
                best_score = 0.0
                for term in custom_terms:
                    if " " in term:
                        continue
                    score = _phonetic_similarity(core, term)
                    if score > best_score:
                        best_score = score
                        best_term = term
                if best_term and best_score >= 0.82:
                    _emit_span([w], best_term, "custom_vocab", out, changes)
                    if best_score < 0.88:
                        _flag_uncertain(w.start, w.end, w.text, f"custom_vocab -> {best_term}", best_score)
                    i += 1
                    continue

        # 4. Preserve unnormalized/ambiguous tokens intact and flag truncated CTC fragments for review
        if core in _UNCERTAIN_FRAGMENT_TOKENS or (core.startswith("ॅ") and len(core) <= 5):
            _flag_uncertain(w.start, w.end, w.text, "truncated/uncertain CTC token", 0.0)

        out.append(w)
        i += 1

    return out, changes
