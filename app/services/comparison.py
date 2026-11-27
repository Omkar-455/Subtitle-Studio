from __future__ import annotations

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

from app.models.base import WordTiming
from app.services.script_processor import contains_devanagari, devanagari_word_to_roman
from app.services.terminology import TerminologyChange, apply_mixed_script_normalization, load_terminology

_ENGLISH_WORD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'’.\-]*$")
_ENGLISH_SUFFIX_RE = re.compile(
    r"(?:tion|sion|ment|ness|ity|able|ible|ally|ingly|edly|ious|eous|ative|itive|ology|graphy|ware|lytics|ics)$"
)
_DEVANAGARI_LOANWORD_VOWELS = ("\u0945", "\u0949", "\u090d", "\u0911")  # ॅ, ॉ, ऍ, ऑ

# Romanized Hindi/Marathi words that an all-Roman Hinglish model emits alongside native speech;
# never transfer these onto Devanagari backbone words when merging Hindi-English candidates.
_ROMAN_HINDI_STOPWORDS = frozenset(
    {
        "main", "mein", "me", "hum", "humne", "humein", "hume", "ham", "hamne",
        "aap", "aapko", "aapke", "aapki", "aapka", "aapmein", "aapse",
        "tum", "tumhe", "tumko", "tumhara", "tumhari", "tumhare", "tu", "tujhe",
        "wo", "woh", "ye", "yeh", "yah", "vah", "isko", "usko", "isse", "usse",
        "inke", "unke", "inhe", "unhe", "mujhe", "mujhko", "mere", "meri", "mera",
        "maine", "apna", "apne", "apni", "khud", "jis", "jisko", "jinke",
        "kisi", "koi", "kuch", "sab", "sabko", "sabse", "har",
        "ka", "ki", "ke", "ko", "se", "par", "pe", "tak", "bhi", "hi", "to", "toh",
        "aur", "ya", "yaa", "lekin", "parantu", "magar", "kyunki", "kyonki", "isliye",
        "agar", "taaki", "taki", "bina", "saath", "sath", "baad", "pehle", "pahle",
        "andar", "bahar", "upar", "neeche", "niche", "paas", "pass", "liye", "liya",
        "wala", "wali", "wale", "waala", "waali", "waale",
        "jaisa", "jaise", "jaisi", "waisa", "waise", "tarah", "tarika",
        "baat", "kaam", "waqt", "samay", "jagah", "log", "logo", "logon",
        "kya", "kyun", "kyu", "kyon", "kaise", "kahan", "kab", "kaun", "kitna", "kitne", "kitni",
        "nahi", "nahin", "na", "ni", "mat", "haan", "ha", "ji",
        "abhi", "ab", "tab", "jab", "phir", "fir", "yahan", "wahan", "idhar", "udhar",
        "bahut", "bohot", "jyada", "zyada", "kam", "kaafi", "kafi", "sirf", "bas",
        "bilkul", "seedha", "sidha", "zaroor", "zaroori", "sach", "jhooth", "sahi", "galat",
        "accha", "achha", "achhe", "acche", "bura", "naya", "naye", "nayi", "purana",
        "hai", "hain", "ho", "hun", "hoon", "tha", "the", "thi", "thin",
        "hua", "hui", "huye", "hue", "hoga", "hogi", "honge", "hona", "hone", "hota", "hoti", "hote",
        "kar", "karo", "karna", "karne", "karni", "karta", "karti", "karte", "kiya", "kiye", "ki",
        "karunga", "karungi", "karega", "karegi", "karenge",
        "ja", "jao", "jana", "jaana", "jaane", "jaata", "jata", "jaati", "jaate", "gaya", "gaye", "gayi",
        "aa", "aao", "aana", "aata", "aaya", "aaye", "aayi", "raha", "rahe", "rahi", "reh", "rehta", "rehte",
        "de", "do", "dena", "diya", "diye", "di", "le", "lo", "lena", "liye",
        "bol", "bolo", "bolna", "bolne", "bola", "bole", "boli", "bolta",
        "samajh", "samjho", "samajhna", "samjha", "samjhe",
        "bata", "batao", "batana", "bataya", "bana", "banao", "banana", "banaya", "bani", "bane", "banega",
        "lag", "laga", "lage", "lagi", "lagta", "lagti", "lagte",
        "mil", "mila", "mile", "mili", "milta", "milte", "milega", "milegi",
        "dikha", "dikhao", "dekh", "dekho", "dekhna", "dekha", "dekhte",
        "sakta", "sakti", "sakte", "pata", "paata", "paayegi", "payegi", "paoge", "jaayegi", "jayegi",
        "chahiye", "padega", "padta", "padti", "padte", "padi", "pada",
        "seekh", "sikho", "sikhna", "seekhna", "seekho", "puch", "pooch", "pucho", "rehna",
        "rakh", "rakho", "rakhna", "karwa", "karwaya", "samne", "din", "saal", "mahine", "mahina", "baar",
        "ek", "teen", "char", "paanch", "chhe", "saat", "aath", "nau", "das",
        "bataie", "bataiye", "pata", "baaki", "baki", "bahut", "thoda", "karti", "hamesha",
        "padhane", "padhati", "jaate", "aate", "karte", "dete", "rehna", "rahiye", "rahenge",
        "aani", "ahe", "aahe", "aahet", "pan", "tar", "mala", "tula", "tumhala", "amhala", "tya",
        "in", "on", "is", "he", "no", "so", "or", "as", "am", "an", "at", "by", "go", "if", "my", "of", "up", "us", "we", "it",
    }
)

_COMMON_SPOKEN_ENGLISH = frozenset(
    {
        "video", "channel", "subscribe", "follow", "comment", "caption", "part", "welcome", "back", "today",
        "degree", "related", "reality", "really", "important", "topic", "result", "time", "level", "point",
        "step", "start", "stop", "end", "best", "good", "bad", "first", "second", "third", "high", "low",
        "real", "actually", "basically", "honestly", "seriously", "literally", "normal", "normally", "simple",
        "basic", "full", "half", "extra", "double", "single", "online", "offline", "live", "class", "classes",
        "batch", "course", "courses", "field", "company", "companies", "industry", "salary", "package",
        "placement", "placements", "interview", "interviews", "resume", "project", "projects", "coding",
        "programming", "python", "sql", "excel", "machine", "learning", "model", "models", "system",
        "network", "server", "cloud", "software", "hardware", "developer", "development", "frontend",
        "backend", "fullstack", "web", "app", "mobile", "testing", "support", "team", "manager", "lead",
        "senior", "junior", "fresher", "freshers", "experience", "experienced", "growth", "option", "options",
        "choice", "decision", "mistake", "problem", "problems", "solving", "solution", "idea", "plan",
        "planning", "future", "scope", "demand", "trend", "trending", "share", "like", "save", "check",
        "join", "register", "registration", "form", "page", "bio", "profile", "account", "detail", "details",
        "info", "information", "session", "event", "program", "training", "certificate", "certification",
        "branch", "stream", "marks", "percentage", "rank", "exam", "exams", "test", "preparation", "practice",
        "concept", "concepts", "logic", "logical", "theory", "practical", "month", "months", "year", "years",
        "week", "weeks", "day", "days", "hour", "hours", "minute", "minutes", "percent", "number", "numbers",
        "list", "group", "world", "people", "person", "student", "students", "teacher", "teachers", "sir",
        "ma'am", "mam", "miss", "bro", "guys", "friends", "family", "parents", "life", "work", "working",
        "study", "studying", "struggle", "struggling", "confuse", "confused", "confusion", "clear", "clarity",
        "pressure", "stress", "burden", "risk", "safe", "guarantee", "guaranteed", "proper", "properly",
        "directly", "indirectly", "personally", "professional", "professionally", "general", "generally",
        "special", "specially", "specific", "specifically", "exact", "exactly", "already", "almost", "always",
        "never", "every", "everyone", "everything", "something", "nothing", "anything", "other", "others",
        "another", "same", "different", "difference", "compare", "comparison", "better", "worse", "worst",
        "top", "bottom", "major", "minor", "total", "final", "finally", "serious", "true", "false", "right",
        "wrong", "easy", "hard", "difficult", "tough", "fast", "slow", "early", "late", "free", "paid",
        "cost", "price", "fee", "fees", "value", "worth", "quality", "quantity", "limit", "limited",
        "unlimited", "open", "close", "closed", "book", "booked", "booking", "seat", "seats", "slot", "slots",
        "link", "click", "tap", "visit", "call", "message", "email", "phone", "whatsapp", "instagram",
        "youtube", "linkedin", "google", "chatgpt", "science", "computer", "engineering", "college",
        "faculty", "faculties", "notes", "reason", "depend", "otherwise", "skill", "skills", "ability",
        "market", "job", "jobs", "technical", "communication", "peer", "career", "focus", "prepare",
        "workshop", "arrange", "data", "analytics", "analyst", "guidance", "guide", "engineer", "roadmap",
    }
)


def _strip_punct_edge(text: str) -> str:
    return text.strip().strip(".,?!।॥;:\"'()[]{}")


def _build_known_english_words(
    terminology: list[dict[str, Any]] | None,
    custom_vocab: list[str] | None,
) -> set[str]:
    known = set(_COMMON_SPOKEN_ENGLISH)
    entries = terminology if terminology is not None else load_terminology()
    for entry in entries:
        for tok in str(entry.get("roman", "")).split():
            clean = _strip_punct_edge(tok).lower()
            if clean:
                known.add(clean)
    for phrase in custom_vocab or []:
        for tok in str(phrase).split():
            clean = _strip_punct_edge(tok).lower()
            if clean:
                known.add(clean)
    return known


def _is_confirmed_english_loanword(
    devanagari_text: str,
    roman_candidate: str,
    known_english: set[str],
    *,
    single_token: bool = False,
) -> bool:
    """Verify that a Roman token from a Hinglish model represents a genuine English word, not Romanized Hindi."""
    clean = _strip_punct_edge(roman_candidate)
    if not clean or not _ENGLISH_WORD_RE.match(clean):
        return False
    lower = clean.lower()
    if lower in _ROMAN_HINDI_STOPWORDS:
        return False
    if clean.isupper() and 2 <= len(clean) <= 6:
        return True
    if lower in known_english:
        return True
    if len(clean) >= 5 and _ENGLISH_SUFFIX_RE.search(lower):
        return True
    if len(clean) >= 5 and lower.endswith("ing"):
        return True
    if single_token and len(clean) >= 4 and any(ch in devanagari_text for ch in _DEVANAGARI_LOANWORD_VOWELS):
        return True
    return False


def _preserve_trailing_punct(roman_text: str, backbone_text: str) -> str:
    clean = roman_text.strip().replace(" '", "'")
    # Preserve canonical clinical/brand casing if Whisper mis-cased or typoed a known term
    m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9'’.\-]+)([^A-Za-z0-9]*)$", clean)
    if m:
        pre, body, suf = m.groups()
        canon_map = {
            "hydraficial": "HydraFacial",
            "hydrafacial": "HydraFacial",
            "dermatologist": "Dermatologist",
        }
        if body.lower() in canon_map:
            clean = f"{pre}{canon_map[body.lower()]}{suf}"
    if clean and clean[-1].isalnum() and backbone_text and backbone_text[-1] in ",.?!":
        return f"{clean}{backbone_text[-1]}"
    return clean


def _phonetic_key(text: str) -> str:
    clean = text.strip(".,?!।॥;:\"'()[]{}")
    if not clean:
        return ""
    rom = devanagari_word_to_roman(clean) if contains_devanagari(clean) else clean
    return re.sub(r"[^a-z0-9]", "", rom.lower())


def _is_roman_english(text: str) -> bool:
    clean = text.strip(".,?!।॥;:\"'()[]{}")
    return len(clean) >= 2 and bool(_ENGLISH_WORD_RE.match(clean)) and any(c.isalpha() for c in clean)


@dataclass
class DisagreementItem:
    start: float
    end: float
    indic_text: str
    whisper_text: str
    reason: str  # "model_disagreement" | "indic_only" | "whisper_only" | "low_confidence"
    similarity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "indic_text": self.indic_text,
            "whisper_text": self.whisper_text,
            "reason": self.reason,
            "similarity": round(self.similarity, 3),
        }


@dataclass
class ComparisonResult:
    merged_words: list[WordTiming]
    disagreements: list[DisagreementItem]
    terminology_changes: list[TerminologyChange]
    whisper_evidence_transfers: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "disagreements": [d.to_dict() for d in self.disagreements],
            "terminology_changes": [c.to_dict() for c in self.terminology_changes],
            "whisper_evidence_transfers": self.whisper_evidence_transfers,
            "disagreement_count": len(self.disagreements),
        }


def _loanword_skeleton(text: str) -> str:
    """Fold Devanagari-English orthographic variations into a phonetic skeleton for alignment."""
    rom = _phonetic_key(text)
    if not rom:
        return ""
    s = rom.replace("ph", "f").replace("ck", "k").replace("qu", "kv").replace("x", "ks")
    s = re.sub(r"c([eiy])", r"s\1", s)
    s = s.replace("c", "k")
    s = re.sub(r"g([eiy])", r"j\1", s)
    s = s.replace("w", "v").replace("z", "j").replace("q", "k")
    s = re.sub(r"(?:ee|ea|ie|ei|iy)", "i", s)
    s = re.sub(r"(?:oo|ou|ue)", "u", s)
    s = re.sub(r"(?:ai|ae|ey|ay)", "e", s)
    s = re.sub(r"(?:au|aw|oa)", "o", s)
    s = s.replace("aa", "a").replace("y", "i")
    if len(s) >= 4 and s.endswith("e") and s[-2] not in "aeiou":
        s = s[:-1]
    s = re.sub(r"(.)\1+", r"\1", s)
    head, tail = s[:1], s[1:]
    tail = tail.replace("m", "n").replace("a", "")
    tail = re.sub(r"(.)\1+", r"\1", tail)
    return head + tail


def _loanword_similarity(ind_tokens: list[WordTiming], whi_tokens: list[WordTiming]) -> float:
    """Compute combined phonetic similarity using both vowel-preserving keys and consonant skeletons."""
    raw1 = "".join(_phonetic_key(w.text) for w in ind_tokens)
    raw2 = "".join(_phonetic_key(w.text) for w in whi_tokens)
    if not raw1 or not raw2:
        return 0.0
    raw_sim = SequenceMatcher(None, raw1, raw2).ratio()

    sk1 = "".join(_loanword_skeleton(w.text) for w in ind_tokens)
    sk2 = "".join(_loanword_skeleton(w.text) for w in whi_tokens)
    if not sk1 or not sk2:
        return raw_sim
    sk_sim = SequenceMatcher(None, sk1, sk2).ratio()

    c1 = sk1[:1] + re.sub(r"[aeiou]", "", sk1[1:])
    c2 = sk2[:1] + re.sub(r"[aeiou]", "", sk2[1:])
    c_sim = SequenceMatcher(None, c1, c2).ratio() if (c1 and c2) else sk_sim
    return max(raw_sim, 0.5 * sk_sim + 0.5 * c_sim)


def _token_transferable(
    devanagari_span: str,
    roman_word: str,
    known_english: set[str],
    allow_only_loanword_transfer: bool,
    *,
    single_token: bool = False,
) -> bool:
    if not _is_roman_english(roman_word):
        return False
    if not allow_only_loanword_transfer:
        return True
    return _is_confirmed_english_loanword(
        devanagari_span, roman_word, known_english, single_token=single_token
    )


def _append_transferred_span(
    merged_pre: list[WordTiming],
    evidence_changes: list[TerminologyChange],
    ind_slice: list[WordTiming],
    whi_slice: list[WordTiming],
) -> None:
    span_start = ind_slice[0].start
    span_end = ind_slice[-1].end
    step = max(0.05, (span_end - span_start) / len(whi_slice))
    out_tokens: list[str] = []
    for idx, ww in enumerate(whi_slice):
        tok = ww.text.strip().replace(" '", "'")
        if idx == len(whi_slice) - 1:
            tok = _preserve_trailing_punct(tok, ind_slice[-1].text)
        out_tokens.append(tok)
        merged_pre.append(
            WordTiming(
                start=round(span_start + idx * step, 3),
                end=round(span_end if idx == len(whi_slice) - 1 else span_start + (idx + 1) * step, 3),
                text=tok,
                probability=ww.probability,
                source=ind_slice[0].source,
            )
        )
    evidence_changes.append(
        TerminologyChange(
            original=" ".join(w.text for w in ind_slice),
            normalized=" ".join(out_tokens),
            start=span_start,
            end=span_end,
            reason="whisper_evidence",
        )
    )


def compare_and_merge_candidates(
    indic_words: list[WordTiming],
    whisper_words: list[WordTiming],
    *,
    custom_vocab: list[str] | None = None,
    terminology: list[dict[str, Any]] | None = None,
    allow_only_loanword_transfer: bool = False,
) -> ComparisonResult:
    """Align primary Devanagari/grammatical backbone with secondary English-capable candidate.

    - Uses ``indic_words`` as grammatical & timestamp backbone (AI4Bharat for Marathi, or Whisper-HI for Hindi).
    - Transfers verified Roman English tokens from ``whisper_words`` ONLY when both models match
      phonetically on the aligned span.
    - When ``allow_only_loanword_transfer=True`` (for all-Roman Hinglish secondary candidates), restricts
      transfers strictly to verified English loanwords so native Hindi words stay in Devanagari.
    - Applies deterministic mixed-script terminology normalization (editable dict + custom vocab).
    - Flags every uncertain word or model disagreement for human review without inventing words.
    """
    if not indic_words:
        norm_words, changes = apply_mixed_script_normalization(
            whisper_words, custom_vocab=custom_vocab, terminology=terminology
        )
        return ComparisonResult(
            merged_words=norm_words,
            disagreements=[],
            terminology_changes=changes,
            whisper_evidence_transfers=0,
        )

    if not whisper_words:
        norm_words, changes = apply_mixed_script_normalization(
            indic_words, custom_vocab=custom_vocab, terminology=terminology
        )
        return ComparisonResult(
            merged_words=norm_words,
            disagreements=[],
            terminology_changes=changes,
            whisper_evidence_transfers=0,
        )

    known_english = _build_known_english_words(terminology, custom_vocab)
    indic_keys = [_phonetic_key(w.text) for w in indic_words]
    whisper_keys = [_phonetic_key(w.text) for w in whisper_words]

    matcher = SequenceMatcher(None, indic_keys, whisper_keys, autojunk=False)
    merged_pre: list[WordTiming] = []
    disagreements: list[DisagreementItem] = []
    evidence_changes: list[TerminologyChange] = []
    transfers = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        ind_slice = indic_words[i1:i2]
        whi_slice = whisper_words[j1:j2]

        if tag == "equal":
            for iw, ww in zip(ind_slice, whi_slice):
                if contains_devanagari(iw.text) and _token_transferable(
                    iw.text, ww.text, known_english, allow_only_loanword_transfer, single_token=True
                ):
                    clean_whi = _preserve_trailing_punct(ww.text, iw.text)
                    merged_pre.append(replace(iw, text=clean_whi))
                    evidence_changes.append(
                        TerminologyChange(
                            original=iw.text,
                            normalized=clean_whi,
                            start=iw.start,
                            end=iw.end,
                            reason="whisper_evidence",
                        )
                    )
                    transfers += 1
                else:
                    merged_pre.append(iw)
                if ww.probability is not None and ww.probability < 0.50:
                    disagreements.append(
                        DisagreementItem(
                            start=iw.start,
                            end=iw.end,
                            indic_text=iw.text,
                            whisper_text=ww.text,
                            reason="low_confidence",
                            similarity=1.0,
                        )
                    )

        elif tag == "replace":
            ind_str = " ".join(w.text for w in ind_slice)
            whi_str = " ".join(w.text for w in whi_slice)
            sim = _loanword_similarity(ind_slice, whi_slice)

            is_1_to_1 = len(ind_slice) == 1 and len(whi_slice) == 1
            all_whi_english = bool(whi_slice) and all(
                _token_transferable(
                    ind_str, w.text, known_english, allow_only_loanword_transfer, single_token=is_1_to_1
                )
                for w in whi_slice
            )
            if (
                all_whi_english
                and sim >= 0.65
                and ind_slice
                and any(contains_devanagari(w.text) for w in ind_slice)
            ):
                _append_transferred_span(merged_pre, evidence_changes, ind_slice, whi_slice)
                transfers += 1
                if sim < 0.78:
                    disagreements.append(
                        DisagreementItem(
                            start=ind_slice[0].start,
                            end=ind_slice[-1].end,
                            indic_text=ind_str,
                            whisper_text=whi_str,
                            reason="model_disagreement",
                            similarity=sim,
                        )
                    )
            elif len(ind_slice) > 1 or len(whi_slice) > 1:
                sub_ind_keys = [_loanword_skeleton(w.text) for w in ind_slice]
                sub_whi_keys = [_loanword_skeleton(w.text) for w in whi_slice]
                sub_matcher = SequenceMatcher(None, sub_ind_keys, sub_whi_keys, autojunk=False)
                for sub_tag, a1, a2, b1, b2 in sub_matcher.get_opcodes():
                    s_ind = ind_slice[a1:a2]
                    s_whi = whi_slice[b1:b2]
                    s_ind_str = " ".join(w.text for w in s_ind)
                    s_whi_str = " ".join(w.text for w in s_whi)
                    if sub_tag in ("equal", "replace") and s_ind and s_whi:
                        sub_sim = _loanword_similarity(s_ind, s_whi)
                        sub_is_1_to_1 = len(s_ind) == 1 and len(s_whi) == 1
                        sub_ok = all(
                            _token_transferable(
                                s_ind_str, w.text, known_english, allow_only_loanword_transfer, single_token=sub_is_1_to_1
                            )
                            for w in s_whi
                        )
                        if sub_ok and sub_sim >= 0.65 and any(contains_devanagari(w.text) for w in s_ind):
                            _append_transferred_span(merged_pre, evidence_changes, s_ind, s_whi)
                            transfers += 1
                            if sub_sim < 0.78:
                                disagreements.append(
                                    DisagreementItem(
                                        start=s_ind[0].start,
                                        end=s_ind[-1].end,
                                        indic_text=s_ind_str,
                                        whisper_text=s_whi_str,
                                        reason="model_disagreement",
                                        similarity=sub_sim,
                                    )
                                )
                        else:
                            merged_pre.extend(s_ind)
                            if sub_sim < 0.78:
                                disagreements.append(
                                    DisagreementItem(
                                        start=s_ind[0].start,
                                        end=s_ind[-1].end,
                                        indic_text=s_ind_str,
                                        whisper_text=s_whi_str,
                                        reason="model_disagreement",
                                        similarity=sub_sim,
                                    )
                                )
                    elif sub_tag == "delete" and s_ind:
                        merged_pre.extend(s_ind)
                        disagreements.append(
                            DisagreementItem(
                                start=s_ind[0].start,
                                end=s_ind[-1].end,
                                indic_text=s_ind_str,
                                whisper_text="—",
                                reason="indic_only",
                                similarity=0.0,
                            )
                        )
                    elif sub_tag == "insert" and s_whi:
                        disagreements.append(
                            DisagreementItem(
                                start=s_whi[0].start,
                                end=s_whi[-1].end,
                                indic_text="—",
                                whisper_text=s_whi_str,
                                reason="whisper_only",
                                similarity=0.0,
                            )
                        )
            else:
                merged_pre.extend(ind_slice)
                if sim < 0.78:
                    disagreements.append(
                        DisagreementItem(
                            start=ind_slice[0].start if ind_slice else whi_slice[0].start,
                            end=ind_slice[-1].end if ind_slice else whi_slice[-1].end,
                            indic_text=ind_str,
                            whisper_text=whi_str,
                            reason="model_disagreement",
                            similarity=sim,
                        )
                    )

        elif tag == "delete":
            # Present in backbone, missing in secondary candidate (e.g. tail past 36.7s or dropped clause)
            merged_pre.extend(ind_slice)
            disagreements.append(
                DisagreementItem(
                    start=ind_slice[0].start,
                    end=ind_slice[-1].end,
                    indic_text=" ".join(w.text for w in ind_slice),
                    whisper_text="—",
                    reason="indic_only",
                    similarity=0.0,
                )
            )

        elif tag == "insert":
            # Present in secondary only; flag for manual review without blindly inserting hallucinations
            disagreements.append(
                DisagreementItem(
                    start=whi_slice[0].start,
                    end=whi_slice[-1].end,
                    indic_text="—",
                    whisper_text=" ".join(w.text for w in whi_slice),
                    reason="whisper_only",
                    similarity=0.0,
                )
            )

    # Finally run deterministic mixed-script terminology dictionary & custom vocab normalization
    norm_uncertain: list[dict[str, Any]] = []
    final_words, dict_changes = apply_mixed_script_normalization(
        merged_pre, custom_vocab=custom_vocab, terminology=terminology, uncertain_out=norm_uncertain
    )

    # Forward uncertain items that weren't already corroborated by Whisper evidence or flagged at that span
    ev_spans = [(c.start, c.end) for c in evidence_changes]
    dis_spans = [(d.start, d.end) for d in disagreements]
    for item in norm_uncertain:
        st, en = float(item["start"]), float(item["end"])
        confirmed_by_whisper = any(not (en < a or st > b) for a, b in ev_spans)
        already_flagged = any(not (en < a or st > b) for a, b in dis_spans)
        if not confirmed_by_whisper and not already_flagged:
            disagreements.append(
                DisagreementItem(
                    start=st,
                    end=en,
                    indic_text=str(item["indic_text"]),
                    whisper_text=str(item["whisper_text"]),
                    reason="uncertain_terminology",
                    similarity=float(item.get("similarity", 0.0)),
                )
            )

    return ComparisonResult(
        merged_words=final_words,
        disagreements=disagreements,
        terminology_changes=evidence_changes + dict_changes,
        whisper_evidence_transfers=transfers,
    )
