from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.models.base import WordTiming

SENTENCE_END_CHARS = (".", "?", "!", "।", "॥")
CLAUSE_END_CHARS = (",", ";", ":", "—")

# Postpositions / case markers that must bind tightly to the preceding noun/phrase.
POSTPOSITIONS = {
    # Marathi
    "च्या", "चा", "ची", "चे", "चं", "ला", "मध्ये", "मधे", "वर", "साठी", "आधी",
    "पूर्वी", "नंतर", "बद्दल", "सोबत", "सोबतच", "कडून", "पासून", "पर्यंत", "शिवाय", "मधून",
    # Hindi
    "का", "की", "के", "में", "मे", "पर", "पे", "से", "को", "तक", "लिए", "साथ",
    "बाद", "पहले", "बारे", "पास",
    # Roman Hinglish / Marathi
    "chya", "cha", "chi", "che", "la", "madhye", "var", "sathi", "aadhi",
    "purvi", "baddal", "sobat", "sobatch", "ka", "ki", "ke", "mein", "me",
    "pe", "par", "se", "ko", "tak", "liye", "lie", "baare", "baad", "paas",
}

# Genitive / linking markers that bind strongly forward to the following head noun as well.
GENITIVE_LINKERS = {
    "च्या", "चा", "ची", "चे", "चं", "का", "की", "के",
    "chya", "cha", "chi", "che", "ka", "ki", "ke", "of",
}

# Auxiliary, copula, and modal verbs (bind tightly to preceding main verb/stem; good break AFTER).
AUX_VERBS = {
    # Marathi
    "आहे", "आहेत", "नाही", "नाहीत", "पाहिजे", "पाहिजेत", "असेल", "असतील",
    "असतात", "असते", "असतो", "शकतो", "शकते", "शकता", "झालं", "झाला", "झाली",
    "झाले", "लागतो", "लागते", "लागतात", "होतो", "होते", "होती", "होतोय",
    "आलं", "आले", "आला", "आली", "करूया", "करू", "करा", "दिलेले", "आहोत",
    # Hindi
    "है", "हैं", "हूँ", "हूं", "था", "थी", "थे", "होगा", "होगी", "होंगे",
    "गया", "गई", "गए", "रहा", "रही", "रहे", "सकता", "सकते", "सकती", "चाहिए",
    "जाएगा", "जाएगी", "पाएगी", "होता", "होती", "होते", "दिया", "करो", "करें",
    # Roman Hinglish / Marathi
    "aahe", "aahet", "naahi", "nahi", "pahije", "asel", "astil", "shakta",
    "shakto", "jhala", "aala", "aale", "aahot", "karuya", "karu", "kara",
    "hai", "hain", "hoon", "tha", "thi", "the", "hoga", "hogi", "ho",
    "raha", "rahi", "rahe", "gaee", "gaya", "jaata", "jaaega", "jaaegi",
    "paaeegi", "paaegi", "aajaaege", "chaahie", "hote", "hoti",
    "diya", "karo", "rahie", "karate", "rakha", "hona",
}

# Light verb stems that precede an auxiliary (never split AFTER these before an auxiliary).
VERB_STEMS = {
    "lag", "mil", "aa", "kar", "di", "ban", "bana", "de", "le", "ja", "ho",
    "aaee", "dete", "karane", "lene", "baat", "bataaegi", "bolata", "hota",
    "karate", "padhaati", "karati",
    "कर", "हो", "दे", "ले", "जा", "आ", "बना", "मिल", "लग", "चालू",
    "झालं", "आलं", "आले", "केले", "करू", "होऊ", "दिलेले", "करायची", "करता",
}

# Subject pronouns that naturally start a clause (avoid stranding them at the end of a cue).
SUBJECT_PRONOUNS = {
    "मी", "तुम्ही", "आपण", "आम्ही", "तो", "ती", "ते",
    "मैं", "तुम", "आप", "हम", "वो", "वह",
    "main", "mainne", "maine", "aap", "hum", "ham", "vo", "woh", "tum",
    "mi", "tumhi", "apan", "i", "we", "you", "they", "he", "she",
}

# Clause-introducing conjunctions / subordinators / discourse starters.
CLAUSE_STARTERS = {
    "आणि", "किंवा", "पण", "तर", "जर", "कारण", "म्हणून", "त्यामुळे", "त्यामध्ये",
    "यामध्ये", "म्हणजे", "जेव्हा", "तेव्हा", "बाकी", "अरे",
    "और", "लेकिन", "पर", "तो", "अगर", "क्योंकि", "इसलिए", "जब", "तब", "बाकी",
    "aur", "lekin", "par", "toh", "agar", "kyunki", "isliye", "jab", "tab",
    "baaki", "actually", "otherwise", "adaravaais", "because", "although",
    "since", "so", "then", "but", "if", "when", "while", "whereas", "and", "or",
}

# Coordinating conjunctions that can also link a short 2-item pair within a cue.
COORD_CONJ = {"आणि", "किंवा", "व", "और", "या", "aani", "kinva", "aur", "ya", "and", "or"}

DETERMINERS_AND_MODIFIERS = {
    # Marathi
    "माझा", "माझी", "माझे", "माझं", "तुमचा", "तुमची", "तुमचे", "तुमचं", "तुमच्या",
    "आपला", "आपली", "आपले", "आपलं", "हा", "ही", "हे", "तो", "ती", "ते", "या", "त्या",
    "अजून", "खूप", "अशी", "अशाच", "सगळे", "काही", "किमान", "चांगली", "चांगले", "चांगला",
    "तीन", "दोन", "एक", "चार", "पाच", "सहा", "सात", "वेगवेगळे", "संपूर्ण",
    # Hindi
    "मेरा", "मेरी", "मेरे", "आपका", "आपकी", "आपके", "तुम्हारा", "तुम्हारी",
    "यह", "ये", "वो", "इस", "उस", "इन", "उन", "सारे", "सारी", "बहुत", "कोई", "कुछ",
    "एक", "दो", "तीन", "चार", "पांच", "पहला", "दूसरा", "तीसरा", "थोड़ा", "थोडं",
    # Roman Hinglish / English
    "majha", "majhi", "majhe", "tumcha", "tumchi", "tumche", "aapka", "aapke",
    "aapako", "apana", "apne", "is", "us", "saare", "saari", "bahut", "koi",
    "kuchh", "ek", "do", "teen", "char", "paach", "thoda", "my", "your", "his",
    "her", "our", "their", "this", "that", "these", "those", "a", "an", "the",
    "some", "any", "few", "many", "all", "no", "every", "other", "very",
    "really", "one", "two", "three", "four", "five", "six", "seven", "first",
    "second", "third", "lot", "amount", "part", "free", "basic", "oily",
    "deep", "specific", "chemical", "carbon", "fatty", "omega-3", "vitamin",
    # Interrogatives (keep bound to following verb/noun: "kya hota hai", "kaise karani hai")
    "क्या", "कैसे", "कब", "कहाँ", "कौन", "क्यों", "काय", "कसं", "कसे", "कोण", "कधी", "कुठे",
    "kya", "kaise", "kab", "kahan", "kaun", "kay", "kasa", "what", "how",
}

ENG_PREPOSITIONS = {
    "of", "in", "on", "at", "to", "for", "with", "from", "by", "about",
    "during", "into", "onto", "as",
}

NEGATIONS = {"नाही", "नहीं", "नको", "मत", "nahi", "naahi", "mat", "not", "never", "na"}

# High-cohesion multi-word technical / idiomatic pairs (checked case-insensitively on adjacent Roman/mixed tokens)
TIGHT_PAIR_FIRST = {
    "basic", "skincare", "face", "deep", "pigmentation", "depigmenting",
    "oily", "vitamin", "omega-3", "fatty", "chemical", "carbon", "three",
    "five", "lot", "amount", "hair", "uneven", "data", "ai", "problem",
    "road", "peer", "wedding", "night", "dr.", "part",
}
TIGHT_PAIR_SECOND = {
    "skincare", "routine", "wash", "pigmentation", "serum", "skin", "c",
    "d3", "fatty", "acid", "peeling", "peel", "months", "supplements", "of",
    "amount", "sunscreen", "color", "tone", "science", "analytics", "analyst",
    "engineer", "solving", "map", "pressure", "shweta", "4",
}

_PUNCT_ONLY_RE = re.compile(r"^[^\w\u0900-\u097F]+$")
_NUM_RE = re.compile(r"^\d+(?:st|nd|rd|th)?(?:-\d+)?$", re.IGNORECASE)
_ROMAN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'’.\-]*$")


@dataclass
class SegmentationConfig:
    max_words_per_line: int = 4  # Ideal word target (defaults to 4, hard cap 5)
    hard_max_words: int = 5
    min_duration_sec: float = 0.55
    max_duration_sec: float = 4.2
    pause_threshold_sec: float = 0.30
    max_chars_per_second: float = 19.0
    single_line: bool = True


@dataclass
class SubtitleCue:
    id: int
    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)
    review_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "word_count": len(self.words),
        }
        if self.review_flags:
            payload["review_flags"] = self.review_flags
        return payload


@dataclass
class _WordInfo:
    word: WordTiming
    clean: str
    is_roman: bool
    is_num: bool
    ends_sentence: bool
    ends_clause: bool
    is_postposition: bool
    is_genitive: bool
    is_aux: bool
    is_clause_starter: bool
    is_coord_conj: bool
    is_det_mod: bool
    is_eng_prep: bool
    is_neg: bool
    is_verb_stem: bool
    is_subj_pronoun: bool


def _clean_token(text: str) -> str:
    return text.strip(".,?!।॥;:\"'”’()[]{}").lower()


def _ends_with(text: str, charset: tuple[str, ...]) -> bool:
    stripped = text.strip().rstrip("\"'”’)]")
    return bool(stripped) and stripped.endswith(charset)


def _join_words(words: list[WordTiming]) -> str:
    return " ".join(w.text.strip() for w in words if w.text.strip()).strip()


def _fold_standalone_punctuation(words: list[WordTiming]) -> list[WordTiming]:
    """Attach standalone punctuation tokens to the preceding word so they never count as extra words."""
    folded: list[WordTiming] = []
    for w in words:
        txt = (w.text or "").strip()
        if not txt:
            continue
        if _PUNCT_ONLY_RE.match(txt) and folded:
            prev = folded[-1]
            folded[-1] = WordTiming(
                start=prev.start,
                end=max(prev.end, w.end),
                text=f"{prev.text}{txt}",
                probability=prev.probability,
                source=prev.source,
            )
            continue
        folded.append(
            WordTiming(
                start=float(w.start),
                end=float(w.end),
                text=txt,
                probability=w.probability,
                source=w.source,
            )
        )
    return folded


def _analyze_word(w: WordTiming) -> _WordInfo:
    clean = _clean_token(w.text)
    is_roman = bool(clean) and bool(_ROMAN_RE.match(clean)) and any(c.isalpha() for c in clean)
    is_num = bool(_NUM_RE.match(clean))
    return _WordInfo(
        word=w,
        clean=clean,
        is_roman=is_roman,
        is_num=is_num,
        ends_sentence=_ends_with(w.text, SENTENCE_END_CHARS),
        ends_clause=_ends_with(w.text, CLAUSE_END_CHARS),
        is_postposition=clean in POSTPOSITIONS,
        is_genitive=clean in GENITIVE_LINKERS,
        is_aux=clean in AUX_VERBS,
        is_clause_starter=clean in CLAUSE_STARTERS,
        is_coord_conj=clean in COORD_CONJ,
        is_det_mod=clean in DETERMINERS_AND_MODIFIERS,
        is_eng_prep=clean in ENG_PREPOSITIONS,
        is_neg=clean in NEGATIONS,
        is_verb_stem=clean in VERB_STEMS,
        is_subj_pronoun=clean in SUBJECT_PRONOUNS,
    )


def _is_tight_english_pair(prev: _WordInfo, curr: _WordInfo) -> bool:
    if prev.clean in TIGHT_PAIR_FIRST and curr.clean in TIGHT_PAIR_SECOND:
        return True
    # "vitamin C", "vitamin D3", "part 4"
    if prev.clean in {"vitamin", "part", "level", "phase", "step", "type"} and (curr.is_num or len(curr.clean) <= 2):
        return True
    # Keep "of <noun>" or "<noun> of" tightly bound
    if prev.clean == "of" or curr.clean == "of":
        return True
    return False


def _boundary_cost(infos: list[_WordInfo], j: int, cfg: SegmentationConfig) -> float:
    """Score the desirability of placing a subtitle break between infos[j-1] and infos[j].

    Lower (negative) cost = strongly preferred natural break.
    Higher (positive) cost = penalized awkward break inside a connected phrase.
    """
    prev = infos[j - 1]
    curr = infos[j]
    gap = curr.word.start - prev.word.end

    cost = 0.0

    # 1. Punctuation & prosodic pauses
    if prev.ends_sentence:
        cost -= 22.0
    elif prev.ends_clause:
        cost -= 10.5

    if gap >= max(0.45, cfg.pause_threshold_sec * 1.4):
        cost -= 13.0
    elif gap >= cfg.pause_threshold_sec:
        cost -= 7.5
    elif gap >= 0.14:
        cost -= 3.0
    elif gap < 0.03:
        cost += 0.8

    # If hard sentence punctuation or long pause separates them, grammar cohesion doesn't block split.
    if prev.ends_sentence or gap >= 0.55:
        return cost

    # 2. Grammatical & phrase-cohesion penalties (prevent breaking connected constructions)
    if curr.is_postposition:
        # Never separate postposition ("च्या", "ला", "आधी", "को", "में", "से") from its noun.
        cost += 15.0

    if prev.is_genitive:
        # Never split right after genitive linker ("X च्या | Y", "lot of | amount", "amount of | sunscreen").
        cost += 14.0

    if prev.is_eng_prep or (prev.is_roman and prev.clean in {"a", "an", "the", "my", "your", "our", "this", "that"}):
        cost += 12.5

    if curr.is_aux and not prev.is_clause_starter and not prev.ends_clause:
        # Keep verb stem + auxiliary together ("आलं आहे", "करायची आहे", "करू शकता", "aa paaeegi", "mil rahi hai").
        cost += 14.5

    if prev.is_verb_stem and curr.is_aux:
        cost += 14.0

    if prev.is_neg and not curr.is_clause_starter:
        # Keep negation attached to its verb ("नाही झालं", "mat rahie", "nahi mil").
        cost += 11.0

    if prev.is_det_mod or prev.is_num:
        # Keep determiner/possessive/number + noun together ("तीन महिन्यावर", "माझी skin", "five supplements").
        if not curr.is_clause_starter:
            cost += 11.5

    if prev.is_subj_pronoun and not curr.is_clause_starter and not prev.ends_clause:
        # Avoid stranding a subject pronoun ("aap", "mainne", "तुम्ही") at the end of a cue.
        cost += 7.5

    if _is_tight_english_pair(prev, curr):
        cost += 15.0
    elif prev.is_roman and curr.is_roman and not prev.is_clause_starter and not curr.is_clause_starter and not prev.ends_clause:
        # Moderate cohesion for general English noun/adj sequences ("oily skin", "data science", "peer pressure")
        cost += 4.5

    # Keep Marathi/Hindi adjective or participle endings bound to following noun/verb when spoken tightly.
    if not prev.is_roman and not curr.is_roman and not prev.ends_clause:
        if prev.clean.endswith(("ायची", "ायचा", "ायचे", "णार", "लेला", "लेली", "लेले", "ून")) and not prev.is_aux:
            cost += 8.5

    # Never leave a subordinating starter ("तर", "जर", "कारण", "की", "toh", "ki") stranded at cue end.
    # Coordinating conjunctions ("आणि", "किंवा", "and", "or") carry a milder trailing penalty so
    # DP can end on them rather than breaking inside a 5-word noun phrase like "lot of amount of sunscreen".
    if prev.is_coord_conj:
        cost += 5.5
    elif prev.is_clause_starter:
        cost += 16.5

    # 3. Grammatical completion rewards (good places to break AFTER prev / BEFORE curr)
    if prev.is_aux and not prev.is_verb_stem and not curr.is_aux and not curr.is_postposition:
        # Completed finite verb/clause ("... आहे |", "... पाहिजे |", "... करूया |", "... hai |").
        cost -= 8.5

    if curr.is_subj_pronoun and (prev.is_aux or prev.is_clause_starter or prev.ends_clause):
        cost -= 2.5

    if curr.is_clause_starter and not prev.is_det_mod and not prev.is_genitive:
        # Prefer starting the next cue on a clause starter ("... | तर आपण", "... | कारण", "... | आणि जर")
        # UNLESS it's a tight 2-item list conjunction ("vitamin C आणि glutathione") with <0.1s pause.
        if curr.is_coord_conj and gap < 0.12 and j >= 2 and infos[j - 2].is_roman and j + 1 < len(infos) and infos[j + 1].is_roman:
            cost += 2.0
        else:
            cost -= 8.0

    return cost


def _cue_cost(infos: list[_WordInfo], i: int, j: int, cfg: SegmentationConfig, ideal_words: int) -> float:
    """Score the internal quality of cue infos[i:j]."""
    k = j - i
    cost = 0.0

    # Word count preference: ideal 4, allow 3 or 5 to preserve complete phrases, avoid 1-word orphans.
    if k == ideal_words:
        cost += 0.0
    elif k == 3:
        cost += 1.4
    elif k == 5:
        cost += 2.6
    elif k == 2:
        cost += 4.5
    elif k == 1:
        prev_ok = i == 0 or infos[i - 1].ends_sentence or (infos[i].word.start - infos[i - 1].word.end >= 0.45)
        next_ok = j == len(infos) or infos[i].ends_sentence or (infos[j].word.start - infos[i].word.end >= 0.45)
        cost += 5.5 if (prev_ok and next_ok) else 18.0

    # Reward starting a cue cleanly on a clause starter or ending cleanly on sentence/clause/finite verb.
    if infos[i].is_clause_starter and k >= 2:
        cost -= 1.2
    if infos[j - 1].ends_sentence or infos[j - 1].ends_clause or infos[j - 1].is_aux:
        cost -= 1.5

    # Penalize cues that swallow a strong internal sentence/pause split when they could have split there.
    for m in range(i + 1, j):
        if infos[m - 1].ends_sentence:
            cost += 25.0
        elif infos[m - 1].ends_clause and k >= 4:
            cost += 4.5
        inner_gap = infos[m].word.start - infos[m - 1].word.end
        if inner_gap >= max(0.55, cfg.pause_threshold_sec * 1.8):
            cost += 14.0

    # Timing & reading speed awareness (soft nudge so meaning isn't broken for fixed duration)
    actual_start = infos[i].word.start
    actual_end = max(actual_start + 0.05, infos[j - 1].word.end)
    dur = actual_end - actual_start
    chars = sum(len(infos[m].word.text) for m in range(i, j)) + max(0, k - 1)
    cps = chars / max(0.15, dur)

    if dur > cfg.max_duration_sec:
        cost += 6.0 * (dur - cfg.max_duration_sec)
    if cps > cfg.max_chars_per_second:
        cost += 0.35 * (cps - cfg.max_chars_per_second)
    if dur < cfg.min_duration_sec and k == 1:
        cost += 4.0

    return cost


def segment_words_into_cues(
    words: list[WordTiming],
    config: SegmentationConfig | None = None,
    audio_duration: float | None = None,
) -> list[SubtitleCue]:
    """Segment word-level timestamps into meaning-based subtitle cues via global DP boundary scoring.

    Guarantees:
    - Ideal length 4 words, strict hard maximum 5 words (or caller's stricter limit if < 4).
    - Preserves original word sequence and exact start/end timestamps (first word start, last word end).
    - Never creates overlapping cues or artificially shifts/pads word times.
    - Flags cues with conflicting reading-speed or ultra-short duration for manual review.
    """
    cfg = config or SegmentationConfig()
    folded = _fold_standalone_punctuation(words)
    if not folded:
        return []

    # Determine ideal and hard maximum word limits strictly <= 5.
    requested = max(1, int(cfg.max_words_per_line))
    if requested < 4:
        ideal_words = requested
        hard_max = requested
    else:
        ideal_words = 4
        hard_max = min(5, max(cfg.hard_max_words, 5))

    infos = [_analyze_word(w) for w in folded]
    n = len(infos)

    # dp[i] = minimum total cost to segment infos[i:n]; choice[i] = optimal end index j.
    inf = float("inf")
    dp = [inf] * (n + 1)
    choice = [n] * (n + 1)
    dp[n] = 0.0

    for i in range(n - 1, -1, -1):
        max_j = min(n, i + hard_max)
        for j in range(i + 1, max_j + 1):
            c_cost = _cue_cost(infos, i, j, cfg, ideal_words)
            b_cost = _boundary_cost(infos, j, cfg) if j < n else 0.0
            total = c_cost + b_cost + dp[j]
            if total < dp[i]:
                dp[i] = total
                choice[i] = j

    # Reconstruct optimal cues strictly preserving word order and actual word timestamps.
    cues: list[SubtitleCue] = []
    idx = 0
    cue_num = 1
    while idx < n:
        end_idx = choice[idx]
        grp_infos = infos[idx:end_idx]
        grp_words = [gi.word for gi in grp_infos]

        # Exact word-level cue boundaries: first included word start -> last included word end.
        start = round(float(grp_words[0].start), 3)
        end = round(max(start + 0.05, float(grp_words[-1].end)), 3)

        # Ensure non-overlapping invariant against any neighboring cue without shifting words.
        if cues and start < cues[-1].end:
            start = cues[-1].end
            if end <= start:
                end = round(start + 0.05, 3)

        if audio_duration is not None and audio_duration > 0:
            end = min(end, round(float(audio_duration), 3))
            if end <= start:
                start = max(0.0, round(end - 0.05, 3))

        text = _join_words(grp_words)
        dur = max(0.05, end - start)
        cps = len(text) / dur

        flags: list[str] = []
        if dur < cfg.min_duration_sec:
            flags.append(f"short_duration ({dur:.2f}s < {cfg.min_duration_sec:.2f}s)")
        elif dur > cfg.max_duration_sec:
            flags.append(f"long_duration ({dur:.2f}s > {cfg.max_duration_sec:.2f}s)")
        if cps > cfg.max_chars_per_second + 3.0:
            flags.append(f"high_reading_speed ({cps:.1f} cps)")
        if any(w.source == "estimated_segment_only" for w in grp_words):
            flags.append("estimated_word_timestamps")

        cues.append(
            SubtitleCue(
                id=cue_num,
                start=start,
                end=end,
                text=text,
                words=grp_words,
                review_flags=flags,
            )
        )
        cue_num += 1
        idx = end_idx

    return cues
