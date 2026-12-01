from __future__ import annotations

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Any

from app.models.base import WordTiming
from app.services.script_processor import contains_devanagari, devanagari_word_to_roman

_LATIN_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'’.\-]*$")
_CANDRA_LOAN_RE = re.compile(r"[\u090d\u0911\u0945\u0949]")  # ऍ, ऑ, ॅ, ॉ
_TRIM_PUNCT = ".,?!।॥;:\"'”’()[]{}"


def _clean_tok(text: str) -> str:
    return (text or "").strip().strip(_TRIM_PUNCT)


def _phonetic_key(text: str, language: str = "mr") -> str:
    """Fold pure cross-orthographic Devanagari/Latin grapheme spellings into a phonetic key (no word lists)."""
    clean = _clean_tok(text)
    if not clean:
        return ""
    is_dev = contains_devanagari(clean)
    if is_dev:
        # Preserve English candra vowels closer to acoustic /æ/ and /ɒ/
        clean = clean.replace("ऍ", "अ").replace("ऑ", "ओ").replace("ॅ", "").replace("ॉ", "ो")
        rom = devanagari_word_to_roman(clean, language=language)
    else:
        rom = clean
    s = re.sub(r"[^a-z0-9]", "", rom.lower())
    if not s:
        return ""
    # Pure phonological grapheme equivalences across Indic Romanization and English orthography
    if not is_dev:
        s = re.sub(r"c([eiy])", r"s\1", s)
        # English a + C + silent -e sounds like /eɪ/+C ("rate"->"ret", "safe"->"sef", "take"->"tek")
        s = re.sub(r"a([bcdfghjklmnpqrstvwxyz])e$", r"e\1", s)
        s = s.replace("ea", "i").replace("our", "ar")
        # Interdental English 'th' before vowel aligns closer to Indic dental /d/ ("द" <-> "the/this/that")
        if re.match(r"^th[aeio]", s):
            s = "d" + s[2:]
    s = s.replace("ph", "f").replace("sh", "s").replace("zh", "j")
    s = re.sub(r"([kgjtdpb])h", r"\1", s)
    s = s.replace("tion", "san").replace("sion", "san")
    # English palatalization before vowel ("congratulations" <-> "च्यु"): only 't' followed by u/i+vowel, never "टू"
    s = re.sub(r"t[iu](?=[aeiou])", "chu", s)
    s = re.sub(r"c(?!h)", "k", s).replace("q", "k").replace("x", "ks").replace("z", "j")
    s = s.replace("ch", "c")
    if s.startswith("v"):
        s = "w" + s[1:]  # Limit v/w equivalence to word-initial position to protect navin != new
    s = s.replace("aa", "a").replace("ee", "i")
    s = s.replace("oo", "u").replace("ou", "u").replace("ae", "e").replace("ai", "e").replace("y", "i")
    # English plural /s/ often realized phonetically as -ज in Devanagari loanwords ("फोटोज" <-> "photos")
    if len(s) >= 4 and s.endswith("j"):
        s = s[:-1] + "s"
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def _is_latin_word(text: str) -> bool:
    clean = _clean_tok(text)
    return len(clean) >= 2 and bool(_LATIN_TOKEN_RE.match(clean)) and any(c.isalpha() for c in clean)


def _preserve_trailing_punct(candidate_text: str, backbone_text: str) -> str:
    clean = (candidate_text or "").strip().replace(" '", "'")
    m = re.search(r"([.,?!।॥]+)$", (backbone_text or "").strip())
    if clean and clean[-1].isalnum() and m:
        return f"{clean}{m.group(1)}"
    return clean


def _phonetic_similarity(a_tokens: list[WordTiming], b_tokens: list[WordTiming], language: str = "mr") -> float:
    k1 = "".join(_phonetic_key(w.text, language=language) for w in a_tokens)
    k2 = "".join(_phonetic_key(w.text, language=language) for w in b_tokens)
    if not k1 or not k2:
        return 0.0
    # Require compatible onset consonant/vowel class (allow silent-h / vowel swaps and k/ch)
    if k1[0] != k2[0] and not (
        {k1[0], k2[0]} <= {"a", "e", "o", "i", "u"} or {k1[0], k2[0]} <= {"c", "k"} or "h" in (k1[0], k2[0])
    ):
        return 0.0
    hi, lo = max(len(k1), len(k2)), min(len(k1), len(k2))
    if lo <= 2 and hi >= 4:
        return 0.0
    if hi - lo > max(2, int(0.45 * hi)):
        return 0.0
    raw_sim = SequenceMatcher(None, k1, k2).ratio()
    # Short CV syllable vowel relaxation (inherent schwa/rounded vowel "द"/"the", "टू"/"to")
    if len(k1) == 2 and len(k2) == 2 and k1[0] == k2[0]:
        if ({k1[1], k2[1]} <= {"a", "e"}) or ({k1[1], k2[1]} <= {"o", "u"}):
            raw_sim = max(raw_sim, 0.80)
    c1 = k1[:1] + re.sub(r"[aeiou]", "", k1[1:])
    c2 = k2[:1] + re.sub(r"[aeiou]", "", k2[1:])
    c_sim = SequenceMatcher(None, c1, c2).ratio() if (c1 and c2) else raw_sim
    # Balance full vowel-aware identity (70%) with consonantal skeleton (30%)
    return 0.70 * raw_sim + 0.30 * c_sim


def _spans_temporally_compatible(a_tokens: list[WordTiming], b_tokens: list[WordTiming], max_gap_sec: float = 1.25) -> bool:
    if not a_tokens or not b_tokens:
        return True
    a_start, a_end = a_tokens[0].start, a_tokens[-1].end
    b_start, b_end = b_tokens[0].start, b_tokens[-1].end
    if not (a_end < b_start or b_end < a_start):
        return True  # Temporal overlap
    gap = max(a_start - b_end, b_start - a_end)
    return gap <= max_gap_sec


@dataclass
class DisagreementItem:
    start: float
    end: float
    primary_text: str
    secondary_text: str
    reason: str  # "model_disagreement" | "primary_only" | "secondary_only" | "low_confidence"
    similarity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "primary_text": self.primary_text,
            "secondary_text": self.secondary_text,
            "indic_text": self.primary_text,
            "whisper_text": self.secondary_text,
            "reason": self.reason,
            "similarity": round(self.similarity, 3),
        }


@dataclass
class EvidenceTransfer:
    original: str
    selected: str
    start: float
    end: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original,
            "normalized": self.selected,
            "selected": self.selected,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "reason": self.reason,
        }


@dataclass
class ComparisonResult:
    merged_words: list[WordTiming]
    disagreements: list[DisagreementItem]
    evidence_transfers: list[EvidenceTransfer]
    secondary_evidence_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "disagreements": [d.to_dict() for d in self.disagreements],
            "evidence_transfers": [c.to_dict() for c in self.evidence_transfers],
            "secondary_evidence_count": self.secondary_evidence_count,
            "disagreement_count": len(self.disagreements),
        }


def compare_and_merge_candidates(
    primary_words: list[WordTiming],
    secondary_words: list[WordTiming],
    *,
    secondary_is_all_roman: bool = False,
    adopt_secondary_latin: bool = True,
    english_validator_words: list[WordTiming] | None = None,
    primary_language: str = "mr",
    primary_model_name: str = "primary",
    secondary_model_name: str = "secondary",
    validator_model_name: str = "english_validator",
) -> ComparisonResult:
    """Compare multi-model ASR candidates using temporal + phonetic hierarchical alignment.

    - Keeps ``primary_words`` as grammatical & timestamp backbone.
    - Never uses lexical dictionaries, stopword lists, or translation text.
    - Supports multi-word English phrases (no >3-word block rejection) and 1:2 / 2:1 compound spans.
    - Applies strict orthographic & anti-homophone guardrails before accepting validator-tier English tokens
      so Indic words (e.g. "केस", "आणि", "तीन", "ते") are never corrupted into English lookalikes.
    - Populates word-level ``spoken_language``, ``output_script``, ``raw_text``, ``source_model``, and ``review_status``.
    """
    lang_code = "hi" if (primary_language or "").lower().startswith("hi") else "mr"

    if not primary_words:
        out_s = [
            replace(
                w,
                raw_text=w.raw_text or w.text,
                output_script="Devanagari" if contains_devanagari(w.text) else "Latin",
                spoken_language=w.spoken_language or ("en" if _is_latin_word(w.text) else lang_code),
                source_model=w.source_model or secondary_model_name,
            )
            for w in secondary_words
        ]
        return ComparisonResult(
            merged_words=out_s,
            disagreements=[],
            evidence_transfers=[],
            secondary_evidence_count=0,
        )

    def _default_annotate(w: WordTiming, *, review_status: str = "verified") -> WordTiming:
        is_lat = _is_latin_word(w.text)
        return replace(
            w,
            raw_text=w.raw_text if w.raw_text is not None else w.text,
            output_script="Devanagari" if contains_devanagari(w.text) else ("Latin" if is_lat else w.output_script),
            spoken_language=w.spoken_language or ("en" if is_lat else lang_code),
            source_model=w.source_model or primary_model_name,
            review_status=review_status,
        )

    if not secondary_words and not english_validator_words:
        return ComparisonResult(
            merged_words=[_default_annotate(w) for w in primary_words],
            disagreements=[],
            evidence_transfers=[],
            secondary_evidence_count=0,
        )

    # Track validated replacements per primary index: start_i -> (end_i, replacement_text, reason, model_name, prob)
    adopted: dict[int, tuple[int, str, str, str, float | None]] = {}
    has_timestamps = any(w.end > w.start + 0.01 for w in primary_words)

    def _passes_validator_guard(
        p_slice: list[WordTiming],
        s_slice: list[WordTiming],
        sim: float,
        prev_is_en: bool,
    ) -> bool:
        pw_joined = "".join(_clean_tok(w.text) for w in p_slice)
        rom = re.sub(r"[^a-zA-Z]", "", devanagari_word_to_roman(pw_joined, language=lang_code))
        cand_tokens = [_clean_tok(w.text) for w in s_slice if _clean_tok(w.text)]
        if not cand_tokens:
            return False
        if len(cand_tokens) == 1:
            bw = cand_tokens[0]
            has_candra = any(_CANDRA_LOAN_RE.search(w.text) for w in p_slice)
            if len(bw) <= 3 or len(rom) <= 3:
                if not ((has_candra and sim >= 0.82) or (prev_is_en and len(rom) >= 2 and sim >= 0.82)):
                    return False
            elif len(bw) == 4 and sim < 0.82 and not has_candra:
                return False
            # Protect Indic postpositions fused onto loanwords ("वेडिंगसाठी" != "wedding")
            if len(rom) >= len(bw) + 4:
                return False
        elif len(cand_tokens) == 2 and len(p_slice) == 1:
            # 1->2 split in validator must substantially improve phonetic coverage (blocks "कॅप्शनमध्ये" -> "caption And")
            if sim < _phonetic_similarity(p_slice, [s_slice[0]], language=lang_code) + 0.12:
                return False
            if len(rom) >= sum(len(x) for x in cand_tokens) + 4:
                return False
        return True

    def _run_adoption_tier(
        src_words: list[WordTiming],
        *,
        model_tag: str,
        reason_label: str,
        min_sim: float,
        require_guard: bool,
    ) -> None:
        if not src_words:
            return
        src_has_ts = has_timestamps and any(w.end > w.start + 0.01 for w in src_words)
        i = 0
        s_cursor = 0
        last_matched_j = -1

        while i < len(primary_words):
            if i in adopted or not contains_devanagari(primary_words[i].text):
                i += 1
                continue

            pw = primary_words[i]
            p_mid = (pw.start + pw.end) / 2.0

            if src_has_ts:
                while s_cursor < len(src_words) and ((src_words[s_cursor].start + src_words[s_cursor].end) / 2.0) < p_mid - 1.5:
                    s_cursor += 1
                j_start = max(0, s_cursor - 2)
            else:
                j_start = max(0, last_matched_j + 1)

            best = None
            j = j_start
            while j < len(src_words):
                sw = src_words[j]
                s_mid = (sw.start + sw.end) / 2.0
                if src_has_ts and s_mid > p_mid + 1.5:
                    break
                if not src_has_ts and j > j_start + 8:
                    break
                if (not src_has_ts or abs(s_mid - p_mid) <= 1.25) and j >= last_matched_j - 1:
                    for p_span in (1, 2):
                        if i + p_span > len(primary_words):
                            continue
                        if any((i + k) in adopted or not contains_devanagari(primary_words[i + k].text) for k in range(p_span)):
                            continue
                        p_slice = primary_words[i : i + p_span]
                        if p_span == 2 and src_has_ts and (p_slice[1].start - p_slice[0].end) > 0.65:
                            continue
                        for s_span in (1, 2):
                            if p_span == 2 and s_span == 2:
                                continue  # Let 1:1 align consecutive pairs without dragging adjacent Marathi tokens
                            if j + s_span > len(src_words):
                                continue
                            s_slice = src_words[j : j + s_span]
                            if not all(_is_latin_word(w.text) for w in s_slice):
                                continue
                            min_prob = min((w.probability for w in s_slice if w.probability is not None), default=1.0)
                            if min_prob < (0.25 if not require_guard else 0.05):
                                continue
                            if p_span == 1 and s_span == 2:
                                rom1 = re.sub(r"[^a-zA-Z]", "", devanagari_word_to_roman(_clean_tok(p_slice[0].text), language=lang_code))
                                joined_en = "".join(_clean_tok(w.text) for w in s_slice)
                                if len(rom1) < 5 or abs(len(rom1) - len(joined_en)) > 4:
                                    continue
                                if require_guard and (
                                    len(rom1) < 7 or min(len(_clean_tok(w.text)) for w in s_slice) < 3
                                ):
                                    continue
                            sim = _phonetic_similarity(p_slice, s_slice, language=lang_code)
                            if p_span == 2 and s_span == 1:
                                best_single = max(
                                    _phonetic_similarity([p_slice[0]], s_slice, language=lang_code),
                                    _phonetic_similarity([p_slice[1]], s_slice, language=lang_code),
                                )
                                if sim < best_single + 0.12:
                                    continue
                            t_diff = (
                                abs(((p_slice[0].start + p_slice[-1].end) / 2.0) - ((s_slice[0].start + s_slice[-1].end) / 2.0))
                                if src_has_ts
                                else abs(i - j) * 0.15
                            )
                            order_pen = 0.08 if j < last_matched_j else 0.0
                            score = sim - 0.06 * t_diff - order_pen + (0.04 if s_span == p_span else 0.0)
                            if sim >= min_sim and (best is None or score > best[0]):
                                best = (score, sim, p_span, s_span, j, s_slice, p_slice, min_prob)
                j += 1

            if best is None:
                i += 1
                continue

            _, sim, p_span, s_span, matched_j, s_slice, p_slice, min_prob = best
            prev_en = (i - 1) in adopted and (not has_timestamps or abs(pw.start - primary_words[i - 1].end) <= 0.45)
            if require_guard and not _passes_validator_guard(p_slice, s_slice, sim, prev_en):
                i += 1
                continue

            cand_txt = " ".join(_clean_tok(w.text) for w in s_slice if _clean_tok(w.text))
            adopted[i] = (i + p_span, cand_txt, f"{reason_label}:{sim:.2f}", model_tag, min_prob)
            last_matched_j = matched_j + s_span - 1
            i += p_span

    # Tier 1: Bilingual mixed-script secondary candidate (never when secondary is all-Roman Hinglish)
    if adopt_secondary_latin and not secondary_is_all_roman and secondary_words:
        _run_adoption_tier(
            secondary_words,
            model_tag=secondary_model_name,
            reason_label="aligned_secondary_latin_script",
            min_sim=0.72,
            require_guard=False,
        )

    # Tier 2: Optional acoustic English validator pass with strict homophone/orthography guardrails
    if adopt_secondary_latin and english_validator_words:
        _run_adoption_tier(
            english_validator_words,
            model_tag=validator_model_name,
            reason_label="validated_english_acoustic_match",
            min_sim=0.76,
            require_guard=True,
        )

    # Sequence disagreement analysis on backbone vs secondary
    p_keys = [_phonetic_key(w.text, language=lang_code) for w in primary_words]
    s_keys = [_phonetic_key(w.text, language=lang_code) for w in secondary_words]
    matcher = SequenceMatcher(None, p_keys, s_keys, autojunk=False)
    disagreements: list[DisagreementItem] = []
    disputed_primary_indices: set[int] = set()

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        p_slice = primary_words[i1:i2]
        s_slice = secondary_words[j1:j2]
        if tag == "equal":
            for idx, (pw, sw) in zip(range(i1, i2), zip(p_slice, s_slice)):
                if (pw.probability is not None and pw.probability < 0.45) or (
                    sw.probability is not None and sw.probability < 0.45
                ):
                    disputed_primary_indices.add(idx)
                    disagreements.append(
                        DisagreementItem(
                            start=pw.start,
                            end=pw.end,
                            primary_text=pw.text,
                            secondary_text=sw.text,
                            reason="low_confidence",
                            similarity=1.0,
                        )
                    )
        elif tag == "replace" and s_slice:
            sim = _phonetic_similarity(p_slice, s_slice, language=lang_code)
            if sim < 0.80 or not _spans_temporally_compatible(p_slice, s_slice):
                disputed_primary_indices.update(range(i1, i2))
                disagreements.append(
                    DisagreementItem(
                        start=p_slice[0].start if p_slice else s_slice[0].start,
                        end=p_slice[-1].end if p_slice else s_slice[-1].end,
                        primary_text=" ".join(w.text for w in p_slice),
                        secondary_text=" ".join(w.text for w in s_slice),
                        reason="model_disagreement",
                        similarity=sim,
                    )
                )
        elif tag == "delete":
            disputed_primary_indices.update(range(i1, i2))
            disagreements.append(
                DisagreementItem(
                    start=p_slice[0].start,
                    end=p_slice[-1].end,
                    primary_text=" ".join(w.text for w in p_slice),
                    secondary_text="—",
                    reason="primary_only",
                    similarity=0.0,
                )
            )
        elif tag == "insert" and s_slice:
            disagreements.append(
                DisagreementItem(
                    start=s_slice[0].start,
                    end=s_slice[-1].end,
                    primary_text="—",
                    secondary_text=" ".join(w.text for w in s_slice),
                    reason="secondary_only",
                    similarity=0.0,
                )
            )

    merged: list[WordTiming] = []
    transfers: list[EvidenceTransfer] = []
    idx = 0
    while idx < len(primary_words):
        if idx in adopted:
            end_i, new_txt, why, m_tag, m_prob = adopted[idx]
            span = primary_words[idx:end_i]
            chosen = _preserve_trailing_punct(new_txt, span[-1].text)
            orig_joined = " ".join(w.text for w in span)
            merged.append(
                replace(
                    span[0],
                    start=span[0].start,
                    end=span[-1].end,
                    text=chosen,
                    probability=m_prob if m_prob is not None else span[0].probability,
                    raw_text=orig_joined,
                    spoken_language="en",
                    output_script="Latin",
                    source_model=f"{primary_model_name}+{m_tag}",
                    review_status="adopted_secondary_latin",
                )
            )
            transfers.append(
                EvidenceTransfer(
                    original=orig_joined,
                    selected=chosen,
                    start=span[0].start,
                    end=span[-1].end,
                    reason=why,
                )
            )
            idx = end_i
        else:
            pw = primary_words[idx]
            rev = "disagreement_review" if (idx in disputed_primary_indices and secondary_words) else "verified"
            merged.append(_default_annotate(pw, review_status=rev))
            idx += 1

    return ComparisonResult(
        merged_words=merged,
        disagreements=disagreements,
        evidence_transfers=transfers,
        secondary_evidence_count=len(transfers),
    )
