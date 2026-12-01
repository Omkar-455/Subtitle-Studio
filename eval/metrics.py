from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import jiwer

from app.models.base import WordTiming
from app.services.script_processor import contains_devanagari, devanagari_word_to_roman


def normalize_for_eval(
    text: str,
    *,
    strip_punctuation: bool = True,
    to_roman: bool = False,
) -> str:
    """Normalize Unicode, punctuation, and spacing before computing WER/CER."""
    t = unicodedata.normalize("NFC", text or "")
    if to_roman and contains_devanagari(t):
        t = " ".join(devanagari_word_to_roman(tok) for tok in t.split())
    t = t.lower()
    if strip_punctuation:
        t = re.sub(r"[.,?!।॥;:\"'()\[\]{}\-—–]", " ", t)
    # Normalize whitespace
    t = re.sub(r"\s+", " ", t).strip()
    return t


@dataclass
class AccuracyMetrics:
    wer: float
    cer: float
    word_match_score: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    ref_words: int
    hyp_words: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "wer": round(self.wer, 4),
            "cer": round(self.cer, 4),
            "word_match_score": round(self.word_match_score, 2),
            "word_match_note": "Word Match Score = max(0, 100 - WER%); inverse-error lexical proxy, not model confidence.",
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "hits": self.hits,
            "ref_words": self.ref_words,
            "hyp_words": self.hyp_words,
        }


def evaluate_transcript(
    reference: str,
    hypothesis: str,
    *,
    to_roman: bool = False,
) -> AccuracyMetrics:
    """Compute WER, CER, Word Match Score, and word-level S/D/I counts between reference and hypothesis."""
    ref_norm = normalize_for_eval(reference, to_roman=to_roman)
    hyp_norm = normalize_for_eval(hypothesis, to_roman=to_roman)

    if not ref_norm:
        wer_val = 0.0 if not hyp_norm else 1.0
        return AccuracyMetrics(
            wer=wer_val,
            cer=wer_val,
            word_match_score=max(0.0, 100.0 - wer_val * 100.0),
            substitutions=0,
            deletions=0,
            insertions=len(hyp_norm.split()),
            hits=0,
            ref_words=0,
            hyp_words=len(hyp_norm.split()),
        )

    if not hyp_norm:
        ref_len = len(ref_norm.split())
        return AccuracyMetrics(
            wer=1.0,
            cer=1.0,
            word_match_score=0.0,
            substitutions=0,
            deletions=ref_len,
            insertions=0,
            hits=0,
            ref_words=ref_len,
            hyp_words=0,
        )

    word_out = jiwer.process_words(ref_norm, hyp_norm)
    char_out = jiwer.process_characters(ref_norm, hyp_norm)
    wer_val = float(word_out.wer)

    return AccuracyMetrics(
        wer=wer_val,
        cer=float(char_out.cer),
        word_match_score=round(max(0.0, 100.0 - wer_val * 100.0), 2),
        substitutions=int(word_out.substitutions),
        deletions=int(word_out.deletions),
        insertions=int(word_out.insertions),
        hits=int(word_out.hits),
        ref_words=len(ref_norm.split()),
        hyp_words=len(hyp_norm.split()),
    )


_LATIN_SPAN_RE = re.compile(r"[a-z]")


def evaluate_mixed_script_spans(reference: str, hypothesis: str) -> dict[str, Any]:
    """Evaluate Indic vs English span WER and genuine Latin-token preservation rate cleanly."""
    ref_toks = normalize_for_eval(reference, to_roman=False).split()
    hyp_toks = normalize_for_eval(hypothesis, to_roman=False).split()

    def _is_en(tok: str) -> bool:
        return bool(_LATIN_SPAN_RE.search(tok)) and not contains_devanagari(tok)

    def _is_ind(tok: str) -> bool:
        return contains_devanagari(tok)

    ref_en = [t for t in ref_toks if _is_en(t)]
    ref_ind = [t for t in ref_toks if _is_ind(t)]
    hyp_en = [t for t in hyp_toks if _is_en(t)]
    hyp_ind = [t for t in hyp_toks if _is_ind(t)]

    # Aligned evaluation between Romanized ref/hyp to pair Indic & English positions cleanly
    ref_rom_toks = [normalize_for_eval(t, to_roman=True) for t in ref_toks]
    hyp_rom_toks = [normalize_for_eval(t, to_roman=True) for t in hyp_toks]
    from difflib import SequenceMatcher

    sm = SequenceMatcher(None, ref_rom_toks, hyp_rom_toks, autojunk=False)
    en_preserved = 0
    en_dev_leaks = 0
    false_latin_on_ind = 0

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        r_seg = ref_toks[i1:i2]
        h_seg = hyp_toks[j1:j2]
        if tag == "equal":
            for rt, ht in zip(r_seg, h_seg):
                if _is_en(rt):
                    if _is_en(ht):
                        en_preserved += 1
                    elif _is_ind(ht):
                        en_dev_leaks += 1
                elif _is_ind(rt) and _is_en(ht):
                    false_latin_on_ind += 1
        elif tag == "replace":
            # Check aligned subpairs for Devanagari leaks or unintended Latin replacement
            for rt, ht in zip(r_seg, h_seg):
                if _is_en(rt) and _is_ind(ht):
                    en_dev_leaks += 1
                elif _is_ind(rt) and _is_en(ht):
                    false_latin_on_ind += 1

    ind_wer = float(jiwer.process_words(" ".join(ref_ind), " ".join(hyp_ind)).wer) if (ref_ind and hyp_ind) else (1.0 if ref_ind else 0.0)
    en_wer = float(jiwer.process_words(" ".join(ref_en), " ".join(hyp_en)).wer) if (ref_en and hyp_en) else (1.0 if ref_en else 0.0)
    pres_rate = round(en_preserved / len(ref_en), 4) if ref_en else None

    return {
        "ref_english_tokens": len(ref_en),
        "ref_indic_tokens": len(ref_ind),
        "hyp_english_tokens": len(hyp_en),
        "hyp_indic_tokens": len(hyp_ind),
        "english_preserved_hits": en_preserved,
        "english_preservation_rate": pres_rate,
        "english_devanagari_leaks": en_dev_leaks,
        "false_latin_on_indic": false_latin_on_ind,
        "indic_span_wer": round(ind_wer, 4) if ref_ind else None,
        "english_span_wer": round(en_wer, 4) if ref_en else None,
    }


def evaluate_cue_and_meaning_checks(
    reference: str,
    hypothesis: str,
    cues: list[dict[str, Any]],
    *,
    max_words_limit: int = 5,
    max_cps_limit: float = 19.0,
) -> dict[str, Any]:
    """Heuristic cue-shaping and lexical fidelity checks (never substitutes human semantic validation)."""
    ref_nums = re.findall(r"\d+", reference or "")
    hyp_low = normalize_for_eval(hypothesis, to_roman=True)
    hyp_nums = set(re.findall(r"\d+", hypothesis or ""))
    # Note: numbers spoken as English/Marathi words ("three" vs "3") are reported literally here
    numeric_tokens_matched = sum(1 for num in ref_nums if num in hyp_nums)

    max_words_seen = max((len(c.get("words") or str(c.get("text", "")).split()) for c in cues), default=0)
    over_word_limit = sum(1 for c in cues if len(c.get("words") or str(c.get("text", "")).split()) > max_words_limit)
    high_cps = 0
    short_cues = 0
    long_cues = 0
    for c in cues:
        dur = max(0.01, float(c.get("end", 0.0)) - float(c.get("start", 0.0)))
        txt = str(c.get("text", ""))
        if dur < 0.55:
            short_cues += 1
        elif dur > 4.2:
            long_cues += 1
        if len(txt) / dur > max_cps_limit + 3.0:
            high_cps += 1

    _ = hyp_low
    return {
        "cue_count": len(cues),
        "max_cue_words": max_words_seen,
        "cues_exceeding_max_words": over_word_limit,
        "short_cues_under_0_55s": short_cues,
        "long_cues_over_4_2s": long_cues,
        "high_reading_speed_cues": high_cps,
        "ref_digit_tokens": len(ref_nums),
        "hyp_digit_exact_matches": numeric_tokens_matched,
        "semantic_coherence_status": "NOT_INDEPENDENTLY_VALIDATED (structural proxy checks only; requires human review)",
        "timing_boundary_status": "NOT_VALIDATED_AGAINST_GOLD_TIMESTAMPS (no human word-timestamp reference in suite)",
    }


def compute_timestamp_deviation(
    ref_boundaries: list[tuple[float, float]] | None,
    cues: list[dict[str, Any]],
) -> dict[str, float | None]:
    """Compare boundary start/end timestamps against reference spans when available."""
    if not ref_boundaries or not cues:
        return {"mean_start_dev_sec": None, "mean_end_dev_sec": None}
    n = min(len(ref_boundaries), len(cues))
    start_devs = [abs(float(cues[i]["start"]) - ref_boundaries[i][0]) for i in range(n)]
    end_devs = [abs(float(cues[i]["end"]) - ref_boundaries[i][1]) for i in range(n)]
    return {
        "mean_start_dev_sec": round(sum(start_devs) / n, 3),
        "mean_end_dev_sec": round(sum(end_devs) / n, 3),
    }


def word_timing_health(words: list[WordTiming]) -> dict[str, Any]:
    """Verify no overlapping or zero-duration word timestamps remain."""
    overlaps = 0
    zero_durs = 0
    for idx, w in enumerate(words):
        if w.end <= w.start:
            zero_durs += 1
        if idx > 0 and w.start < words[idx - 1].end - 1e-6:
            overlaps += 1
    return {
        "word_count": len(words),
        "overlaps": overlaps,
        "zero_durations": zero_durs,
    }
