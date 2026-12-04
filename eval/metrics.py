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


def _split_reference_phrases(reference: str | list[str]) -> list[str]:
    """Return normalized reference phrase chunks (supporting explicit phrase list or punctuation/conjunction boundaries)."""
    import re

    if isinstance(reference, (list, tuple)):
        chunks = [str(x).strip() for x in reference if str(x).strip()]
    else:
        raw = str(reference or "").strip()
        if not raw:
            return []
        # Split on strong clause/sentence punctuation and common coordinating breaks as a deterministic baseline
        chunks = [c.strip() for c in re.split(r"(?<=[।.?!,;:])\s+", raw) if c.strip()]
    return [normalize_for_eval(c, to_roman=True) for c in chunks if normalize_for_eval(c, to_roman=True)]


def _boundary_positions_from_chunks(chunk_token_lists: list[list[str]]) -> set[int]:
    """Convert ordered token chunks into cumulative inter-word boundary indices (1-based token count)."""
    boundaries: set[int] = set()
    offset = 0
    for idx, toks in enumerate(chunk_token_lists):
        offset += len(toks)
        if idx < len(chunk_token_lists) - 1 and offset > 0:
            boundaries.add(offset)
    return boundaries


def evaluate_phrase_boundary_f1(
    reference_phrases: str | list[str],
    cues: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute cue phrase-boundary Precision, Recall, and F1 over aligned token boundary offsets."""
    ref_chunks_raw = _split_reference_phrases(reference_phrases)
    # _split_reference_phrases returns strings from normalize_tokens; tokenize into words
    ref_chunk_tokens = [chunk.split() for chunk in ref_chunks_raw if chunk.split()]
    cue_chunk_tokens = [
        normalize_for_eval(str(c.get("text", "")), to_roman=True).split()
        for c in (cues or [])
        if normalize_for_eval(str(c.get("text", "")), to_roman=True).split()
    ]

    ref_flat = [t for ch in ref_chunk_tokens for t in ch]
    hyp_flat = [t for ch in cue_chunk_tokens for t in ch]
    ref_bounds = _boundary_positions_from_chunks(ref_chunk_tokens)
    hyp_bounds = _boundary_positions_from_chunks(cue_chunk_tokens)

    if not ref_bounds and not hyp_bounds:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0, "ref_boundaries": 0, "hyp_boundaries": 0}
    if not ref_bounds or not hyp_bounds:
        tp = 0
        fp = len(hyp_bounds)
        fn = len(ref_bounds)
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": tp, "fp": fp, "fn": fn, "ref_boundaries": len(ref_bounds), "hyp_boundaries": len(hyp_bounds)}

    # Align reference word indices to hypothesis word indices via SequenceMatcher so minor ASR insertions/deletions don't shift every downstream boundary.
    import difflib

    sm = difflib.SequenceMatcher(None, ref_flat, hyp_flat)
    ref_to_hyp_boundary: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if i1 == i2 and j1 == j2:
            continue
        span_ref = max(1, i2 - i1)
        span_hyp = max(0, j2 - j1)
        for r_pos in range(i1, i2 + 1):
            frac = (r_pos - i1) / span_ref
            ref_to_hyp_boundary[r_pos] = round(j1 + frac * span_hyp)

    mapped_ref_bounds = {ref_to_hyp_boundary.get(b, b) for b in ref_bounds if ref_to_hyp_boundary.get(b, b) > 0}
    # Allow +-1 token tolerance for conjunction attachment Differences across styles
    matched_ref: set[int] = set()
    matched_hyp: set[int] = set()
    for hb in sorted(hyp_bounds):
        for tol in (0, -1, 1):
            cand = hb + tol
            if cand in mapped_ref_bounds and cand not in matched_ref:
                matched_ref.add(cand)
                matched_hyp.add(hb)
                break

    tp = len(matched_hyp)
    fp = max(0, len(hyp_bounds) - tp)
    fn = max(0, len(mapped_ref_bounds) - tp)
    precision = round(tp / len(hyp_bounds), 4) if hyp_bounds else 0.0
    recall = round(tp / len(mapped_ref_bounds), 4) if mapped_ref_bounds else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "ref_boundaries": len(mapped_ref_bounds),
        "hyp_boundaries": len(hyp_bounds),
        "mode": "annotated_phrase_chunks" if isinstance(reference_phrases, (list, tuple)) else "clause_punctuation_baseline",
    }


def evaluate_word_timing_accuracy(
    words: list[Any],
    gold_timestamps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare predicted word start/end against gold human timestamps if present, or report NOT_VALIDATED_AGAINST_GOLD_TIMESTAMPS."""
    if not gold_timestamps:
        return {
            "status": "NOT_VALIDATED_AGAINST_GOLD_TIMESTAMPS",
            "validated_words": 0,
            "median_start_err_ms": None,
            "p95_start_err_ms": None,
            "median_end_err_ms": None,
            "p95_end_err_ms": None,
        }

    hyp_tokens: list[tuple[str, float, float]] = []
    for w in words or []:
        text = w.get("text", "") if isinstance(w, dict) else getattr(w, "text", "")
        s = float(w.get("start", 0.0) if isinstance(w, dict) else getattr(w, "start", 0.0))
        e = float(w.get("end", 0.0) if isinstance(w, dict) else getattr(w, "end", 0.0))
        norm = normalize_for_eval(text, to_roman=True).strip()
        if norm:
            hyp_tokens.append((norm, s, e))

    gold_tokens: list[tuple[str, float, float]] = []
    for g in gold_timestamps:
        norm = normalize_for_eval(str(g.get("text", "")), to_roman=True).strip()
        if norm and "start" in g and "end" in g:
            gold_tokens.append((norm, float(g["start"]), float(g["end"])))

    if not hyp_tokens or not gold_tokens:
        return {
            "status": "NOT_VALIDATED_AGAINST_GOLD_TIMESTAMPS",
            "validated_words": 0,
            "median_start_err_ms": None,
            "p95_start_err_ms": None,
            "median_end_err_ms": None,
            "p95_end_err_ms": None,
        }

    import difflib
    import statistics

    sm = difflib.SequenceMatcher(None, [t[0] for t in gold_tokens], [t[0] for t in hyp_tokens])
    start_errs_ms: list[float] = []
    end_errs_ms: list[float] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                _, gs, ge = gold_tokens[i1 + k]
                _, hs, he = hyp_tokens[j1 + k]
                start_errs_ms.append(abs(hs - gs) * 1000.0)
                end_errs_ms.append(abs(he - ge) * 1000.0)

    if not start_errs_ms:
        return {
            "status": "NO_ALIGNED_GOLD_TOKENS",
            "validated_words": 0,
            "median_start_err_ms": None,
            "p95_start_err_ms": None,
            "median_end_err_ms": None,
            "p95_end_err_ms": None,
        }

    s_sorted = sorted(start_errs_ms)
    e_sorted = sorted(end_errs_ms)
    p95_idx = min(len(s_sorted) - 1, max(0, int(round(0.95 * (len(s_sorted) - 1)))))
    return {
        "status": "VALIDATED_AGAINST_GOLD_TIMESTAMPS",
        "validated_words": len(s_sorted),
        "median_start_err_ms": round(statistics.median(s_sorted), 1),
        "p95_start_err_ms": round(s_sorted[p95_idx], 1),
        "median_end_err_ms": round(statistics.median(e_sorted), 1),
        "p95_end_err_ms": round(e_sorted[p95_idx], 1),
    }
