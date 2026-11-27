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
    """Compute WER, CER, and word-level S/D/I counts between reference and hypothesis."""
    ref_norm = normalize_for_eval(reference, to_roman=to_roman)
    hyp_norm = normalize_for_eval(hypothesis, to_roman=to_roman)

    if not ref_norm:
        return AccuracyMetrics(
            wer=0.0 if not hyp_norm else 1.0,
            cer=0.0 if not hyp_norm else 1.0,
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
            substitutions=0,
            deletions=ref_len,
            insertions=0,
            hits=0,
            ref_words=ref_len,
            hyp_words=0,
        )

    word_out = jiwer.process_words(ref_norm, hyp_norm)
    char_out = jiwer.process_characters(ref_norm, hyp_norm)

    return AccuracyMetrics(
        wer=float(word_out.wer),
        cer=float(char_out.cer),
        substitutions=int(word_out.substitutions),
        deletions=int(word_out.deletions),
        insertions=int(word_out.insertions),
        hits=int(word_out.hits),
        ref_words=len(ref_norm.split()),
        hyp_words=len(hyp_norm.split()),
    )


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
