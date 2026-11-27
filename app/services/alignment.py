from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from app.models.base import WordTiming


@dataclass
class AlignmentReport:
    """Summary of word-level timestamp validation and repair."""

    word_count: int
    zero_duration_fixed: int
    overlaps_fixed: int
    anomalous_tails_capped: int
    alignment_method: str
    limitations: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "word_count": self.word_count,
            "zero_duration_fixed": self.zero_duration_fixed,
            "overlaps_fixed": self.overlaps_fixed,
            "anomalous_tails_capped": self.anomalous_tails_capped,
            "alignment_method": self.alignment_method,
            "limitations": self.limitations,
        }


def validate_and_repair_word_timings(
    words: Iterable[WordTiming],
    audio_duration: float | None = None,
    alignment_method: str = "whisper_cross_attention_dtw",
    language: str | None = None,
) -> tuple[list[WordTiming], AlignmentReport]:
    """Validate and repair word timestamps without inventing equal-duration timings.

    Fixes:
    - Non-finite / negative timestamps.
    - Zero or inverted word durations (e.g. DTW quantization collapsing end <= start).
    - Consecutive word overlaps (prev.end > curr.start).
    - Pathological trailing stretch (e.g. a 1-2 char token spanning >2.5s of trailing silence).
    """
    cleaned: list[WordTiming] = []
    for raw in words:
        text = (raw.text or "").strip()
        if not text:
            continue
        start = float(raw.start) if math.isfinite(raw.start) else 0.0
        end = float(raw.end) if math.isfinite(raw.end) else start + 0.1
        start = max(0.0, start)
        end = max(0.0, end)
        cleaned.append(
            WordTiming(
                start=start,
                end=end,
                text=text,
                probability=raw.probability,
                source=raw.source,
            )
        )

    zero_fixed = 0
    overlaps_fixed = 0
    tails_capped = 0

    for idx, word in enumerate(cleaned):
        next_start = cleaned[idx + 1].start if idx + 1 < len(cleaned) else audio_duration

        # Cap anomalous trailing stretch on isolated short words or silence tails.
        dur = word.end - word.start
        clean_len = len(word.text.strip(".,?!।\"'"))
        max_plausible = max(1.8, min(3.5, 0.35 + 0.22 * clean_len))
        if dur > max_plausible and clean_len <= 4:
            capped_end = word.start + min(1.0, max(0.35, 0.15 * clean_len))
            if next_start is None or capped_end <= next_start:
                word.end = capped_end
                tails_capped += 1

        # Fix zero-duration or inverted end <= start.
        if word.end <= word.start + 0.01:
            min_step = min(0.18, max(0.04, 0.03 * max(1, clean_len)))
            proposed = word.start + min_step
            if next_start is not None and next_start > word.start + 0.02:
                proposed = min(proposed, next_start)
            word.end = round(proposed, 3)
            zero_fixed += 1

        if audio_duration is not None and audio_duration > 0:
            word.start = min(word.start, max(0.0, audio_duration - 0.02))
            word.end = min(word.end, audio_duration)
            if word.end <= word.start:
                word.end = min(audio_duration, word.start + 0.04)

    # Resolve any remaining consecutive overlaps by clamping at midpoint or next start.
    for idx in range(len(cleaned) - 1):
        curr = cleaned[idx]
        nxt = cleaned[idx + 1]
        if curr.end > nxt.start:
            overlaps_fixed += 1
            if nxt.start > curr.start + 0.02:
                curr.end = round(nxt.start, 3)
            else:
                mid = round((curr.start + nxt.end) / 2.0, 3)
                curr.end = max(curr.start + 0.02, mid)
                nxt.start = curr.end
                if nxt.end <= nxt.start:
                    nxt.end = round(nxt.start + 0.04, 3)

    limitations: list[str] = []
    if language in ("mr", "hi", "hinglish", "auto", None):
        limitations.append(
            "English-only forced aligners (e.g., WhisperX English Wav2Vec2) are intentionally not applied to Marathi/Hindi/Hinglish. "
            "Timings come directly from Whisper cross-attention DTW or IndicConformer CTC frame posteriors."
        )
    if any(w.source == "estimated_segment_only" for w in cleaned):
        limitations.append(
            "Some words had no word-level model timestamps and are explicitly marked as segment-derived."
        )

    report = AlignmentReport(
        word_count=len(cleaned),
        zero_duration_fixed=zero_fixed,
        overlaps_fixed=overlaps_fixed,
        anomalous_tails_capped=tails_capped,
        alignment_method=alignment_method,
        limitations=limitations,
    )
    return cleaned, report
