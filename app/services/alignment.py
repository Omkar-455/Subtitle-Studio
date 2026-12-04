from __future__ import annotations

import logging
import math
import os
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from app.config import MODELS_DIR
from app.models.base import WordTiming
from app.services.diagnostics import query_system_hardware
from app.services.script_processor import contains_devanagari, devanagari_word_to_roman

logger = logging.getLogger(__name__)

_MMS_LOCK = threading.Lock()
_MMS_BUNDLE_CACHE: tuple[Any, Any, Any, dict[str, int]] | None = None
_MMS_LOAD_ERROR: str | None = None


@dataclass
class TimestampCorrection:
    word_index: int
    text: str
    original_start: float
    original_end: float
    corrected_start: float
    corrected_end: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "word_index": self.word_index,
            "text": self.text,
            "original_start": round(self.original_start, 3),
            "original_end": round(self.original_end, 3),
            "corrected_start": round(self.corrected_start, 3),
            "corrected_end": round(self.corrected_end, 3),
            "reason": self.reason,
        }


@dataclass
class AlignmentReport:
    """Summary of word-level timestamp validation, forced alignment, and repairs."""

    word_count: int
    zero_duration_fixed: int
    overlaps_fixed: int
    anomalous_tails_capped: int
    alignment_method: str
    estimated_word_count: int
    limitations: list[str]
    corrections: list[TimestampCorrection]

    def to_dict(self) -> dict[str, Any]:
        return {
            "word_count": self.word_count,
            "zero_duration_fixed": self.zero_duration_fixed,
            "overlaps_fixed": self.overlaps_fixed,
            "anomalous_tails_capped": self.anomalous_tails_capped,
            "alignment_method": self.alignment_method,
            "estimated_word_count": self.estimated_word_count,
            "limitations": self.limitations,
            "corrections": [c.to_dict() for c in self.corrections],
        }


def unload_mms_aligner() -> None:
    """Release cached Torch MMS_FA forced alignment model to free host RAM."""
    global _MMS_BUNDLE_CACHE
    with _MMS_LOCK:
        if _MMS_BUNDLE_CACHE is not None:
            _MMS_BUNDLE_CACHE = None
            import gc
            gc.collect()


def _load_mms_aligner() -> tuple[Any, Any, Any, dict[str, int]] | None:
    global _MMS_BUNDLE_CACHE, _MMS_LOAD_ERROR
    if _MMS_BUNDLE_CACHE is not None:
        return _MMS_BUNDLE_CACHE
    if _MMS_LOAD_ERROR is not None:
        return None
    with _MMS_LOCK:
        if _MMS_BUNDLE_CACHE is not None:
            return _MMS_BUNDLE_CACHE
        hw = query_system_hardware()
        avail_commit = hw.get("commit_available_gb")
        if avail_commit is not None and avail_commit < 2.2:
            logger.warning("Skipping MMS_FA forced aligner: low available commit memory (%.2f GB)", avail_commit)
            return None
        try:
            import torch
            import torchaudio

            torch.set_num_threads(min(6, max(1, (os.cpu_count() or 4) // 2)))
            from app.services.model_manager import resolve_model_path

            resolved_torch = resolve_model_path("torch-mms-fa")
            if resolved_torch is not None:
                os.environ["TORCH_HOME"] = str(resolved_torch)
            else:
                os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
            bundle = torchaudio.pipelines.MMS_FA
            model = bundle.get_model()
            model.eval()
            tokenizer = bundle.get_tokenizer()
            aligner = bundle.get_aligner()
            char_dict = bundle.get_dict()
            _MMS_BUNDLE_CACHE = (model, tokenizer, aligner, char_dict)
            return _MMS_BUNDLE_CACHE
        except Exception as exc:
            if not any(k in str(exc).lower() for k in ("memory", "alloc", "1455")):
                _MMS_LOAD_ERROR = str(exc)
            logger.warning("MMS_FA forced aligner unavailable: %s", exc)
            return None


def align_words_acoustically(
    wav_path: Path,
    words: list[WordTiming],
    *,
    language: str | None = None,
) -> tuple[list[WordTiming], str, list[str]]:
    """Run acoustic forced alignment using Meta MMS_FA (20ms frames) over word sequence.

    Works on Devanagari (Marathi/Hindi transiently romanized for MMS Latin emission matching)
    and Roman English while preserving original word strings intact.
    Processes audio in windows of up to ~25s aligned at coarse anchor hints to bound memory.
    """
    if not words:
        return [], "none", []

    loaded = _load_mms_aligner()
    if loaded is None:
        return words, "fallback_original", [_MMS_LOAD_ERROR or "MMS_FA forced aligner unavailable."]

    model, tokenizer, aligner, char_dict = loaded
    try:
        import numpy as np
        import soundfile as sf
        import torch

        samples, sr = sf.read(str(wav_path), dtype="float32")
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1)
        if sr != 16000:
            return words, "fallback_original", [f"Expected 16kHz WAV for forced alignment, got {sr}Hz."]

        total_dur = len(samples) / 16000.0
        # Map each word to MMS-valid lowercase characters cleanly
        mms_tokens: list[str] = []
        valid_indices: list[int] = []
        for idx, w in enumerate(words):
            txt = (w.text or "").strip()
            rom = devanagari_word_to_roman(txt, language=language) if contains_devanagari(txt) else txt
            cleaned = "".join(c for c in rom.lower() if c in char_dict and c != "-")
            if cleaned:
                mms_tokens.append(cleaned)
                valid_indices.append(idx)

        if not valid_indices:
            return words, "fallback_original", ["No alignable phonetic tokens for MMS_FA."]

        out = [
            replace(
                w,
                raw_start=w.raw_start if w.raw_start is not None else w.start,
                raw_end=w.raw_end if w.raw_end is not None else w.end,
            )
            for w in words
        ]

        # Run acoustic emission in bounded 30s slices when total_dur > 45s using existing coarse word boundaries
        # to guarantee tight memory usage and accurate long-audio alignment.
        windows: list[tuple[int, int, float, float]] = []  # (valid_lo, valid_hi, audio_start_s, audio_end_s)
        if total_dur <= 45.0:
            windows.append((0, len(valid_indices), 0.0, total_dur))
        else:
            cursor_v = 0
            while cursor_v < len(valid_indices):
                w0_idx = valid_indices[cursor_v]
                w0_start = max(0.0, out[w0_idx].start - 0.5)
                end_v = cursor_v
                while end_v + 1 < len(valid_indices):
                    nxt_word = out[valid_indices[end_v + 1]]
                    if nxt_word.end - w0_start > 26.0:
                        break
                    end_v += 1
                w_last = out[valid_indices[end_v]]
                a_end = min(total_dur, w_last.end + 0.8)
                if end_v + 1 == len(valid_indices):
                    a_end = total_dur
                windows.append((cursor_v, end_v + 1, w0_start, max(w0_start + 0.5, a_end)))
                cursor_v = end_v + 1

        for v_lo, v_hi, a_start, a_end in windows:
            s_samp = int(round(a_start * 16000))
            e_samp = min(len(samples), int(round(a_end * 16000)))
            seg_arr = samples[s_samp:e_samp]
            if len(seg_arr) < 1600:
                continue
            sub_toks = mms_tokens[v_lo:v_hi]
            try:
                with torch.inference_mode():
                    emission, _ = model(torch.from_numpy(seg_arr).unsqueeze(0))
                    toks = tokenizer(sub_toks)
                    spans = aligner(emission[0], toks)
                ratio = (len(seg_arr) / 16000.0) / max(1, emission.size(1))
                for rel_k, sp in enumerate(spans):
                    if not sp:
                        continue
                    orig_idx = valid_indices[v_lo + rel_k]
                    new_s = round(a_start + sp[0].start * ratio, 3)
                    new_e = round(max(new_s + 0.04, a_start + sp[-1].end * ratio), 3)
                    conf = sum(float(x.score) for x in sp) / max(1, len(sp))
                    w_obj = out[orig_idx]
                    w_obj.raw_start = w_obj.raw_start if w_obj.raw_start is not None else w_obj.start
                    w_obj.raw_end = w_obj.raw_end if w_obj.raw_end is not None else w_obj.end
                    w_obj.start = new_s
                    w_obj.end = new_e
                    w_obj.probability = round(conf, 4)
                    w_obj.source = "mms_forced_align"
                    w_obj.is_estimated = False
            except Exception as win_exc:
                logger.warning("MMS_FA window alignment fallback [%0.1f-%0.1f]: %s", a_start, a_end, win_exc)

        return out, "mms_forced_align", [
            "Aligned acoustically via Meta MMS_FA (20ms frames; CC-BY-NC-4.0 weights) preserving original text."
        ]
    except Exception as exc:
        logger.warning("MMS_FA alignment failed cleanly: %s", exc)
        return words, "fallback_original", [f"Acoustic forced alignment skipped: {exc}"]


def validate_and_repair_word_timings(
    words: Iterable[WordTiming],
    audio_duration: float | None = None,
    alignment_method: str = "whisper_cross_attention_dtw",
    language: str | None = None,
) -> tuple[list[WordTiming], AlignmentReport]:
    """Validate and repair word timestamps with full raw provenance logging."""
    cleaned: list[WordTiming] = []
    for raw in words:
        text = (raw.text or "").strip()
        if not text:
            continue
        orig_s = float(raw.start) if math.isfinite(raw.start) else 0.0
        orig_e = float(raw.end) if math.isfinite(raw.end) else orig_s + 0.1
        start = max(0.0, orig_s)
        end = max(0.0, orig_e)
        cleaned.append(
            replace(
                raw,
                start=start,
                end=end,
                text=text,
                raw_start=raw.raw_start if raw.raw_start is not None else orig_s,
                raw_end=raw.raw_end if raw.raw_end is not None else orig_e,
                is_estimated=raw.is_estimated or (raw.source in ("estimated_segment_only", "segment_unaligned")),
            )
        )

    zero_fixed = 0
    overlaps_fixed = 0
    tails_capped = 0
    corrections: list[TimestampCorrection] = []

    def _record_fix(idx: int, w: WordTiming, before_s: float, before_e: float, reason: str) -> None:
        w.correction_reason = f"{w.correction_reason}; {reason}" if w.correction_reason else reason
        corrections.append(
            TimestampCorrection(
                word_index=idx,
                text=w.text,
                original_start=before_s,
                original_end=before_e,
                corrected_start=w.start,
                corrected_end=w.end,
                reason=reason,
            )
        )

    for idx, word in enumerate(cleaned):
        next_start = cleaned[idx + 1].start if idx + 1 < len(cleaned) else audio_duration
        b_s, b_e = word.start, word.end

        # Cap anomalous trailing stretch on short words (e.g. DTW absorbing trailing silence)
        dur = word.end - word.start
        clean_len = len(word.text.strip(".,?!।\"'"))
        max_plausible = max(1.8, min(3.5, 0.35 + 0.22 * clean_len))
        if dur > max_plausible and clean_len <= 4 and word.source != "segment_unaligned":
            capped_end = word.start + min(1.0, max(0.35, 0.15 * clean_len))
            if next_start is None or capped_end <= next_start:
                word.end = round(capped_end, 3)
                tails_capped += 1
                _record_fix(idx, word, b_s, b_e, "anomalous_trailing_stretch_capped")
                b_s, b_e = word.start, word.end

        # Fix zero-duration or inverted end <= start
        if word.end <= word.start + 0.01:
            min_step = min(0.18, max(0.04, 0.03 * max(1, clean_len)))
            proposed = word.start + min_step
            if next_start is not None and next_start > word.start + 0.02:
                proposed = min(proposed, next_start)
            word.end = round(proposed, 3)
            zero_fixed += 1
            _record_fix(idx, word, b_s, b_e, "zero_or_inverted_duration_fixed")
            b_s, b_e = word.start, word.end

        if audio_duration is not None and audio_duration > 0:
            clamped_s = min(word.start, max(0.0, audio_duration - 0.02))
            clamped_e = min(word.end, audio_duration)
            if clamped_e <= clamped_s:
                clamped_e = min(audio_duration, clamped_s + 0.04)
            if abs(clamped_s - word.start) > 1e-4 or abs(clamped_e - word.end) > 1e-4:
                word.start = round(clamped_s, 3)
                word.end = round(clamped_e, 3)
                _record_fix(idx, word, b_s, b_e, "clamped_to_audio_duration")

    for idx in range(len(cleaned) - 1):
        curr = cleaned[idx]
        nxt = cleaned[idx + 1]
        if curr.end > nxt.start:
            overlaps_fixed += 1
            b_cs, b_ce = curr.start, curr.end
            b_ns, b_ne = nxt.start, nxt.end
            if curr.source == "segment_unaligned" and nxt.source == "segment_unaligned" and abs(curr.start - nxt.start) < 1e-3:
                # Preserve shared segment span explicitly without inventing per-word offsets
                continue
            if nxt.start > curr.start + 0.02:
                curr.end = round(nxt.start, 3)
                _record_fix(idx, curr, b_cs, b_ce, "overlap_trimmed_to_next_start")
            else:
                mid = round((curr.start + nxt.end) / 2.0, 3)
                curr.end = max(curr.start + 0.02, mid)
                nxt.start = curr.end
                if nxt.end <= nxt.start:
                    nxt.end = round(nxt.start + 0.04, 3)
                _record_fix(idx, curr, b_cs, b_ce, "overlap_split_midpoint")
                _record_fix(idx + 1, nxt, b_ns, b_ne, "overlap_split_midpoint")

    limitations: list[str] = []
    if language in ("mr", "hi", "hinglish", "auto", None):
        limitations.append(
            "English-only forced aligners (WhisperX English Wav2Vec2) are not used for Marathi/Hindi/Hinglish."
        )
    if any(w.source == "ctc_frame" for w in cleaned):
        limitations.append(
            "IndicConformer frame timings use quantized Conformer CTC emission steps (40ms frame intervals); refine with MMS_FA for tighter acoustic boundaries."
        )
    if any(w.source == "segment_unaligned" for w in cleaned):
        limitations.append(
            "Words marked 'segment_unaligned' lacked word-level model timestamps and retain segment span without fabricated equal splits."
        )
    if any(w.source == "estimated_segment_only" for w in cleaned):
        limitations.append("Some words carry estimated timings flagged explicitly for review.")

    est_count = sum(1 for w in cleaned if w.is_estimated)
    report = AlignmentReport(
        word_count=len(cleaned),
        zero_duration_fixed=zero_fixed,
        overlaps_fixed=overlaps_fixed,
        anomalous_tails_capped=tails_capped,
        alignment_method=alignment_method,
        estimated_word_count=est_count,
        limitations=limitations,
        corrections=corrections,
    )
    return cleaned, report
