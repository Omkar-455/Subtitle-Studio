from __future__ import annotations

import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import onnx_asr
import onnxruntime as ort

from app.models.base import ASREngine, ProgressCallback, RawSegment, TranscriptionResult, WordTiming
from app.services.audio import split_wav_into_chunks, wav_duration

# Ungated MIT-licensed ONNX exports of AI4Bharat IndicConformer Hybrid CTC/RNNT Large
INDIC_CONFORMER_REPOS: dict[str, str] = {
    "marathi": "OpenVoiceOS/ai4bharat-indicconformer-mr-onnx",
    "mr": "OpenVoiceOS/ai4bharat-indicconformer-mr-onnx",
    "hindi": "OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
    "hi": "OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
}


def ctc_tokens_to_words(
    tokens: list[str],
    timestamps: list[float],
    offset_sec: float = 0.0,
    chunk_duration: float | None = None,
) -> list[WordTiming]:
    """Group subword CTC tokens + frame timestamps into word-level timings.

    IndicConformer SentencePiece vocab marks word boundaries via leading spaces (' ')
    or SentencePiece underscore ('▁').
    """
    if not tokens or not timestamps:
        return []

    word_groups: list[tuple[str, float, float]] = []
    cur_chars: list[str] = []
    cur_start: float | None = None
    cur_last: float | None = None

    for tok, ts in zip(tokens, timestamps):
        if not tok:
            continue
        t_val = float(ts) + offset_sec
        starts_new_word = tok.startswith(" ") or tok.startswith("▁")
        clean_tok = tok.lstrip(" ▁")

        if starts_new_word and cur_chars:
            word_text = "".join(cur_chars).strip()
            if word_text and cur_start is not None and cur_last is not None:
                word_groups.append((word_text, cur_start, cur_last))
            cur_chars = []
            cur_start = None
            cur_last = None

        if not clean_tok:
            continue

        if cur_start is None:
            cur_start = t_val
        cur_chars.append(clean_tok)
        cur_last = t_val

    if cur_chars and cur_start is not None and cur_last is not None:
        word_text = "".join(cur_chars).strip()
        if word_text:
            word_groups.append((word_text, cur_start, cur_last))

    words: list[WordTiming] = []
    max_end = (offset_sec + chunk_duration) if chunk_duration else None
    for idx, (text, start, last_tok_ts) in enumerate(word_groups):
        next_start = word_groups[idx + 1][1] if idx + 1 < len(word_groups) else max_end
        # CTC emits token timestamps at peak frame; extend naturally up to next word or +0.25s.
        est_end = max(start + 0.08, last_tok_ts + 0.14)
        if next_start is not None:
            end = min(est_end, max(start + 0.05, next_start - 0.01))
        else:
            end = est_end
        words.append(
            WordTiming(
                start=round(start, 3),
                end=round(end, 3),
                text=text,
                source="ctc",
            )
        )
    return words


class IndicConformerEngine(ASREngine):
    """AI4Bharat IndicConformer ONNX engine (Marathi & Hindi) with CTC token timestamps."""

    engine_id = "indic_conformer"
    display_name = "AI4Bharat IndicConformer (ONNX)"

    def __init__(self, *, quantization: str = "int8") -> None:
        self.quantization = quantization
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self._provider: str = "CPUExecutionProvider"

    def _select_provider(self) -> list[str]:
        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            self._provider = "CUDAExecutionProvider"
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._provider = "CPUExecutionProvider"
        return ["CPUExecutionProvider"]

    def is_loaded(self, language: str | None = None) -> bool:
        if language:
            return language in self._models
        return bool(self._models)

    def unload(self) -> None:
        with self._lock:
            self._models.clear()

    def load_for_language(self, language: str) -> tuple[Any, float]:
        repo = INDIC_CONFORMER_REPOS.get(language)
        if not repo:
            raise RuntimeError(
                f"AI4Bharat IndicConformer ONNX supports Marathi ('marathi') and Hindi ('hindi') only, not '{language}'."
            )
        with self._lock:
            if repo in self._models:
                return self._models[repo], 0.0

            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            t0 = time.perf_counter()
            providers = self._select_provider()
            quant = self.quantization if self.quantization in ("int8", None) else None
            adapter = onnx_asr.load_model(repo, quantization=quant, providers=providers)
            ts_adapter = adapter.with_timestamps()
            self._models[repo] = ts_adapter
            return ts_adapter, time.perf_counter() - t0

    def load(self) -> float:
        _, dt = self.load_for_language("marathi")
        return dt

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "marathi",
        script_mode: str = "native",
        beam_size: int = 5,
        vad_filter: bool = True,
        vad_min_silence_ms: int = 500,
        vad_speech_pad_ms: int = 400,
        chunk_length_sec: int = 0,
        custom_vocab: list[str] | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        repo = INDIC_CONFORMER_REPOS.get(language)
        if not repo:
            raise RuntimeError(
                f"IndicConformer engine supports 'marathi' and 'hindi'. Got '{language}'. "
                "Use Whisper Large-v3 for English, Hinglish, or Auto-Detect."
            )

        ts_model, load_sec = self.load_for_language(language)
        total_duration = wav_duration(audio_path)

        # Conformer attention scales quadratically; process recordings >45s in 30s chunks safely.
        effective_chunk = chunk_length_sec if chunk_length_sec > 0 else (30 if total_duration > 48 else 0)

        all_words: list[WordTiming] = []
        raw_segments: list[RawSegment] = []

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="indic_chunks_") as tmp_dir:
            chunks = split_wav_into_chunks(
                audio_path,
                total_duration=total_duration,
                chunk_length_sec=effective_chunk,
                work_dir=Path(tmp_dir),
            )
            for idx, chunk in enumerate(chunks):
                if progress_cb:
                    pct = 25.0 + 60.0 * (idx / max(1, len(chunks)))
                    progress_cb(pct, f"Running IndicConformer CTC ({idx + 1}/{len(chunks)})")

                res = ts_model.recognize(str(chunk.path))
                chunk_words = ctc_tokens_to_words(
                    list(res.tokens),
                    list(res.timestamps),
                    offset_sec=chunk.offset_sec,
                    chunk_duration=chunk.duration_sec,
                )
                all_words.extend(chunk_words)
                chunk_text = (res.text or "").strip()
                if chunk_text:
                    raw_segments.append(
                        RawSegment(
                            start=round(chunk.offset_sec, 3),
                            end=round(chunk.offset_sec + chunk.duration_sec, 3),
                            text=chunk_text,
                            words=chunk_words,
                        )
                    )

        transcribe_sec = time.perf_counter() - t0
        raw_text = " ".join(s.text for s in raw_segments if s.text).strip()
        lang_code = "mr" if language in ("marathi", "mr") else "hi"

        return TranscriptionResult(
            engine=self.engine_id,
            model_name=f"{repo} ({self.quantization or 'fp32'})",
            device="cuda" if "CUDA" in self._provider else "cpu",
            compute_type=self.quantization or "fp32",
            language=lang_code,
            language_probability=1.0,
            duration=total_duration,
            raw_text=raw_text,
            segments=raw_segments,
            words=all_words,
            alignment_method="indic_conformer_ctc_frames",
            alignment_limitations=[
                "IndicConformer outputs native Devanagari only (English loanwords are transliterated phonetically) and emits no punctuation.",
                f"ONNX Runtime provider active: {self._provider}.",
            ],
            model_load_sec=load_sec,
            transcribe_sec=transcribe_sec,
            metadata={"repo": repo, "onnx_provider": self._provider},
        )

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.engine_id,
            "display_name": self.display_name,
            "model_name": "ai4bharat/indicconformer-onnx (mr/hi)",
            "device": "cuda" if "CUDA" in self._provider else "cpu",
            "compute_type": self.quantization or "fp32",
            "loaded": self.is_loaded(),
        }
