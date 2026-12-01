from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class WordTiming:
    """Single recognized word with verified timestamps and provenance."""

    start: float
    end: float
    text: str
    probability: float | None = None
    source: str = "asr"  # "asr" | "ctc_frame" | "mms_forced_align" | "segment_unaligned" | "user_edited"
    raw_start: float | None = None
    raw_end: float | None = None
    correction_reason: str | None = None
    is_estimated: bool = False
    spoken_language: str | None = None
    output_script: str | None = None
    raw_text: str | None = None
    source_model: str | None = None
    review_status: str = "verified"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "probability": round(float(self.probability), 4) if self.probability is not None else None,
            "source": self.source,
            "is_estimated": bool(self.is_estimated),
            "review_status": self.review_status,
        }
        if self.raw_start is not None:
            payload["raw_start"] = round(float(self.raw_start), 3)
        if self.raw_end is not None:
            payload["raw_end"] = round(float(self.raw_end), 3)
        if self.correction_reason:
            payload["correction_reason"] = self.correction_reason
        if self.spoken_language:
            payload["spoken_language"] = self.spoken_language
        if self.output_script:
            payload["output_script"] = self.output_script
        if self.raw_text is not None:
            payload["raw_text"] = self.raw_text
        if self.source_model:
            payload["source_model"] = self.source_model
        return payload


@dataclass
class RawSegment:
    """Raw ASR segment before subtitle cue segmentation."""

    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    word_timing_available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "avg_logprob": round(float(self.avg_logprob), 4) if self.avg_logprob is not None else None,
            "no_speech_prob": round(float(self.no_speech_prob), 4) if self.no_speech_prob is not None else None,
            "word_timing_available": self.word_timing_available,
        }


@dataclass
class TranscriptionResult:
    """Structured output returned by any ASR engine adapter."""

    engine: str
    model_name: str
    device: str
    compute_type: str
    language: str | None
    language_probability: float
    duration: float
    raw_text: str
    segments: list[RawSegment] = field(default_factory=list)
    words: list[WordTiming] = field(default_factory=list)
    alignment_method: str = "whisper_cross_attention_dtw"
    alignment_limitations: list[str] = field(default_factory=list)
    model_load_sec: float = 0.0
    transcribe_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "model_name": self.model_name,
            "device": self.device,
            "compute_type": self.compute_type,
            "language": self.language,
            "language_probability": round(float(self.language_probability), 4),
            "duration": round(float(self.duration), 3),
            "raw_text": self.raw_text,
            "alignment_method": self.alignment_method,
            "alignment_limitations": self.alignment_limitations,
            "raw_segments": [s.to_dict() for s in self.segments],
            "words": [w.to_dict() for w in self.words],
            "metadata": self.metadata,
        }


ProgressCallback = Callable[[float, str], None]


class ASREngine(ABC):
    """Modular base class for speech recognition engines."""

    engine_id: str = "base"
    display_name: str = "Base ASR"

    @abstractmethod
    def load(self) -> float:
        """Load model weights if not already cached. Returns load duration in seconds."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether weights are currently resident in memory."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights from memory/VRAM."""

    @abstractmethod
    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
        script_mode: str = "marathi_native",
        beam_size: int = 5,
        vad_filter: bool = True,
        vad_min_silence_ms: int = 550,
        vad_speech_pad_ms: int = 600,
        chunk_length_sec: int = 0,
        progress_cb: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        """Run speech recognition and return structured words, segments, and diagnostics."""

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """Return model metadata and load status."""
