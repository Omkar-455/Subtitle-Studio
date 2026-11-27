from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class WordTiming:
    """Single recognized word with verified start and end timestamps (seconds)."""

    start: float
    end: float
    text: str
    probability: float | None = None
    source: str = "asr"  # "asr" | "ctc" | "estimated_segment_only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "probability": round(float(self.probability), 4) if self.probability is not None else None,
            "source": self.source,
        }


@dataclass
class RawSegment:
    """Raw ASR segment before subtitle cue segmentation."""

    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)
    avg_logprob: float | None = None
    no_speech_prob: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "text": self.text,
            "avg_logprob": round(float(self.avg_logprob), 4) if self.avg_logprob is not None else None,
            "no_speech_prob": round(float(self.no_speech_prob), 4) if self.no_speech_prob is not None else None,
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
    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
        script_mode: str = "native",
        beam_size: int = 5,
        vad_filter: bool = True,
        vad_min_silence_ms: int = 500,
        vad_speech_pad_ms: int = 400,
        chunk_length_sec: int = 0,
        custom_vocab: list[str] | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        """Run speech recognition on a 16kHz mono WAV file."""

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """Return runtime status, model name, device, and compute type."""
