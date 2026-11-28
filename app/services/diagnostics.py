from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Any


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live NVIDIA GPU memory and utilization via nvidia-smi."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {"available": False}
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            return {"available": False}
        return {
            "available": True,
            "name": parts[0],
            "memory_used_mb": int(float(parts[1])),
            "memory_total_mb": int(float(parts[2])),
            "memory_free_mb": int(float(parts[3])),
            "utilization_pct": int(float(parts[4])),
        }
    except Exception:
        return {"available": False}


@dataclass
class ProcessingDiagnostics:
    """Genuine per-stage timings and verified device/provider telemetry."""

    audio_duration_sec: float = 0.0
    audio_extract_sec: float = 0.0
    audio_enhance_sec: float = 0.0
    audio_cache_hit: bool = False
    audio_enhancement_applied: str = "none"
    model_load_sec: float = 0.0
    transcribe_sec: float = 0.0
    alignment_sec: float = 0.0
    punctuation_sec: float = 0.0
    segmentation_sec: float = 0.0
    script_sec: float = 0.0
    total_sec: float = 0.0
    engine: str = ""
    model_name: str = ""
    compute_type: str = ""
    device: str = ""
    provider: str = ""
    beam_size: int = 5
    vad_filter: bool = True
    word_count: int = 0
    cue_count: int = 0
    audio_coverage_ratio: float = 0.0
    segmentation_method: str = ""
    punctuation_model: str = ""
    gpu_before: dict[str, Any] = field(default_factory=dict)
    gpu_after: dict[str, Any] = field(default_factory=dict)
    audio_quality: dict[str, Any] = field(default_factory=dict)
    alignment_method: str = ""
    alignment_limitations: list[str] = field(default_factory=list)

    @property
    def realtime_factor(self) -> float | None:
        if self.audio_duration_sec > 0 and self.transcribe_sec > 0:
            return round(self.transcribe_sec / self.audio_duration_sec, 3)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_duration_sec": round(self.audio_duration_sec, 3),
            "audio_extract_sec": round(self.audio_extract_sec, 3),
            "audio_enhance_sec": round(self.audio_enhance_sec, 3),
            "audio_cache_hit": self.audio_cache_hit,
            "audio_enhancement_applied": self.audio_enhancement_applied,
            "model_load_sec": round(self.model_load_sec, 3),
            "transcribe_sec": round(self.transcribe_sec, 3),
            "alignment_sec": round(self.alignment_sec, 3),
            "punctuation_sec": round(self.punctuation_sec, 3),
            "segmentation_sec": round(self.segmentation_sec, 3),
            "script_sec": round(self.script_sec, 3),
            "total_sec": round(self.total_sec, 3),
            "realtime_factor": self.realtime_factor,
            "engine": self.engine,
            "model_name": self.model_name,
            "compute_type": self.compute_type,
            "device": self.device,
            "provider": self.provider,
            "beam_size": self.beam_size,
            "vad_filter": self.vad_filter,
            "word_count": self.word_count,
            "cue_count": self.cue_count,
            "audio_coverage_ratio": round(self.audio_coverage_ratio, 4),
            "segmentation_method": self.segmentation_method,
            "punctuation_model": self.punctuation_model,
            "gpu_before": self.gpu_before,
            "gpu_after": self.gpu_after,
            "audio_quality": self.audio_quality,
            "alignment_method": self.alignment_method,
            "alignment_limitations": self.alignment_limitations,
        }
