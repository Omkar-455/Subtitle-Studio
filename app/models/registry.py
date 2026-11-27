from __future__ import annotations

import gc
import threading
from typing import Any

from app.config import StudioSettings
from app.models.base import ASREngine
from app.models.indic_conformer import IndicConformerEngine
from app.models.whisper_engine import WhisperEngine

ENGINE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "compare",
        "name": "Dual-Model Compare & Mixed-Script (MR / HI / Hinglish)",
        "languages": ["auto", "marathi", "hindi", "hinglish"],
        "notes": "Marathi pairs AI4Bharat + Whisper Large-v3; Hindi & Hinglish pair Whisper Large-v3 (HI backbone) + Hinglish-Swift-CT2, preserving both raw transcripts, flagging disagreements, and keeping English terms in Roman script.",
    },
    {
        "id": "whisper",
        "name": "Whisper Large-v3 (GPU)",
        "languages": ["auto", "marathi", "hindi", "english", "hinglish"],
        "notes": "Multilingual GPU engine with language-aware code-switching prompts and tail recovery; preserves English in Roman script and outputs punctuation.",
    },
    {
        "id": "indic_conformer",
        "name": "AI4Bharat IndicConformer (MR/HI)",
        "languages": ["marathi", "hindi"],
        "notes": "MIT-licensed ONNX Conformer CTC. Highest Marathi/Hindi Devanagari accuracy & fast CTC timestamps; outputs Devanagari unless mixed-script terminology normalization is enabled.",
    },
    {
        "id": "hinglish_ct2",
        "name": "Whisper-Hindi2Hinglish-Swift (CT2)",
        "languages": ["hinglish", "hindi", "english"],
        "notes": "Apache-2.0 Roman Hinglish model (Whisper-base fine-tune by Oriserve). Fast for Hindi-English Roman Hinglish; not recommended for Marathi.",
    },
]


class EngineRegistry:
    """Thread-safe singleton cache for loaded ASR engines to prevent weight reloads and VRAM collisions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._whisper_cache: dict[tuple[str, str, str], WhisperEngine] = {}
        self._indic: IndicConformerEngine | None = None

    def get_engine(self, settings: StudioSettings) -> ASREngine:
        engine_id = settings.engine

        if engine_id == "indic_conformer":
            with self._lock:
                if self._indic is None:
                    self._indic = IndicConformerEngine(quantization="int8")
                return self._indic

        if engine_id == "hinglish_ct2":
            key = ("MSpider3/whisper-hindi2hinglish-swift-ct2", settings.device, settings.compute_type)
            with self._lock:
                if key not in self._whisper_cache:
                    self._evict_other_cuda_models(keep_key=key)
                    self._whisper_cache[key] = WhisperEngine(
                        engine_id="hinglish_ct2",
                        display_name="Whisper-Hindi2Hinglish-Swift (CT2)",
                        model_size="MSpider3/whisper-hindi2hinglish-swift-ct2",
                        device=settings.device,
                        compute_type=settings.compute_type,
                        use_batched=False,
                        batch_size=4,
                        forced_language_code="en",  # Per model card: "en" emits Roman Hinglish; "hi" falls back to Devanagari
                    )
                return self._whisper_cache[key]

        # Default: faster-whisper (e.g. large-v3, medium, etc.)
        key = (settings.whisper_model, settings.device, settings.compute_type)
        with self._lock:
            if key not in self._whisper_cache:
                self._evict_other_cuda_models(keep_key=key)
                self._whisper_cache[key] = WhisperEngine(
                    engine_id="whisper",
                    display_name=f"Whisper {settings.whisper_model}",
                    model_size=settings.whisper_model,
                    device=settings.device,
                    compute_type=settings.compute_type,
                    use_batched=False,
                    batch_size=4,
                )
            return self._whisper_cache[key]

    def _evict_other_cuda_models(self, keep_key: tuple[str, str, str]) -> None:
        """Free previous Whisper CUDA model before loading another to protect 4GB VRAM."""
        to_remove = [k for k in self._whisper_cache if k != keep_key]
        for k in to_remove:
            self._whisper_cache[k].unload()
            del self._whisper_cache[k]
        if to_remove:
            gc.collect()

    def status(self) -> dict[str, Any]:
        with self._lock:
            loaded_whisper = [eng.info() for eng in self._whisper_cache.values() if eng.is_loaded()]
            indic_info = self._indic.info() if self._indic and self._indic.is_loaded() else None
            return {
                "loaded_models": loaded_whisper + ([indic_info] if indic_info else []),
                "catalog": ENGINE_CATALOG,
            }


REGISTRY = EngineRegistry()
