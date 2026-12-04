from __future__ import annotations

import gc
import threading
from typing import Any

from app.config import MODELS_DIR, StudioSettings
from app.models.base import ASREngine
from app.models.indic_conformer import IndicConformerEngine
from app.models.whisper_engine import WhisperEngine

HINGLISH_APEX_DIR = MODELS_DIR / "anchor-hinglish-apex-ct2"

ENGINE_CATALOG: list[dict[str, Any]] = [
    {
        "id": "auto_route",
        "name": "Recommended (Language-Routed ASR)",
        "languages": ["auto", "marathi", "hindi", "english", "marathi_english", "hindi_english", "hinglish"],
        "notes": "Routes Marathi -> AI4Bharat IndicConformer ONNX; Marathi+English -> IndicConformer + Whisper mixed-script evidence fusion; Hindi & Hindi+English -> Whisper Large-v3 (HI); Hinglish -> Whisper-Hindi2Hinglish-Apex (CT2); English -> Whisper Large-v3 (EN).",
    },
    {
        "id": "compare",
        "name": "Multi-Model Compare (Evidence-Based)",
        "languages": ["auto", "marathi", "hindi", "english", "marathi_english", "hindi_english", "hinglish"],
        "notes": "Runs two independent models, preserves unaltered raw transcripts, aligns temporally, and flags disagreements without dictionary guesses.",
    },
    {
        "id": "indic_conformer",
        "name": "AI4Bharat IndicConformer (MR / HI ONNX)",
        "languages": ["marathi", "hindi", "marathi_english", "hindi_english"],
        "notes": "MIT-licensed ONNX Conformer CTC tuned on AI4Bharat Indic corpora. Primary Marathi engine; runs fp32 on CUDAExecutionProvider when CUDA is active.",
    },
    {
        "id": "whisper",
        "name": "Whisper Large-v3 (CUDA)",
        "languages": ["auto", "marathi", "hindi", "english", "marathi_english", "hindi_english", "hinglish"],
        "notes": "CTranslate2 Whisper Large-v3 with initial_prompt=None, overlapping chunk recovery, and energy-backed VAD retry.",
    },
    {
        "id": "hinglish_apex",
        "name": "Oriserve Whisper-Hindi2Hinglish-Apex (CT2)",
        "languages": ["hinglish", "hindi", "hindi_english", "english"],
        "notes": "Whisper-Large-v3-Turbo fine-tuned on ~550-700h noisy Hinglish & Indian-accented speech; faster and more accurate than legacy Swift-CT2.",
    },
    {
        "id": "hinglish_ct2",
        "name": "Whisper-Hindi2Hinglish-Swift (CT2 Legacy)",
        "languages": ["hinglish", "hindi", "hindi_english", "english"],
        "notes": "Lightweight Whisper-base Hinglish baseline model kept for comparison.",
    },
]


def resolve_primary_engine_id(engine_id: str, language: str) -> str:
    """Resolve explicit language routing without allowing auto-detection to override explicit languages."""
    if engine_id != "auto_route":
        return engine_id
    lang = (language or "auto").lower().strip()
    if lang in ("marathi", "mr", "marathi_english"):
        return "indic_conformer"
    if lang in ("hindi", "hi", "hindi_english", "english", "en"):
        return "whisper"
    if lang == "hinglish":
        return "hinglish_apex"
    return "whisper"


def resolve_settings_for_runtime(settings: StudioSettings) -> tuple[StudioSettings, dict[str, Any]]:
    """Resolve adaptive hardware-verified device/quantization/threads without silently downgrading ASR models."""
    from app.services.hardware import resolve_runtime_profile

    profile_info = resolve_runtime_profile(settings.performance_profile)
    updates: dict[str, Any] = {}
    req_dev = (settings.device or "auto").lower().strip()
    if req_dev == "auto" or (req_dev == "cuda" and profile_info["whisper_device"] != "cuda"):
        updates["device"] = profile_info["whisper_device"]
    if (settings.compute_type or "auto").lower().strip() == "auto" or (
        updates.get("device", settings.device) == "cpu" and "float16" in settings.compute_type
    ):
        updates["compute_type"] = profile_info["whisper_compute_type"]
    if settings.cpu_threads <= 0:
        updates["cpu_threads"] = int(profile_info["cpu_threads"])
    resolved = settings.model_copy(update=updates) if updates else settings
    return resolved, profile_info


class EngineRegistry:
    """Thread-safe singleton cache preventing repeated loads while protecting 4GB VRAM and 15GB RAM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._whisper_cache: dict[tuple[str, str, str], WhisperEngine] = {}
        self._indic: IndicConformerEngine | None = None

    def _evict_all_except(self, keep_whisper_key: tuple[str, str, str] | None = None, keep_indic: bool = False) -> None:
        changed = False
        to_remove = [k for k in self._whisper_cache if k != keep_whisper_key]
        for k in to_remove:
            self._whisper_cache[k].unload()
            del self._whisper_cache[k]
            changed = True
        if not keep_indic and self._indic is not None and self._indic.is_loaded():
            self._indic.unload()
            changed = True
        # Also release heavy auxiliary CPU/GPU caches (MMS_FA, Stanza, pcs_47lang) before CT2 MKL allocations
        if keep_whisper_key is not None or changed:
            try:
                from app.services.alignment import unload_mms_aligner
                from app.services.punctuation import unload_punctuation_model
                from app.services.segmentation import unload_stanza_pipelines

                unload_mms_aligner()
                unload_stanza_pipelines()
                if keep_whisper_key is not None:
                    unload_punctuation_model()
            except Exception:
                pass
            gc.collect()

    def get_engine(self, settings: StudioSettings) -> ASREngine:
        resolved, profile_info = resolve_settings_for_runtime(settings)
        engine_id = resolved.engine

        if engine_id == "indic_conformer":
            indic_dev = profile_info.get("indic_device", resolved.device) if (settings.device or "auto").lower() in ("auto", "cuda") else settings.device
            with self._lock:
                self._evict_all_except(keep_whisper_key=None, keep_indic=True)
                if self._indic is None or self._indic.requested_device != indic_dev:
                    self._indic = IndicConformerEngine(
                        device=indic_dev,
                        quantization=None,
                        cpu_threads=resolved.cpu_threads,
                    )
                return self._indic

        if engine_id == "hinglish_apex":
            model_ref = str(HINGLISH_APEX_DIR) if (HINGLISH_APEX_DIR / "model.bin").exists() else "abhayhadez/anchor-hinglish-apex-ct2"
            if model_ref.startswith("abhayhadez/"):
                try:
                    from app.services.model_manager import resolve_model_path

                    reg_apex = resolve_model_path("anchor-hinglish-apex-ct2")
                    if reg_apex is not None:
                        model_ref = str(reg_apex)
                except Exception:
                    pass
            key = (model_ref, resolved.device, resolved.compute_type)
            with self._lock:
                if key not in self._whisper_cache:
                    self._evict_all_except(keep_whisper_key=key, keep_indic=False)
                    self._whisper_cache[key] = WhisperEngine(
                        engine_id="hinglish_apex",
                        display_name="Whisper-Hindi2Hinglish-Apex (CT2)",
                        model_size=model_ref,
                        device=resolved.device,
                        compute_type=resolved.compute_type,
                        forced_language_code="en",
                        cpu_threads=resolved.cpu_threads,
                    )
                return self._whisper_cache[key]

        if engine_id == "hinglish_ct2":
            key = ("MSpider3/whisper-hindi2hinglish-swift-ct2", resolved.device, resolved.compute_type)
            with self._lock:
                if key not in self._whisper_cache:
                    self._evict_all_except(keep_whisper_key=key, keep_indic=False)
                    self._whisper_cache[key] = WhisperEngine(
                        engine_id="hinglish_ct2",
                        display_name="Whisper-Hindi2Hinglish-Swift (CT2)",
                        model_size="MSpider3/whisper-hindi2hinglish-swift-ct2",
                        device=resolved.device,
                        compute_type=resolved.compute_type,
                        forced_language_code="en",
                        cpu_threads=resolved.cpu_threads,
                    )
                return self._whisper_cache[key]

        whisper_ref = resolved.whisper_model
        if whisper_ref == "large-v3":
            try:
                from app.services.model_manager import resolve_model_path

                reg_wh = resolve_model_path("whisper-large-v3")
                if reg_wh is not None:
                    whisper_ref = str(reg_wh)
            except Exception:
                pass
        key = (whisper_ref, resolved.device, resolved.compute_type)
        with self._lock:
            if key not in self._whisper_cache:
                self._evict_all_except(keep_whisper_key=key, keep_indic=False)
                self._whisper_cache[key] = WhisperEngine(
                    engine_id="whisper",
                    display_name=f"Whisper {resolved.whisper_model}",
                    model_size=whisper_ref,
                    device=resolved.device,
                    compute_type=resolved.compute_type,
                    cpu_threads=resolved.cpu_threads,
                )
            return self._whisper_cache[key]

    def unload_all(self) -> None:
        """Unload all active ASR engines and heavy auxiliary NLP caches."""
        with self._lock:
            self._evict_all_except(keep_whisper_key=None, keep_indic=False)

    def status(self) -> dict[str, Any]:
        with self._lock:
            loaded_whisper = [eng.info() for eng in self._whisper_cache.values() if eng.is_loaded()]
            indic_info = self._indic.info() if self._indic and self._indic.is_loaded() else None
            return {
                "loaded_models": loaded_whisper + ([indic_info] if indic_info else []),
                "catalog": ENGINE_CATALOG,
            }


REGISTRY = EngineRegistry()
