from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_CUDA_DLLS_CONFIGURED = False


def configure_cuda_dll_paths() -> None:
    """Register bundled CTranslate2 / NVIDIA CUDA 12 / cuDNN 9 / cuFFT DLL directories on Windows."""
    global _CUDA_DLLS_CONFIGURED
    if _CUDA_DLLS_CONFIGURED or os.name != "nt":
        return
    _CUDA_DLLS_CONFIGURED = True
    try:
        spec = importlib.util.find_spec("ctranslate2")
        if not spec or not spec.origin:
            return
        ct2_dir = Path(spec.origin).parent
        sp_dir = ct2_dir.parent
        dll_dirs = [ct2_dir]
        nvidia_dir = sp_dir / "nvidia"
        if nvidia_dir.exists():
            dll_dirs.extend(p / "bin" for p in nvidia_dir.iterdir() if (p / "bin").exists())
        existing = [str(d) for d in dll_dirs if d.exists()]
        for d in existing:
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
        if existing:
            cur_path = os.environ.get("PATH", "")
            os.environ["PATH"] = os.pathsep.join(existing) + (os.pathsep + cur_path if cur_path else "")
    except Exception:
        pass


configure_cuda_dll_paths()

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
FRONTEND_DIR = ROOT / "frontend"
PUBLIC_DIR = FRONTEND_DIR / "public"
STATIC_DIR = PUBLIC_DIR / "static"
STORAGE_DIR = ROOT / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
EXPORTS_DIR = STORAGE_DIR / "exports"
CACHE_DIR = STORAGE_DIR / "cache"
MODELS_DIR = STORAGE_DIR / "models"
PROJECTS_DIR = ROOT / "projects"
DB_PATH = STORAGE_DIR / "subtitle_studio.db"
SETTINGS_PATH = STORAGE_DIR / "settings.json"

for _folder in (UPLOADS_DIR, EXPORTS_DIR, CACHE_DIR, MODELS_DIR, PROJECTS_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# Keep newly downloaded Stanza and Torch Hub weights inside project D: storage instead of C: user profile
os.environ.setdefault("STANZA_RESOURCES_DIR", str(MODELS_DIR / "stanza"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))

ALLOWED_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi",
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg",
}

SUPPORTED_LANGUAGES: dict[str, str | None] = {
    "auto": None,
    "marathi": "mr",
    "hindi": "hi",
    "english": "en",
    "marathi_english": "mr",
    "hindi_english": "hi",
    "hinglish": None,
}

# Verified output script modes + mixed-script representations + legacy alias mapping
SUPPORTED_SCRIPT_MODES = (
    "preserve_mixed",
    "native",
    "roman",
    "marathi_native",
    "marathi_roman",
    "marathi_english",
    "marathi_roman_mixed",
    "hindi_native",
    "hindi_roman",
    "hindi_english",
    "english",
    "hinglish",
)

LEGACY_SCRIPT_MODE_ALIASES: dict[str, str] = {
    "roman_hinglish": "hinglish",
    "mixed": "preserve_mixed",
}

LANGUAGE_SCRIPT_OPTIONS: dict[str, list[dict[str, str]]] = {
    "auto": [
        {"value": "preserve_mixed", "label": "Preserve Mixed Language (recommended)", "example": "Keeps Marathi/Hindi in Devanagari and spoken English words in English."},
        {"value": "native", "label": "Native Script", "example": "Outputs detected Indian language in native script."},
        {"value": "roman", "label": "Roman Script", "example": "Transliterates Devanagari speech cleanly into readable Roman script."},
    ],
    "marathi": [
        {"value": "marathi_native", "label": "Native Script", "example": "Standard Marathi Devanagari script."},
        {"value": "marathi_roman", "label": "Roman Script", "example": "Transliterates Marathi Devanagari into Roman Marathi."},
        {"value": "marathi_english", "label": "Marathi + English (Mixed Script)", "example": "आज आपण एक important topic discuss करणार आहोत."},
        {"value": "marathi_roman_mixed", "label": "Roman Marathi + English", "example": "Aaj apan ek important topic discuss karnaar aahot."},
    ],
    "hindi": [
        {"value": "hindi_native", "label": "Native Script", "example": "Standard Hindi Devanagari script."},
        {"value": "hindi_roman", "label": "Roman Script", "example": "Transliterates Hindi Devanagari into Roman Hindi."},
        {"value": "hindi_english", "label": "Hindi + English (Mixed Script)", "example": "आज हम एक important topic discuss करने वाले हैं।"},
        {"value": "hinglish", "label": "Roman Hinglish", "example": "Aaj hum ek important topic discuss karne wale hain."},
    ],
    "marathi_english": [
        {"value": "marathi_english", "label": "Marathi + English (Mixed Script)", "example": "आज आपण एक important topic discuss करणार आहोत."},
        {"value": "marathi_roman_mixed", "label": "Roman Marathi + English", "example": "Aaj apan ek important topic discuss karnaar aahot."},
    ],
    "hindi_english": [
        {"value": "hindi_english", "label": "Hindi + English (Mixed Script)", "example": "आज हम एक important topic discuss करने वाले हैं।"},
        {"value": "hinglish", "label": "Roman Hinglish", "example": "Aaj hum ek important topic discuss karne wale hain."},
    ],
    "hinglish": [
        {"value": "hinglish", "label": "Roman Hinglish", "example": "Aaj hum ek important topic discuss karne wale hain."},
        {"value": "hindi_english", "label": "Hindi + English (Mixed Script)", "example": "आज हम एक important topic discuss करने वाले हैं।"},
    ],
    "english": [
        {"value": "english", "label": "English", "example": "Standard English subtitles."},
    ],
}


def is_valid_script_mode(mode: str | None) -> bool:
    clean = (mode or "").lower().strip()
    return clean in SUPPORTED_SCRIPT_MODES or clean in LEGACY_SCRIPT_MODE_ALIASES


class StudioSettings(BaseModel):
    """Persistent application & pipeline defaults."""

    engine: str = "auto_route"  # "auto_route" | "compare" | "indic_conformer" | "whisper" | "hinglish_apex" | "hinglish_ct2"
    whisper_model: str = Field(default_factory=lambda: os.getenv("WHISPER_MODEL", "large-v3"))
    device: str = Field(default_factory=lambda: os.getenv("WHISPER_DEVICE", "cuda"))
    compute_type: str = Field(
        default_factory=lambda: os.getenv(
            "WHISPER_COMPUTE_TYPE",
            "int8_float16" if os.getenv("WHISPER_DEVICE", "cuda") == "cuda" else "int8",
        )
    )
    beam_size: int = Field(default=2, ge=1, le=10)
    vad_filter: bool = True
    vad_min_silence_ms: int = Field(default=550, ge=100, le=5000)
    vad_speech_pad_ms: int = Field(default=600, ge=0, le=2000)
    chunk_length_sec: int = Field(default=0, ge=0, le=600)
    script_mode: str = "marathi_native"
    audio_enhancement: str = "auto"  # "off" | "auto" | "enhance"
    compare_models: bool = False
    enable_punctuation: bool = True
    enable_forced_alignment: bool = True
    max_words_per_line: int = Field(default=4, ge=1, le=5)
    min_duration_sec: float = Field(default=0.55, ge=0.2, le=3.0)
    max_duration_sec: float = Field(default=4.2, ge=1.0, le=10.0)
    pause_threshold_sec: float = Field(default=0.30, ge=0.1, le=2.0)
    max_chars_per_second: float = Field(default=19.0, ge=8.0, le=40.0)


_LEGACY_REMOVED_SETTING_KEYS = ("preserve_terminology", "custom_vocab", "use_correction")


def load_settings() -> StudioSettings:
    """Load persisted settings from disk, migrating out removed terminology keys cleanly."""
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cleaned = False
                for old_key in _LEGACY_REMOVED_SETTING_KEYS:
                    if old_key in data:
                        data.pop(old_key, None)
                        cleaned = True
                if data.get("script_mode") == "roman_hinglish":
                    data["script_mode"] = "hinglish"
                    cleaned = True
                settings = StudioSettings(**data)
                if cleaned:
                    save_settings(settings)
                return settings
        except Exception:
            pass
    return StudioSettings()


def save_settings(settings: StudioSettings) -> StudioSettings:
    """Persist settings to storage/settings.json."""
    SETTINGS_PATH.write_text(
        json.dumps(settings.model_dump(), indent=2),
        encoding="utf-8",
    )
    return settings


def settings_from_overrides(**overrides: Any) -> StudioSettings:
    """Merge per-request overrides onto persisted settings."""
    base = load_settings().model_dump()
    for key, value in overrides.items():
        if value is not None and key in base:
            base[key] = value
    return StudioSettings(**base)
