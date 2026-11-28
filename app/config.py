from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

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
    "hinglish": None,
}

# Verified 6 output script choices (plus legacy alias mapping handled in script_processor.py)
SUPPORTED_SCRIPT_MODES = (
    "marathi_native",
    "marathi_roman",
    "hindi_native",
    "hindi_roman",
    "english",
    "hinglish",
)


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
    beam_size: int = Field(default=5, ge=1, le=10)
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
