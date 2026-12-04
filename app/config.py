from __future__ import annotations

import importlib.util
import json
import os
import sys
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
        # Desktop external / system CUDA 12 lookup (lets slim NSIS installer pick up local/AppData CUDA DLLs automatically)
        env_data = os.getenv("SUBTITLE_STUDIO_DATA_DIR")
        cuda_rt_candidates = []
        if env_data:
            cuda_rt_candidates.append(Path(env_data).expanduser() / "cuda_runtime")
        if os.name == "nt":
            local_app = os.getenv("LOCALAPPDATA")
            if local_app:
                cuda_rt_candidates.append(Path(local_app) / "Subtitle Studio" / "cuda_runtime")
        for rt_dir in cuda_rt_candidates:
            if rt_dir.exists():
                dll_dirs.append(rt_dir)
                dll_dirs.extend(p / "bin" for p in rt_dir.iterdir() if p.is_dir() and (p / "bin").exists())
        cuda_path = os.getenv("CUDA_PATH")
        if cuda_path:
            dll_dirs.append(Path(cuda_path) / "bin")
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


def configure_ct2_memory_safety() -> str | None:
    """Disable CTranslate2 MKL packing before DLL init when Windows RAM or pagefile commit is tight.

    CTranslate2 caches CT2_USE_MKL on first import; setting CT2_USE_MKL=0 cuts CPU int8
    Whisper large-v3 commit from ~8.4 GB to ~3.9 GB without affecting CUDA execution.
    """
    if "CT2_USE_MKL" in os.environ:
        return os.environ["CT2_USE_MKL"]
    if os.name != "nt":
        return None
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            ram_total_gb = ms.ullTotalPhys / (1024**3)
            commit_avail_gb = ms.ullAvailPageFile / (1024**3)
            if ram_total_gb < 24.0 or commit_avail_gb < 12.0 or os.getenv("SUBTITLE_STUDIO_DESKTOP") == "1":
                os.environ["CT2_USE_MKL"] = "0"
                return "0"
    except Exception:
        pass
    return os.environ.get("CT2_USE_MKL")


configure_cuda_dll_paths()
configure_ct2_memory_safety()

ROOT = Path(__file__).resolve().parents[1]
_BUNDLED_ROOT = Path(getattr(sys, "_MEIPASS", ROOT))
APP_DIR = ROOT / "app" if (ROOT / "app").exists() else (_BUNDLED_ROOT / "app")
FRONTEND_DIR = ROOT / "frontend" if (ROOT / "frontend").exists() else (_BUNDLED_ROOT / "frontend")
_ENV_PUBLIC_DIR = os.getenv("SUBTITLE_STUDIO_PUBLIC_DIR")
PUBLIC_DIR = Path(_ENV_PUBLIC_DIR) if _ENV_PUBLIC_DIR else (FRONTEND_DIR / "public")
STATIC_DIR = PUBLIC_DIR / "static"


def resolve_default_data_dir() -> tuple[Path, bool]:
    """Return (data_dir, is_desktop_isolated_dir). Keeps repo dev storage intact unless desktop mode is active."""
    env_dir = os.getenv("SUBTITLE_STUDIO_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve(), True
    is_desktop = bool(getattr(sys, "frozen", False)) or os.getenv("SUBTITLE_STUDIO_DESKTOP") == "1"
    if not is_desktop:
        return ROOT, False
    if sys.platform == "win32":
        base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "Subtitle Studio", True
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Subtitle Studio", True
    base = Path(os.getenv("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    return base / "subtitle-studio", True


DATA_DIR, IS_DESKTOP_MODE = resolve_default_data_dir()
STORAGE_DIR = DATA_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
EXPORTS_DIR = STORAGE_DIR / "exports"
CACHE_DIR = STORAGE_DIR / "cache"
LOGS_DIR = STORAGE_DIR / "logs"
PATHS_CONFIG_PATH = STORAGE_DIR / "paths.json"


def load_custom_paths() -> dict[str, str]:
    """Read optional persisted directory overrides (models_dir, projects_dir) cleanly."""
    if not PATHS_CONFIG_PATH.exists():
        return {}
    try:
        raw = json.loads(PATHS_CONFIG_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def save_custom_paths(*, models_dir: str | None = None, projects_dir: str | None = None) -> dict[str, str]:
    """Persist verified custom directory overrides without overwriting unrelated keys."""
    PATHS_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cur = load_custom_paths()
    if models_dir is not None:
        if models_dir:
            cur["models_dir"] = str(Path(models_dir).expanduser().resolve())
        else:
            cur.pop("models_dir", None)
    if projects_dir is not None:
        if projects_dir:
            cur["projects_dir"] = str(Path(projects_dir).expanduser().resolve())
        else:
            cur.pop("projects_dir", None)
    PATHS_CONFIG_PATH.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    return cur


def _resolve_configurable_dir(env_key: str, cfg_key: str, default_dir: Path) -> Path:
    env_val = os.getenv(env_key)
    raw = env_val or load_custom_paths().get(cfg_key)
    if raw:
        try:
            cand = Path(raw).expanduser().resolve()
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            pass
    default_dir.mkdir(parents=True, exist_ok=True)
    return default_dir


MODELS_DIR = _resolve_configurable_dir("SUBTITLE_STUDIO_MODELS_DIR", "models_dir", STORAGE_DIR / "models")
PROJECTS_DIR = _resolve_configurable_dir("SUBTITLE_STUDIO_PROJECTS_DIR", "projects_dir", DATA_DIR / "projects")
DB_PATH = STORAGE_DIR / "subtitle_studio.db"
SETTINGS_PATH = STORAGE_DIR / "settings.json"
MODEL_REGISTRY_PATH = MODELS_DIR / "model_registry.json"

for _folder in (UPLOADS_DIR, EXPORTS_DIR, CACHE_DIR, LOGS_DIR, MODELS_DIR, PROJECTS_DIR):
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
    performance_profile: str = "best_quality"  # "best_quality" | "balanced" | "compatibility"
    whisper_model: str = Field(default_factory=lambda: os.getenv("WHISPER_MODEL", "large-v3"))
    device: str = Field(default_factory=lambda: os.getenv("WHISPER_DEVICE", "auto"))
    compute_type: str = Field(default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "auto"))
    cpu_threads: int = Field(default=0, ge=0, le=64)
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
