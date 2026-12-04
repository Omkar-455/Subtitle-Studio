from __future__ import annotations

import hmac
import json
import os
import shutil
import sqlite3
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Windows environment bootstrap: FFmpeg PATH, NVIDIA CUDA 12 DLLs, and reliable HF downloads.
if sys.platform == "win32":
    if not shutil.which("ffmpeg"):
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
                u_path, _ = winreg.QueryValueEx(key, "Path")
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment") as key:
                m_path, _ = winreg.QueryValueEx(key, "Path")
            os.environ["PATH"] = f"{u_path};{m_path};{os.environ.get('PATH', '')}"
        except Exception:
            pass

    import site
    for pkg in site.getsitepackages():
        for dname in ("ctranslate2", "nvidia"):
            target_path = Path(pkg) / dname
            if target_path.exists():
                try:
                    os.add_dll_directory(str(target_path))
                except Exception:
                    pass
                os.environ["PATH"] = f"{target_path};{os.environ.get('PATH', '')}"
                for sub in ("bin", "lib"):
                    for dll_dir in target_path.glob(f"*/{sub}"):
                        if dll_dir.is_dir():
                            try:
                                os.add_dll_directory(str(dll_dir))
                            except Exception:
                                pass
                            os.environ["PATH"] = f"{dll_dir};{os.environ.get('PATH', '')}"

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# Compatibility patch for PyAV >= 19 where metadata_errors was removed from av.open()
try:
    import av
    _orig_av_open = av.open

    def _safe_av_open(*args: Any, **kwargs: Any) -> Any:
        if "metadata_errors" in kwargs:
            try:
                return _orig_av_open(*args, **kwargs)
            except TypeError:
                kwargs.pop("metadata_errors", None)
                return _orig_av_open(*args, **kwargs)
        return _orig_av_open(*args, **kwargs)

    av.open = _safe_av_open
except Exception:
    pass

import ctranslate2
import numpy as np
import onnxruntime as ort
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    ALLOWED_EXTENSIONS,
    DB_PATH,
    EXPORTS_DIR,
    IS_DESKTOP_MODE,
    LANGUAGE_SCRIPT_OPTIONS,
    PUBLIC_DIR,
    STATIC_DIR,
    STORAGE_DIR,
    SUPPORTED_LANGUAGES,
    SUPPORTED_SCRIPT_MODES,
    UPLOADS_DIR,
    StudioSettings,
    is_valid_script_mode,
    load_settings,
    save_settings,
    settings_from_overrides,
)
from app.models.base import WordTiming
from app.models.registry import ENGINE_CATALOG, REGISTRY, resolve_primary_engine_id, resolve_settings_for_runtime
from app.services.alignment import align_words_acoustically, unload_mms_aligner, validate_and_repair_word_timings
from app.services.audio import cleanup_cache, enhance_audio_wav, extract_mono_wav
from app.services.comparison import compare_and_merge_candidates
from app.services.diagnostics import ProcessingDiagnostics, query_gpu_telemetry, query_system_hardware
from app.services.exporter import make_ass, make_srt, make_vtt
from app.services.hardware import PERFORMANCE_PROFILES, detect_hardware, resolve_runtime_profile
from app.services.model_manager import (
    cancel_download_job,
    discover_and_register_models,
    get_download_job,
    get_onboarding_status,
    import_models_from_folder,
    set_onboarding_completed,
    start_pack_download,
)
from app.services.projects import (
    ProjectDeletionError,
    create_project,
    delete_project,
    export_project_file,
    get_or_create_thumbnail,
    get_project_download_path,
    get_project_media_path,
    list_projects,
    open_project,
    reconcile_projects,
    rename_project,
    save_project_edits,
    save_project_transcription_result,
)
from app.services.punctuation import restore_punctuation_on_words, unload_punctuation_model
from app.services.script_processor import apply_script_and_correction, resolve_script_mode
from app.services.segmentation import SegmentationConfig, segment_words_into_cues_with_info, unload_stanza_pipelines
from app.services.storage_manager import (
    cleanup_temp_artifacts,
    get_storage_report,
    migrate_legacy_projects_if_needed,
    recover_interrupted_jobs,
    relocate_data_directory,
    run_db_migrations,
)

JOBS_DIR = STORAGE_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)


def _startup_initialize() -> None:
    run_db_migrations(DB_PATH)
    if IS_DESKTOP_MODE:
        try:
            migrate_legacy_projects_if_needed()
        except Exception:
            pass
    reconcile_projects()
    recover_interrupted_jobs(JOBS_DIR)
    cleanup_temp_artifacts(STORAGE_DIR, max_age_hours=24.0)

    def _bg_scan() -> None:
        try:
            discover_and_register_models(compute_sha256=False)
        except Exception:
            pass

    threading.Thread(target=_bg_scan, name="model-cache-prescan", daemon=True).start()


_startup_initialize()

VERCEL_PRODUCTION_ORIGIN = "https://subtitle-studio-sepia.vercel.app"
TAURI_ALLOWED_ORIGINS = {
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
}
ALLOWED_CORS_ORIGINS = [
    VERCEL_PRODUCTION_ORIGIN,
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    *sorted(TAURI_ALLOWED_ORIGINS),
]
ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
_STATE_CHANGING_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def _active_auth_token() -> str:
    return (os.getenv("SUBTITLE_STUDIO_AUTH_TOKEN") or "").strip()


def _is_trusted_desktop_origin(origin: str) -> bool:
    low = origin.strip().lower()
    if low in TAURI_ALLOWED_ORIGINS:
        return True
    if low.startswith(("http://127.0.0.1:", "http://localhost:", "http://[::1]:")):
        return True
    return low in ("http://127.0.0.1", "http://localhost")


def _graceful_backend_shutdown() -> None:
    with _CANCEL_LOCK:
        for jid, job in list(JOBS.items()):
            if job.get("status") in ("queued", "processing"):
                _CANCELLED_JOBS.add(jid)
    try:
        EXECUTOR.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    try:
        REGISTRY.unload_all()
        unload_mms_aligner()
        unload_punctuation_model()
        unload_stanza_pipelines()
    except Exception:
        pass
    try:
        conn = sqlite3.connect(str(DB_PATH), timeout=5.0)
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        conn.close()
    except Exception:
        pass


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    yield
    _graceful_backend_shutdown()


app = FastAPI(title="Subtitle Studio", version="2.0.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost|tauri\.localhost)(:\d+)?$|^tauri://localhost$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Subtitle-Studio-Client", "X-Subtitle-Studio-Token", "Authorization", "Accept", "Range"],
    expose_headers=["Content-Range", "Content-Length", "Accept-Ranges", "Content-Disposition"],
    max_age=600,
)


def _extract_hostname(host_header: str) -> str:
    raw = (host_header or "").strip().lower()
    if raw.startswith("["):
        end_idx = raw.find("]")
        return raw[: end_idx + 1] if end_idx != -1 else raw
    return raw.split(":", 1)[0]


def _extract_request_token(request: Request) -> str:
    hdr = request.headers.get("x-subtitle-studio-token")
    if hdr:
        return hdr.strip()
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if request.method == "GET" and (
        request.url.path.startswith("/api/media/")
        or request.url.path.endswith("/media")
        or request.url.path.endswith("/thumbnail")
        or "/download/" in request.url.path
    ):
        return (request.query_params.get("token") or "").strip()
    return ""


@app.middleware("http")
async def local_security_and_pna_middleware(request: Request, call_next: Any) -> Any:
    hostname = _extract_hostname(request.headers.get("host", ""))
    if hostname and hostname not in ALLOWED_LOCAL_HOSTS:
        return JSONResponse(status_code=403, content={"detail": f"Blocked untrusted host: {hostname}"})

    auth_token = _active_auth_token()
    origin = request.headers.get("origin")
    if origin:
        clean_origin = origin.strip().rstrip("/")
        if auth_token:
            if not _is_trusted_desktop_origin(origin) and clean_origin != VERCEL_PRODUCTION_ORIGIN:
                return JSONResponse(status_code=403, content={"detail": f"Blocked untrusted desktop origin: {origin}"})
        elif origin not in ALLOWED_CORS_ORIGINS and not _is_trusted_desktop_origin(origin):
            return JSONResponse(status_code=403, content={"detail": f"Blocked untrusted origin: {origin}"})

    if auth_token and request.method != "OPTIONS" and request.url.path.startswith("/api/"):
        supplied = _extract_request_token(request)
        if not supplied or not hmac.compare_digest(supplied, auth_token):
            return JSONResponse(status_code=401, content={"detail": "Missing or invalid desktop session token."})

    if not auth_token and request.method in _STATE_CHANGING_METHODS and origin == VERCEL_PRODUCTION_ORIGIN:
        if request.headers.get("x-subtitle-studio-client") != "subtitle-studio-web":
            return JSONResponse(
                status_code=403,
                content={"detail": "Missing required Subtitle Studio client verification header."},
            )

    response = await call_next(request)
    if (
        origin in ALLOWED_CORS_ORIGINS
        or (origin and _is_trusted_desktop_origin(origin))
        or request.headers.get("access-control-request-private-network", "").lower() == "true"
    ):
        response.headers["Access-Control-Allow-Private-Network"] = "true"
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Single-worker GPU executor prevents concurrent model runs from colliding on 4GB VRAM.
EXECUTOR = ThreadPoolExecutor(max_workers=1)
JOBS: dict[str, dict[str, Any]] = {}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
_CANCEL_LOCK = threading.Lock()
_CANCELLED_JOBS: set[str] = set()


class _JobCancelledError(RuntimeError):
    """Raised cleanly when user cancels an in-flight transcription job."""


def _is_job_cancelled(job_id: str) -> bool:
    with _CANCEL_LOCK:
        return job_id in _CANCELLED_JOBS


def _check_not_cancelled(job_id: str) -> None:
    if _is_job_cancelled(job_id):
        raise _JobCancelledError("Cancelled by user")


def _save_job(job: dict[str, Any]) -> None:
    JOBS[job["id"]] = job
    try:
        (JOBS_DIR / f"{job['id']}.json").write_text(
            json.dumps(job, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _load_job(job_id: str) -> dict[str, Any]:
    if job_id in JOBS:
        return JOBS[job_id]
    path = JOBS_DIR / f"{job_id}.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        JOBS[job_id] = data
        return data
    raise HTTPException(404, "Job not found")


class ExportRequest(BaseModel):
    segments: list[dict[str, Any]]
    format: str = "srt"


class ResegmentRequest(BaseModel):
    max_words_per_line: int = Field(default=4, ge=1, le=5)
    script_mode: str = "marathi_native"
    source_candidate: str = "merged"  # "merged" | "indic_conformer" | "whisper" | "hinglish_apex" | "hinglish_ct2"
    enable_punctuation: bool = True
    pause_threshold_sec: float = Field(default=0.30, ge=0.1, le=2.0)


class RenameProjectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=180)


class SaveProjectRequest(BaseModel):
    segments: list[dict[str, Any]] | None = None
    language: str | None = None
    requested_language: str | None = None
    script_mode: str | None = None
    source_candidate: str | None = None
    max_words_per_line: int | None = Field(default=None, ge=1, le=5)
    settings: dict[str, Any] | None = None


class PackDownloadRequest(BaseModel):
    packs: list[str] = Field(default_factory=list)


class ModelImportRequest(BaseModel):
    folder_path: str = Field(..., min_length=1)
    copy_into_cache: bool = False
    verify_load: bool = True


class StorageRelocateRequest(BaseModel):
    kind: str = Field(..., min_length=1)  # "models" | "projects"
    dest_dir: str = Field(..., min_length=1)
    copy_existing: bool = True
    verify_sha256: bool = True
    delete_source: bool = False


def _deserialize_words(items: list[dict[str, Any]]) -> list[WordTiming]:
    return [
        WordTiming(
            start=float(w["start"]),
            end=float(w["end"]),
            text=str(w["text"]),
            probability=w.get("probability"),
            source=str(w.get("source", "asr")),
            raw_start=w.get("raw_start"),
            raw_end=w.get("raw_end"),
            correction_reason=w.get("correction_reason"),
            is_estimated=bool(w.get("is_estimated", False)),
            spoken_language=w.get("spoken_language"),
            output_script=w.get("output_script"),
            raw_text=w.get("raw_text"),
            source_model=w.get("source_model"),
            review_status=str(w.get("review_status", "verified")),
        )
        for w in items
    ]


def _word_audio_coverage(words: list[WordTiming], duration: float) -> float:
    if not words or duration <= 0:
        return 0.0
    last_end = max(w.end for w in words)
    return min(1.0, round(last_end / duration, 4))


def _run_transcription_job(
    job_id: str,
    input_path: Path,
    language: str,
    settings: StudioSettings,
    project_id: str | None = None,
    cache_dir: Path | None = None,
) -> None:
    job = _load_job(job_id)
    t_total_start = time.perf_counter()
    settings, _rt_profile = resolve_settings_for_runtime(settings)
    run_comparison = settings.engine == "compare" or settings.compare_models

    hw_before = query_system_hardware()
    gpu_before = query_gpu_telemetry()
    diag = ProcessingDiagnostics(
        engine=settings.engine,
        model_name=settings.whisper_model,
        compute_type=settings.compute_type,
        device=settings.device,
        beam_size=settings.beam_size,
        vad_filter=settings.vad_filter,
        gpu_before=gpu_before,
        peak_vram_mb=int(gpu_before.get("memory_used_mb") or 0) if isinstance(gpu_before, dict) else 0,
        peak_ram_mb=float(hw_before.get("process_peak_ws_mb") or 0.0),
        hardware=hw_before,
    )

    try:
        _check_not_cancelled(job_id)
        job.update(status="processing", progress=5, message="Extracting 16kHz mono audio (FFmpeg)")
        _save_job(job)

        t0 = time.perf_counter()
        raw_wav_path, audio_duration, cache_hit = extract_mono_wav(input_path, use_cache=True, cache_dir=cache_dir)
        diag.audio_extract_sec = time.perf_counter() - t0
        diag.audio_duration_sec = audio_duration
        diag.audio_cache_hit = cache_hit
        _check_not_cancelled(job_id)

        # Optional audio quality analysis + non-destructive enhancement
        t_enh = time.perf_counter()
        asr_wav_path, quality_report, enh_strategy = enhance_audio_wav(
            raw_wav_path,
            mode=settings.audio_enhancement,
            cache_dir=cache_dir or raw_wav_path.parent,
        )
        diag.audio_enhance_sec = time.perf_counter() - t_enh
        diag.audio_enhancement_applied = enh_strategy
        diag.audio_quality = quality_report.to_dict()
        _check_not_cancelled(job_id)

        def on_progress(pct: float, msg: str) -> None:
            _check_not_cancelled(job_id)
            job.update(progress=int(round(pct)), message=msg)

        # Auto language identification ONLY when user requested language == "auto"
        resolved_spoken_language = language
        auto_detected_lang: str | None = None
        auto_detected_prob: float = 0.0
        if language == "auto":
            whi_probe = REGISTRY.get_engine(settings.model_copy(update={"engine": "whisper"}))
            if hasattr(whi_probe, "detect_language"):
                try:
                    job.update(progress=12, message="Detecting spoken language")
                    _save_job(job)
                    dl, dp = whi_probe.detect_language(asr_wav_path)
                    auto_detected_lang = dl
                    auto_detected_prob = dp
                    indic_min_prob = 0.35 if settings.script_mode == "preserve_mixed" else 0.40
                    if dl == "mr" and dp >= indic_min_prob:
                        resolved_spoken_language = "marathi"
                    elif dl in ("hi", "ur") and dp >= indic_min_prob:
                        resolved_spoken_language = "hindi"
                    elif dl == "en" and dp >= 0.45:
                        resolved_spoken_language = "english"
                except Exception:
                    pass
        _check_not_cancelled(job_id)

        # Mixed Marathi+English and Hindi+English use cross-model acoustic English verification
        # automatically unless the caller locked a single engine.
        is_mixed_marathi = resolved_spoken_language == "marathi_english" or (
            resolved_spoken_language == "marathi"
            and settings.script_mode in ("marathi_english", "marathi_roman_mixed", "preserve_mixed")
        )
        is_mixed_hindi = resolved_spoken_language == "hindi_english" or (
            resolved_spoken_language == "hindi"
            and settings.script_mode in ("hindi_english", "preserve_mixed")
        )
        if settings.engine == "auto_route" and (is_mixed_marathi or is_mixed_hindi):
            run_comparison = True

        indic_result = None
        hinglish_result = None
        whisper_result = None
        indic_words: list[WordTiming] = []
        hinglish_words: list[WordTiming] = []
        whisper_words: list[WordTiming] = []
        validator_words: list[WordTiming] = []
        align_report = None

        if run_comparison:
            eff_lang = resolved_spoken_language if resolved_spoken_language != "auto" else "hindi"
            if eff_lang in ("marathi", "marathi_english"):
                # Primary Marathi: AI4Bharat IndicConformer MR; Secondary: Whisper Large-v3 (bilingual auto + EN validator)
                ind_eng = REGISTRY.get_engine(settings.model_copy(update={"engine": "indic_conformer"}))
                job.update(progress=18, message="Running AI4Bharat IndicConformer Marathi (candidate 1/2)")
                _save_job(job)
                indic_result = ind_eng.transcribe(
                    asr_wav_path,
                    language="marathi",
                    script_mode=settings.script_mode,
                    progress_cb=lambda pct, msg: on_progress(18 + (pct - 25) * 0.45, f"[AI4Bharat] {msg}"),
                )
                indic_words, align_report = validate_and_repair_word_timings(
                    indic_result.words,
                    audio_duration=audio_duration,
                    alignment_method=indic_result.alignment_method,
                    language="mr",
                )
                _check_not_cancelled(job_id)

                try:
                    whi_eng = REGISTRY.get_engine(settings.model_copy(update={"engine": "whisper"}))
                    job.update(progress=58, message="Running Whisper Large-v3 (candidate 2/2)")
                    _save_job(job)
                    try:
                        whisper_result = whi_eng.transcribe(
                            asr_wav_path,
                            language="auto" if is_mixed_marathi else "marathi",
                            script_mode=settings.script_mode,
                            beam_size=settings.beam_size,
                            vad_filter=settings.vad_filter,
                            vad_min_silence_ms=settings.vad_min_silence_ms,
                            vad_speech_pad_ms=settings.vad_speech_pad_ms,
                            chunk_length_sec=settings.chunk_length_sec,
                            progress_cb=lambda pct, msg: on_progress(58 + (pct - 25) * 0.35, f"[Whisper] {msg}"),
                        )
                    except Exception as first_sec_exc:
                        if getattr(whi_eng, "device", "cpu") != "cpu":
                            whi_eng = REGISTRY.get_engine(
                                settings.model_copy(update={"engine": "whisper", "device": "cpu", "compute_type": "int8"})
                            )
                            whisper_result = whi_eng.transcribe(
                                asr_wav_path,
                                language="auto" if is_mixed_marathi else "marathi",
                                script_mode=settings.script_mode,
                                beam_size=settings.beam_size,
                                vad_filter=settings.vad_filter,
                                vad_min_silence_ms=settings.vad_min_silence_ms,
                                vad_speech_pad_ms=settings.vad_speech_pad_ms,
                                chunk_length_sec=settings.chunk_length_sec,
                                progress_cb=lambda pct, msg: on_progress(58 + (pct - 25) * 0.35, f"[Whisper CPU fallback] {msg}"),
                            )
                        else:
                            raise first_sec_exc
                    whisper_words, _ = validate_and_repair_word_timings(
                        whisper_result.words,
                        audio_duration=audio_duration,
                        alignment_method=whisper_result.alignment_method,
                        language="mr",
                    )
                    if is_mixed_marathi and hasattr(whi_eng, "transcribe_english_validator"):
                        validator_words = whi_eng.transcribe_english_validator(
                            asr_wav_path,
                            vad_filter=settings.vad_filter,
                            vad_min_silence_ms=settings.vad_min_silence_ms,
                            vad_speech_pad_ms=settings.vad_speech_pad_ms,
                        )
                except _JobCancelledError:
                    raise
                except Exception as sec_exc:
                    if not is_mixed_marathi or not indic_words:
                        raise
                    whisper_result = None
                    whisper_words = []
                    validator_words = []
                    if align_report is not None:
                        align_report.limitations.append(
                            f"Secondary mixed-script English pass unavailable ({sec_exc}); retained primary IndicConformer transcript."
                        )

                primary_result = indic_result
                if whisper_result is not None:
                    diag.engine = f"compare (indic_conformer + {whisper_result.engine})"
                    diag.model_name = f"{indic_result.model_name} + {whisper_result.model_name}"
                    diag.model_load_sec = indic_result.model_load_sec + whisper_result.model_load_sec
                    diag.transcribe_sec = indic_result.transcribe_sec + whisper_result.transcribe_sec
                else:
                    diag.engine = indic_result.engine
                    diag.model_name = indic_result.model_name
                    diag.model_load_sec = indic_result.model_load_sec
                    diag.transcribe_sec = indic_result.transcribe_sec
                diag.device = indic_result.device
                diag.provider = str((indic_result.metadata or {}).get("onnx_provider") or indic_result.device)
                diag.compute_type = indic_result.compute_type
                diag.alignment_method = indic_result.alignment_method
            else:
                # Hindi / Hindi+English / Hinglish / English comparison: Whisper Large-v3 + EN validator + optional Hinglish-Apex
                whi_lang = "english" if eff_lang == "english" else "hindi"
                whi_eng = REGISTRY.get_engine(settings.model_copy(update={"engine": "whisper"}))
                job.update(progress=18, message=f"Running Whisper Large-v3 ({whi_lang}) candidate 1/2")
                _save_job(job)
                whisper_result = whi_eng.transcribe(
                    asr_wav_path,
                    language=whi_lang,
                    script_mode=settings.script_mode,
                    beam_size=settings.beam_size,
                    vad_filter=settings.vad_filter,
                    vad_min_silence_ms=settings.vad_min_silence_ms,
                    vad_speech_pad_ms=settings.vad_speech_pad_ms,
                    chunk_length_sec=settings.chunk_length_sec,
                    progress_cb=lambda pct, msg: on_progress(18 + (pct - 25) * 0.45, f"[Whisper] {msg}"),
                )
                whisper_words, align_report = validate_and_repair_word_timings(
                    whisper_result.words,
                    audio_duration=audio_duration,
                    alignment_method=whisper_result.alignment_method,
                    language=whisper_result.language or whi_lang,
                )
                if is_mixed_hindi and hasattr(whi_eng, "transcribe_english_validator"):
                    try:
                        validator_words = whi_eng.transcribe_english_validator(
                            asr_wav_path,
                            vad_filter=settings.vad_filter,
                            vad_min_silence_ms=settings.vad_min_silence_ms,
                            vad_speech_pad_ms=settings.vad_speech_pad_ms,
                        )
                    except Exception:
                        validator_words = []
                _check_not_cancelled(job_id)

                run_hinglish_cand = (
                    eff_lang == "hinglish"
                    or settings.engine == "compare"
                    or settings.compare_models
                )
                if run_hinglish_cand:
                    hin_eng = REGISTRY.get_engine(settings.model_copy(update={"engine": "hinglish_apex"}))
                    job.update(progress=58, message="Running Hinglish-Apex (CT2) candidate 2/2")
                    _save_job(job)
                    hinglish_result = hin_eng.transcribe(
                        asr_wav_path,
                        language="hinglish",
                        script_mode=settings.script_mode,
                        beam_size=settings.beam_size,
                        vad_filter=settings.vad_filter,
                        vad_min_silence_ms=settings.vad_min_silence_ms,
                        vad_speech_pad_ms=settings.vad_speech_pad_ms,
                        chunk_length_sec=settings.chunk_length_sec,
                        progress_cb=lambda pct, msg: on_progress(58 + (pct - 25) * 0.4, f"[Hinglish-Apex] {msg}"),
                    )
                    hinglish_words, align_hin = validate_and_repair_word_timings(
                        hinglish_result.words,
                        audio_duration=audio_duration,
                        alignment_method=hinglish_result.alignment_method,
                        language="hi",
                    )

                if eff_lang == "hinglish" and hinglish_result is not None:
                    primary_result = hinglish_result
                    align_report = align_hin
                else:
                    primary_result = whisper_result

                diag.engine = f"compare ({primary_result.engine})"
                diag.model_name = (
                    f"{whisper_result.model_name} + {hinglish_result.model_name}"
                    if hinglish_result is not None
                    else f"{whisper_result.model_name} (mixed-script validated)"
                )
                diag.device = primary_result.device
                diag.provider = "CTranslate2 CUDA" if primary_result.device == "cuda" else "CTranslate2 CPU"
                diag.compute_type = primary_result.compute_type
                diag.model_load_sec = whisper_result.model_load_sec + (hinglish_result.model_load_sec if hinglish_result else 0.0)
                diag.transcribe_sec = whisper_result.transcribe_sec + (hinglish_result.transcribe_sec if hinglish_result else 0.0)
                diag.alignment_method = primary_result.alignment_method
        else:
            # Explicit or Auto-Routed single-primary engine
            target_engine_id = resolve_primary_engine_id(settings.engine, resolved_spoken_language)
            if settings.engine == "auto_route" and resolved_spoken_language == "hinglish" and settings.script_mode == "hindi_english":
                target_engine_id = "whisper"
            run_lang = resolved_spoken_language
            if target_engine_id == "whisper" and run_lang == "hindi_english":
                run_lang = "hindi"
            elif target_engine_id == "whisper" and run_lang == "marathi_english":
                run_lang = "marathi"
            elif target_engine_id == "indic_conformer" and run_lang not in ("marathi", "mr", "marathi_english", "hindi", "hi", "hindi_english"):
                run_lang = "marathi"

            eng_settings = settings.model_copy(update={"engine": target_engine_id})
            engine = REGISTRY.get_engine(eng_settings)
            job.update(progress=18, message=f"Loading {engine.display_name}")
            _save_job(job)

            asr_result = engine.transcribe(
                asr_wav_path,
                language=run_lang,
                script_mode=settings.script_mode,
                beam_size=settings.beam_size,
                vad_filter=settings.vad_filter,
                vad_min_silence_ms=settings.vad_min_silence_ms,
                vad_speech_pad_ms=settings.vad_speech_pad_ms,
                chunk_length_sec=settings.chunk_length_sec,
                progress_cb=on_progress,
            )
            primary_result = asr_result
            t_align = time.perf_counter()
            repaired, align_report = validate_and_repair_word_timings(
                asr_result.words,
                audio_duration=audio_duration,
                alignment_method=asr_result.alignment_method,
                language=asr_result.language or run_lang,
            )
            diag.alignment_sec = time.perf_counter() - t_align

            if asr_result.engine == "indic_conformer":
                indic_result = asr_result
                indic_words = repaired
            elif asr_result.engine in ("hinglish_apex", "hinglish_ct2"):
                hinglish_result = asr_result
                hinglish_words = repaired
            else:
                whisper_result = asr_result
                whisper_words = repaired

            diag.engine = asr_result.engine
            diag.model_name = asr_result.model_name
            diag.compute_type = asr_result.compute_type
            diag.device = asr_result.device
            diag.provider = str((asr_result.metadata or {}).get("onnx_provider") or ("CTranslate2 CUDA" if asr_result.device == "cuda" else "CPU"))
            diag.model_load_sec = asr_result.model_load_sec
            diag.transcribe_sec = asr_result.transcribe_sec
            diag.alignment_method = asr_result.alignment_method
            diag.alignment_limitations = list(align_report.limitations)

        # Phase 1: Evidence-based candidate comparison (zero hardcoded vocab/stopwords)
        t_comp = time.perf_counter()
        comparison_data: dict[str, Any] = {
            "disagreements": [],
            "evidence_transfers": [],
            "secondary_evidence_count": 0,
            "disagreement_count": 0,
        }
        comparison_mode = "single"
        if indic_words and whisper_words:
            comp_res = compare_and_merge_candidates(
                indic_words,
                whisper_words,
                secondary_is_all_roman=False,
                adopt_secondary_latin=True,
                english_validator_words=validator_words or None,
                primary_language="mr",
                primary_model_name="indic_conformer",
                secondary_model_name="whisper",
                validator_model_name="whisper_en_validator",
            )
            merged_words = comp_res.merged_words
            comparison_data = comp_res.to_dict()
            source_candidate = "merged"
            comparison_mode = "marathi_indic_whisper"
        elif whisper_words and (hinglish_words or validator_words):
            if resolved_spoken_language == "hinglish" and hinglish_words:
                comp_res = compare_and_merge_candidates(
                    hinglish_words,
                    whisper_words,
                    secondary_is_all_roman=False,
                    adopt_secondary_latin=False,
                    primary_language="hi",
                    primary_model_name="hinglish_apex",
                    secondary_model_name="whisper",
                )
                source_candidate = "hinglish_apex"
            else:
                comp_res = compare_and_merge_candidates(
                    whisper_words,
                    hinglish_words,
                    secondary_is_all_roman=True,
                    adopt_secondary_latin=bool(is_mixed_hindi and validator_words),
                    english_validator_words=validator_words or None,
                    primary_language="hi",
                    primary_model_name="whisper",
                    secondary_model_name="hinglish_apex",
                    validator_model_name="whisper_en_validator",
                )
                source_candidate = "merged" if comp_res.secondary_evidence_count > 0 else "whisper"
            merged_words = comp_res.merged_words
            comparison_data = comp_res.to_dict()
            comparison_mode = "hindi_hinglish" if hinglish_words else "hindi_english_validated"
        else:
            merged_words = indic_words or hinglish_words or whisper_words
            if indic_words:
                source_candidate = "indic_conformer"
            elif hinglish_words:
                source_candidate = hinglish_result.engine if hinglish_result else "hinglish_apex"
            else:
                source_candidate = "whisper"

        # Phase 2: Optional Acoustic Forced Alignment via MMS_FA ONLY when words lack acoustic frame/DTW timings
        _check_not_cancelled(job_id)
        eff_lang_code = primary_result.language or auto_detected_lang or resolved_spoken_language
        needs_forced_align = (
            settings.enable_forced_alignment
            and quality_report.speech_level_dbfs > -62.0
            and bool(merged_words)
            and any(w.is_estimated or w.source in ("segment_unaligned", "estimated_segment_only") for w in merged_words)
        )
        if needs_forced_align:
            REGISTRY.unload_all()
            prior_limitations = list(align_report.limitations) if align_report is not None else []
            t_fa = time.perf_counter()
            try:
                aligned_words, fa_method, fa_notes = align_words_acoustically(
                    asr_wav_path,
                    merged_words,
                    language=eff_lang_code,
                )
            finally:
                unload_mms_aligner()
            merged_words, align_report = validate_and_repair_word_timings(
                aligned_words,
                audio_duration=audio_duration,
                alignment_method=fa_method,
                language=eff_lang_code,
            )
            diag.alignment_sec += time.perf_counter() - t_fa
            diag.alignment_method = fa_method
            merged_limits = list(prior_limitations)
            for note in list(fa_notes) + list(align_report.limitations):
                if note not in merged_limits:
                    merged_limits.append(note)
            align_report.limitations = merged_limits
            diag.alignment_limitations = merged_limits
        elif align_report is not None:
            diag.alignment_limitations = list(align_report.limitations)

        # Phase 3: Optional Local Punctuation Restoration (word-invariant)
        _check_not_cancelled(job_id)
        job.update(progress=88, message="Restoring punctuation & syntactic boundaries")
        t_punct = time.perf_counter()
        try:
            punct_words, punct_report = restore_punctuation_on_words(
                merged_words,
                language=eff_lang_code,
                enabled=settings.enable_punctuation,
            )
        finally:
            unload_punctuation_model()
        diag.punctuation_sec = time.perf_counter() - t_punct
        diag.punctuation_model = punct_report.model_name if punct_report.applied else punct_report.provider

        # Phase 4: Script Conversion (preserving mixed-language English tokens)
        t_script = time.perf_counter()
        resolved_script = resolve_script_mode(settings.script_mode, language if language in ("marathi_english", "hindi_english") else eff_lang_code)
        script_words = apply_script_and_correction(
            punct_words,
            script_mode=resolved_script,
            language=eff_lang_code,
        )
        diag.script_sec = (time.perf_counter() - t_script) + (time.perf_counter() - t_comp)

        # Phase 5: Language-Aware Syntactic Cue Segmentation (Stanza UD + DP)
        t_seg = time.perf_counter()
        seg_cfg = SegmentationConfig(
            max_words_per_line=settings.max_words_per_line,
            min_duration_sec=settings.min_duration_sec,
            max_duration_sec=settings.max_duration_sec,
            pause_threshold_sec=settings.pause_threshold_sec,
            max_chars_per_second=settings.max_chars_per_second,
        )
        try:
            cues, seg_method = segment_words_into_cues_with_info(
                script_words,
                seg_cfg,
                audio_duration=audio_duration,
                language=eff_lang_code,
            )
        finally:
            if _rt_profile.get("sequential_model_loading", True):
                unload_stanza_pipelines()
        diag.segmentation_sec = time.perf_counter() - t_seg
        diag.segmentation_method = seg_method

        diag.word_count = len(script_words)
        diag.cue_count = len(cues)
        diag.audio_coverage_ratio = _word_audio_coverage(script_words, audio_duration)
        gpu_after = query_gpu_telemetry()
        hw_after = query_system_hardware()
        diag.gpu_after = gpu_after
        diag.hardware = hw_after
        diag.peak_ram_mb = max(
            diag.peak_ram_mb,
            float(hw_after.get("process_peak_ws_mb") or 0.0),
        )
        diag.peak_vram_mb = max(
            diag.peak_vram_mb,
            int(gpu_after.get("memory_used_mb") or 0) if isinstance(gpu_after, dict) else 0,
        )
        diag.total_sec = time.perf_counter() - t_total_start

        segments_out = [c.to_dict() for c in cues]
        punctuated_text = " ".join(w.text for w in punct_words).strip()
        script_text = " ".join(w.text for w in script_words).strip()

        result = {
            "language": primary_result.language or auto_detected_lang,
            "requested_language": language,
            "routed_language": resolved_spoken_language,
            "language_probability": round(float(primary_result.language_probability or auto_detected_prob), 4),
            "duration": round(float(audio_duration), 3),
            "script_mode": resolved_script,
            "source_candidate": source_candidate,
            "comparison_mode": comparison_mode,
            "max_words_per_line": settings.max_words_per_line,
            "raw_text": primary_result.raw_text,
            "indic_raw_text": indic_result.raw_text if indic_result else None,
            "hinglish_raw_text": hinglish_result.raw_text if hinglish_result else None,
            "whisper_raw_text": whisper_result.raw_text if whisper_result else None,
            "punctuated_text": punctuated_text,
            "normalized_mixed_text": punctuated_text,
            "script_text": script_text,
            "segments": segments_out,
            "words": [w.to_dict() for w in script_words],
            "raw_words": [w.to_dict() for w in punct_words],
            "pre_punct_words": [w.to_dict() for w in merged_words],
            "indic_raw_words": [w.to_dict() for w in indic_words] if indic_words else None,
            "hinglish_raw_words": [w.to_dict() for w in hinglish_words] if hinglish_words else None,
            "whisper_raw_words": [w.to_dict() for w in whisper_words] if whisper_words else None,
            "english_validator_words": [w.to_dict() for w in validator_words] if validator_words else None,
            "comparison": comparison_data,
            "punctuation_report": punct_report.to_dict(),
            "audio_quality": quality_report.to_dict(),
            "alignment_report": align_report.to_dict() if align_report else {},
            "diagnostics": diag.to_dict(),
        }

        (EXPORTS_DIR / f"{job_id}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (EXPORTS_DIR / f"{job_id}.srt").write_text(make_srt(segments_out), encoding="utf-8-sig")

        _check_not_cancelled(job_id)
        if project_id:
            save_project_transcription_result(project_id, result=result, status="completed")

        job.update(
            status="completed",
            progress=100,
            message="Transcription complete",
            result=result,
        )
        _save_job(job)
        cleanup_cache(cache_dir=cache_dir)
    except _JobCancelledError:
        diag.total_sec = time.perf_counter() - t_total_start
        diag.gpu_after = query_gpu_telemetry()
        if project_id:
            save_project_transcription_result(project_id, result=None, status="cancelled", error_message="Cancelled by user")
        job.update(
            status="cancelled",
            progress=0,
            message="Cancelled by user",
            diagnostics=diag.to_dict(),
        )
        _save_job(job)
        cleanup_cache(cache_dir=cache_dir)
    except Exception as exc:
        diag.total_sec = time.perf_counter() - t_total_start
        diag.gpu_after = query_gpu_telemetry()
        if project_id:
            save_project_transcription_result(project_id, result=None, status="error", error_message=str(exc))
        job.update(
            status="error",
            progress=0,
            message=str(exc),
            diagnostics=diag.to_dict(),
        )
        _save_job(job)


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(PUBLIC_DIR / "index.html")


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    settings = load_settings()
    reg_status = REGISTRY.status()
    fast_hw = detect_hardware(run_smoke_test=False)
    rt_profile = resolve_runtime_profile(settings.performance_profile, hw=fast_hw)
    host_hdr = request.headers.get("host") or f"127.0.0.1:{os.getenv('SUBTITLE_STUDIO_PORT', '8000')}"
    backend_origin = f"http://{host_hdr}"
    try:
        local_port = int(host_hdr.rsplit(":", 1)[1]) if ":" in host_hdr else int(os.getenv("SUBTITLE_STUDIO_PORT", "8000"))
    except ValueError:
        local_port = int(os.getenv("SUBTITLE_STUDIO_PORT", "8000"))
    return {
        "status": "ok",
        "version": "2.0.0",
        "desktop_mode": IS_DESKTOP_MODE,
        "auth_required": bool(_active_auth_token()),
        "backend_origin": backend_origin,
        "local_port": local_port,
        "allowed_origins": ALLOWED_CORS_ORIGINS,
        "model_loaded": len(reg_status["loaded_models"]) > 0,
        "device": rt_profile["whisper_device"] if settings.device == "auto" else settings.device,
        "compute_type": rt_profile["whisper_compute_type"] if settings.compute_type == "auto" else settings.compute_type,
        "runtime_profile": rt_profile,
        "ct2_cuda_count": fast_hw["capabilities"]["ct2_cuda_device_count"],
        "ort_providers": fast_hw["capabilities"]["ort_providers"],
        "gpu": query_gpu_telemetry(),
        "engines": reg_status,
    }


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    settings = load_settings()
    fast_hw = detect_hardware(run_smoke_test=False)
    return {
        "settings": settings.model_dump(),
        "performance_profiles": list(PERFORMANCE_PROFILES),
        "runtime_profile": resolve_runtime_profile(settings.performance_profile, hw=fast_hw),
        "languages": list(SUPPORTED_LANGUAGES.keys()),
        "script_modes": list(SUPPORTED_SCRIPT_MODES),
        "language_script_options": LANGUAGE_SCRIPT_OPTIONS,
        "engines": ENGINE_CATALOG,
    }


@app.get("/api/hardware")
def api_hardware(smoke_test: bool = True, refresh: bool = False) -> dict[str, Any]:
    settings = load_settings()
    hw = detect_hardware(run_smoke_test=smoke_test, refresh=refresh)
    return {
        "hardware": hw,
        "runtime_profile": resolve_runtime_profile(settings.performance_profile, hw=hw),
    }


@app.post("/api/hardware/smoke-test")
def api_hardware_smoke_test() -> dict[str, Any]:
    settings = load_settings()
    hw = detect_hardware(run_smoke_test=True, refresh=True)
    return {
        "hardware": hw,
        "runtime_profile": resolve_runtime_profile(settings.performance_profile, hw=hw),
    }


@app.get("/api/storage")
def api_storage() -> dict[str, Any]:
    return get_storage_report()


@app.get("/api/storage/paths")
def api_storage_paths() -> dict[str, Any]:
    rep = get_storage_report()
    return {
        "data_dir": rep["data_dir"],
        "models_dir": rep["models_dir"],
        "projects_dir": rep["projects_dir"],
        "paths_config_path": rep["paths_config_path"],
        "custom_paths": rep["custom_paths"],
        "legacy_repo_dependencies": rep["legacy_repo_dependencies"],
    }


@app.post("/api/storage/paths")
def api_update_storage_paths(payload: StorageRelocateRequest) -> dict[str, Any]:
    try:
        result = relocate_data_directory(
            payload.kind,
            payload.dest_dir,
            copy_existing=payload.copy_existing,
            verify_sha256=payload.verify_sha256,
            delete_source=payload.delete_source,
        )
        return {"result": result, "storage": get_storage_report()}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


@app.post("/api/storage/cleanup")
def api_storage_cleanup() -> dict[str, Any]:
    cleaned = cleanup_temp_artifacts(STORAGE_DIR, max_age_hours=0.0)
    return {"cleaned": cleaned, "storage": get_storage_report()}


@app.get("/api/onboarding/status")
def api_onboarding_status() -> dict[str, Any]:
    settings = load_settings()
    hw = detect_hardware(run_smoke_test=True)
    st = get_onboarding_status()
    st["hardware"] = hw
    st["runtime_profile"] = resolve_runtime_profile(settings.performance_profile, hw=hw)
    st["storage"] = get_storage_report()
    return st


@app.post("/api/onboarding/complete")
def api_onboarding_complete() -> dict[str, Any]:
    return set_onboarding_completed(True)


@app.get("/api/models/inventory")
def api_models_inventory(verify_hashes: bool = False) -> dict[str, Any]:
    return discover_and_register_models(compute_sha256=verify_hashes)


@app.post("/api/models/download")
def api_models_download(payload: PackDownloadRequest) -> dict[str, Any]:
    try:
        return start_pack_download(payload.packs)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/models/downloads/{job_id}")
def api_models_download_status(job_id: str) -> dict[str, Any]:
    job = get_download_job(job_id)
    if not job:
        raise HTTPException(404, "Model download job not found.")
    return job


@app.post("/api/models/downloads/{job_id}/cancel")
def api_models_download_cancel(job_id: str) -> dict[str, Any]:
    if not cancel_download_job(job_id):
        raise HTTPException(404, "Model download job not found.")
    return {"cancelled": True, "job_id": job_id}


@app.post("/api/models/import")
def api_models_import(payload: ModelImportRequest) -> dict[str, Any]:
    try:
        return import_models_from_folder(
            payload.folder_path,
            copy_into_cache=payload.copy_into_cache,
            verify_load=payload.verify_load,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/shutdown")
def api_shutdown() -> dict[str, Any]:
    """Flush databases, cancel active jobs, unload weights, and trigger clean desktop backend exit."""
    _graceful_backend_shutdown()
    if os.getenv("SUBTITLE_STUDIO_ALLOW_EXIT", "0") == "1" or IS_DESKTOP_MODE:
        def _delayed_exit() -> None:
            time.sleep(0.25)
            os._exit(0)

        threading.Thread(target=_delayed_exit, daemon=True).start()
    return {"status": "shutting_down"}


@app.post("/api/config")
def update_config(payload: StudioSettings) -> dict[str, Any]:
    if payload.script_mode and not is_valid_script_mode(payload.script_mode):
        raise HTTPException(400, f"Unsupported script_mode: {payload.script_mode}")
    saved = save_settings(payload)
    return {"settings": saved.model_dump()}


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    project_name: str | None = Form(None),
    engine: str | None = Form(None),
    performance_profile: str | None = Form(None),
    whisper_model: str | None = Form(None),
    compute_type: str | None = Form(None),
    beam_size: int | None = Form(None),
    vad_filter: bool | None = Form(None),
    script_mode: str | None = Form(None),
    audio_enhancement: str | None = Form(None),
    compare_models: bool | None = Form(None),
    enable_punctuation: bool | None = Form(None),
    enable_forced_alignment: bool | None = Form(None),
    max_words_per_line: int | None = Form(None),
    chunk_length_sec: int | None = Form(None),
) -> dict[str, str]:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported file type. Upload a video or audio file.")
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(400, "Unsupported language selection.")
    if script_mode is not None and not is_valid_script_mode(script_mode):
        raise HTTPException(400, f"Unsupported script_mode: {script_mode}")

    settings = settings_from_overrides(
        engine=engine,
        performance_profile=performance_profile,
        whisper_model=whisper_model,
        compute_type=compute_type,
        beam_size=beam_size,
        vad_filter=vad_filter,
        script_mode=script_mode,
        audio_enhancement=audio_enhancement,
        compare_models=compare_models,
        enable_punctuation=enable_punctuation,
        enable_forced_alignment=enable_forced_alignment,
        max_words_per_line=max_words_per_line,
        chunk_length_sec=chunk_length_sec,
    )
    save_settings(settings)

    job_id = uuid.uuid4().hex[:12]
    safe_name = Path(file.filename or "upload").name
    proj = create_project(
        original_filename=safe_name,
        source_file_obj=file.file,
        is_video=(ext in VIDEO_EXTENSIONS),
        project_name=project_name,
        settings_dict=settings.model_dump(),
        requested_language=language,
        job_id=job_id,
    )
    input_path = proj["media_path"]

    job = {
        "id": job_id,
        "project_id": proj["id"],
        "project_name": proj["name"],
        "filename": safe_name,
        "media_filename": input_path.name if input_path else safe_name,
        "is_video": ext in VIDEO_EXTENSIONS,
        "status": "queued",
        "progress": 0,
        "message": "Queued for local processing",
        "settings": settings.model_dump(),
        "result": None,
    }
    _save_job(job)
    EXECUTOR.submit(
        _run_transcription_job,
        job_id,
        input_path,
        language,
        settings,
        proj["id"],
        proj["cache_dir"],
    )
    return {"job_id": job_id, "project_id": proj["id"], "project_name": proj["name"]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    return _load_job(job_id)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    job = _load_job(job_id)
    with _CANCEL_LOCK:
        _CANCELLED_JOBS.add(job_id)
    if job.get("status") in ("queued", "processing"):
        job.update(status="cancelled", message="Cancelled by user")
        _save_job(job)
        if job.get("project_id"):
            try:
                save_project_transcription_result(
                    str(job["project_id"]),
                    result=None,
                    status="cancelled",
                    error_message="Cancelled by user",
                )
            except Exception:
                pass
    return {"status": job.get("status"), "job_id": job_id}


def _apply_resegment_to_result(
    result: dict[str, Any],
    payload: ResegmentRequest,
    *,
    duration_override: float | None = None,
) -> dict[str, Any]:
    indic_items = result.get("indic_raw_words")
    hinglish_items = result.get("hinglish_raw_words")
    whisper_items = result.get("whisper_raw_words")
    validator_items = result.get("english_validator_words")
    lang = result.get("language") or result.get("requested_language")

    reseg_disagreements: list[dict[str, Any]] = []
    reseg_transfers: list[dict[str, Any]] = []

    if payload.source_candidate == "indic_conformer" and indic_items:
        chosen_words = _deserialize_words(indic_items)
    elif payload.source_candidate in ("hinglish_apex", "hinglish_ct2") and hinglish_items:
        chosen_words = _deserialize_words(hinglish_items)
    elif payload.source_candidate == "whisper" and whisper_items:
        chosen_words = _deserialize_words(whisper_items)
    elif indic_items and whisper_items:
        comp = compare_and_merge_candidates(
            _deserialize_words(indic_items),
            _deserialize_words(whisper_items),
            secondary_is_all_roman=False,
            adopt_secondary_latin=True,
            english_validator_words=_deserialize_words(validator_items) if validator_items else None,
            primary_language="mr",
            primary_model_name="indic_conformer",
            secondary_model_name="whisper",
            validator_model_name="whisper_en_validator",
        )
        chosen_words = comp.merged_words
        reseg_disagreements = [d.to_dict() for d in comp.disagreements]
        reseg_transfers = [t.to_dict() for t in comp.evidence_transfers]
    elif whisper_items and (hinglish_items or validator_items):
        comp = compare_and_merge_candidates(
            _deserialize_words(whisper_items),
            _deserialize_words(hinglish_items) if hinglish_items else [],
            secondary_is_all_roman=bool(hinglish_items),
            adopt_secondary_latin=bool(validator_items),
            english_validator_words=_deserialize_words(validator_items) if validator_items else None,
            primary_language="hi",
            primary_model_name="whisper",
            secondary_model_name="hinglish_apex",
            validator_model_name="whisper_en_validator",
        )
        chosen_words = comp.merged_words
        reseg_disagreements = [d.to_dict() for d in comp.disagreements]
        reseg_transfers = [t.to_dict() for t in comp.evidence_transfers]
    elif result.get("pre_punct_words") or result.get("raw_words") or result.get("words"):
        chosen_words = _deserialize_words(result.get("pre_punct_words") or result.get("raw_words") or result["words"])
    else:
        raise HTTPException(400, "No word-level timestamps available to re-segment.")

    if payload.enable_punctuation and payload.source_candidate in ("indic_conformer", "merged", "whisper", "hinglish_apex", "hinglish_ct2"):
        chosen_words, _ = restore_punctuation_on_words(
            chosen_words,
            language=lang,
            enabled=payload.enable_punctuation,
        )

    resolved_script = resolve_script_mode(payload.script_mode, lang)
    script_words = apply_script_and_correction(
        chosen_words,
        script_mode=resolved_script,
        language=lang,
    )
    dur_val = duration_override if duration_override is not None else float(result.get("duration") or 0.0)
    cues, seg_method = segment_words_into_cues_with_info(
        script_words,
        SegmentationConfig(
            max_words_per_line=payload.max_words_per_line,
            pause_threshold_sec=payload.pause_threshold_sec,
        ),
        audio_duration=dur_val or None,
        language=lang,
    )

    punct_text = " ".join(w.text for w in chosen_words).strip()
    result["segments"] = [c.to_dict() for c in cues]
    result["words"] = [w.to_dict() for w in script_words]
    result["punctuated_text"] = punct_text
    result["normalized_mixed_text"] = punct_text
    result["script_text"] = " ".join(w.text for w in script_words).strip()
    result["script_mode"] = resolved_script
    result["source_candidate"] = payload.source_candidate
    result["max_words_per_line"] = payload.max_words_per_line
    if "comparison" in result and (reseg_disagreements or reseg_transfers):
        result["comparison"]["evidence_transfers"] = reseg_transfers
        result["comparison"]["disagreements"] = reseg_disagreements
        result["comparison"]["disagreement_count"] = len(reseg_disagreements)
    if "diagnostics" in result:
        result["diagnostics"]["cue_count"] = len(cues)
        result["diagnostics"]["segmentation_method"] = seg_method

    return {
        "segments": result["segments"],
        "punctuated_text": punct_text,
        "normalized_mixed_text": punct_text,
        "script_text": result["script_text"],
        "source_candidate": payload.source_candidate,
        "script_mode": resolved_script,
        "comparison": result.get("comparison"),
        "diagnostics": result.get("diagnostics"),
    }


@app.post("/api/jobs/{job_id}/resegment")
def resegment_job(job_id: str, payload: ResegmentRequest) -> dict[str, Any]:
    """Switch candidate, script mode, or syntactic cue segmentation without re-running ASR."""
    if payload.script_mode and not is_valid_script_mode(payload.script_mode):
        raise HTTPException(400, f"Unsupported script_mode: {payload.script_mode}")
    job = _load_job(job_id)
    result = job.get("result")
    if not result:
        raise HTTPException(400, "Job has no transcription result.")

    out = _apply_resegment_to_result(result, payload)
    _save_job(job)
    if job.get("project_id"):
        try:
            save_project_edits(
                str(job["project_id"]),
                segments=out["segments"],
                script_mode=out["script_mode"],
                source_candidate=payload.source_candidate,
                max_words_per_line=payload.max_words_per_line,
                settings_patch={"enable_punctuation": payload.enable_punctuation},
            )
        except Exception:
            pass
    return out


@app.post("/api/jobs/{job_id}/export")
def export_job(job_id: str, payload: ExportRequest) -> dict[str, str]:
    _load_job(job_id)
    fmt = payload.format.lower()
    if fmt not in {"srt", "vtt", "ass", "json"}:
        raise HTTPException(400, "Format must be srt, vtt, ass, or json")

    if fmt == "json":
        content = json.dumps({"segments": payload.segments}, ensure_ascii=False, indent=2)
    else:
        content = {"srt": make_srt, "vtt": make_vtt, "ass": make_ass}[fmt](payload.segments)

    path = EXPORTS_DIR / f"{job_id}.{fmt}"
    path.write_text(content, encoding="utf-8-sig" if fmt == "srt" else "utf-8")
    return {"download_url": f"/api/download/{job_id}.{fmt}"}


@app.get("/api/download/{filename}")
def download(filename: str) -> FileResponse:
    path = (EXPORTS_DIR / Path(filename).name).resolve()
    if path.parent != EXPORTS_DIR.resolve() or not path.exists():
        raise HTTPException(404, "Export not found")
    return FileResponse(path, filename=path.name)


@app.get("/api/media/{job_id}")
def media_stream(job_id: str) -> FileResponse:
    job = _load_job(job_id)
    if job.get("project_id"):
        try:
            return FileResponse(get_project_media_path(str(job["project_id"])))
        except (KeyError, FileNotFoundError):
            pass
    media_name = job.get("media_filename")
    if not media_name:
        raise HTTPException(404, "Media file not available")
    path = (UPLOADS_DIR / Path(media_name).name).resolve()
    if path.parent != UPLOADS_DIR.resolve() or not path.exists():
        raise HTTPException(404, "Media file expired or deleted")
    return FileResponse(path)


# -------------------- Project Management Endpoints --------------------


@app.get("/api/projects")
def api_list_projects(q: str = "") -> dict[str, Any]:
    return list_projects(q)


@app.post("/api/projects")
async def api_create_project(
    file: UploadFile = File(...),
    name: str | None = Form(None),
    language: str = Form("auto"),
    script_mode: str = Form("marathi_native"),
) -> dict[str, Any]:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported file type. Upload a video or audio file.")
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(400, "Unsupported language selection.")
    if script_mode is not None and not is_valid_script_mode(script_mode):
        raise HTTPException(400, f"Unsupported script_mode: {script_mode}")

    safe_name = Path(file.filename or "upload").name
    settings = settings_from_overrides(script_mode=script_mode)
    proj = create_project(
        original_filename=safe_name,
        source_file_obj=file.file,
        is_video=(ext in VIDEO_EXTENSIONS),
        project_name=name,
        settings_dict=settings.model_dump(),
        requested_language=language,
    )
    save_project_transcription_result(proj["id"], result=None, status="created")
    return open_project(proj["id"], touch=False)


@app.get("/api/projects/{project_id}")
def api_open_project(project_id: str, touch: bool = True) -> dict[str, Any]:
    try:
        return open_project(project_id, touch=touch)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.patch("/api/projects/{project_id}")
@app.put("/api/projects/{project_id}")
def api_rename_project(project_id: str, payload: RenameProjectRequest) -> dict[str, Any]:
    try:
        return rename_project(project_id, payload.name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.put("/api/projects/{project_id}/save")
@app.post("/api/projects/{project_id}/save")
def api_save_project(project_id: str, payload: SaveProjectRequest) -> dict[str, Any]:
    try:
        return save_project_edits(
            project_id,
            segments=payload.segments,
            language=payload.language,
            requested_language=payload.requested_language,
            script_mode=payload.script_mode,
            source_candidate=payload.source_candidate,
            max_words_per_line=payload.max_words_per_line,
            settings_patch=payload.settings,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/projects/{project_id}/resegment")
def api_resegment_project(project_id: str, payload: ResegmentRequest) -> dict[str, Any]:
    if payload.script_mode and not is_valid_script_mode(payload.script_mode):
        raise HTTPException(400, f"Unsupported script_mode: {payload.script_mode}")
    try:
        proj = open_project(project_id, touch=False)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc

    orig = proj.get("original_transcript") or {}
    if not orig:
        raise HTTPException(400, "Project has no original transcript word timings to re-segment.")

    out = _apply_resegment_to_result(orig, payload, duration_override=proj.get("duration"))
    saved = save_project_edits(
        project_id,
        segments=out["segments"],
        script_mode=out["script_mode"],
        source_candidate=payload.source_candidate,
        max_words_per_line=payload.max_words_per_line,
        settings_patch={"enable_punctuation": payload.enable_punctuation},
    )
    out["updated_at"] = saved["updated_at"]
    return out


@app.post("/api/projects/{project_id}/export")
def api_export_project(project_id: str, payload: ExportRequest) -> dict[str, str]:
    fmt = payload.format.lower()
    if fmt not in {"srt", "vtt", "ass", "json"}:
        raise HTTPException(400, "Format must be srt, vtt, ass, or json")
    try:
        out_path = export_project_file(project_id, payload.segments, fmt)
        return {"download_url": f"/api/projects/{project_id}/download/{out_path.name}"}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/projects/{project_id}/download/{filename}")
def api_download_project_export(project_id: str, filename: str) -> FileResponse:
    try:
        path = get_project_download_path(project_id, filename)
        return FileResponse(path, filename=path.name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/projects/{project_id}/media")
def api_project_media(project_id: str) -> FileResponse:
    try:
        return FileResponse(get_project_media_path(project_id))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/projects/{project_id}/waveform")
def api_project_waveform(project_id: str, buckets: int = 240) -> dict[str, Any]:
    """Return lightweight normalized peak envelope for the editor timeline waveform."""
    try:
        media_path = get_project_media_path(project_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc

    n_buckets = max(40, min(600, int(buckets)))
    cache_dir = Path(media_path).parent.parent / "cache"
    wav_path, dur, _ = extract_mono_wav(media_path, use_cache=True, cache_dir=cache_dir)
    samples, _ = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    if len(samples) == 0:
        return {"duration": 0.0, "peaks": [0.0] * n_buckets}
    chunks = np.array_split(np.abs(samples), n_buckets)
    raw_peaks = [float(np.max(c)) if len(c) else 0.0 for c in chunks]
    max_p = max(raw_peaks) or 1.0
    peaks = [round(p / max_p, 3) for p in raw_peaks]
    return {"duration": round(dur, 3), "peaks": peaks}


@app.get("/api/projects/{project_id}/thumbnail")
def api_project_thumbnail(project_id: str) -> FileResponse:
    try:
        return FileResponse(get_or_create_thumbnail(project_id), media_type="image/jpeg")
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(500, str(exc)) from exc


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str) -> Any:
    try:
        return delete_project(project_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ProjectDeletionError as exc:
        return JSONResponse(
            status_code=409,
            content={"detail": str(exc), "remaining_files": exc.remaining_files},
        )
