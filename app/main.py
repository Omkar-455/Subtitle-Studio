from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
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

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import (
    ALLOWED_EXTENSIONS,
    EXPORTS_DIR,
    STATIC_DIR,
    STORAGE_DIR,
    SUPPORTED_LANGUAGES,
    UPLOADS_DIR,
    StudioSettings,
    load_settings,
    save_settings,
    settings_from_overrides,
)
from app.models.base import WordTiming
from app.models.indic_conformer import INDIC_CONFORMER_REPOS
from app.models.registry import ENGINE_CATALOG, REGISTRY
from app.services.alignment import validate_and_repair_word_timings
from app.services.audio import cleanup_cache, extract_mono_wav
from app.services.comparison import compare_and_merge_candidates
from app.services.diagnostics import ProcessingDiagnostics, query_gpu_telemetry
from app.services.exporter import make_ass, make_srt, make_vtt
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
from app.services.script_processor import apply_script_and_correction, resolve_script_mode
from app.services.segmentation import SegmentationConfig, segment_words_into_cues
from app.services.terminology import (
    apply_mixed_script_normalization,
    load_terminology,
    parse_custom_vocab,
    save_terminology,
)

JOBS_DIR = STORAGE_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
reconcile_projects()

app = FastAPI(title="Subtitle Studio", version="0.3.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Single-worker GPU executor prevents concurrent model runs from colliding on 4GB VRAM.
EXECUTOR = ThreadPoolExecutor(max_workers=1)
JOBS: dict[str, dict[str, Any]] = {}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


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


def _cleanup_old_uploads(max_keep: int = 12) -> None:
    files = sorted(UPLOADS_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[max_keep:]:
        stale.unlink(missing_ok=True)


class ExportRequest(BaseModel):
    segments: list[dict[str, Any]]
    format: str = "srt"


class ResegmentRequest(BaseModel):
    max_words_per_line: int = Field(default=4, ge=1, le=5)
    script_mode: str = "marathi_native"
    source_candidate: str = "merged"  # "merged" | "indic_conformer" | "whisper" | "hinglish_ct2"
    preserve_terminology: bool = True
    custom_vocab: str = ""
    use_correction: bool = False
    pause_threshold_sec: float = Field(default=0.30, ge=0.1, le=2.0)


class TerminologyPayload(BaseModel):
    entries: list[dict[str, Any]]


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


def _deserialize_words(items: list[dict[str, Any]]) -> list[WordTiming]:
    return [
        WordTiming(
            start=float(w["start"]),
            end=float(w["end"]),
            text=str(w["text"]),
            probability=w.get("probability"),
            source=str(w.get("source", "asr")),
        )
        for w in items
    ]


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
    vocab_list = parse_custom_vocab(settings.custom_vocab)
    run_comparison = settings.engine == "compare" or settings.compare_models

    diag = ProcessingDiagnostics(
        engine="compare" if run_comparison else settings.engine,
        model_name=settings.whisper_model,
        compute_type=settings.compute_type,
        device=settings.device,
        beam_size=settings.beam_size,
        vad_filter=settings.vad_filter,
        gpu_before=query_gpu_telemetry(),
    )

    try:
        job.update(status="processing", progress=5, message="Extracting 16kHz mono audio (FFmpeg)")
        _save_job(job)

        t0 = time.perf_counter()
        wav_path, audio_duration, cache_hit = extract_mono_wav(input_path, use_cache=True, cache_dir=cache_dir)
        diag.audio_extract_sec = time.perf_counter() - t0
        diag.audio_duration_sec = audio_duration
        diag.audio_cache_hit = cache_hit

        def on_progress(pct: float, msg: str) -> None:
            job.update(progress=int(round(pct)), message=msg)

        indic_result = None
        hinglish_result = None
        whisper_result = None
        indic_words: list[WordTiming] = []
        hinglish_words: list[WordTiming] = []
        whisper_words: list[WordTiming] = []
        align_report = None

        if run_comparison:
            # Dual-candidate workflow:
            # - Marathi: Whisper Large-v3 (English/punctuation) + AI4Bharat IndicConformer (Marathi backbone)
            # - Hindi/Hinglish: Whisper Large-v3 (HI Devanagari backbone) + Hinglish-Swift-CT2 (English loanword evidence)
            whi_settings = settings.model_copy(update={"engine": "whisper"})
            whi_eng = REGISTRY.get_engine(whi_settings)
            job.update(progress=16, message="Loading Whisper Large-v3 (comparison candidate 1/2)")
            _save_job(job)

            whisper_result = whi_eng.transcribe(
                wav_path,
                language=language,
                script_mode=settings.script_mode,
                beam_size=settings.beam_size,
                vad_filter=settings.vad_filter,
                vad_min_silence_ms=settings.vad_min_silence_ms,
                vad_speech_pad_ms=settings.vad_speech_pad_ms,
                chunk_length_sec=settings.chunk_length_sec,
                custom_vocab=vocab_list,
                progress_cb=lambda pct, msg: on_progress(16 + (pct - 16) * 0.55, f"[Whisper] {msg}"),
            )
            whisper_words, align_report = validate_and_repair_word_timings(
                whisper_result.words,
                audio_duration=audio_duration,
                alignment_method=whisper_result.alignment_method,
                language=whisper_result.language or language,
            )

            detected_lang = whisper_result.language
            use_marathi_indic = (language == "marathi") or (language == "auto" and detected_lang == "mr")
            use_hindi_hinglish = (
                language in ("hindi", "hinglish")
                or (language == "auto" and detected_lang in ("hi", "ur"))
            )

            if use_marathi_indic:
                ind_settings = settings.model_copy(update={"engine": "indic_conformer"})
                ind_eng = REGISTRY.get_engine(ind_settings)
                job.update(progress=62, message="Running AI4Bharat IndicConformer (marathi) candidate 2/2")
                _save_job(job)
                indic_result = ind_eng.transcribe(
                    wav_path,
                    language="mr",
                    script_mode=settings.script_mode,
                    custom_vocab=vocab_list,
                    progress_cb=lambda pct, msg: on_progress(62 + (pct - 25) * 0.4, f"[AI4Bharat] {msg}"),
                )
                indic_words, align_report = validate_and_repair_word_timings(
                    indic_result.words,
                    audio_duration=audio_duration,
                    alignment_method=indic_result.alignment_method,
                    language="mr",
                )
            elif use_hindi_hinglish:
                hin_settings = settings.model_copy(update={"engine": "hinglish_ct2"})
                hin_eng = REGISTRY.get_engine(hin_settings)
                job.update(progress=62, message="Running Hinglish-Swift-CT2 (Hindi-English) candidate 2/2")
                _save_job(job)
                hinglish_result = hin_eng.transcribe(
                    wav_path,
                    language="hinglish",
                    script_mode=settings.script_mode,
                    beam_size=settings.beam_size,
                    vad_filter=settings.vad_filter,
                    vad_min_silence_ms=settings.vad_min_silence_ms,
                    vad_speech_pad_ms=settings.vad_speech_pad_ms,
                    chunk_length_sec=settings.chunk_length_sec,
                    custom_vocab=vocab_list,
                    progress_cb=lambda pct, msg: on_progress(62 + (pct - 25) * 0.4, f"[Hinglish-CT2] {msg}"),
                )
                hinglish_words, _ = validate_and_repair_word_timings(
                    hinglish_result.words,
                    audio_duration=audio_duration,
                    alignment_method=hinglish_result.alignment_method,
                    language="hinglish",
                )

            primary_result = indic_result or whisper_result
            if indic_result:
                diag.engine = "compare (indic_conformer + whisper)"
                diag.model_name = f"{indic_result.model_name} + {whisper_result.model_name}"
                diag.model_load_sec = whisper_result.model_load_sec + indic_result.model_load_sec
                diag.transcribe_sec = whisper_result.transcribe_sec + indic_result.transcribe_sec
                diag.alignment_method = "indic_conformer_ctc + whisper_dtw_comparison"
            elif hinglish_result:
                diag.engine = "compare (whisper + hinglish_ct2)"
                diag.model_name = f"{whisper_result.model_name} + {hinglish_result.model_name}"
                diag.model_load_sec = whisper_result.model_load_sec + hinglish_result.model_load_sec
                diag.transcribe_sec = whisper_result.transcribe_sec + hinglish_result.transcribe_sec
                diag.alignment_method = "whisper_dtw + hinglish_ct2_loanword_comparison"
            else:
                diag.engine = "compare (whisper_only)"
                diag.model_name = whisper_result.model_name
                diag.model_load_sec = whisper_result.model_load_sec
                diag.transcribe_sec = whisper_result.transcribe_sec
                diag.alignment_method = whisper_result.alignment_method

            diag.compute_type = whisper_result.compute_type
            diag.device = whisper_result.device
            diag.alignment_limitations = list(align_report.limitations if align_report else [])
        else:
            # Single-engine mode
            engine = REGISTRY.get_engine(settings)
            job.update(progress=18, message=f"Loading {engine.display_name}")
            _save_job(job)

            asr_result = engine.transcribe(
                wav_path,
                language=language,
                script_mode=settings.script_mode,
                beam_size=settings.beam_size,
                vad_filter=settings.vad_filter,
                vad_min_silence_ms=settings.vad_min_silence_ms,
                vad_speech_pad_ms=settings.vad_speech_pad_ms,
                chunk_length_sec=settings.chunk_length_sec,
                custom_vocab=vocab_list,
                progress_cb=on_progress,
            )
            primary_result = asr_result
            t_align = time.perf_counter()
            repaired, align_report = validate_and_repair_word_timings(
                asr_result.words,
                audio_duration=audio_duration,
                alignment_method=asr_result.alignment_method,
                language=asr_result.language or language,
            )
            diag.alignment_sec = time.perf_counter() - t_align

            if asr_result.engine == "indic_conformer":
                indic_result = asr_result
                indic_words = repaired
            elif asr_result.engine == "hinglish_ct2":
                hinglish_result = asr_result
                hinglish_words = repaired
            else:
                whisper_result = asr_result
                whisper_words = repaired

            diag.engine = asr_result.engine
            diag.model_name = asr_result.model_name
            diag.compute_type = asr_result.compute_type
            diag.device = asr_result.device
            diag.model_load_sec = asr_result.model_load_sec
            diag.transcribe_sec = asr_result.transcribe_sec
            diag.alignment_method = asr_result.alignment_method
            diag.alignment_limitations = list(align_report.limitations)

        # Phase: Comparison, Mixed-Script Terminology Normalization & Script Mode
        job.update(progress=92, message="Normalizing mixed-script terminology & comparing models")
        t_script = time.perf_counter()

        comparison_data: dict[str, Any] = {"disagreements": [], "terminology_changes": [], "whisper_evidence_transfers": 0, "disagreement_count": 0}
        comparison_mode = "single"
        if indic_words and whisper_words:
            comp_res = compare_and_merge_candidates(
                indic_words,
                whisper_words,
                custom_vocab=vocab_list,
                allow_only_loanword_transfer=False,
            )
            base_merged_words = comp_res.merged_words if settings.preserve_terminology else indic_words
            comparison_data = comp_res.to_dict()
            source_candidate = "merged"
            comparison_mode = "marathi_indic_whisper"
        elif whisper_words and hinglish_words:
            comp_res = compare_and_merge_candidates(
                whisper_words,
                hinglish_words,
                custom_vocab=vocab_list,
                allow_only_loanword_transfer=True,
            )
            base_merged_words = comp_res.merged_words if settings.preserve_terminology else whisper_words
            comparison_data = comp_res.to_dict()
            source_candidate = "merged"
            comparison_mode = "hindi_hinglish"
        else:
            single_words = indic_words or hinglish_words or whisper_words
            if settings.preserve_terminology:
                uncertain_flags: list[dict[str, Any]] = []
                base_merged_words, term_changes = apply_mixed_script_normalization(
                    single_words, custom_vocab=vocab_list, uncertain_out=uncertain_flags
                )
                comparison_data["terminology_changes"] = [c.to_dict() for c in term_changes]
                comparison_data["disagreements"] = uncertain_flags
                comparison_data["disagreement_count"] = len(uncertain_flags)
            else:
                base_merged_words = single_words
            source_candidate = "indic_conformer" if indic_words else ("hinglish_ct2" if hinglish_words else "whisper")

        resolved_script = resolve_script_mode(settings.script_mode, primary_result.language or language)
        script_words = apply_script_and_correction(
            base_merged_words,
            script_mode=resolved_script,
            language=primary_result.language or language,
            use_correction=settings.use_correction,
        )
        diag.script_sec = time.perf_counter() - t_script

        # Smart cue segmentation from word timings
        t_seg = time.perf_counter()
        seg_cfg = SegmentationConfig(
            max_words_per_line=settings.max_words_per_line,
            min_duration_sec=settings.min_duration_sec,
            max_duration_sec=settings.max_duration_sec,
            pause_threshold_sec=settings.pause_threshold_sec,
            max_chars_per_second=settings.max_chars_per_second,
        )
        cues = segment_words_into_cues(script_words, seg_cfg, audio_duration=audio_duration)
        diag.segmentation_sec = time.perf_counter() - t_seg

        diag.word_count = len(script_words)
        diag.cue_count = len(cues)
        diag.gpu_after = query_gpu_telemetry()
        diag.total_sec = time.perf_counter() - t_total_start

        segments_out = [c.to_dict() for c in cues]
        normalized_mixed_text = " ".join(w.text for w in base_merged_words).strip()
        script_text = " ".join(w.text for w in script_words).strip()

        result = {
            "language": primary_result.language,
            "requested_language": language,
            "language_probability": round(float(primary_result.language_probability), 4),
            "duration": round(float(audio_duration), 3),
            "script_mode": resolved_script,
            "source_candidate": source_candidate,
            "comparison_mode": comparison_mode,
            "preserve_terminology": settings.preserve_terminology,
            "use_correction": settings.use_correction,
            "mixed_script_normalized": settings.preserve_terminology and len(comparison_data["terminology_changes"]) > 0,
            "max_words_per_line": settings.max_words_per_line,
            "raw_text": primary_result.raw_text,
            "indic_raw_text": indic_result.raw_text if indic_result else None,
            "hinglish_raw_text": hinglish_result.raw_text if hinglish_result else None,
            "whisper_raw_text": whisper_result.raw_text if whisper_result else None,
            "normalized_mixed_text": normalized_mixed_text,
            "script_text": script_text,
            "segments": segments_out,
            "words": [w.to_dict() for w in script_words],
            "raw_words": [w.to_dict() for w in base_merged_words],
            "indic_raw_words": [w.to_dict() for w in indic_words] if indic_words else None,
            "hinglish_raw_words": [w.to_dict() for w in hinglish_words] if hinglish_words else None,
            "whisper_raw_words": [w.to_dict() for w in whisper_words] if whisper_words else None,
            "comparison": comparison_data,
            "alignment_report": align_report.to_dict() if align_report else {},
            "diagnostics": diag.to_dict(),
        }

        (EXPORTS_DIR / f"{job_id}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (EXPORTS_DIR / f"{job_id}.srt").write_text(make_srt(segments_out), encoding="utf-8-sig")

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
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = load_settings()
    reg_status = REGISTRY.status()
    return {
        "status": "ok",
        "model_loaded": len(reg_status["loaded_models"]) > 0,
        "device": settings.device,
        "compute_type": settings.compute_type,
        "gpu": query_gpu_telemetry(),
        "engines": reg_status,
    }


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return {
        "settings": load_settings().model_dump(),
        "engines": ENGINE_CATALOG,
        "languages": list(SUPPORTED_LANGUAGES.keys()),
        "gpu": query_gpu_telemetry(),
    }


@app.post("/api/config")
def update_config(payload: StudioSettings) -> dict[str, Any]:
    saved = save_settings(payload)
    return {"settings": saved.model_dump()}


@app.get("/api/terminology")
def get_terminology() -> dict[str, Any]:
    return {"entries": load_terminology()}


@app.post("/api/terminology")
def update_terminology(payload: TerminologyPayload) -> dict[str, Any]:
    saved = save_terminology(payload.entries)
    return {"entries": saved, "count": len(saved)}


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    project_name: str | None = Form(None),
    engine: str | None = Form(None),
    whisper_model: str | None = Form(None),
    compute_type: str | None = Form(None),
    beam_size: int | None = Form(None),
    vad_filter: bool | None = Form(None),
    script_mode: str | None = Form(None),
    compare_models: bool | None = Form(None),
    preserve_terminology: bool | None = Form(None),
    custom_vocab: str | None = Form(None),
    max_words_per_line: int | None = Form(None),
    use_correction: bool | None = Form(None),
    chunk_length_sec: int | None = Form(None),
) -> dict[str, str]:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported file type. Upload a video or audio file.")
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(400, "Unsupported language selection.")

    settings = settings_from_overrides(
        engine=engine,
        whisper_model=whisper_model,
        compute_type=compute_type,
        beam_size=beam_size,
        vad_filter=vad_filter,
        script_mode=script_mode,
        compare_models=compare_models,
        preserve_terminology=preserve_terminology,
        custom_vocab=custom_vocab,
        max_words_per_line=max_words_per_line,
        use_correction=use_correction,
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


def _apply_resegment_to_result(
    result: dict[str, Any],
    payload: ResegmentRequest,
    *,
    duration_override: float | None = None,
) -> dict[str, Any]:
    vocab_list = parse_custom_vocab(payload.custom_vocab)
    indic_items = result.get("indic_raw_words")
    hinglish_items = result.get("hinglish_raw_words")
    whisper_items = result.get("whisper_raw_words")
    reseg_changes: list[dict[str, Any]] = []
    reseg_disagreements: list[dict[str, Any]] = []

    if payload.source_candidate == "indic_conformer" and indic_items:
        chosen_words = _deserialize_words(indic_items)
        if payload.preserve_terminology:
            chosen_words, tc = apply_mixed_script_normalization(
                chosen_words, custom_vocab=vocab_list, uncertain_out=reseg_disagreements
            )
            reseg_changes = [c.to_dict() for c in tc]
    elif payload.source_candidate == "hinglish_ct2" and hinglish_items:
        chosen_words = _deserialize_words(hinglish_items)
        if payload.preserve_terminology:
            chosen_words, tc = apply_mixed_script_normalization(
                chosen_words, custom_vocab=vocab_list, uncertain_out=reseg_disagreements
            )
            reseg_changes = [c.to_dict() for c in tc]
    elif payload.source_candidate == "whisper" and whisper_items:
        chosen_words = _deserialize_words(whisper_items)
        if payload.preserve_terminology:
            chosen_words, tc = apply_mixed_script_normalization(
                chosen_words, custom_vocab=vocab_list, uncertain_out=reseg_disagreements
            )
            reseg_changes = [c.to_dict() for c in tc]
    elif indic_items and whisper_items:
        comp = compare_and_merge_candidates(
            _deserialize_words(indic_items),
            _deserialize_words(whisper_items),
            custom_vocab=vocab_list,
            allow_only_loanword_transfer=False,
        )
        chosen_words = comp.merged_words if payload.preserve_terminology else _deserialize_words(indic_items)
        reseg_changes = [c.to_dict() for c in comp.terminology_changes]
        reseg_disagreements = [d.to_dict() for d in comp.disagreements]
    elif whisper_items and hinglish_items:
        comp = compare_and_merge_candidates(
            _deserialize_words(whisper_items),
            _deserialize_words(hinglish_items),
            custom_vocab=vocab_list,
            allow_only_loanword_transfer=True,
        )
        chosen_words = comp.merged_words if payload.preserve_terminology else _deserialize_words(whisper_items)
        reseg_changes = [c.to_dict() for c in comp.terminology_changes]
        reseg_disagreements = [d.to_dict() for d in comp.disagreements]
    elif result.get("raw_words") or result.get("words"):
        chosen_words = _deserialize_words(result.get("raw_words") or result["words"])
        if payload.preserve_terminology:
            chosen_words, tc = apply_mixed_script_normalization(
                chosen_words, custom_vocab=vocab_list, uncertain_out=reseg_disagreements
            )
            reseg_changes = [c.to_dict() for c in tc]
    else:
        raise HTTPException(400, "No word-level timestamps available to re-segment.")

    lang = result.get("language") or result.get("requested_language")
    resolved_script = resolve_script_mode(payload.script_mode, lang)
    script_words = apply_script_and_correction(
        chosen_words,
        script_mode=resolved_script,
        language=lang,
        use_correction=payload.use_correction,
    )
    dur_val = duration_override if duration_override is not None else float(result.get("duration") or 0.0)
    cues = segment_words_into_cues(
        script_words,
        SegmentationConfig(
            max_words_per_line=payload.max_words_per_line,
            pause_threshold_sec=payload.pause_threshold_sec,
        ),
        audio_duration=dur_val or None,
    )

    normalized_mixed_text = " ".join(w.text for w in chosen_words).strip()
    result["segments"] = [c.to_dict() for c in cues]
    result["words"] = [w.to_dict() for w in script_words]
    result["normalized_mixed_text"] = normalized_mixed_text
    result["script_text"] = " ".join(w.text for w in script_words).strip()
    result["script_mode"] = resolved_script
    result["source_candidate"] = payload.source_candidate
    result["max_words_per_line"] = payload.max_words_per_line
    if "comparison" in result and payload.preserve_terminology:
        result["comparison"]["terminology_changes"] = reseg_changes
        result["comparison"]["disagreements"] = reseg_disagreements
        result["comparison"]["disagreement_count"] = len(reseg_disagreements)
    if "diagnostics" in result:
        result["diagnostics"]["cue_count"] = len(cues)

    return {
        "segments": result["segments"],
        "normalized_mixed_text": normalized_mixed_text,
        "script_text": result["script_text"],
        "source_candidate": payload.source_candidate,
        "script_mode": resolved_script,
        "comparison": result.get("comparison"),
        "diagnostics": result.get("diagnostics"),
    }


@app.post("/api/jobs/{job_id}/resegment")
def resegment_job(job_id: str, payload: ResegmentRequest) -> dict[str, Any]:
    """Switch candidate, apply mixed-script terminology, script mode, and smart cue segmentation without re-running ASR."""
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
                settings_patch={
                    "custom_vocab": payload.custom_vocab,
                    "preserve_terminology": payload.preserve_terminology,
                    "use_correction": payload.use_correction,
                },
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
        settings_patch={
            "custom_vocab": payload.custom_vocab,
            "preserve_terminology": payload.preserve_terminology,
            "use_correction": payload.use_correction,
        },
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
