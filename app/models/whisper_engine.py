from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from app.config import SUPPORTED_LANGUAGES, configure_cuda_dll_paths

configure_cuda_dll_paths()

import ctranslate2
from faster_whisper import BatchedInferencePipeline, WhisperModel

from app.models.base import ASREngine, ProgressCallback, RawSegment, TranscriptionResult, WordTiming
from app.services.audio import (
    analyze_audio_quality,
    chunk_speech_energy_active,
    deduplicate_overlap_words,
    split_wav_into_chunks,
    wav_duration,
)
from app.services.diagnostics import query_gpu_telemetry, query_system_hardware

_DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
# Strip stray Cyrillic/CJK/Hangul/Arabic script slips emitted occasionally by Hinglish CT2 models
_STRAY_SCRIPT_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF]+")


def _clean_whisper_token(raw_tok: str) -> str:
    txt = (raw_tok or "").replace("\ufffd", "").strip()
    if not txt:
        return ""
    if _STRAY_SCRIPT_RE.search(txt):
        cleaned = _STRAY_SCRIPT_RE.sub("", txt).strip(" .")
        return cleaned if (_DEVANAGARI_CHAR_RE.search(cleaned) or _LATIN_CHAR_RE.search(cleaned) or cleaned.isdigit()) else ""
    return txt


def _annotate_whisper_word(
    wt: WordTiming,
    *,
    engine_id: str,
    default_lang: str | None,
) -> WordTiming:
    has_dev = bool(_DEVANAGARI_CHAR_RE.search(wt.text))
    is_lat = bool(_LATIN_CHAR_RE.search(wt.text)) and not has_dev
    wt.raw_text = wt.text
    wt.source_model = engine_id
    wt.output_script = "Latin" if is_lat else ("Devanagari" if has_dev else None)
    wt.spoken_language = "en" if is_lat else (default_lang or None)
    wt.review_status = "verified"
    return wt


class WhisperEngine(ASREngine):
    """faster-whisper CUDA/CPU engine with clean prompting, overlap chunking, and energy-backed VAD fallback."""

    def __init__(
        self,
        *,
        engine_id: str = "whisper",
        display_name: str = "Whisper Large-v3 (faster-whisper)",
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "int8_float16",
        use_batched: bool = False,
        batch_size: int = 4,
        forced_language_code: str | None = None,
        cpu_threads: int = 0,
    ) -> None:
        self.engine_id = engine_id
        self.display_name = display_name
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.use_batched = use_batched
        self.batch_size = batch_size
        self.forced_language_code = forced_language_code
        self.cpu_threads = cpu_threads

        self._lock = threading.Lock()
        self._model: WhisperModel | None = None
        self._batched: BatchedInferencePipeline | None = None
        self._cuda_fallback_reason: str | None = None

    def _is_cuda_runtime_error(self, exc: Exception) -> bool:
        if self.device != "cuda":
            return False
        low = str(exc).lower()
        return any(
            tok in low
            for tok in (
                "cublas",
                "cudnn",
                "cudart",
                "cufft",
                "cuda",
                "not found",
                "cannot be loaded",
                "insufficient driver",
                "out of memory",
                "alloc",
            )
        )

    def _fallback_to_cpu(self, exc: Exception) -> float:
        with self._lock:
            self._batched = None
            self._model = None
            self._cuda_fallback_reason = f"CUDA runtime unavailable ({exc}); switched Whisper to CPU int8."
            self.device = "cpu"
            self.compute_type = "int8"
            if self.cpu_threads <= 0:
                self.cpu_threads = min(4, max(1, (os.cpu_count() or 4) // 2))
        return self.load()

    def is_loaded(self) -> bool:
        return self._model is not None

    def unload(self) -> None:
        with self._lock:
            self._batched = None
            self._model = None

    def load(self) -> float:
        with self._lock:
            if self._model is not None:
                return 0.0

            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            t0 = time.perf_counter()
            if self.device == "cuda":
                cuda_count = ctranslate2.get_cuda_device_count()
                if cuda_count <= 0:
                    raise RuntimeError(
                        "CUDA requested, but CTranslate2 detected 0 CUDA devices. "
                        "Check NVIDIA driver, CUDA 12 runtime DLLs, and GPU availability."
                    )
                supported = ctranslate2.get_supported_compute_types("cuda")
                if self.compute_type not in supported:
                    raise RuntimeError(
                        f"Compute type '{self.compute_type}' is not supported on CUDA. Supported: {sorted(supported)}"
                    )
                if "large" in self.model_size.lower() and self.engine_id == "whisper" and self.compute_type == "int8_float16":
                    avail_commit = query_system_hardware().get("commit_available_gb")
                    gpu_info = query_gpu_telemetry()
                    total_vram = gpu_info.get("memory_total_mb") if isinstance(gpu_info, dict) else None
                    # On 4GB VRAM GPUs or constrained host commit, int8 loads 3x faster & runs ~30% faster with matching WER
                    if (avail_commit is not None and avail_commit < 8.0) or (isinstance(total_vram, (int, float)) and total_vram <= 4500):
                        self.compute_type = "int8"

            def _load_cpu_with_mem_retry(initial_exc: Exception) -> None:
                import gc

                last_exc: Exception = initial_exc
                cur = self.cpu_threads if self.cpu_threads > 0 else 8
                candidates = [t for t in (4, 2, 1) if t < cur]
                if not candidates:
                    candidates = [1]
                for retry_threads in candidates:
                    gc.collect()
                    try:
                        self.device = "cpu"
                        self.compute_type = "int8"
                        self.cpu_threads = retry_threads
                        self._model = WhisperModel(
                            self.model_size,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=retry_threads,
                        )
                        if self.use_batched:
                            self._batched = BatchedInferencePipeline(model=self._model)
                        return
                    except Exception as r_exc:
                        self._model = None
                        self._batched = None
                        last_exc = r_exc
                        if not any(k in str(r_exc).lower() for k in ("mkl_malloc", "out of memory", "1455", "paging file", "alloc")):
                            break
                raise last_exc

            try:
                load_kwargs: dict[str, Any] = {
                    "device": self.device,
                    "compute_type": self.compute_type,
                }
                if self.cpu_threads > 0:
                    load_kwargs["cpu_threads"] = self.cpu_threads
                self._model = WhisperModel(self.model_size, **load_kwargs)
                if self.use_batched:
                    self._batched = BatchedInferencePipeline(model=self._model)
            except Exception as exc:
                self._model = None
                self._batched = None
                err_low = str(exc).lower()
                is_mem_err = any(k in err_low for k in ("mkl_malloc", "out of memory", "1455", "paging file", "alloc"))
                if self.device == "cuda" and self.compute_type != "int8" and is_mem_err:
                    import gc
                    gc.collect()
                    try:
                        self.compute_type = "int8"
                        self._model = WhisperModel(
                            self.model_size,
                            device="cuda",
                            compute_type="int8",
                        )
                        if self.use_batched:
                            self._batched = BatchedInferencePipeline(model=self._model)
                        return time.perf_counter() - t0
                    except Exception as retry_exc:
                        exc = retry_exc
                        self._model = None
                        self._batched = None
                        is_mem_err = any(k in str(exc).lower() for k in ("mkl_malloc", "out of memory", "1455", "paging file", "alloc"))
                if self.device == "cpu" and is_mem_err:
                    try:
                        _load_cpu_with_mem_retry(exc)
                        return time.perf_counter() - t0
                    except Exception as cpu_mem_exc:
                        exc = cpu_mem_exc
                if self._is_cuda_runtime_error(exc):
                    self._cuda_fallback_reason = f"CUDA runtime unavailable ({exc}); switched Whisper to CPU int8."
                    self.device = "cpu"
                    self.compute_type = "int8"
                    if self.cpu_threads <= 0:
                        self.cpu_threads = min(4, max(1, (os.cpu_count() or 4) // 2))
                    cpu_kwargs: dict[str, Any] = {
                        "device": "cpu",
                        "compute_type": "int8",
                        "cpu_threads": self.cpu_threads,
                    }
                    try:
                        self._model = WhisperModel(self.model_size, **cpu_kwargs)
                        if self.use_batched:
                            self._batched = BatchedInferencePipeline(model=self._model)
                        return time.perf_counter() - t0
                    except Exception as fb_exc:
                        if any(k in str(fb_exc).lower() for k in ("mkl_malloc", "out of memory", "1455", "paging file", "alloc")):
                            _load_cpu_with_mem_retry(fb_exc)
                            return time.perf_counter() - t0
                        raise RuntimeError(
                            f"Failed to initialize {self.model_size} on {self.device} ({self.compute_type}): {fb_exc}"
                        ) from fb_exc
                raise RuntimeError(
                    f"Failed to initialize {self.model_size} on {self.device} ({self.compute_type}): {exc}"
                ) from exc

            return time.perf_counter() - t0

    def detect_language(self, audio_path: Path) -> tuple[str, float]:
        """Run explicit language identification probe without mutating caller state."""
        self.load()
        assert self._model is not None
        try:
            _, info = self._model.transcribe(
                str(audio_path),
                language=None,
                beam_size=1,
                vad_filter=True,
                without_timestamps=True,
                condition_on_previous_text=False,
            )
        except Exception as exc:
            if not self._is_cuda_runtime_error(exc):
                raise
            self._fallback_to_cpu(exc)
            assert self._model is not None
            _, info = self._model.transcribe(
                str(audio_path),
                language=None,
                beam_size=1,
                vad_filter=True,
                without_timestamps=True,
                condition_on_previous_text=False,
            )
        return str(getattr(info, "language", "auto") or "auto"), float(getattr(info, "language_probability", 0.0) or 0.0)

    def _resolve_language_hint(self, language: str) -> str | None:
        if self.forced_language_code is not None:
            return self.forced_language_code
        if language in ("mr", "hi", "en"):
            return language
        return SUPPORTED_LANGUAGES.get(language)

    def _decode_chunk_pass(
        self,
        chunk_path: Path,
        offset_sec: float,
        duration_sec: float,
        total_duration: float,
        *,
        lang_code: str | None,
        beam_size: int,
        use_vad: bool,
        vad_params: dict[str, Any] | None,
        tmp_dir: str,
        chunk_idx: int,
        progress_cb: ProgressCallback | None,
    ) -> tuple[list[RawSegment], list[WordTiming], Any, bool, bool]:
        assert self._model is not None
        if self.use_batched and self._batched is not None and use_vad:
            seg_iter, info_obj = self._batched.transcribe(
                str(chunk_path),
                language=lang_code,
                batch_size=self.batch_size,
                beam_size=beam_size,
                initial_prompt=None,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters=vad_params,
                without_timestamps=False,
            )
        else:
            seg_iter, info_obj = self._model.transcribe(
                str(chunk_path),
                language=lang_code,
                beam_size=beam_size,
                temperature=(0.0, 0.2),
                initial_prompt=None,
                word_timestamps=True,
                vad_filter=use_vad,
                vad_parameters=vad_params if use_vad else None,
                condition_on_previous_text=False,
            )

        c_segs: list[RawSegment] = []
        c_words: list[WordTiming] = []
        c_tail_rec = False
        has_unaligned = False

        for seg in seg_iter:
            seg_start = round(float(seg.start) + offset_sec, 3)
            seg_end = round(float(seg.end) + offset_sec, 3)
            seg_text = _clean_whisper_token(seg.text or "")

            seg_words: list[WordTiming] = []
            if getattr(seg, "words", None):
                for w in seg.words:
                    w_txt = _clean_whisper_token(w.word or "")
                    if not w_txt:
                        continue
                    ws = round(float(w.start) + offset_sec, 3)
                    we = round(float(w.end) + offset_sec, 3)
                    wt = _annotate_whisper_word(
                        WordTiming(
                            start=ws,
                            end=we,
                            text=w_txt,
                            probability=float(getattr(w, "probability", 0.0))
                            if getattr(w, "probability", None) is not None
                            else None,
                            source="asr",
                            raw_start=ws,
                            raw_end=we,
                            is_estimated=False,
                        ),
                        engine_id=self.engine_id,
                        default_lang=lang_code,
                    )
                    seg_words.append(wt)
                    c_words.append(wt)
            elif seg_text:
                # Never divide segment duration equally to fabricate word times;
                # preserve exact segment span and flag word timing as unavailable.
                has_unaligned = True
                for tok in seg_text.split():
                    wt = _annotate_whisper_word(
                        WordTiming(
                            start=seg_start,
                            end=seg_end,
                            text=tok,
                            source="segment_unaligned",
                            raw_start=seg_start,
                            raw_end=seg_end,
                            is_estimated=True,
                        ),
                        engine_id=self.engine_id,
                        default_lang=lang_code,
                    )
                    seg_words.append(wt)
                    c_words.append(wt)

            # Detect Whisper 224-token truncation: short final word stretched >2s to chunk end
            if (
                len(seg_words) >= 2
                and seg_end >= (offset_sec + duration_sec - 0.5)
                and (seg_words[-1].end - seg_words[-1].start) > 2.0
                and len(seg_words[-1].text.strip(".,?!।")) <= 3
                and seg_words[-1].source == "asr"
            ):
                trunc_word = seg_words.pop()
                if c_words and c_words[-1] is trunc_word:
                    c_words.pop()
                resume_at = seg_words[-1].end if seg_words else trunc_word.start
                remaining = (offset_sec + duration_sec) - resume_at
                if remaining > 1.2:
                    tail_wav = Path(tmp_dir) / f"tail_{chunk_idx}.wav"
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-ss", f"{max(0.0, resume_at - offset_sec):.3f}",
                            "-i", str(chunk_path), "-c", "copy", str(tail_wav),
                        ],
                        capture_output=True,
                    )
                    if tail_wav.exists() and tail_wav.stat().st_size > 1000:
                        tail_iter, _ = self._model.transcribe(
                            str(tail_wav),
                            language=lang_code,
                            beam_size=beam_size,
                            temperature=(0.0, 0.2),
                            initial_prompt=None,
                            word_timestamps=True,
                            vad_filter=False,
                            condition_on_previous_text=False,
                        )
                        tail_segs = list(tail_iter)
                        if tail_segs:
                            c_tail_rec = True
                            seg_end = round(resume_at, 3)
                            seg_text = " ".join(w.text for w in seg_words).strip()
                            c_segs.append(
                                RawSegment(
                                    start=seg_start,
                                    end=seg_end,
                                    text=seg_text,
                                    words=seg_words,
                                    avg_logprob=getattr(seg, "avg_logprob", None),
                                    no_speech_prob=getattr(seg, "no_speech_prob", None),
                                    word_timing_available=not has_unaligned,
                                )
                            )
                            for tseg in tail_segs:
                                t_words: list[WordTiming] = []
                                tseg_s = round(float(tseg.start) + resume_at, 3)
                                tseg_e = round(float(tseg.end) + resume_at, 3)
                                for tw in getattr(tseg, "words", None) or []:
                                    tw_txt = _clean_whisper_token(tw.word or "")
                                    if not tw_txt:
                                        continue
                                    tws = round(float(tw.start) + resume_at, 3)
                                    twe = round(float(tw.end) + resume_at, 3)
                                    tw_obj = _annotate_whisper_word(
                                        WordTiming(
                                            start=tws,
                                            end=twe,
                                            text=tw_txt,
                                            probability=float(getattr(tw, "probability", 0.0))
                                            if getattr(tw, "probability", None) is not None
                                            else None,
                                            source="asr",
                                            raw_start=tws,
                                            raw_end=twe,
                                            is_estimated=False,
                                        ),
                                        engine_id=self.engine_id,
                                        default_lang=lang_code,
                                    )
                                    t_words.append(tw_obj)
                                    c_words.append(tw_obj)
                                c_segs.append(
                                    RawSegment(
                                        start=tseg_s,
                                        end=tseg_e,
                                        text=_clean_whisper_token(tseg.text or ""),
                                        words=t_words,
                                        word_timing_available=bool(t_words),
                                    )
                                )
                            continue

            c_segs.append(
                RawSegment(
                    start=seg_start,
                    end=seg_end,
                    text=seg_text,
                    words=seg_words,
                    avg_logprob=getattr(seg, "avg_logprob", None),
                    no_speech_prob=getattr(seg, "no_speech_prob", None),
                    word_timing_available=not any(w.source == "segment_unaligned" for w in seg_words),
                )
            )
            if progress_cb and total_duration > 0:
                pct = min(90.0, 25.0 + 65.0 * (seg_end / total_duration))
                progress_cb(pct, f"Transcribing on {self.device.upper()} ({seg_end:.1f}s / {total_duration:.1f}s)")

        # Defense-in-depth: collapse extreme consecutive identical-word decoder loops (>=4 in a row).
        cleaned_words: list[WordTiming] = []
        run_norm = ""
        run_len = 0
        for w in c_words:
            norm = re.sub(r"[^\w\u0900-\u097F]+", "", w.text or "").lower()
            if norm and norm == run_norm:
                run_len += 1
                if run_len >= 4:
                    continue
            else:
                run_norm = norm
                run_len = 1
            cleaned_words.append(w)

        return c_segs, cleaned_words, info_obj, c_tail_rec, has_unaligned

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
        _ = script_mode
        load_sec = self.load()
        assert self._model is not None

        total_duration = wav_duration(audio_path)
        quality = analyze_audio_quality(audio_path)
        lang_code = self._resolve_language_hint(language)

        vad_params = (
            {
                "threshold": 0.30,
                "min_silence_duration_ms": vad_min_silence_ms,
                "speech_pad_ms": vad_speech_pad_ms,
            }
            if vad_filter
            else None
        )

        raw_segments: list[RawSegment] = []
        all_words: list[WordTiming] = []
        detected_lang: str | None = lang_code
        detected_prob: float = 1.0 if lang_code else 0.0
        tail_recovered = False
        vad_retried_regions = 0
        any_unaligned = False

        t_transcribe_start = time.perf_counter()
        # Use 24s chunks with 0.75s overlap for recordings > 36s so boundaries never lock script/hallucinate
        effective_chunk = chunk_length_sec if chunk_length_sec > 0 else (24 if total_duration > 36.0 else 0)

        with tempfile.TemporaryDirectory(prefix="subtitle_chunks_") as tmp_dir:
            chunks = split_wav_into_chunks(
                audio_path,
                total_duration=total_duration,
                chunk_length_sec=effective_chunk,
                work_dir=Path(tmp_dir),
                overlap_sec=0.75,
            )

            for attempt in range(2):
                raw_segments = []
                all_words = []
                tail_recovered = False
                vad_retried_regions = 0
                any_unaligned = False
                try:
                    for chunk_idx, chunk in enumerate(chunks):
                        if progress_cb and len(chunks) > 1:
                            pct = 25.0 + 60.0 * (chunk.offset_sec / max(0.1, total_duration))
                            progress_cb(pct, f"Transcribing chunk {chunk_idx + 1}/{len(chunks)} on {self.device.upper()}")

                        chunk_segs, chunk_words, info, chunk_tail_rec, chunk_unaligned = self._decode_chunk_pass(
                            chunk.path,
                            chunk.offset_sec,
                            chunk.duration_sec,
                            total_duration,
                            lang_code=lang_code,
                            beam_size=beam_size,
                            use_vad=vad_filter,
                            vad_params=vad_params,
                            tmp_dir=tmp_dir,
                            chunk_idx=chunk_idx,
                            progress_cb=progress_cb,
                        )

                        # Energy-backed VAD safety guard: never let VAD silently drop real speech!
                        if vad_filter:
                            uncovered_empty = not chunk_words and chunk_speech_energy_active(
                                audio_path,
                                chunk.offset_sec,
                                chunk.offset_sec + chunk.duration_sec,
                                noise_floor_dbfs=quality.noise_floor_dbfs,
                            )
                            missing_tail = (
                                bool(chunk_words)
                                and (chunk.offset_sec + chunk.duration_sec - chunk_words[-1].end) > 3.0
                                and chunk_speech_energy_active(
                                    audio_path,
                                    chunk_words[-1].end + 0.2,
                                    chunk.offset_sec + chunk.duration_sec,
                                    noise_floor_dbfs=quality.noise_floor_dbfs,
                                )
                            )
                            missing_head = (
                                bool(chunk_words)
                                and (chunk_words[0].start - chunk.offset_sec) > 2.5
                                and chunk_speech_energy_active(
                                    audio_path,
                                    chunk.offset_sec,
                                    chunk_words[0].start - 0.2,
                                    noise_floor_dbfs=quality.noise_floor_dbfs,
                                )
                            )
                            missing_gap = len(chunk_words) >= 2 and any(
                                (chunk_words[k + 1].start - chunk_words[k].end) > 4.0
                                and chunk_speech_energy_active(
                                    audio_path,
                                    chunk_words[k].end + 0.3,
                                    chunk_words[k + 1].start - 0.3,
                                    noise_floor_dbfs=quality.noise_floor_dbfs,
                                )
                                for k in range(len(chunk_words) - 1)
                            )
                            if uncovered_empty or missing_tail or missing_head or missing_gap:
                                r_segs, r_words, r_info, r_tail, r_unaligned = self._decode_chunk_pass(
                                    chunk.path,
                                    chunk.offset_sec,
                                    chunk.duration_sec,
                                    total_duration,
                                    lang_code=lang_code,
                                    beam_size=beam_size,
                                    use_vad=False,
                                    vad_params=None,
                                    tmp_dir=tmp_dir,
                                    chunk_idx=chunk_idx,
                                    progress_cb=progress_cb,
                                )
                                if len(r_words) > len(chunk_words):
                                    vad_retried_regions += 1
                                    chunk_segs, chunk_words, info, chunk_tail_rec, chunk_unaligned = (
                                        r_segs,
                                        r_words,
                                        r_info,
                                        r_tail,
                                        r_unaligned,
                                    )

                        if chunk_idx == 0:
                            detected_lang = getattr(info, "language", lang_code) or lang_code
                            detected_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

                        raw_segments.extend(chunk_segs)
                        if chunk_idx == 0:
                            all_words.extend(chunk_words)
                        else:
                            all_words = deduplicate_overlap_words(all_words, chunk_words, boundary_sec=chunk.core_start_sec)

                        if chunk_tail_rec:
                            tail_recovered = True
                        if chunk_unaligned:
                            any_unaligned = True
                    break
                except Exception as exc:
                    if attempt == 0 and self._is_cuda_runtime_error(exc):
                        self._fallback_to_cpu(exc)
                        continue
                    raise

        transcribe_sec = time.perf_counter() - t_transcribe_start
        raw_text = " ".join(w.text for w in all_words).strip()

        limitations = [
            f"Verified CTranslate2 backend on {self.device.upper()} ({self.compute_type}) with initial_prompt=None.",
            "English-only forced aligners are excluded for Marathi/Hindi/Hinglish.",
        ]
        if self._cuda_fallback_reason:
            limitations.append(self._cuda_fallback_reason)
        if tail_recovered:
            limitations.append("Recovered truncated trailing speech on dense 224-token segment.")
        if vad_retried_regions:
            limitations.append(f"Retried {vad_retried_regions} chunk(s) without VAD after detecting uncovered audio energy.")
        if any_unaligned:
            limitations.append("Some segments lacked word-level DTW timestamps and are marked 'segment_unaligned'.")

        return TranscriptionResult(
            engine=self.engine_id,
            model_name=self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            language=detected_lang,
            language_probability=detected_prob,
            duration=total_duration,
            raw_text=raw_text,
            segments=raw_segments,
            words=all_words,
            alignment_method="whisper_cross_attention_dtw",
            alignment_limitations=limitations,
            model_load_sec=load_sec,
            transcribe_sec=transcribe_sec,
            metadata={
                "beam_size": beam_size,
                "vad_filter": vad_filter,
                "vad_retried_regions": vad_retried_regions,
                "initial_prompt_used": False,
                "tail_recovered": tail_recovered,
                "chunk_overlap_sec": 0.75 if len(chunks) > 1 else 0.0,
            },
        )

    def transcribe_english_validator(
        self,
        audio_path: Path,
        *,
        vad_filter: bool = True,
        vad_min_silence_ms: int = 550,
        vad_speech_pad_ms: int = 600,
    ) -> list[WordTiming]:
        """Run a fast English-mode pass over the already-loaded Whisper model solely for cross-model loanword verification."""
        self.load()
        assert self._model is not None
        total_duration = wav_duration(audio_path)
        vad_params = (
            {
                "threshold": 0.30,
                "min_silence_duration_ms": vad_min_silence_ms,
                "speech_pad_ms": vad_speech_pad_ms,
            }
            if vad_filter
            else None
        )
        effective_chunk = 24 if total_duration > 36.0 else 0
        all_words: list[WordTiming] = []
        with tempfile.TemporaryDirectory(prefix="wh_en_val_") as tmp_dir:
            chunks = split_wav_into_chunks(
                audio_path,
                total_duration=total_duration,
                chunk_length_sec=effective_chunk,
                work_dir=Path(tmp_dir),
                overlap_sec=0.75,
            )
            for attempt in range(2):
                all_words = []
                try:
                    for idx, chunk in enumerate(chunks):
                        segs, _ = self._model.transcribe(
                            str(chunk.path),
                            language="en",
                            beam_size=1,
                            temperature=(0.0, 0.2),
                            initial_prompt=None,
                            word_timestamps=True,
                            vad_filter=vad_filter,
                            vad_parameters=vad_params,
                            condition_on_previous_text=False,
                        )
                        c_words: list[WordTiming] = []
                        for seg in segs:
                            for w in getattr(seg, "words", None) or []:
                                w_txt = _clean_whisper_token(w.word or "")
                                if not w_txt:
                                    continue
                                ws = round(float(w.start) + chunk.offset_sec, 3)
                                we = round(float(w.end) + chunk.offset_sec, 3)
                                c_words.append(
                                    _annotate_whisper_word(
                                        WordTiming(
                                            start=ws,
                                            end=we,
                                            text=w_txt,
                                            probability=float(getattr(w, "probability", 0.0))
                                            if getattr(w, "probability", None) is not None
                                            else None,
                                            source="asr",
                                            raw_start=ws,
                                            raw_end=we,
                                            is_estimated=False,
                                        ),
                                        engine_id=f"{self.engine_id}_en_validator",
                                        default_lang="en",
                                    )
                                )
                        if idx == 0:
                            all_words.extend(c_words)
                        else:
                            all_words = deduplicate_overlap_words(all_words, c_words, boundary_sec=chunk.core_start_sec)
                    break
                except Exception as exc:
                    if attempt == 0 and self._is_cuda_runtime_error(exc):
                        self._fallback_to_cpu(exc)
                        continue
                    raise
        return all_words

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.engine_id,
            "display_name": self.display_name,
            "model_name": self.model_size,
            "device": self.device,
            "compute_type": self.compute_type,
            "loaded": self.is_loaded(),
        }
