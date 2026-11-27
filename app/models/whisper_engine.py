from __future__ import annotations

import os
import tempfile
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import ctranslate2
from faster_whisper import BatchedInferencePipeline, WhisperModel

from app.config import SUPPORTED_LANGUAGES
from app.models.base import ASREngine, ProgressCallback, RawSegment, TranscriptionResult, WordTiming
from app.services.audio import split_wav_into_chunks, wav_duration

# Concise domain-neutral code-switching prompts that guide script preservation
# without inventing words. Used only when user enables language-aware prompting.
_LANGUAGE_PROMPTS: dict[str, str] = {
    "marathi": "मित्रांनो, आज आपण important topic discuss करणार आहोत. Video save करा.",
    "hindi": "दोस्तों, generally college में engineering, BCA, computer science, peer pressure और offline workshop के बारे में discuss करेंगे।",
    "hinglish": "दोस्तों, generally college में engineering, BCA, computer science, peer pressure और offline workshop के बारे में discuss करेंगे।",
    "auto": "मित्रांनो, दोस्तों, generally college में engineering, skincare routine और workshop के बारे में discuss करेंगे।",
    "english": "Welcome back. Today we discuss an important topic.",
}


class WhisperEngine(ASREngine):
    """faster-whisper CUDA/CPU engine with persistent model cache and chunk offset support."""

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
    ) -> None:
        self.engine_id = engine_id
        self.display_name = display_name
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.use_batched = use_batched
        self.batch_size = batch_size
        self.forced_language_code = forced_language_code

        self._lock = threading.Lock()
        self._model: WhisperModel | None = None
        self._batched: BatchedInferencePipeline | None = None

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

            t0 = time.perf_counter()
            if self.device == "cuda":
                cuda_count = ctranslate2.get_cuda_device_count()
                if cuda_count <= 0:
                    raise RuntimeError(
                        "CUDA requested, but CTranslate2 detected 0 CUDA devices. "
                        "Check NVIDIA driver, CUDA 12 runtime DLLs (cublas64_12.dll), and GPU availability."
                    )
                supported = ctranslate2.get_supported_compute_types("cuda")
                if self.compute_type not in supported:
                    raise RuntimeError(
                        f"Compute type '{self.compute_type}' is not supported on this CUDA GPU. "
                        f"Supported types: {sorted(supported)}"
                    )

            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
                if self.use_batched:
                    self._batched = BatchedInferencePipeline(model=self._model)
            except Exception as exc:
                # Never silently fall back to CPU when CUDA fails.
                self._model = None
                self._batched = None
                raise RuntimeError(
                    f"Failed to initialize {self.model_size} on {self.device} ({self.compute_type}): {exc}"
                ) from exc

            return time.perf_counter() - t0

    def _resolve_language_hint(self, language: str) -> str | None:
        if self.forced_language_code is not None:
            return self.forced_language_code
        return SUPPORTED_LANGUAGES.get(language)

    def _resolve_initial_prompt(self, language: str) -> str | None:
        if self.forced_language_code is not None:
            return None
        return _LANGUAGE_PROMPTS.get(language)

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "auto",
        script_mode: str = "marathi_native",
        beam_size: int = 5,
        vad_filter: bool = True,
        vad_min_silence_ms: int = 600,
        vad_speech_pad_ms: int = 600,
        chunk_length_sec: int = 0,
        custom_vocab: list[str] | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        load_sec = self.load()
        assert self._model is not None

        total_duration = wav_duration(audio_path)
        lang_code = self._resolve_language_hint(language)
        initial_prompt = self._resolve_initial_prompt(language)
        if custom_vocab and self.forced_language_code is None:
            # Keep prompt concise (max 8 terms) so decoder never hits Whisper's 224-token Devanagari cap.
            vocab_str = ", ".join(custom_vocab[:8])
            initial_prompt = f"{initial_prompt} {vocab_str}.".strip() if initial_prompt else vocab_str

        vad_params = (
            {
                "threshold": 0.35,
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

        t_transcribe_start = time.perf_counter()

        # Silence-split long recordings (> 48s) at ~30s pauses when chunk_length_sec == 0
        # so long videos process safely without distorting short clips.
        effective_chunk = chunk_length_sec if chunk_length_sec > 0 else (30 if total_duration > 48.0 else 0)

        with tempfile.TemporaryDirectory(prefix="subtitle_chunks_") as tmp_dir:
            chunks = split_wav_into_chunks(
                audio_path,
                total_duration=total_duration,
                chunk_length_sec=effective_chunk,
                work_dir=Path(tmp_dir),
            )

            for chunk_idx, chunk in enumerate(chunks):
                if progress_cb and len(chunks) > 1:
                    pct = 25.0 + 65.0 * (chunk.offset_sec / max(0.1, total_duration))
                    progress_cb(pct, f"Transcribing chunk {chunk_idx + 1}/{len(chunks)} on {self.device.upper()}")

                def _decode_chunk(prompt_text: str | None) -> tuple[list[RawSegment], list[WordTiming], Any, bool]:
                    if self.use_batched and self._batched is not None and vad_filter:
                        seg_iter, info_obj = self._batched.transcribe(
                            str(chunk.path),
                            language=lang_code,
                            batch_size=self.batch_size,
                            beam_size=beam_size,
                            initial_prompt=prompt_text,
                            word_timestamps=True,
                            vad_filter=True,
                            vad_parameters=vad_params,
                            without_timestamps=False,
                        )
                    else:
                        seg_iter, info_obj = self._model.transcribe(
                            str(chunk.path),
                            language=lang_code,
                            beam_size=beam_size,
                            temperature=[0.0, 0.2, 0.4, 0.6],
                            initial_prompt=prompt_text,
                            word_timestamps=True,
                            vad_filter=vad_filter,
                            vad_parameters=vad_params,
                            condition_on_previous_text=False,
                        )

                    c_segs: list[RawSegment] = []
                    c_words: list[WordTiming] = []
                    c_tail_rec = False

                    for seg in seg_iter:
                        seg_start = round(float(seg.start) + chunk.offset_sec, 3)
                        seg_end = round(float(seg.end) + chunk.offset_sec, 3)
                        seg_text = (seg.text or "").replace("\ufffd", "").strip()

                        seg_words: list[WordTiming] = []
                        if getattr(seg, "words", None):
                            for w in seg.words:
                                w_txt = (w.word or "").replace("\ufffd", "").strip()
                                wt = WordTiming(
                                    start=round(float(w.start) + chunk.offset_sec, 3),
                                    end=round(float(w.end) + chunk.offset_sec, 3),
                                    text=w_txt,
                                    probability=float(getattr(w, "probability", 0.0))
                                    if getattr(w, "probability", None) is not None
                                    else None,
                                    source="asr",
                                )
                                if wt.text:
                                    seg_words.append(wt)
                                    c_words.append(wt)
                        elif seg_text:
                            # Explicit fallback flag: never fabricate equal-duration timings silently.
                            tokens = seg_text.split()
                            span = max(0.1, seg_end - seg_start)
                            step = span / max(1, len(tokens))
                            for idx, tok in enumerate(tokens):
                                wt = WordTiming(
                                    start=round(seg_start + idx * step, 3),
                                    end=round(seg_start + (idx + 1) * step, 3),
                                    text=tok,
                                    source="estimated_segment_only",
                                )
                                seg_words.append(wt)
                                c_words.append(wt)

                        # Detect Whisper 224-token Devanagari window truncation:
                        # last word is a short fragment stretched > 2.0s to chunk end.
                        if (
                            len(seg_words) >= 2
                            and seg_end >= (chunk.offset_sec + chunk.duration_sec - 0.5)
                            and (seg_words[-1].end - seg_words[-1].start) > 2.0
                            and len(seg_words[-1].text.strip(".,?!।")) <= 3
                        ):
                            trunc_word = seg_words.pop()
                            if c_words and c_words[-1] is trunc_word:
                                c_words.pop()
                            resume_at = seg_words[-1].end if seg_words else trunc_word.start
                            remaining = (chunk.offset_sec + chunk.duration_sec) - resume_at
                            if remaining > 1.2:
                                import subprocess
                                tail_wav = Path(tmp_dir) / f"tail_{chunk_idx}.wav"
                                subprocess.run(
                                    [
                                        "ffmpeg", "-y", "-ss", f"{max(0.0, resume_at - chunk.offset_sec):.3f}",
                                        "-i", str(chunk.path), "-c", "copy", str(tail_wav),
                                    ],
                                    capture_output=True,
                                )
                                if tail_wav.exists() and tail_wav.stat().st_size > 1000:
                                    tail_iter, _ = self._model.transcribe(
                                        str(tail_wav),
                                        language=lang_code,
                                        beam_size=beam_size,
                                        temperature=[0.0, 0.2, 0.4],
                                        initial_prompt=prompt_text,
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
                                            )
                                        )
                                        for tseg in tail_segs:
                                            t_words: list[WordTiming] = []
                                            for tw in getattr(tseg, "words", None) or []:
                                                tw_obj = WordTiming(
                                                    start=round(float(tw.start) + resume_at, 3),
                                                    end=round(float(tw.end) + resume_at, 3),
                                                    text=(tw.word or "").replace("\ufffd", "").strip(),
                                                    probability=float(getattr(tw, "probability", 0.0))
                                                    if getattr(tw, "probability", None) is not None
                                                    else None,
                                                    source="asr",
                                                )
                                                if tw_obj.text:
                                                    t_words.append(tw_obj)
                                                    c_words.append(tw_obj)
                                            c_segs.append(
                                                RawSegment(
                                                    start=round(float(tseg.start) + resume_at, 3),
                                                    end=round(float(tseg.end) + resume_at, 3),
                                                    text=(tseg.text or "").replace("\ufffd", "").strip(),
                                                    words=t_words,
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
                            )
                        )

                        if progress_cb and total_duration > 0:
                            pct = min(90.0, 25.0 + 65.0 * (seg_end / total_duration))
                            progress_cb(pct, f"Transcribing on {self.device.upper()} ({seg_end:.1f}s / {total_duration:.1f}s)")

                    return c_segs, c_words, info_obj, c_tail_rec

                chunk_segs, chunk_words, info, chunk_tail_rec = _decode_chunk(initial_prompt)

                # Guard against Whisper echoing initial_prompt or collapsing on dense code-switched chunks
                if initial_prompt:
                    chunk_txt = " ".join(s.text for s in chunk_segs).strip().lower()
                    prompt_cmp = initial_prompt.strip().lower()
                    echo_ratio = SequenceMatcher(None, chunk_txt, prompt_cmp).ratio() if chunk_txt else 0.0
                    collapsed_long_chunk = chunk.duration_sec >= 12.0 and len(chunk_words) <= 15
                    if echo_ratio >= 0.45 or (collapsed_long_chunk and chunk_idx > 0):
                        retry_segs, retry_words, retry_info, retry_tail_rec = _decode_chunk(None)
                        if len(retry_words) > len(chunk_words):
                            chunk_segs, chunk_words, info, chunk_tail_rec = (
                                retry_segs,
                                retry_words,
                                retry_info,
                                retry_tail_rec,
                            )

                if chunk_idx == 0:
                    detected_lang = getattr(info, "language", lang_code) or lang_code
                    detected_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

                raw_segments.extend(chunk_segs)
                all_words.extend(chunk_words)
                if chunk_tail_rec:
                    tail_recovered = True

        transcribe_sec = time.perf_counter() - t_transcribe_start
        raw_text = " ".join(s.text for s in raw_segments if s.text).strip()

        limitations = [
            "Whisper Large-v3 uses cross-attention DTW for word timings; English-only forced aligners are not used for Marathi/Hindi."
        ]
        if tail_recovered:
            limitations.append(
                "Detected Whisper 224-token Devanagari window truncation on a dense segment and automatically recovered the trailing speech window."
            )
        if any(w.source == "estimated_segment_only" for w in all_words):
            limitations.append("Some segments lacked token-level DTW timings and fell back to flagged segment spans.")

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
                "use_batched": self.use_batched and vad_filter,
                "initial_prompt_used": initial_prompt is not None,
                "tail_recovered": tail_recovered,
            },
        )

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.engine_id,
            "display_name": self.display_name,
            "model_name": self.model_size,
            "device": self.device,
            "compute_type": self.compute_type,
            "loaded": self.is_loaded(),
        }
