from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from app.config import MODELS_DIR, configure_cuda_dll_paths

configure_cuda_dll_paths()

import numpy as np
import onnx_asr
import onnxruntime as ort
from huggingface_hub import snapshot_download

from app.models.base import ASREngine, ProgressCallback, RawSegment, TranscriptionResult, WordTiming
from app.services.audio import deduplicate_overlap_words, split_wav_into_chunks, wav_duration

INDIC_CONFORMER_REPOS: dict[str, str] = {
    "marathi": "OpenVoiceOS/ai4bharat-indicconformer-mr-onnx",
    "mr": "OpenVoiceOS/ai4bharat-indicconformer-mr-onnx",
    "marathi_english": "OpenVoiceOS/ai4bharat-indicconformer-mr-onnx",
    "hindi": "OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
    "hi": "OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
    "hindi_english": "OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
}


def ctc_tokens_to_words(
    tokens: list[str],
    timestamps: list[float],
    offset_sec: float = 0.0,
    chunk_duration: float | None = None,
    *,
    token_end_timestamps: list[float] | None = None,
    token_probs: list[float] | None = None,
    frame_step_sec: float = 0.04,
) -> list[WordTiming]:
    """Group subword CTC tokens + measured CTC emission frames into word-level timings.

    When token_end_timestamps are provided (directly from encoder frame spans), end times
    come strictly from the last non-blank frame emitted for that token rather than a fixed +140ms guess.
    """
    if not tokens or not timestamps:
        return []

    end_list = token_end_timestamps if (token_end_timestamps and len(token_end_timestamps) == len(tokens)) else None
    prob_list = token_probs if (token_probs and len(token_probs) == len(tokens)) else None

    word_groups: list[tuple[str, float, float, float | None, bool]] = []
    cur_chars: list[str] = []
    cur_start: float | None = None
    cur_end: float | None = None
    cur_probs: list[float] = []
    has_measured_ends = end_list is not None

    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        t_start = float(timestamps[idx]) + offset_sec
        t_end = (float(end_list[idx]) + offset_sec) if end_list else (t_start + frame_step_sec)
        starts_new_word = tok.startswith(" ") or tok.startswith("▁")
        clean_tok = tok.lstrip(" ▁")

        if starts_new_word and cur_chars:
            word_text = "".join(cur_chars).strip()
            if word_text and cur_start is not None and cur_end is not None:
                mean_p = (sum(cur_probs) / len(cur_probs)) if cur_probs else None
                word_groups.append((word_text, cur_start, cur_end, mean_p, has_measured_ends))
            cur_chars = []
            cur_start = None
            cur_end = None
            cur_probs = []

        if not clean_tok:
            continue

        if cur_start is None:
            cur_start = t_start
        cur_chars.append(clean_tok)
        cur_end = max(cur_end or t_end, t_end)
        if prob_list is not None:
            cur_probs.append(float(prob_list[idx]))

    if cur_chars and cur_start is not None and cur_end is not None:
        word_text = "".join(cur_chars).strip()
        if word_text:
            mean_p = (sum(cur_probs) / len(cur_probs)) if cur_probs else None
            word_groups.append((word_text, cur_start, cur_end, mean_p, has_measured_ends))

    words: list[WordTiming] = []
    max_end = (offset_sec + chunk_duration) if chunk_duration else None
    for idx, (text, start, measured_end, mean_p, measured) in enumerate(word_groups):
        next_start = word_groups[idx + 1][1] if idx + 1 < len(word_groups) else max_end
        end = max(start + frame_step_sec, measured_end)
        if next_start is not None:
            end = min(end, max(start + 0.04, next_start))
        words.append(
            WordTiming(
                start=round(start, 3),
                end=round(end, 3),
                text=text,
                probability=round(mean_p, 4) if mean_p is not None else None,
                source="ctc_frame" if measured else "ctc",
                raw_start=round(start, 3),
                raw_end=round(end, 3),
                is_estimated=True,  # CTC frame step is quantized at 40ms unless refined by forced alignment
            )
        )
    return words


def _decode_ctc_with_frame_spans(
    asr_core: Any,
    wav_path: Path,
    offset_sec: float,
    chunk_duration: float,
) -> tuple[str, list[WordTiming], float]:
    """Run Conformer encoder and extract per-token frame spans (start_frame .. last_frame) from logprobs."""
    from onnx_asr.utils import read_wav_files

    waveforms, waveforms_len, _sr = read_wav_files(str(wav_path), 16_000, None)
    features, features_len = asr_core._preprocessor(waveforms, waveforms_len)
    encoder_out, encoder_out_lens = asr_core._encode(features, features_len)

    t_len = int(encoder_out_lens[0])
    frame_step = float(getattr(asr_core, "window_step", 0.01)) * float(getattr(asr_core, "_subsampling_factor", 8))
    probs_frame = encoder_out[0, :t_len]  # logprobs [T, V]
    arg_ids = np.argmax(probs_frame, axis=-1)
    blank_idx = int(getattr(asr_core, "_blank_idx", probs_frame.shape[-1] - 1))
    vocab = asr_core._vocab

    tokens: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    tok_probs: list[float] = []

    i = 0
    while i < t_len:
        tid = int(arg_ids[i])
        if tid == blank_idx:
            i += 1
            continue
        # Repeated identical non-blank frames span the acoustic duration of this CTC emission
        j = i
        max_lp = float(probs_frame[j, tid])
        while j + 1 < t_len and int(arg_ids[j + 1]) == tid:
            j += 1
            max_lp = max(max_lp, float(probs_frame[j, tid]))

        # Also check immediate trailing frame if posterior stays non-trivial (> 0.15) before blank collapse
        end_frame = j
        if end_frame + 1 < t_len and int(arg_ids[end_frame + 1]) == blank_idx:
            if float(np.exp(probs_frame[end_frame + 1, tid])) >= 0.15:
                end_frame += 1

        tokens.append(vocab[tid])
        starts.append(i * frame_step)
        ends.append((end_frame + 1) * frame_step)
        tok_probs.append(float(np.exp(max_lp)))
        i = j + 1

    raw_text = re.sub(asr_core.DECODE_SPACE_PATTERN, lambda x: " " if x.group(1) else "", "".join(tokens)).strip()
    words = ctc_tokens_to_words(
        tokens,
        starts,
        offset_sec=offset_sec,
        chunk_duration=chunk_duration,
        token_end_timestamps=ends,
        token_probs=tok_probs,
        frame_step_sec=frame_step,
    )
    return raw_text, words, frame_step


class IndicConformerEngine(ASREngine):
    """AI4Bharat IndicConformer ONNX engine (Marathi & Hindi) with verified CUDA provider and frame spans."""

    engine_id = "indic_conformer"
    display_name = "AI4Bharat IndicConformer (ONNX)"

    def __init__(self, *, device: str = "cuda", quantization: str | None = None, cpu_threads: int = 0) -> None:
        self.requested_device = device
        self.cpu_threads = cpu_threads
        # Use FP32 (model.onnx + model.onnx_data) on both CUDA and CPU because OpenVoiceOS int8 ConvInteger(10) ops are unimplemented in ONNX Runtime 1.23.x.
        self.quantization = quantization
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self._active_providers: dict[str, list[str]] = {}
        self._provider: str = "CPUExecutionProvider"
        self._precisions: dict[str, str] = {}
        self._precision: str = "int8" if quantization == "int8" else "fp32"

    def _local_model_dir(self, language: str) -> Path:
        code = "mr" if language in ("marathi", "mr") else "hi"
        model_id = f"indicconformer-{code}-onnx"
        try:
            from app.services.model_manager import resolve_model_path

            reg_path = resolve_model_path(model_id)
            if reg_path is not None:
                return reg_path
        except Exception:
            pass
        return MODELS_DIR / model_id

    def is_loaded(self, language: str | None = None) -> bool:
        if language:
            repo = INDIC_CONFORMER_REPOS.get(language, language)
            return repo in self._models
        return bool(self._models)

    def unload(self) -> None:
        with self._lock:
            self._models.clear()
            self._active_providers.clear()
            self._precisions.clear()

    def load_for_language(self, language: str) -> tuple[Any, float]:
        repo = INDIC_CONFORMER_REPOS.get(language)
        if not repo:
            raise RuntimeError(
                f"AI4Bharat IndicConformer ONNX supports Marathi ('marathi') and Hindi ('hindi') only, not '{language}'."
            )
        with self._lock:
            if repo in self._models:
                return self._models[repo], 0.0

            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            t0 = time.perf_counter()

            local_dir = self._local_model_dir(language)
            avail = ort.get_available_providers()
            use_cuda = self.requested_device == "cuda" and "CUDAExecutionProvider" in avail

            patterns = ["config.json", "vocab.txt", "model.onnx", "model.onnx_data"]
            has_fp32_ready = (local_dir / "vocab.txt").exists() and (local_dir / "model.onnx").exists() and (local_dir / "model.onnx_data").exists()
            if not has_fp32_ready:
                # Never overwrite a read-only HF cache directory cleanly unless downloading into MODELS_DIR
                dl_dir = local_dir if not (local_dir / "model.int8.onnx").exists() or os.access(local_dir, os.W_OK) else (MODELS_DIR / f"indicconformer-{'mr' if language in ('marathi', 'mr') else 'hi'}-onnx")
                snapshot_download(repo, local_dir=str(dl_dir), allow_patterns=patterns)
                local_dir = dl_dir

            has_fp32 = (local_dir / "model.onnx").exists()
            has_int8 = (local_dir / "model.int8.onnx").exists()
            req_dev = (self.requested_device or "cpu").lower()
            use_ep = (
                ("CoreMLExecutionProvider" if req_dev == "coreml" and "CoreMLExecutionProvider" in avail else None)
                or ("DmlExecutionProvider" if req_dev == "dml" and "DmlExecutionProvider" in avail else None)
                or ("OpenVINOExecutionProvider" if req_dev == "openvino" and "OpenVINOExecutionProvider" in avail else None)
            )
            use_fp32 = has_fp32 or (not has_int8)
            quant = None if use_fp32 else "int8"
            if use_cuda and use_fp32:
                providers: list[str] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                provider_opts: list[dict[str, Any]] = [
                    {
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "cudnn_conv_use_max_workspace": "0",
                    },
                    {},
                ]
            elif use_ep and use_fp32:
                providers = [use_ep, "CPUExecutionProvider"]
                provider_opts = [{}, {}]
            else:
                providers = ["CPUExecutionProvider"]
                provider_opts = [{}]

            so = ort.SessionOptions()
            so.enable_mem_pattern = False
            so.enable_cpu_mem_arena = False
            if not (use_cuda and use_fp32):
                so.intra_op_num_threads = self.cpu_threads if self.cpu_threads > 0 else min(6, max(1, (os.cpu_count() or 4) // 2))

            try:
                adapter = onnx_asr.load_model(
                    "nemo-conformer-ctc",
                    path=str(local_dir),
                    quantization=quant,
                    sess_options=so,
                    providers=providers,
                    provider_options=provider_opts,
                    preprocessor_config={"providers": ["CPUExecutionProvider"]},
                    resampler_config={"providers": ["CPUExecutionProvider"]},
                )
            except Exception:
                if providers != ["CPUExecutionProvider"]:
                    # Clean CPU fallback when an unverified accelerator provider rejects Conformer CTC ops
                    quant = None if has_fp32 else "int8"
                    adapter = onnx_asr.load_model(
                        "nemo-conformer-ctc",
                        path=str(local_dir),
                        quantization=quant,
                        sess_options=so,
                        providers=["CPUExecutionProvider"],
                        provider_options=[{}],
                        preprocessor_config={"providers": ["CPUExecutionProvider"]},
                        resampler_config={"providers": ["CPUExecutionProvider"]},
                    )
                else:
                    raise
            active = adapter.asr._model.get_providers()
            prec = "int8" if quant == "int8" else "fp32"
            self._active_providers[repo] = active
            self._provider = active[0] if active else "CPUExecutionProvider"
            self._precisions[repo] = prec
            self._precision = prec
            self._models[repo] = adapter
            return adapter, time.perf_counter() - t0

    def load(self) -> float:
        _, dt = self.load_for_language("marathi")
        return dt

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str = "marathi",
        script_mode: str = "marathi_native",
        beam_size: int = 5,
        vad_filter: bool = True,
        vad_min_silence_ms: int = 550,
        vad_speech_pad_ms: int = 600,
        chunk_length_sec: int = 0,
        progress_cb: ProgressCallback | None = None,
    ) -> TranscriptionResult:
        _ = (script_mode, beam_size, vad_filter, vad_min_silence_ms, vad_speech_pad_ms)
        repo = INDIC_CONFORMER_REPOS.get(language)
        if not repo:
            raise RuntimeError(
                f"IndicConformer engine supports 'marathi' and 'hindi'. Got '{language}'."
            )

        adapter, load_sec = self.load_for_language(language)
        active_providers = self._active_providers.get(repo, ["CPUExecutionProvider"])
        actual_provider = active_providers[0] if active_providers else "CPUExecutionProvider"
        is_cuda = "CUDA" in actual_provider
        total_duration = wav_duration(audio_path)

        # Keep Conformer chunks <= 18s (with overlap) so 4GB CUDA BFCArena never fragments or OOMs
        effective_chunk = chunk_length_sec if chunk_length_sec > 0 else (15 if total_duration > 20.0 else 0)

        all_words: list[WordTiming] = []
        raw_segments: list[RawSegment] = []
        frame_step_sec = 0.04

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="indic_chunks_") as tmp_dir:
            chunks = split_wav_into_chunks(
                audio_path,
                total_duration=total_duration,
                chunk_length_sec=effective_chunk,
                work_dir=Path(tmp_dir),
                overlap_sec=0.75,
            )
            for idx, chunk in enumerate(chunks):
                if progress_cb:
                    pct = 25.0 + 60.0 * (idx / max(1, len(chunks)))
                    progress_cb(pct, f"Running IndicConformer ({actual_provider}) chunk {idx + 1}/{len(chunks)}")

                chunk_text, chunk_words, frame_step_sec = _decode_ctc_with_frame_spans(
                    adapter.asr,
                    chunk.path,
                    offset_sec=chunk.offset_sec,
                    chunk_duration=chunk.duration_sec,
                )
                if idx == 0:
                    all_words.extend(chunk_words)
                else:
                    all_words = deduplicate_overlap_words(all_words, chunk_words, boundary_sec=chunk.core_start_sec)

                if chunk_text:
                    raw_segments.append(
                        RawSegment(
                            start=round(chunk.offset_sec, 3),
                            end=round(chunk.offset_sec + chunk.duration_sec, 3),
                            text=chunk_text,
                            words=chunk_words,
                        )
                    )

        transcribe_sec = time.perf_counter() - t0
        lang_code = "mr" if language in ("marathi", "mr", "marathi_english") else "hi"
        annotated_words: list[WordTiming] = []
        for w in all_words:
            has_dev = bool(re.search(r"[\u0900-\u097F]", w.text))
            is_lat = bool(re.search(r"[A-Za-z]", w.text)) and not has_dev
            annotated_words.append(
                replace(
                    w,
                    raw_text=w.raw_text if w.raw_text is not None else w.text,
                    spoken_language="en" if is_lat else lang_code,
                    output_script="Latin" if is_lat else "Devanagari",
                    source_model="indic_conformer",
                    review_status="verified",
                )
            )
        all_words = annotated_words
        raw_text = " ".join(w.text for w in all_words).strip()

        limitations = [
            f"IndicConformer outputs native Devanagari without native punctuation; CTC token frames quantized at {int(round(frame_step_sec * 1000))}ms.",
            f"Verified active ONNX Runtime provider: {actual_provider} (requested: {self.requested_device}).",
        ]
        if self.requested_device == "cuda" and not is_cuda:
            limitations.append("WARNING: CUDAExecutionProvider fallback occurred; running on CPUExecutionProvider.")

        loaded_prec = self._precisions.get(repo, self._precision)
        return TranscriptionResult(
            engine=self.engine_id,
            model_name=f"{repo} ({loaded_prec})",
            device="cuda" if is_cuda else "cpu",
            compute_type=loaded_prec,
            language=lang_code,
            language_probability=1.0,
            duration=total_duration,
            raw_text=raw_text,
            segments=raw_segments,
            words=all_words,
            alignment_method="indic_conformer_ctc_frames",
            alignment_limitations=limitations,
            model_load_sec=load_sec,
            transcribe_sec=transcribe_sec,
            metadata={
                "repo": repo,
                "onnx_provider": actual_provider,
                "active_providers": active_providers,
                "frame_step_sec": frame_step_sec,
                "chunk_overlap_sec": 0.75 if len(chunks) > 1 else 0.0,
            },
        )

    def info(self) -> dict[str, Any]:
        is_cuda = "CUDA" in self._provider
        return {
            "engine": self.engine_id,
            "display_name": self.display_name,
            "model_name": "ai4bharat/indicconformer-onnx (mr/hi)",
            "device": "cuda" if is_cuda else "cpu",
            "onnx_provider": self._provider,
            "compute_type": self._precision,
            "loaded": self.is_loaded(),
        }
