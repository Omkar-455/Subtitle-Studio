# Subtitle Studio (Local Indian-Language Subtitle Generator)

A local-first web application for generating, editing, previewing, and exporting accurate **Marathi, Hindi, English, and Hinglish** subtitles on your own computer.

## Key Capabilities
- **Modular ASR Engines**:
  - **Whisper Large-v3 (`faster-whisper` on CUDA)**: Multilingual GPU inference with language-aware code-switching prompts, silence-aware chunk splitting (prevents Devanagari decoder truncation), persistent model caching, and configurable precision (`int8_float16` default for 4 GB VRAM, `float16`, `int8`).
  - **AI4Bharat IndicConformer ONNX (`marathi`, `hindi`)**: MIT-licensed ONNX Conformer CTC model (`OpenVoiceOS/ai4bharat-indicconformer-mr-onnx`, `hi-onnx`) delivering higher Marathi/Hindi Devanagari accuracy, 8x–18x faster inference, and CTC frame-level token timestamps. *(Limitation: outputs Devanagari only without Roman English or punctuation.)*
  - **Whisper-Hindi2Hinglish-Swift (`hinglish_ct2`)**: Apache-2.0 Roman Hinglish CTranslate2 model tuned for fast Hindi-English Roman transcription. *(Limitation: Whisper-base size fine-tuned on Hindi; not suitable for Marathi.)*
- **Word-Level Timestamps & Smart Segmentation**:
  - Validates and repairs zero-duration tokens, overlaps, and anomalous trailing stretches.
  - Builds single-line subtitle cues strictly from word timestamps using configurable max words per cue (default `4`), pause detection (`0.35s`), sentence/clause punctuation, reading speed (`18 chars/s`), and orphan-word protection.
  - Supports instant **Re-split** (`POST /api/jobs/{id}/resegment`) when changing words-per-line or script mode without re-running ASR.
- **Language & Script Modes**:
  - **Native script**: Devanagari for Marathi/Hindi + Roman script preserved for English terms.
  - **Roman Hinglish**: Natural phonetic Roman script for Marathi/Hindi with English words preserved.
  - **Optional Safe Correction Layer**: Conservative dictionary normalization for unambiguous Devanagari-transliterated English terms and Marathi/Hindi spelling bleeds — never translates, rewrites, or drops unclear speech, and always preserves the raw ASR transcript.
- **Media Preview, Diagnostics & Export**:
  - Built-in video/audio player synchronized with live active subtitle cue highlighting and click-to-seek rows.
  - Real per-stage timings (audio extraction, cache status, model load, transcription, RTF, alignment, segmentation, GPU VRAM telemetry).
  - Exports **SRT**, **VTT** (comma-safe), **ASS**, and **JSON**.

## Requirements
- Windows 10/11 64-bit
- Python 3.11+ (tested on Python 3.13.5)
- NVIDIA GPU + compatible NVIDIA driver + CUDA 12 cuBLAS DLLs (`app/main.py` automatically registers `ctranslate2`/`nvidia` DLL paths on Windows)
- FFmpeg & FFprobe available on `PATH`

## Running on Windows
1. Confirm `ffmpeg -version` and `nvidia-smi` work.
2. Run `run_windows.bat` (creates `.venv`, installs `requirements.txt`, defaults `WHISPER_COMPUTE_TYPE=int8_float16` for 4 GB VRAM safety, and starts `uvicorn` at `http://127.0.0.1:8000`).
3. Open `http://127.0.0.1:8000`.

## Running Accuracy Benchmarks & Tests
- Run unit and API regression tests:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- Run the evaluation suite (`eval/references/sample_suite.json`) across engines:
  ```powershell
  .\.venv\Scripts\python.exe -m eval.runner --engines whisper indic_conformer hinglish_ct2
  ```
  Results are printed to console and written to `storage/exports/eval_report.json`.

## Alignment & Model Limitations
- English-only forced aligners (e.g., WhisperX English Wav2Vec2) are intentionally **not** applied to Marathi, Hindi, or Hinglish audio. Word timings come directly from Whisper cross-attention DTW or IndicConformer CTC frame posteriors.
- On 4 GB GPUs (e.g., RTX 2050), keep `WHISPER_COMPUTE_TYPE=int8_float16` when running Whisper Large-v3.
