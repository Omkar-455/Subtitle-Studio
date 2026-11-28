# Subtitle Studio (Local Indian-Language Subtitle Generator)

A local-first web application for generating, aligning, syntactically segmenting, editing, and exporting accurate **Marathi, Hindi, English, and Hinglish** subtitles on your own hardware.

## Key Capabilities
- **Language-Specific ASR Routing (No Hardcoded Prompts or Vocabulary Lists)**:
  - **Auto-Route (Default)**: Routes **Marathi** to AI4Bharat IndicConformer ONNX CUDA, **Hindi** / **English** to Whisper Large-v3 (`faster-whisper` CUDA without biasing prompts), and **Hinglish** to Oriserve `Whisper-Hindi2Hinglish-Apex` CT2 (`abhayhadez/anchor-hinglish-apex-ct2`). When `language=auto` is selected, a fast acoustic language probe selects the pipeline without overriding explicit user choices.
  - **Dual-Model Comparison Mode**: For Marathi, runs AI4Bharat IndicConformer + Whisper Large-v3 (or for Hindi/Hinglish, Whisper Large-v3 + Hinglish-Apex CT2), merges via temporal + phonological grapheme alignment without dictionary tables, and preserves both raw candidates for instant switching.
  - **Overlapping Chunking & VAD Retry**: Splits long audio into overlapping chunks (`0.75s` overlap on mid-speech cuts), deduplicates boundary words, and retries silence-skipped chunks with `vad_filter=False` when frame RMS energy confirms active speech.
- **Audio Quality Probe & Optional Non-Destructive Enhancement**:
  - Measures RMS dBFS, peak dBFS, clipping ratio, noise floor, and estimated SNR before ASR.
  - Supports **Auto** (EBU R128 loudness normalization on quiet tracks, `PyRNNoise` denoising on noisy tracks with SNR `< 16 dB`), **Off** (raw WAV untouched), and **Enhance** (denoised + normalized cached copy, preserving raw source audio).
- **Word-Level Timing & Acoustic Forced Alignment**:
  - Extracts IndicConformer CTC token start/end frame spans directly from `encoder_out` (`40ms` step) rather than fixed word-duration estimates.
  - Refines Devanagari and Latin word timings via Meta `MMS_FA` (`torchaudio.pipelines.MMS_FA`) when `enable_forced_alignment` is enabled and speech signal is present.
  - Explicitly logs repaired zero-durations, overlaps, tail caps, and `segment_unaligned` cases in `alignment_report`.
- **Word-Invariant Punctuation, Pure Grapheme Script Modes & Syntactic Segmentation**:
  - Restores sentence and clause punctuation locally via `1-800-BAD-CODE/punct_cap_seg_47_language` ONNX (`pcs_47lang`) without adding, dropping, or rewriting spoken words.
  - Supports **6 Script Modes** (`marathi_native`, `marathi_roman`, `hindi_native`, `hindi_roman`, `english`, `hinglish`) via pure grapheme transliteration rules (including Marathi `ळ`, `ऱ`, `ज्ञ -> dny`, `ॅ`/`ॉ`, and medial schwa deletion).
  - Segments cues using **Stanford Stanza** Universal Dependencies (`mr`, `hi`, `en` + code-switched English span enrichment) and dynamic programming (`4` words ideal, `5` strict max), with deterministic prosody/punctuation DP fallback.
- **Project Management & Word-Level Timeline Editor**:
  - SQLite-backed Recent Projects (`New`, `Open/Edit`, `Rename`, `Delete`, auto-save, crash recovery via `reconcile_projects()`).
  - Interactive HTML/CSS/JS editor with waveform + subtitle cue canvas (`zoom`, `seek`), word-chip inspection/edit/delete/play/move (`← Cue` / `Cue →`), split cue at playhead, merge cues, undo/redo, Find & Replace, candidate/script switching without re-running ASR, and **SRT / VTT / ASS / JSON** export.

## Architecture: Local GPU Engine + Static Frontend (`frontend/public/`)
- **Single-source frontend**: Static HTML/CSS/JS lives solely in `frontend/public/` (`index.html`, `static/style.css`, `static/app.js`).
- **Local Windows mode**: FastAPI serves `frontend/public/` directly at `http://127.0.0.1:8000` (`run_windows.bat`).
- **Hosted Vercel mode (`https://subtitle-studio-sepia.vercel.app`)**: Vercel deploys ONLY the static `frontend/public/` bundle (`Root Directory: frontend`, `Framework Preset: Other`, `Output Directory: public`, blank Build/Install commands, zero Python functions). Click **Connect to this computer** in the top bar to connect directly to your local `http://127.0.0.1:8000` FastAPI GPU backend via Chrome Local Network Access without ever uploading media files to Vercel.

## Requirements & Local Models
- Windows 10/11 64-bit, Python 3.11+ (tested on Python 3.13.5), NVIDIA GPU + CUDA 12 libraries + FFmpeg/FFprobe on `PATH`.
- Local model artifacts are stored under `storage/models/` (`indicconformer-mr-onnx`, `indicconformer-hi-onnx`, `pcs_47lang`, `anchor-hinglish-apex-ct2`, `stanza/{mr,hi,en}`, `torch/hub/checkpoints`).

## Running on Windows
1. Confirm `ffmpeg -version` and `nvidia-smi` work.
2. Run `run_windows.bat` (or activate `.venv` and run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`).
3. Open `http://127.0.0.1:8000` (or open your Vercel frontend URL and click **Connect to this computer**).

## Tests & Benchmarks
- Run unit and API tests:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- Run evaluation across real benchmark recordings (`eval/references/sample_suite.json`):
  ```powershell
  .\.venv\Scripts\python.exe -m eval.runner --engines auto_route whisper indic_conformer hinglish_apex
  ```
  Outputs console metrics and writes `storage/exports/eval_report.json`. Missing non-template audio prerequisites fail explicitly instead of silently passing.
