# Subtitle Studio 2.0 — Windows/macOS Desktop & Local-First Web ASR Workstation

Subtitle Studio 2.0 is a local-first multilingual subtitle editing suite for **Windows x64**, **macOS Apple Silicon (ARM64)**, and **macOS Intel (x64)** wrapped around a standalone Python/FastAPI speech-recognition sidecar, alongside a static **Vercel web portal** (`frontend/public/`) that connects strictly to your local machine.

All audio, video, AI model inference, word timestamps, subtitle edits, and project files stay on your computer — **no cloud transcription API and no AI backend is ever deployed to Vercel.**

---

## Architecture: Desktop Sidecar vs. Vercel Web Portal

| Mode | Frontend Entry Point | Local Backend & Port | Auth & Isolation |
| :--- | :--- | :--- | :--- |
| **Windows / macOS Desktop App** | Bundled Tauri 2 WebView (`tauri.localhost`) | Tauri auto-spawns bundled `subtitle-studio-backend` on `127.0.0.1:<ephemeral>` (`--port 0`) | Per-launch CSPRNG `X-Subtitle-Studio-Token`; auto health-wait & clean exit on window close |
| **Local Web Mode** | Served directly at `http://127.0.0.1:8000` | `run_windows.bat` or `uvicorn app.main:app --host 127.0.0.1 --port 8000` | Local loopback only (`Host` check + PNA headers) |
| **Hosted Vercel Web Mode** (`https://subtitle-studio-sepia.vercel.app`) | Static `frontend/public/` on Vercel | Connects by default to `http://127.0.0.1:8000`, **or** pairs dynamically to a custom port / running Desktop sidecar via **Settings -> Copy Vercel Pair URL** (`#backend=...&token=...`) | Allowed only over loopback + CORS allowlist (`VERCEL_PRODUCTION_ORIGIN`) + Chrome Local Network Access (`Access-Control-Allow-Private-Network: true`) |

---

## Key Capabilities
- **Mixed-Language & Native/Roman Script Pipeline**:
  - **Auto-Route (Default)**: Routes Marathi to AI4Bharat IndicConformer ONNX; **Marathi+English** to dual-model IndicConformer + Whisper Large-v3 temporal/phonological fusion (`comparison.py`); Hindi / **Hindi+English** / English to Whisper Large-v3 (`faster-whisper`) with English acoustic validation; and **Hinglish** to `Whisper-Hindi2Hinglish-Apex` CT2 (`abhayhadez/anchor-hinglish-apex-ct2`) — with **zero** hardcoded dictionaries or prompting hacks.
  - Supports **Marathi**, **Hindi**, **English**, **Marathi + English**, **Hindi + English**, **Hinglish**, and **Auto + Preserve Mixed Language**, plus Native / Roman / Mixed writing styles.
- **Hardware-Adaptive Execution (`app/services/hardware.py`)**:
  - Probes NVIDIA CUDA (`ctranslate2` + BLAS/cuDNN DLLs and ONNX Runtime `CUDAExecutionProvider`), Apple Silicon NEON/CoreML, DirectML, OpenVINO, and multi-core CPU `int8` execution without silently downgrading Whisper Large-v3, IndicConformer, or Hinglish-Apex architectures.
- **OS-Isolated, Independently Configurable Storage (`app/config.py`, `app/services/storage_manager.py`)**:
  - Installed desktop apps isolate user projects, SQLite (`schema_migrations`), settings, exports, logs, and default model registry under `%LOCALAPPDATA%\Subtitle Studio` (Windows) or `~/Library/Application Support/Subtitle Studio` (macOS) — completely independent of the git source directory or `.venv`.
  - Override `models_dir` or `projects_dir` onto any drive via `SUBTITLE_STUDIO_MODELS_DIR` / `SUBTITLE_STUDIO_PROJECTS_DIR`, `paths.json`, or `POST /api/storage/paths` (copy -> SHA-256 verify -> register before any source removal).
- **Zero-Duplicate Model Manager (`app/services/model_manager.py`)**:
  - Reuses existing verified weights across `MODELS_DIR`, `~/.cache/huggingface/hub`, and imported external/SSD directories without redownloading; keeps optional experimental models (`trelis-tara`, `torch-mms-fa`) optional; saves desktop exports natively via **Save Subtitles As** (`SRT`, `VTT`, `ASS`, `JSON`).
- **Full Word-Level Subtitle Editor & Project Workflow**:
  - **Change file / Remove file / Reset form / + New transcription**, safe mid-run cancellation, auto-save, Recent Projects, Rename, Safe Delete, Waveform timeline, Split/Merge cues, Undo/Redo, Find & Replace.

---

## Installation & Running

### Option A — Windows Desktop Application (Standalone, No Python Needed)
1. Download or build `Subtitle Studio_2.0.0_x64-setup.exe` and install to any folder (e.g. `D:\Subtitle`).
2. Launch **Subtitle Studio** from the Start Menu (`Subtitle Studio.lnk`). The app starts the bundled `subtitle-studio-backend.exe` automatically, waits for `/api/health`, and shuts it down cleanly on exit.
3. On first launch, use **Set up Subtitle Studio** (Language Packs) to reuse local model caches, import models from an external folder without copying duplicates, or download selected offline language packs.

### Option B — Local Web Backend + Vercel Portal (`http://127.0.0.1:8000`)
1. Ensure Python 3.11+ and `ffmpeg`/`ffprobe` are available (dev `.venv` or `D:\Subtitle\backend\subtitle-studio-backend.exe --host 127.0.0.1 --port 8000`).
2. Run `run_windows.bat` or:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
3. Open `http://127.0.0.1:8000` locally, **or** visit https://subtitle-studio-sepia.vercel.app and click **Connect to this computer**.
4. To connect Vercel directly to an already-running **Desktop** instance on its dynamic port, open **Settings -> Connection -> Copy Vercel Pairing URL** in the desktop app (or enter `http://127.0.0.1:<port>` in Vercel's local backend field).

---

## Building From Source (Developers)

1. **Install Python Dependencies**:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest pyinstaller
   ```
2. **Build Standalone Backend Sidecar (No Model Weights Bundled)**:
   ```powershell
   .\.venv\Scripts\python.exe packaging\build_sidecar.py --smoke-test
   ```
3. **Build Desktop Application & NSIS/MSI Installer**:
   ```powershell
   cd desktop
   npm install
   npx tauri build
   ```
   Automated GitHub Actions CI/Release workflows live in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and [`.github/workflows/release.yml`](.github/workflows/release.yml).

---

## Tests & Benchmarks
- **Python unit, security & API tests**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Rust Tauri unit tests**:
  ```powershell
  cd desktop/src-tauri
  cargo test --lib
  ```
- **Frontend syntax check**:
  ```powershell
  node --check frontend/public/static/app.js
  ```
- **Multilingual & mixed-script accuracy benchmark** (`eval/references/sample_suite.json`):
  ```powershell
  .\.venv\Scripts\python.exe -m eval.runner --engines auto_route whisper indic_conformer hinglish_apex
  ```

## Third-Party Licenses
See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for model weights and native runtime license attributions.
