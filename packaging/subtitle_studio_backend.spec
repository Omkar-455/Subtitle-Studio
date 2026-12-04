# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir spec for Subtitle Studio 2.0 FastAPI + ASR sidecar (zero bundled weights)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT_DIR = Path(SPECPATH).resolve().parent
ENTRY_SCRIPT = str(ROOT_DIR / "packaging" / "server_entry.py")

datas = [
    (str(ROOT_DIR / "frontend" / "public"), "frontend/public"),
]
binaries = []
hiddenimports = [
    "app",
    "app.main",
    "app.config",
    "app.models",
    "app.models.base",
    "app.models.registry",
    "app.models.whisper_engine",
    "app.models.indic_conformer",
    "app.models.hinglish_apex",
    "app.services",
    "app.services.alignment",
    "app.services.audio",
    "app.services.comparison",
    "app.services.diagnostics",
    "app.services.exporter",
    "app.services.hardware",
    "app.services.model_manager",
    "app.services.projects",
    "app.services.punctuation",
    "app.services.script_processor",
    "app.services.segmentation",
    "app.services.storage_manager",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "multipart",
    "python_multipart",
]

COLLECT_PACKAGES = [
    "fastapi",
    "starlette",
    "pydantic",
    "pydantic_core",
    "uvicorn",
    "anyio",
    "psutil",
    "huggingface_hub",
    "tokenizers",
    "sentencepiece",
    "faster_whisper",
    "ctranslate2",
    "onnx_asr",
    "onnxruntime",
    "punctuators",
    "indic_transliteration",
    "stanza",
    "pyrnnoise",
    "av",
    "scipy",
    "soundfile",
    "torch",
    "torchaudio",
]

for pkg in COLLECT_PACKAGES:
    try:
        p_datas, p_bins, p_hidden = collect_all(pkg)
        datas.extend(p_datas)
        binaries.extend(p_bins)
        hiddenimports.extend(p_hidden)
    except Exception:
        pass

for opt_pkg in ("cadence_punctuation",):
    try:
        hiddenimports.extend(collect_submodules(opt_pkg))
    except Exception:
        pass

# Bundle NVIDIA CUDA 12 / cuDNN / cuFFT runtime DLLs ONLY when SUBTITLE_STUDIO_INCLUDE_CUDA=1
# (Omitting multi-GB CUDA DLLs keeps Windows NSIS installer under NSIS 2 GB limit; CUDA DLLs load from system CUDA or %LOCALAPPDATA%/Subtitle Studio/cuda_runtime when available.)
INCLUDE_CUDA_BINS = os.getenv("SUBTITLE_STUDIO_INCLUDE_CUDA", "0") == "1"
if sys.platform == "win32" and INCLUDE_CUDA_BINS:
    for sp in sys.path:
        nvidia_dir = Path(sp) / "nvidia"
        if nvidia_dir.exists() and nvidia_dir.is_dir():
            for pkg_dir in nvidia_dir.iterdir():
                bin_dir = pkg_dir / "bin"
                if bin_dir.exists():
                    for dll in bin_dir.glob("*.dll"):
                        binaries.append((str(dll), f"nvidia/{pkg_dir.name}/bin"))
            break

EXCLUDES = [
    "tkinter",
    "_tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "playwright",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "torch.utils.tensorboard",
]

a = Analysis(
    [ENTRY_SCRIPT],
    pathex=[str(ROOT_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=0,
)

# Guardrail: strip test suites, C++ headers/libs, TensorRT stub, and accidental model weights
FORBIDDEN_SUFFIXES = (".onnx", ".safetensors", ".pt", ".pth", ".bin", ".mp4", ".wav", ".mkv")
NON_RUNTIME_SUFFIXES = (".lib", ".a", ".h", ".hpp", ".cuh", ".pyi", ".cmake", ".pdb")
clean_datas = []
for dest, src, kind in a.datas:
    low = str(dest).replace("\\", "/").lower()
    if any(seg in low for seg in ("storage/", "/eval/", "eval/", "/tests/", "/test/")):
        continue
    if low.endswith(NON_RUNTIME_SUFFIXES) or low.endswith("/protoc.exe"):
        continue
    if low.endswith(FORBIDDEN_SUFFIXES) and not low.startswith(("torch/", "torchaudio/", "stanza/", "spacy/", "indic_transliteration/")):
        if "models/" in low or "projects/" in low:
            continue
    clean_datas.append((dest, src, kind))
a.datas = clean_datas

CUDA_HEAVY_DLLS = (
    "cublas64_12.dll",
    "cublaslt64_12.dll",
    "cudart64_12.dll",
    "cufft64_11.dll",
    "cufftw64_11.dll",
    "nvjitlink_120_0.dll",
    "onnxruntime_providers_cuda.dll",
    "cudnn64_9.dll",
    "cudnn_adv64_9.dll",
    "cudnn_cnn64_9.dll",
    "cudnn_engines_precompiled64_9.dll",
    "cudnn_engines_runtime_compiled64_9.dll",
    "cudnn_graph64_9.dll",
    "cudnn_heuristic64_9.dll",
    "cudnn_ops64_9.dll",
)
clean_bins = []
for dest, src, kind in a.binaries:
    low = str(dest).replace("\\", "/").lower()
    fname = low.rsplit("/", 1)[-1]
    if low.endswith(("onnxruntime_providers_tensorrt.dll", "protoc.exe")) or low.endswith(NON_RUNTIME_SUFFIXES):
        continue
    if not INCLUDE_CUDA_BINS and (fname in CUDA_HEAVY_DLLS or "/nvidia/" in low):
        continue
    clean_bins.append((dest, src, kind))
a.binaries = clean_bins

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="subtitle-studio-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="subtitle-studio-backend",
)
