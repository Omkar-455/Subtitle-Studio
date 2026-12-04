from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil


def query_system_hardware() -> dict[str, Any]:
    """Collect real local OS, CPU, physical/commit RAM, process working set, and disk telemetry."""
    vm = psutil.virtual_memory()
    total_phys_gb: float | None = round(vm.total / (1024**3), 2)
    avail_phys_gb: float | None = round(vm.available / (1024**3), 2)
    avail_commit_gb: float | None = None
    proc_ws_mb: float | None = None
    proc_peak_ws_mb: float | None = None

    try:
        proc = psutil.Process()
        mem_info = proc.memory_info()
        proc_ws_mb = round(mem_info.rss / (1024**2), 1)
        proc_peak_ws_mb = round(getattr(mem_info, "peak_wset", mem_info.rss) / (1024**2), 1)
    except Exception:
        pass

    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(ms)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                avail_commit_gb = round(ms.ullAvailPageFile / (1024**3), 2)
        except Exception:
            pass

    disk_free_gb = None
    disk_total_gb = None
    try:
        du = shutil.disk_usage(Path.cwd())
        disk_free_gb = round(du.free / (1024**3), 2)
        disk_total_gb = round(du.total / (1024**3), 2)
    except Exception:
        pass

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": platform.processor() or "unknown",
        "cpu_physical_cores": psutil.cpu_count(logical=False) or (os.cpu_count() or 1),
        "cpu_logical_cores": psutil.cpu_count(logical=True) or (os.cpu_count() or 1),
        "ram_total_gb": total_phys_gb,
        "ram_available_gb": avail_phys_gb,
        "commit_available_gb": avail_commit_gb,
        "process_ws_mb": proc_ws_mb,
        "process_peak_ws_mb": proc_peak_ws_mb,
        "disk_free_gb": disk_free_gb,
        "disk_total_gb": disk_total_gb,
    }


def query_gpu_telemetry() -> dict[str, Any]:
    """Query live NVIDIA GPU memory and utilization via NVML or nvidia-smi fallback."""
    try:
        from app.services.hardware import _probe_nvml, _probe_nvidia_smi

        nv = _probe_nvml() or _probe_nvidia_smi()
        if nv:
            return nv
    except Exception:
        pass
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {"available": False}
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            return {"available": False}
        return {
            "available": True,
            "name": parts[0],
            "memory_used_mb": int(float(parts[1])),
            "memory_total_mb": int(float(parts[2])),
            "memory_free_mb": int(float(parts[3])),
            "utilization_pct": int(float(parts[4])),
        }
    except Exception:
        return {"available": False}


@dataclass
class ProcessingDiagnostics:
    """Genuine per-stage timings and verified device/provider telemetry."""

    audio_duration_sec: float = 0.0
    audio_extract_sec: float = 0.0
    audio_enhance_sec: float = 0.0
    audio_cache_hit: bool = False
    audio_enhancement_applied: str = "none"
    model_load_sec: float = 0.0
    transcribe_sec: float = 0.0
    alignment_sec: float = 0.0
    punctuation_sec: float = 0.0
    segmentation_sec: float = 0.0
    script_sec: float = 0.0
    total_sec: float = 0.0
    engine: str = ""
    model_name: str = ""
    compute_type: str = ""
    device: str = ""
    provider: str = ""
    beam_size: int = 5
    vad_filter: bool = True
    word_count: int = 0
    cue_count: int = 0
    audio_coverage_ratio: float = 0.0
    segmentation_method: str = ""
    punctuation_model: str = ""
    gpu_before: dict[str, Any] = field(default_factory=dict)
    gpu_after: dict[str, Any] = field(default_factory=dict)
    audio_quality: dict[str, Any] = field(default_factory=dict)
    alignment_method: str = ""
    alignment_limitations: list[str] = field(default_factory=list)
    peak_ram_mb: float = 0.0
    peak_vram_mb: int = 0
    hardware: dict[str, Any] = field(default_factory=dict)

    @property
    def realtime_factor(self) -> float | None:
        if self.audio_duration_sec > 0 and self.transcribe_sec > 0:
            return round(self.transcribe_sec / self.audio_duration_sec, 3)
        return None

    @property
    def end_to_end_realtime_factor(self) -> float | None:
        if self.audio_duration_sec > 0 and self.total_sec > 0:
            return round(self.total_sec / self.audio_duration_sec, 3)
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_duration_sec": round(self.audio_duration_sec, 3),
            "audio_extract_sec": round(self.audio_extract_sec, 3),
            "audio_enhance_sec": round(self.audio_enhance_sec, 3),
            "audio_cache_hit": self.audio_cache_hit,
            "audio_enhancement_applied": self.audio_enhancement_applied,
            "model_load_sec": round(self.model_load_sec, 3),
            "transcribe_sec": round(self.transcribe_sec, 3),
            "alignment_sec": round(self.alignment_sec, 3),
            "punctuation_sec": round(self.punctuation_sec, 3),
            "segmentation_sec": round(self.segmentation_sec, 3),
            "script_sec": round(self.script_sec, 3),
            "total_sec": round(self.total_sec, 3),
            "realtime_factor": self.realtime_factor,
            "end_to_end_realtime_factor": self.end_to_end_realtime_factor,
            "engine": self.engine,
            "model_name": self.model_name,
            "compute_type": self.compute_type,
            "device": self.device,
            "provider": self.provider,
            "beam_size": self.beam_size,
            "vad_filter": self.vad_filter,
            "word_count": self.word_count,
            "cue_count": self.cue_count,
            "audio_coverage_ratio": round(self.audio_coverage_ratio, 4),
            "segmentation_method": self.segmentation_method,
            "punctuation_model": self.punctuation_model,
            "gpu_before": self.gpu_before,
            "gpu_after": self.gpu_after,
            "peak_ram_mb": round(self.peak_ram_mb, 1),
            "peak_vram_mb": self.peak_vram_mb,
            "hardware": self.hardware,
            "audio_quality": self.audio_quality,
            "alignment_method": self.alignment_method,
            "alignment_limitations": self.alignment_limitations,
        }
