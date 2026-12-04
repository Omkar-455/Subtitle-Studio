from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from app.config import MODELS_DIR, configure_cuda_dll_paths

PERFORMANCE_PROFILES = ("best_quality", "balanced", "compatibility")
PLATFORM_PROFILES = (
    "windows_nvidia",
    "windows_amd",
    "windows_intel",
    "macos_apple_silicon",
    "macos_intel",
    "cpu_only",
)

_HW_LOCK = threading.Lock()
_SMOKE_CACHE: dict[str, Any] | None = None
_SMOKE_CHECKED_AT: float = 0.0
_SMOKE_TTL_SEC = 300.0


def _varint(value: int) -> bytes:
    out = bytearray()
    v = int(value)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_ld(field_num: int, payload: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(payload)) + payload


def _pb_vi(field_num: int, value: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(value)


def _tiny_onnx_relu_bytes() -> bytes:
    """Build a minimal 1-node Relu ONNX graph in memory to verify actual ORT execution."""
    def _value_info(name: str) -> bytes:
        shape = _pb_ld(1, _pb_vi(1, 1)) + _pb_ld(1, _pb_vi(1, 4))
        ttype = _pb_vi(1, 1) + _pb_ld(2, shape)  # elem_type = FLOAT(1)
        return _pb_ld(1, name.encode("utf-8")) + _pb_ld(2, _pb_ld(1, ttype))

    node = _pb_ld(1, b"x") + _pb_ld(2, b"y") + _pb_ld(4, b"Relu")
    graph = _pb_ld(1, node) + _pb_ld(2, b"smoke") + _pb_ld(11, _value_info("x")) + _pb_ld(12, _value_info("y"))
    return _pb_vi(1, 8) + _pb_ld(8, _pb_vi(2, 13)) + _pb_ld(7, graph)


def _probe_processor_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if str(val).strip():
                    return str(val).strip()
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            res = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=2)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout.strip()
        except Exception:
            pass
    elif Path("/proc/cpuinfo").exists():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def _probe_cpu_features() -> dict[str, Any]:
    arch = (platform.machine() or "").lower()
    is_arm64 = arch in ("arm64", "aarch64")
    features: dict[str, Any] = {
        "avx": False,
        "avx2": False,
        "avx512f": False,
        "neon": is_arm64,
        "onednn": False,
        "mkl": False,
        "openmp": False,
    }
    if sys.platform == "win32" and not is_arm64:
        try:
            k32 = ctypes.windll.kernel32
            features["avx"] = bool(k32.IsProcessorFeaturePresent(39))
            features["avx2"] = bool(k32.IsProcessorFeaturePresent(40))
            features["avx512f"] = bool(k32.IsProcessorFeaturePresent(41))
        except Exception:
            pass
    elif sys.platform == "darwin" and not is_arm64:
        try:
            res = subprocess.run(["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"], capture_output=True, text=True, timeout=2)
            txt = res.stdout.upper()
            features["avx"] = "AVX1.0" in txt
            features["avx2"] = "AVX2" in txt
            features["avx512f"] = "AVX512F" in txt
        except Exception:
            pass
    elif Path("/proc/cpuinfo").exists() and not is_arm64:
        try:
            flags = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
            features["avx"] = " avx " in flags
            features["avx2"] = " avx2 " in flags
            features["avx512f"] = " avx512f " in flags
        except Exception:
            pass

    try:
        import torch

        mkldnn_mod = getattr(torch.backends, "mkldnn", None)
        features["onednn"] = bool(mkldnn_mod and mkldnn_mod.is_available())
        cfg_txt = torch.__config__.show()
        features["mkl"] = "USE_MKL=ON" in cfg_txt or "BLAS_INFO=mkl" in cfg_txt
        features["openmp"] = "USE_OPENMP=ON" in cfg_txt or "OpenMP" in cfg_txt
    except Exception:
        pass
    return features


def _probe_nvml() -> dict[str, Any] | None:
    if sys.platform == "darwin":
        return None
    candidates = ("nvml.dll", r"C:\Windows\System32\nvml.dll") if sys.platform == "win32" else ("libnvidia-ml.so.1", "libnvidia-ml.so")
    lib = None
    for cand in candidates:
        try:
            lib = ctypes.WinDLL(cand) if sys.platform == "win32" else ctypes.CDLL(cand)
            break
        except OSError:
            continue
    if lib is None:
        return None

    class _NvmlMemory(ctypes.Structure):
        _fields_ = [("total", ctypes.c_uint64), ("free", ctypes.c_uint64), ("used", ctypes.c_uint64)]

    class _NvmlUtil(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    initialized = False
    try:
        if lib.nvmlInit_v2() != 0:
            return None
        initialized = True
        count = ctypes.c_uint(0)
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0 or count.value <= 0:
            return None

        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) != 0:
            return None

        name_buf = ctypes.create_string_buffer(96)
        lib.nvmlDeviceGetName(handle, name_buf, 96)
        drv_buf = ctypes.create_string_buffer(80)
        lib.nvmlSystemGetDriverVersion(drv_buf, 80)
        mem = _NvmlMemory()
        mem_ok = lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0
        util = _NvmlUtil()
        util_ok = lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0

        return {
            "available": True,
            "manufacturer": "NVIDIA",
            "name": name_buf.value.decode("utf-8", errors="ignore").strip(),
            "driver_version": drv_buf.value.decode("utf-8", errors="ignore").strip() or None,
            "memory_total_mb": int(round(mem.total / (1024**2))) if mem_ok else None,
            "memory_used_mb": int(round(mem.used / (1024**2))) if mem_ok else 0,
            "memory_free_mb": int(round(mem.free / (1024**2))) if mem_ok else None,
            "utilization_pct": int(util.gpu) if util_ok else 0,
            "source": "nvml",
        }
    except Exception:
        return None
    finally:
        if initialized:
            try:
                lib.nvmlShutdown()
            except Exception:
                pass


def _probe_nvidia_smi() -> dict[str, Any] | None:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.used,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 6:
            return None
        return {
            "available": True,
            "manufacturer": "NVIDIA",
            "name": parts[0],
            "driver_version": parts[1],
            "memory_used_mb": int(float(parts[2])),
            "memory_total_mb": int(float(parts[3])),
            "memory_free_mb": int(float(parts[4])),
            "utilization_pct": int(float(parts[5])),
            "source": "nvidia-smi",
        }
    except Exception:
        return None


def _clean_reg_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-16-le", errors="ignore").replace("\x00", "").strip()
    return str(val or "").replace("\x00", "").strip()


def _infer_gpu_vendor(name: str, provider: str = "") -> str:
    joined = f"{name} {provider}".lower()
    if "nvidia" in joined or "geforce" in joined or "rtx" in joined or "gtx" in joined or "quadro" in joined:
        return "NVIDIA"
    if "amd" in joined or "radeon" in joined or "ati " in joined:
        return "AMD"
    if "intel" in joined or "arc" in joined or "uhd" in joined or "iris" in joined:
        return "Intel"
    if "apple" in joined:
        return "Apple"
    return provider.strip() or "Unknown"


def _probe_windows_display_adapters() -> list[dict[str, Any]]:
    if sys.platform != "win32":
        return []
    adapters: list[dict[str, Any]] = []
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}",
        ) as key:
            idx = 0
            while True:
                try:
                    sub = winreg.EnumKey(key, idx)
                    idx += 1
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(key, sub) as sk:
                        desc = ""
                        provider = ""
                        drv_ver = None
                        vram_mb = None
                        try:
                            desc = _clean_reg_str(winreg.QueryValueEx(sk, "DriverDesc")[0])
                        except OSError:
                            pass
                        try:
                            provider = _clean_reg_str(winreg.QueryValueEx(sk, "ProviderName")[0])
                        except OSError:
                            pass
                        try:
                            drv_ver = _clean_reg_str(winreg.QueryValueEx(sk, "DriverVersion")[0]) or None
                        except OSError:
                            pass
                        try:
                            raw_mem = winreg.QueryValueEx(sk, "HardwareInformation.qwMemorySize")[0]
                            if isinstance(raw_mem, int) and raw_mem > 0:
                                vram_mb = int(round(raw_mem / (1024**2)))
                        except OSError:
                            pass
                        if desc:
                            adapters.append(
                                {
                                    "manufacturer": _infer_gpu_vendor(desc, provider),
                                    "model": desc,
                                    "vram_total_mb": vram_mb,
                                    "driver_version": drv_ver,
                                }
                            )
                except OSError:
                    continue
    except Exception:
        pass
    return adapters


def _probe_macos_displays() -> list[dict[str, Any]]:
    if sys.platform != "darwin":
        return []
    try:
        res = subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"], capture_output=True, text=True, timeout=4)
        if res.returncode != 0:
            return []
        data = json.loads(res.stdout)
        adapters: list[dict[str, Any]] = []
        for item in data.get("SPDisplaysDataType", []):
            name = str(item.get("sppci_model") or item.get("_name") or "Unknown GPU")
            vendor = _infer_gpu_vendor(name, str(item.get("spdisplays_vendor") or ""))
            vram_raw = str(item.get("spdisplays_vram") or item.get("spdisplays_vram_shared") or "")
            vram_mb = None
            if "GB" in vram_raw.upper():
                try:
                    vram_mb = int(float(vram_raw.upper().replace("GB", "").strip()) * 1024)
                except ValueError:
                    pass
            elif "MB" in vram_raw.upper():
                try:
                    vram_mb = int(float(vram_raw.upper().replace("MB", "").strip()))
                except ValueError:
                    pass
            adapters.append(
                {
                    "manufacturer": vendor,
                    "model": name,
                    "vram_total_mb": vram_mb,
                    "driver_version": str(item.get("spdisplays_mtlgpufamily") or "") or None,
                    "metal_family": item.get("spdisplays_mtlgpufamily"),
                }
            )
        return adapters
    except Exception:
        return []


def verify_accelerator_inference(run_smoke_test: bool = True, refresh: bool = False) -> dict[str, Any]:
    """Verify actual inference runtime initialization & execution rather than trusting driver flags."""
    global _SMOKE_CACHE, _SMOKE_CHECKED_AT
    with _HW_LOCK:
        if not refresh and _SMOKE_CACHE is not None and (time.monotonic() - _SMOKE_CHECKED_AT) < _SMOKE_TTL_SEC:
            return dict(_SMOKE_CACHE)

    configure_cuda_dll_paths()

    res: dict[str, Any] = {
        "smoke_tested": bool(run_smoke_test),
        "cuda_available": False,
        "cuda_initialized": False,
        "cuda_inference_verified": False,
        "ct2_cuda_verified": False,
        "ort_cuda_verified": False,
        "ct2_cuda_device_count": 0,
        "ct2_cuda_supported_types": [],
        "ort_providers": [],
        "ort_verified_providers": [],
        "torch_version": None,
        "torch_cuda_available": False,
        "torch_mps_available": False,
        "torch_mps_verified": False,
        "coreml_available": False,
        "coreml_verified": False,
        "directml_available": False,
        "directml_verified": False,
        "openvino_available": False,
        "openvino_verified": False,
        "errors": {},
    }

    # 1. CTranslate2 CUDA verification (verify both device copy AND required BLAS/cuDNN runtime libraries)
    try:
        import ctranslate2

        cnt = int(ctranslate2.get_cuda_device_count())
        res["ct2_cuda_device_count"] = cnt
        if cnt > 0:
            res["cuda_available"] = True
            res["ct2_cuda_supported_types"] = sorted(ctranslate2.get_supported_compute_types("cuda"))
            if run_smoke_test:
                sv = ctranslate2.StorageView.from_array(np.zeros((2, 2), dtype=np.float32))
                _ = sv.to_device(ctranslate2.Device.cuda)
                ct2_runtime_ok = True
                if sys.platform == "win32":
                    for req_dll in ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll"):
                        try:
                            ctypes.WinDLL(req_dll)
                        except OSError as dll_exc:
                            ct2_runtime_ok = False
                            res["errors"]["ctranslate2_cuda"] = f"CUDA runtime library unavailable ({req_dll}): {dll_exc}"
                            break
                elif sys.platform.startswith("linux"):
                    for req_so in ("libcublas.so.12", "libcudnn.so.9"):
                        try:
                            ctypes.CDLL(req_so)
                        except OSError as so_exc:
                            ct2_runtime_ok = False
                            res["errors"]["ctranslate2_cuda"] = f"CUDA shared library unavailable ({req_so}): {so_exc}"
                            break
                res["ct2_cuda_verified"] = ct2_runtime_ok
                res["cuda_initialized"] = ct2_runtime_ok
                res["cuda_inference_verified"] = ct2_runtime_ok
    except Exception as exc:
        res["errors"]["ctranslate2_cuda"] = str(exc)

    # 2. ONNX Runtime providers & genuine mini-graph execution check
    try:
        import onnxruntime as ort

        avail = list(ort.get_available_providers())
        res["ort_providers"] = avail
        res["coreml_available"] = "CoreMLExecutionProvider" in avail
        res["directml_available"] = "DmlExecutionProvider" in avail
        res["openvino_available"] = "OpenVINOExecutionProvider" in avail
        if "CUDAExecutionProvider" in avail:
            res["cuda_available"] = True

        if run_smoke_test:
            try:
                ort.set_default_logger_severity(4)  # Suppress noisy missing-EP C++ logs during probe
            except Exception:
                pass
            model_bytes = _tiny_onnx_relu_bytes()
            x_in = np.array([[-1.0, 2.5, -0.5, 4.0]], dtype=np.float32)
            for prov in avail:
                if prov == "TensorrtExecutionProvider":
                    continue
                try:
                    prov_list = [prov, "CPUExecutionProvider"] if prov != "CPUExecutionProvider" else ["CPUExecutionProvider"]
                    sess = ort.InferenceSession(model_bytes, providers=prov_list)
                    active_provs = sess.get_providers()
                    _ = sess.run(["y"], {"x": x_in})
                    if prov in active_provs and prov not in res["ort_verified_providers"]:
                        res["ort_verified_providers"].append(prov)
                except Exception as prov_exc:
                    res["errors"][f"ort_{prov}"] = str(prov_exc)

            res["ort_cuda_verified"] = "CUDAExecutionProvider" in res["ort_verified_providers"]
            res["cuda_inference_verified"] = bool(res["ct2_cuda_verified"] or res["ort_cuda_verified"])
            res["coreml_verified"] = "CoreMLExecutionProvider" in res["ort_verified_providers"]
            res["directml_verified"] = "DmlExecutionProvider" in res["ort_verified_providers"]
            res["openvino_verified"] = "OpenVINOExecutionProvider" in res["ort_verified_providers"]
    except Exception as exc:
        res["errors"]["onnxruntime"] = str(exc)

    # 3. PyTorch CUDA / Apple MPS verification (only load heavy Torch when smoke testing)
    if run_smoke_test:
        try:
            import torch

            res["torch_version"] = str(torch.__version__)
            res["torch_cuda_available"] = bool(torch.cuda.is_available())
            mps_backend = getattr(torch.backends, "mps", None)
            res["torch_mps_available"] = bool(mps_backend and mps_backend.is_available())
            if res["torch_mps_available"]:
                try:
                    t = torch.ones((2, 2), device="mps")
                    _ = float((t @ t).sum().cpu().item())
                    res["torch_mps_verified"] = True
                except Exception as mps_exc:
                    res["errors"]["torch_mps"] = str(mps_exc)
        except Exception as exc:
            res["errors"]["torch"] = str(exc)

    if run_smoke_test:
        with _HW_LOCK:
            _SMOKE_CACHE = dict(res)
            _SMOKE_CHECKED_AT = time.monotonic()
    return res


def detect_hardware(run_smoke_test: bool = True, refresh: bool = False) -> dict[str, Any]:
    """Collect OS, CPU, RAM, GPU, runtime verification, and model-cache telemetry."""
    os_name = "macOS" if sys.platform == "darwin" else ("Windows" if sys.platform == "win32" else platform.system())
    arch = platform.machine() or "unknown"
    is_apple_silicon = sys.platform == "darwin" and arch.lower() in ("arm64", "aarch64")

    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 2)
    ram_available_gb = round(vm.available / (1024**3), 2)
    commit_avail_gb = None
    if sys.platform == "win32":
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
                commit_avail_gb = round(ms.ullAvailPageFile / (1024**3), 2)
        except Exception:
            pass

    disk_target = MODELS_DIR if MODELS_DIR.exists() else Path.cwd()
    du = shutil.disk_usage(disk_target)

    nv = _probe_nvml() or _probe_nvidia_smi()
    adapters = _probe_windows_display_adapters() if sys.platform == "win32" else (_probe_macos_displays() if sys.platform == "darwin" else [])
    if nv and not any(a.get("manufacturer") == "NVIDIA" for a in adapters):
        adapters.insert(
            0,
            {
                "manufacturer": "NVIDIA",
                "model": nv["name"],
                "vram_total_mb": nv.get("memory_total_mb"),
                "driver_version": nv.get("driver_version"),
            },
        )

    # Prefer NVIDIA > Apple > AMD > Intel for primary GPU selection
    rank = {"NVIDIA": 0, "Apple": 1, "AMD": 2, "Intel": 3}
    sorted_gpus = sorted(adapters, key=lambda g: rank.get(str(g.get("manufacturer")), 9))
    primary = dict(sorted_gpus[0]) if sorted_gpus else {}
    if nv and primary.get("manufacturer") == "NVIDIA":
        primary.update(
            {
                "vram_total_mb": nv.get("memory_total_mb") or primary.get("vram_total_mb"),
                "vram_used_mb": nv.get("memory_used_mb"),
                "vram_free_mb": nv.get("memory_free_mb"),
                "driver_version": nv.get("driver_version") or primary.get("driver_version"),
                "utilization_pct": nv.get("utilization_pct"),
            }
        )

    smoke = verify_accelerator_inference(run_smoke_test=run_smoke_test, refresh=refresh)
    gpu_detected = bool(sorted_gpus or nv)

    vendor = str(primary.get("manufacturer") or "")
    if sys.platform == "darwin":
        platform_key = "macos_apple_silicon" if is_apple_silicon else "macos_intel"
    elif sys.platform == "win32" and vendor == "NVIDIA" and smoke["cuda_inference_verified"]:
        platform_key = "windows_nvidia"
    elif sys.platform == "win32" and vendor == "AMD":
        platform_key = "windows_amd"
    elif sys.platform == "win32" and vendor == "Intel":
        platform_key = "windows_intel"
    elif smoke["cuda_inference_verified"]:
        platform_key = "windows_nvidia" if sys.platform == "win32" else "cpu_only"
    else:
        platform_key = "cpu_only"

    model_dirs = [p for p in MODELS_DIR.iterdir() if p.is_dir()] if MODELS_DIR.exists() else []
    return {
        "os": os_name,
        "os_version": platform.version(),
        "platform": platform.platform(),
        "architecture": arch,
        "is_apple_silicon": is_apple_silicon,
        "processor_model": _probe_processor_model(),
        "physical_cores": psutil.cpu_count(logical=False) or (os.cpu_count() or 1),
        "logical_threads": psutil.cpu_count(logical=True) or (os.cpu_count() or 1),
        "cpu_utilization_pct": round(float(psutil.cpu_percent(interval=0.05)), 1),
        "cpu_features": _probe_cpu_features(),
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_available_gb,
        "commit_available_gb": commit_avail_gb,
        "disk_free_gb": round(du.free / (1024**3), 2),
        "disk_total_gb": round(du.total / (1024**3), 2),
        "model_cache_dir": str(MODELS_DIR),
        "model_cache_available": len(model_dirs) > 0,
        "model_cache_count": len(model_dirs),
        "gpus": sorted_gpus,
        "primary_gpu": {
            "gpu_detected": gpu_detected,
            "manufacturer": primary.get("manufacturer"),
            "model": primary.get("model"),
            "vram_total_mb": primary.get("vram_total_mb"),
            "vram_used_mb": primary.get("vram_used_mb"),
            "vram_free_mb": primary.get("vram_free_mb"),
            "driver_version": primary.get("driver_version"),
            "utilization_pct": primary.get("utilization_pct"),
        },
        "capabilities": {
            "gpu_detected": gpu_detected,
            "cuda_available": smoke["cuda_available"],
            "cuda_initialized": smoke["cuda_initialized"],
            "cuda_inference_verified": smoke["cuda_inference_verified"],
            "ct2_cuda_verified": smoke["ct2_cuda_verified"],
            "ort_cuda_verified": smoke["ort_cuda_verified"],
            "ct2_cuda_device_count": smoke["ct2_cuda_device_count"],
            "ct2_cuda_supported_types": smoke["ct2_cuda_supported_types"],
            "ort_providers": smoke["ort_providers"],
            "ort_verified_providers": smoke["ort_verified_providers"],
            "torch_version": smoke["torch_version"],
            "torch_cuda_available": smoke["torch_cuda_available"],
            "torch_mps_available": smoke["torch_mps_available"],
            "torch_mps_verified": smoke["torch_mps_verified"],
            "coreml_available": smoke["coreml_available"],
            "coreml_verified": smoke["coreml_verified"],
            "directml_available": smoke["directml_available"],
            "directml_verified": smoke["directml_verified"],
            "openvino_available": smoke["openvino_available"],
            "openvino_verified": smoke["openvino_verified"],
            "smoke_errors": smoke["errors"],
        },
        "platform_profile": platform_key,
    }


def resolve_runtime_profile(
    profile: str = "best_quality",
    hw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select verified device/quantization/thread settings without ever silently downgrading ASR model accuracy."""
    perf = (profile or "best_quality").strip().lower()
    if perf not in PERFORMANCE_PROFILES:
        perf = "best_quality"

    info = hw or detect_hardware(run_smoke_test=True)
    caps = info.get("capabilities", {})
    gpu = info.get("primary_gpu", {})
    plat = info.get("platform_profile", "cpu_only")

    phys_cores = int(info.get("physical_cores") or 4)
    ram_gb = float(info.get("ram_total_gb") or 8.0)
    ram_avail_gb = info.get("ram_available_gb")
    commit_avail_gb = info.get("commit_available_gb")
    vram_mb = int(gpu.get("vram_total_mb") or 0)
    cpu_threads = max(1, min(phys_cores, 8 if ram_gb >= 12 else 4))
    if (ram_avail_gb is not None and float(ram_avail_gb) < 5.0) or (commit_avail_gb is not None and float(commit_avail_gb) < 8.5):
        cpu_threads = min(cpu_threads, 4)

    disclosures: list[str] = []
    # Strict quality invariant: keep large-v3, IndicConformer, and Hinglish-Apex intact across all tiers.
    whisper_model = "large-v3"
    sequential_unloading = True
    max_concurrent_jobs = 1

    ct2_cuda_ok = bool(caps.get("ct2_cuda_verified", caps.get("cuda_inference_verified")))
    ort_cuda_ok = "CUDAExecutionProvider" in caps.get("ort_verified_providers", [])

    if plat == "windows_nvidia" and (ct2_cuda_ok or ort_cuda_ok):
        indic_device = "cuda" if ort_cuda_ok else "cpu"
        if ct2_cuda_ok and vram_mb >= 7500 and perf == "best_quality":
            whisper_device = "cuda"
            whisper_compute = "int8_float16"
            beam_size = 3
            sequential_unloading = ram_gb < 20.0
        elif ct2_cuda_ok and vram_mb >= 3800:
            whisper_device = "cuda"
            whisper_compute = "int8"
            beam_size = 2 if perf in ("best_quality", "balanced") else 1
            disclosures.append(
                f"Using int8 quantization on {vram_mb} MB VRAM GPU with sequential model unloading to fit Whisper Large-v3 without downgrading model architecture."
            )
        elif ct2_cuda_ok:
            whisper_device = "cpu"
            whisper_compute = "int8"
            beam_size = 1 if perf == "compatibility" else 2
            disclosures.append(f"GPU VRAM ({vram_mb} MB) below Whisper Large-v3 CUDA threshold; using optimized CPU int8.")
        else:
            whisper_device = "cpu"
            whisper_compute = "int8"
            beam_size = 2 if (perf == "best_quality" and phys_cores >= 6 and ram_gb >= 12) else 1
            err_msg = (caps.get("smoke_errors") or {}).get("ctranslate2_cuda") or "CUDA BLAS/cuDNN runtime libraries unavailable"
            disclosures.append(
                f"Whisper Large-v3 using optimized CPU int8 ({err_msg}) without downgrading model architecture."
            )
    elif plat == "macos_apple_silicon":
        whisper_device = "cpu"  # CTranslate2 executes on Apple Silicon ARM64 CPU/NEON (no Metal CT2 backend)
        whisper_compute = "int8"
        beam_size = 2 if perf in ("best_quality", "balanced") else 1
        indic_device = "coreml" if caps.get("coreml_verified") else "cpu"
        disclosures.append(
            "Apple Silicon uses CoreML/CPU for ONNX when verified and optimized ARM64 CPU int8 for CTranslate2 Whisper Large-v3."
        )
    elif plat in ("windows_amd", "windows_intel"):
        whisper_device = "cpu"
        whisper_compute = "int8"
        beam_size = 2 if perf == "best_quality" else 1
        if caps.get("directml_verified"):
            indic_device = "dml"
            disclosures.append(f"{gpu.get('model')} uses DirectML ONNX when supported, with CPU fallback for CTranslate2 Whisper Large-v3.")
        elif caps.get("openvino_verified"):
            indic_device = "openvino"
            disclosures.append(f"{gpu.get('model')} uses OpenVINO ONNX when supported, with CPU fallback for Whisper Large-v3.")
        else:
            indic_device = "cpu"
            disclosures.append(
                f"{gpu.get('model') or 'Integrated GPU'} detected without a verified Whisper/IndicConformer GPU provider; running verified CPU inference without model downgrade."
            )
    else:
        whisper_device = "cpu"
        whisper_compute = "int8"
        beam_size = 2 if (perf == "best_quality" and phys_cores >= 6 and ram_gb >= 12) else 1
        indic_device = "cpu"
        ct2_err = (caps.get("smoke_errors") or {}).get("ctranslate2_cuda")
        if caps.get("gpu_detected") and ct2_err:
            disclosures.append(
                f"GPU detected without verified CUDA compute runtime ({ct2_err}); running multi-threaded CPU int8 inference while keeping full ASR models intact."
            )
        else:
            disclosures.append("Running optimized multi-threaded CPU inference while keeping full ASR models intact.")

    return {
        "performance_profile": perf,
        "platform_profile": plat,
        "whisper_model": whisper_model,
        "whisper_device": whisper_device,
        "whisper_compute_type": whisper_compute,
        "indic_device": indic_device,
        "beam_size": beam_size,
        "cpu_threads": cpu_threads,
        "sequential_model_loading": sequential_unloading,
        "max_concurrent_jobs": max_concurrent_jobs,
        "vram_budget_mb": max(0, vram_mb - 512) if vram_mb > 512 else 0,
        "ram_budget_gb": round(max(2.0, ram_gb * 0.72), 2),
        "disclosures": disclosures,
    }
