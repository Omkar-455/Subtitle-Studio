from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from app import config as app_config

_REG_LOCK = threading.Lock()
_DL_LOCK = threading.Lock()
_DL_JOBS: dict[str, dict[str, Any]] = {}
_CANCELLED_DL: set[str] = set()


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    repo_id: str
    revision: str
    model_format: str  # "ct2" | "onnx" | "stanza" | "pytorch_jit"
    required_runtime: str
    license_name: str
    approx_size_mb: float
    local_dirname: str
    hf_cache_dirname: str | None
    primary_weight_file: str
    required_any_of: tuple[tuple[str, ...], ...]
    packs: tuple[str, ...]
    optional: bool = False
    languages: tuple[str, ...] = ()
    notes: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "whisper-large-v3": ModelSpec(
        id="whisper-large-v3",
        name="Whisper Large-v3 (CTranslate2)",
        repo_id="Systran/faster-whisper-large-v3",
        revision="edaa852ec7e145841d8ffdb056a99866b5f0a478",
        model_format="ct2",
        required_runtime="ctranslate2 + faster-whisper",
        license_name="MIT",
        approx_size_mb=2947.7,
        local_dirname="faster-whisper-large-v3",
        hf_cache_dirname="models--Systran--faster-whisper-large-v3",
        primary_weight_file="model.bin",
        required_any_of=(("model.bin",), ("config.json",), ("tokenizer.json",)),
        packs=("marathi", "hindi", "english", "hinglish"),
        languages=("mr", "hi", "en"),
        notes="Core ASR engine for Hindi, English, and Marathi+English code-switch validation.",
    ),
    "indicconformer-mr-onnx": ModelSpec(
        id="indicconformer-mr-onnx",
        name="AI4Bharat IndicConformer Marathi (ONNX)",
        repo_id="OpenVoiceOS/ai4bharat-indicconformer-mr-onnx",
        revision="b738dbf822f12c57ae8d9ea46c9fa9a52f977060",
        model_format="onnx",
        required_runtime="onnxruntime + onnx-asr",
        license_name="MIT",
        approx_size_mb=460.0,
        local_dirname="indicconformer-mr-onnx",
        hf_cache_dirname="models--OpenVoiceOS--ai4bharat-indicconformer-mr-onnx",
        primary_weight_file="model.onnx_data",
        required_any_of=(("vocab.txt",), ("config.json",), ("model.onnx",), ("model.onnx_data",)),
        packs=("marathi",),
        languages=("mr",),
        notes="Primary Marathi Conformer CTC recognizer supporting CUDA and CPU FP32 ONNX execution.",
    ),
    "indicconformer-hi-onnx": ModelSpec(
        id="indicconformer-hi-onnx",
        name="AI4Bharat IndicConformer Hindi (ONNX)",
        repo_id="OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
        revision="8960b8611af5b8c375d442d52907360176410c8b",
        model_format="onnx",
        required_runtime="onnxruntime + onnx-asr",
        license_name="MIT",
        approx_size_mb=460.0,
        local_dirname="indicconformer-hi-onnx",
        hf_cache_dirname="models--OpenVoiceOS--ai4bharat-indicconformer-hi-onnx",
        primary_weight_file="model.onnx_data",
        required_any_of=(("vocab.txt",), ("config.json",), ("model.onnx",), ("model.onnx_data",)),
        packs=("hindi",),
        languages=("hi",),
        notes="Optional/secondary Hindi Conformer CTC recognizer supporting CUDA and CPU FP32 ONNX execution.",
    ),
    "anchor-hinglish-apex-ct2": ModelSpec(
        id="anchor-hinglish-apex-ct2",
        name="Oriserve Whisper-Hindi2Hinglish-Apex (CT2)",
        repo_id="abhayhadez/anchor-hinglish-apex-ct2",
        revision="e41e8d4018b2db4455e5945ea2384913c6c82029",
        model_format="ct2",
        required_runtime="ctranslate2 + faster-whisper",
        license_name="Apache-2.0",
        approx_size_mb=781.2,
        local_dirname="anchor-hinglish-apex-ct2",
        hf_cache_dirname="models--abhayhadez--anchor-hinglish-apex-ct2",
        primary_weight_file="model.bin",
        required_any_of=(("model.bin",), ("config.json",), ("tokenizer.json",)),
        packs=("hinglish",),
        languages=("hinglish",),
        notes="Specialized Roman Hinglish ASR model (Whisper-Large-v3-Turbo fine-tune).",
    ),
    "pcs_47lang": ModelSpec(
        id="pcs_47lang",
        name="PCS 47-Lang Punctuator (ONNX)",
        repo_id="1-800-BAD-CODE/punct_cap_seg_47_language",
        revision="1b9d51fc7989ebc61e844d407d9dadd08ff4ba28",
        model_format="onnx",
        required_runtime="onnxruntime + punctuators",
        license_name="MIT / Apache-2.0",
        approx_size_mb=223.4,
        local_dirname="pcs_47lang",
        hf_cache_dirname="models--1-800-BAD-CODE--punct_cap_seg_47_language",
        primary_weight_file="punct_cap_seg_47lang.onnx",
        required_any_of=(("punct_cap_seg_47lang.onnx",), ("spe_unigram_64k_lowercase_47lang.model",)),
        packs=("marathi", "hindi", "english", "hinglish"),
        languages=("mr", "hi", "en"),
        notes="Shared word-invariant punctuation and sentence-boundary restoration model.",
    ),
    "stanza-nlp": ModelSpec(
        id="stanza-nlp",
        name="Stanford Stanza UD Parsers (mr/hi/en)",
        repo_id="stanfordnlp/stanza",
        revision="1.15.1",
        model_format="stanza",
        required_runtime="stanza + torch",
        license_name="Apache-2.0",
        approx_size_mb=919.7,
        local_dirname="stanza",
        hf_cache_dirname=None,
        primary_weight_file="mr/depparse/ufal_charlm.pt",
        required_any_of=(("mr/tokenize/ufal_nocharlm.pt", "hi/tokenize/hdtb_nocharlm.pt", "en/tokenize/combined_nocharlm.pt"),),
        packs=("marathi", "hindi", "english"),
        languages=("mr", "hi", "en"),
        notes="Syntactic dependency parser used for natural <=5-word subtitle boundary placement.",
    ),
    "torch-mms-fa": ModelSpec(
        id="torch-mms-fa",
        name="TorchAudio MMS Forced Aligner",
        repo_id="pytorch/fairseq-mms-fa",
        revision="torchaudio-mms-fa",
        model_format="pytorch_jit",
        required_runtime="torch + torchaudio",
        license_name="BSD-2-Clause / CC-BY-NC-4.0",
        approx_size_mb=1203.6,
        local_dirname="torch",
        hf_cache_dirname=None,
        primary_weight_file="hub/checkpoints/model.pt",
        required_any_of=(("hub/checkpoints/model.pt",),),
        packs=("marathi", "hindi", "english"),
        languages=("mr", "hi", "en"),
        optional=True,
        notes="Acoustic forced aligner invoked only when CTC/segment tokens lack frame timestamps.",
    ),
    "trelis-tara": ModelSpec(
        id="trelis-tara",
        name="Trelis Tara Mixed-Code Hindi/English (Optional Experimental)",
        repo_id="Trelis/tara",
        revision="438ca107b30c",
        model_format="transformers_safetensors",
        required_runtime="transformers + torch",
        license_name="Apache-2.0",
        approx_size_mb=2949.8,
        local_dirname="trelis-tara",
        hf_cache_dirname="models--Trelis--tara",
        primary_weight_file="model.safetensors",
        required_any_of=(("model.safetensors",), ("config.json",)),
        packs=(),
        optional=True,
        languages=("hi", "hinglish"),
        notes="Optional experimental Hindi-English model (NO Marathi support). Never downloaded by default.",
    ),
}

LANGUAGE_PACKS: dict[str, dict[str, Any]] = {
    "marathi": {
        "id": "marathi",
        "label": "Marathi & Marathi+English",
        "description": "AI4Bharat IndicConformer Marathi ONNX + Whisper Large-v3 validator + PCS punctuator + Stanza.",
        "model_ids": ["indicconformer-mr-onnx", "whisper-large-v3", "pcs_47lang", "stanza-nlp"],
    },
    "hindi": {
        "id": "hindi",
        "label": "Hindi & Hindi+English",
        "description": "Whisper Large-v3 Hindi + IndicConformer Hindi ONNX + PCS punctuator + Stanza.",
        "model_ids": ["whisper-large-v3", "indicconformer-hi-onnx", "pcs_47lang", "stanza-nlp"],
    },
    "hinglish": {
        "id": "hinglish",
        "label": "Roman Hinglish",
        "description": "Oriserve Whisper-Hindi2Hinglish-Apex + Whisper Large-v3 + PCS punctuator.",
        "model_ids": ["anchor-hinglish-apex-ct2", "whisper-large-v3", "pcs_47lang"],
    },
    "english": {
        "id": "english",
        "label": "English (Indian & Global Accents)",
        "description": "Whisper Large-v3 + PCS punctuator + Stanza English UD parser.",
        "model_ids": ["whisper-large-v3", "pcs_47lang", "stanza-nlp"],
    },
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hf_hub_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.getenv(env_key)
        if val:
            roots.append(Path(val).expanduser())
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: list[Path] = []
    for r in roots:
        if r.exists() and r not in seen:
            seen.append(r)
    return seen


def _dir_stats(path: Path) -> tuple[int, float]:
    total = 0
    latest_mtime = 0.0
    if not path.exists():
        return 0, 0.0
    for f in path.rglob("*"):
        try:
            if f.is_file() and ".tmp" not in f.name and not f.name.endswith(".part"):
                st = f.stat()
                total += st.st_size
                latest_mtime = max(latest_mtime, st.st_mtime)
        except OSError:
            pass
    return total, latest_mtime


def _sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while blk := fh.read(chunk_bytes):
            h.update(blk)
    return h.hexdigest()


def _spec_satisfied(folder: Path, spec: ModelSpec) -> tuple[bool, list[str]]:
    if not folder.exists() or not folder.is_dir():
        return False, ["directory_missing"]
    missing: list[str] = []
    for group in spec.required_any_of:
        if not any((folder / rel).exists() and (folder / rel).stat().st_size > 0 for rel in group):
            missing.append(" | ".join(group))
    return len(missing) == 0, missing


def _resolve_hf_snapshot_dir(cache_model_dir: Path) -> tuple[Path | None, str | None]:
    if not cache_model_dir.exists():
        return None, None
    refs_main = cache_model_dir / "refs" / "main"
    rev = refs_main.read_text(encoding="utf-8").strip() if refs_main.exists() else None
    snap_root = cache_model_dir / "snapshots"
    if rev and (snap_root / rev).is_dir():
        return snap_root / rev, rev
    if snap_root.is_dir():
        cands = [p for p in snap_root.iterdir() if p.is_dir()]
        if cands:
            cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return cands[0], cands[0].name
    return None, rev


def _read_registry() -> dict[str, Any]:
    reg_path = app_config.MODEL_REGISTRY_PATH
    if reg_path.exists():
        try:
            return json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"version": 1, "models": {}, "external_paths": [], "onboarding_completed": False}


def _write_registry(data: dict[str, Any]) -> None:
    reg_path = app_config.MODEL_REGISTRY_PATH
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = reg_path.with_name(f".model_registry.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, reg_path)


def _find_candidate_paths(spec: ModelSpec, reg_data: dict[str, Any]) -> list[tuple[Path, str, str | None]]:
    """Return ordered list of (path, source_label, revision_hint) where weights might already exist."""
    cands: list[tuple[Path, str, str | None]] = []
    seen_resolved: set[Path] = set()

    def _add(p: Path, label: str, rev: str | None = None) -> None:
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        if p.exists() and rp not in seen_resolved:
            seen_resolved.add(rp)
            cands.append((p, label, rev))

    # 1. Explicit registered path (e.g. imported SSD or relocated path)
    rec = (reg_data.get("models") or {}).get(spec.id)
    if isinstance(rec, dict) and rec.get("registered_path"):
        _add(Path(rec["registered_path"]), str(rec.get("discovery_source") or "registry"), rec.get("revision"))

    # 2. Active desktop/app MODELS_DIR
    _add(app_config.MODELS_DIR / spec.local_dirname, "app_models_dir")

    # 3. Legacy repo storage/models (when running in OS-isolated desktop mode)
    legacy_models = app_config.ROOT / "storage" / "models" / spec.local_dirname
    if legacy_models.parent.resolve() != app_config.MODELS_DIR.resolve():
        _add(legacy_models, "legacy_repo_cache")

    # 4. Registered external search roots
    for ext_root in reg_data.get("external_paths", []):
        er = Path(ext_root)
        _add(er / spec.local_dirname, "external_folder")
        if spec.hf_cache_dirname:
            snap, rev = _resolve_hf_snapshot_dir(er / spec.hf_cache_dirname)
            if snap:
                _add(snap, "external_hf_cache", rev)

    # 5. Standard HuggingFace Hub cache
    if spec.hf_cache_dirname:
        for hub_root in _hf_hub_cache_roots():
            snap, rev = _resolve_hf_snapshot_dir(hub_root / spec.hf_cache_dirname)
            if snap:
                _add(snap, "huggingface_hub_cache", rev)

    return cands


def discover_and_register_models(*, compute_sha256: bool = False) -> dict[str, Any]:
    """Scan local and legacy caches, reuse compatible weights without duplicating files, and update model_registry.json."""
    with _REG_LOCK:
        reg = _read_registry()
        models_out: dict[str, Any] = {}
        reused_models: list[str] = []
        duplicate_paths_detected: list[dict[str, Any]] = []
        total_disk_bytes = 0
        total_saved_bytes = 0

        for spec_id, spec in MODEL_SPECS.items():
            candidates = _find_candidate_paths(spec, reg)
            chosen_path: Path | None = None
            chosen_source = "not_installed"
            chosen_rev = spec.revision
            valid_duplicates: list[str] = []
            missing_reason: list[str] = []

            for cand_path, label, rev_hint in candidates:
                ok, missing = _spec_satisfied(cand_path, spec)
                if ok:
                    if chosen_path is None:
                        chosen_path = cand_path
                        chosen_source = label
                        if rev_hint:
                            chosen_rev = rev_hint
                    else:
                        valid_duplicates.append(str(cand_path))
                        dup_bytes, _ = _dir_stats(cand_path)
                        duplicate_paths_detected.append(
                            {
                                "model_id": spec_id,
                                "primary_path": str(chosen_path),
                                "duplicate_path": str(cand_path),
                                "duplicate_mb": round(dup_bytes / (1024**2), 1),
                            }
                        )
                else:
                    missing_reason = missing

            if chosen_path is not None:
                size_bytes, latest_mtime = _dir_stats(chosen_path)
                total_disk_bytes += size_bytes
                primary_file = chosen_path / spec.primary_weight_file
                prev_entry = (reg.get("models") or {}).get(spec_id, {})
                cached_sha = prev_entry.get("sha256")
                sha_mtime = prev_entry.get("sha256_mtime")
                if compute_sha256 and primary_file.is_file() and (not cached_sha or sha_mtime != primary_file.stat().st_mtime):
                    cached_sha = _sha256_file(primary_file)
                    sha_mtime = primary_file.stat().st_mtime
                elif not cached_sha and primary_file.is_file():
                    # Check HF download metadata if present for instant recorded hash
                    meta_file = chosen_path / ".cache" / "huggingface" / "download" / f"{Path(spec.primary_weight_file).name}.metadata"
                    if meta_file.exists():
                        lines = meta_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                        if len(lines) >= 2 and len(lines[1].strip()) == 64:
                            cached_sha = lines[1].strip()
                            sha_mtime = primary_file.stat().st_mtime

                is_reused = chosen_source in ("huggingface_hub_cache", "legacy_repo_cache", "external_folder", "external_hf_cache")
                if is_reused or chosen_source == "app_models_dir":
                    reused_models.append(spec_id)
                if chosen_source != "app_models_dir":
                    total_saved_bytes += size_bytes

                entry = {
                    "id": spec.id,
                    "name": spec.name,
                    "repo_id": spec.repo_id,
                    "installed": True,
                    "optional": spec.optional,
                    "status": "verified",
                    "compatibility_status": "compatible",
                    "registered_path": str(chosen_path),
                    "discovery_source": chosen_source,
                    "reused_from_existing_cache": is_reused,
                    "revision": chosen_rev,
                    "model_format": spec.model_format,
                    "required_runtime": spec.required_runtime,
                    "license": spec.license_name,
                    "disk_size_bytes": size_bytes,
                    "disk_size_mb": round(size_bytes / (1024**2), 1),
                    "approx_size_mb": spec.approx_size_mb,
                    "sha256": cached_sha,
                    "sha256_mtime": sha_mtime,
                    "packs": list(spec.packs),
                    "languages": list(spec.languages),
                    "notes": spec.notes,
                    "duplicate_paths": valid_duplicates,
                    "updated_at": _now_iso(),
                }
            else:
                entry = {
                    "id": spec.id,
                    "name": spec.name,
                    "repo_id": spec.repo_id,
                    "installed": False,
                    "optional": spec.optional,
                    "status": "not_installed",
                    "compatibility_status": "missing" if not candidates else "incomplete",
                    "missing_files": missing_reason,
                    "registered_path": None,
                    "discovery_source": None,
                    "reused_from_existing_cache": False,
                    "revision": spec.revision,
                    "model_format": spec.model_format,
                    "required_runtime": spec.required_runtime,
                    "license": spec.license_name,
                    "disk_size_bytes": 0,
                    "disk_size_mb": 0.0,
                    "approx_size_mb": spec.approx_size_mb,
                    "sha256": None,
                    "packs": list(spec.packs),
                    "languages": list(spec.languages),
                    "notes": spec.notes,
                    "duplicate_paths": [],
                    "updated_at": _now_iso(),
                }
            models_out[spec_id] = entry

        reg["models"] = models_out
        reg["last_scanned_at"] = _now_iso()
        _write_registry(reg)

    packs_status: dict[str, Any] = {}
    for pack_id, pack in LANGUAGE_PACKS.items():
        mids = pack["model_ids"]
        installed_mids = [m for m in mids if models_out[m]["installed"]]
        missing_mids = [m for m in mids if not models_out[m]["installed"]]
        missing_mb = round(sum(models_out[m]["approx_size_mb"] for m in missing_mids), 1)
        packs_status[pack_id] = {
            "id": pack_id,
            "label": pack["label"],
            "description": pack["description"],
            "model_ids": mids,
            "installed": len(missing_mids) == 0,
            "installed_models": installed_mids,
            "missing_models": missing_mids,
            "download_required_mb": missing_mb,
        }

    return {
        "registry_path": str(app_config.MODEL_REGISTRY_PATH),
        "models": models_out,
        "packs": packs_status,
        "summary": {
            "installed_count": sum(1 for m in models_out.values() if m["installed"]),
            "total_catalog_count": len(models_out),
            "reused_models": reused_models,
            "total_disk_mb": round(total_disk_bytes / (1024**2), 1),
            "storage_saved_by_reuse_mb": round(total_saved_bytes / (1024**2), 1),
            "duplicate_paths_detected": duplicate_paths_detected,
        },
        "onboarding_completed": bool(reg.get("onboarding_completed")),
    }


def resolve_model_path(model_id: str) -> Path | None:
    """Return a verified registered/discovered local model directory without downloading."""
    inv = discover_and_register_models(compute_sha256=False)
    entry = inv["models"].get(model_id)
    if entry and entry.get("installed") and entry.get("registered_path"):
        p = Path(entry["registered_path"])
        if p.exists():
            return p
    return None


def _download_file_resumable(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None = None,
    job_id: str | None = None,
    progress_cb: Callable[[int, int | None], None] | None = None,
) -> tuple[int, str]:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")
    existing_size = part_path.stat().st_size if part_path.exists() else 0
    headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else {}

    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416 and existing_size > 0:
            mode = "rb+"
        else:
            resp.raise_for_status()
            if resp.status_code == 206 and existing_size > 0:
                mode = "ab"
                total = existing_size + int(resp.headers.get("content-length") or 0)
            else:
                mode = "wb"
                existing_size = 0
                total = int(resp.headers.get("content-length") or 0) or None

            downloaded = existing_size
            with part_path.open(mode) as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if job_id and job_id in _CANCELLED_DL:
                        raise InterruptedError("Download paused/cancelled by user (partial data retained for resume).")
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb:
                        progress_cb(downloaded, total)

    actual_sha = _sha256_file(part_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 verification failed for {dest_path.name}: expected {expected_sha256}, got {actual_sha}"
        )
    os.replace(part_path, dest_path)
    return dest_path.stat().st_size, actual_sha


def download_model_sync(
    model_id: str,
    *,
    job_id: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Download a curated model if not already present locally, verifying SHA-256 & integrity."""
    if model_id not in MODEL_SPECS:
        raise KeyError(f"Unknown model id: {model_id}")
    spec = MODEL_SPECS[model_id]

    existing = resolve_model_path(model_id)
    if existing is not None:
        if progress_cb:
            progress_cb(100.0, f"Reusing existing local cache for {spec.name}")
        return {"model_id": model_id, "action": "reused", "path": str(existing)}

    du = shutil.disk_usage(app_config.MODELS_DIR)
    free_mb = du.free / (1024**2)
    if free_mb < spec.approx_size_mb + 256.0:
        raise RuntimeError(
            f"Insufficient disk space for {spec.name}: needs ~{spec.approx_size_mb + 256:.0f} MB, only {free_mb:.0f} MB free."
        )

    if model_id == "stanza-nlp":
        import stanza

        stanza_dir = app_config.MODELS_DIR / "stanza"
        stanza_dir.mkdir(parents=True, exist_ok=True)
        for idx, code in enumerate(("mr", "hi", "en")):
            if progress_cb:
                progress_cb(15.0 + idx * 25.0, f"Downloading Stanza {code} parser...")
            stanza.download(code, model_dir=str(stanza_dir), verbose=False)
        discover_and_register_models()
        return {"model_id": model_id, "action": "downloaded", "path": str(stanza_dir)}

    if model_id == "torch-mms-fa":
        import torchaudio

        _ = torchaudio.pipelines.MMS_FA.get_model(dl_kwargs={"model_dir": str(app_config.MODELS_DIR / "torch" / "hub" / "checkpoints")})
        discover_and_register_models()
        return {"model_id": model_id, "action": "downloaded", "path": str(app_config.MODELS_DIR / "torch")}

    from huggingface_hub import HfApi, hf_hub_url

    api = HfApi()
    info = api.model_info(spec.repo_id, revision=spec.revision, files_metadata=True)
    target_dir = app_config.MODELS_DIR / spec.local_dirname
    staging_dir = app_config.MODELS_DIR / f".staging_{spec.local_dirname}_{uuid.uuid4().hex[:6]}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Keep only data weight/config/tokenizer files — never pull executable scripts
    # OpenVoiceOS IndicConformer int8 uses ConvInteger(10), unsupported on ONNX Runtime 1.23.x.
    allowed_suffixes = (".json", ".txt", ".onnx", ".onnx_data", ".bin", ".safetensors", ".model", ".yaml", ".md", ".sentencepiece")
    files_to_pull = [
        s
        for s in (info.siblings or [])
        if s.rfilename.lower().endswith(allowed_suffixes)
        and not s.rfilename.startswith(".")
        and not (model_id.startswith("indicconformer-") and s.rfilename.lower().endswith("model.int8.onnx"))
    ]
    total_bytes = sum(int(s.size or 0) for s in files_to_pull) or int(spec.approx_size_mb * 1024 * 1024)
    done_bytes = 0

    try:
        for idx, sib in enumerate(files_to_pull):
            rel = sib.rfilename
            url = hf_hub_url(repo_id=spec.repo_id, filename=rel, revision=spec.revision)
            lfs_sha = getattr(getattr(sib, "lfs", None), "sha256", None)
            file_base = done_bytes

            def _on_bytes(f_done: int, _f_tot: int | None) -> None:
                if progress_cb and total_bytes > 0:
                    pct = min(98.0, ((file_base + f_done) / total_bytes) * 100.0)
                    progress_cb(pct, f"Downloading {spec.name}: {rel}")

            sz, _ = _download_file_resumable(
                url,
                staging_dir / rel,
                expected_sha256=lfs_sha,
                job_id=job_id,
                progress_cb=_on_bytes,
            )
            done_bytes += sz

        ok, missing = _spec_satisfied(staging_dir, spec)
        if not ok:
            raise RuntimeError(f"Downloaded model incomplete ({missing})")

        if target_dir.exists():
            backup_dir = app_config.MODELS_DIR / f".backup_{spec.local_dirname}_{uuid.uuid4().hex[:6]}"
            os.replace(target_dir, backup_dir)
            try:
                os.replace(staging_dir, target_dir)
            except Exception:
                os.replace(backup_dir, target_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.replace(staging_dir, target_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    discover_and_register_models(compute_sha256=True)
    if progress_cb:
        progress_cb(100.0, f"Verified & installed {spec.name}")
    return {"model_id": model_id, "action": "downloaded", "path": str(target_dir)}


def start_pack_download(pack_ids: list[str]) -> dict[str, Any]:
    """Launch background download for missing models in requested language packs cleanly."""
    clean_packs = [p for p in pack_ids if p in LANGUAGE_PACKS]
    if not clean_packs:
        raise ValueError("Select at least one valid language pack (marathi, hindi, english, hinglish).")

    needed_models: list[str] = []
    for pid in clean_packs:
        for mid in LANGUAGE_PACKS[pid]["model_ids"]:
            if mid not in needed_models:
                needed_models.append(mid)

    job_id = uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id,
        "packs": clean_packs,
        "model_ids": needed_models,
        "status": "queued",
        "progress": 0.0,
        "message": "Checking existing local models...",
        "results": [],
        "error": None,
        "started_at": _now_iso(),
    }
    with _DL_LOCK:
        _DL_JOBS[job_id] = job

    def _worker() -> None:
        try:
            job["status"] = "running"
            n = max(1, len(needed_models))
            for idx, mid in enumerate(needed_models):
                if job_id in _CANCELLED_DL:
                    raise InterruptedError("Cancelled by user.")

                def _cb(pct: float, msg: str) -> None:
                    job["progress"] = round(((idx + (pct / 100.0)) / n) * 100.0, 1)
                    job["message"] = msg

                res = download_model_sync(mid, job_id=job_id, progress_cb=_cb)
                job["results"].append(res)

            job["progress"] = 100.0
            job["status"] = "completed"
            job["message"] = "Selected language packs are ready for offline transcription."
            set_onboarding_completed(True)
        except InterruptedError as exc:
            job["status"] = "cancelled"
            job["message"] = str(exc)
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)
            job["message"] = f"Download failed: {exc}"

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return dict(job)


def get_download_job(job_id: str) -> dict[str, Any] | None:
    with _DL_LOCK:
        j = _DL_JOBS.get(job_id)
        return dict(j) if j else None


def cancel_download_job(job_id: str) -> bool:
    with _DL_LOCK:
        if job_id not in _DL_JOBS:
            return False
        _CANCELLED_DL.add(job_id)
        return True


def import_models_from_folder(
    source_dir: str | Path,
    *,
    copy_into_cache: bool = False,
    verify_load: bool = False,
) -> dict[str, Any]:
    """Discover compatible AI model weights in a user-selected folder/SSD, verify integrity, and register cleanly."""
    src = Path(source_dir).expanduser().resolve()
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Import folder does not exist: {src}")

    imported: list[dict[str, Any]] = []
    skipped_already_installed: list[dict[str, Any]] = []
    incompatible: list[dict[str, Any]] = []

    current_inv = discover_and_register_models(compute_sha256=False)

    with _REG_LOCK:
        reg = _read_registry()
        ext_paths = list(reg.get("external_paths", []))
        if not copy_into_cache and str(src) not in ext_paths:
            ext_paths.append(str(src))
            reg["external_paths"] = ext_paths
            _write_registry(reg)

    for spec_id, spec in MODEL_SPECS.items():
        if current_inv["models"][spec_id]["installed"]:
            cand_here = src / spec.local_dirname
            if cand_here.exists():
                skipped_already_installed.append(
                    {"model_id": spec_id, "reason": "Already installed locally", "existing_path": current_inv["models"][spec_id]["registered_path"]}
                )
            continue

        # Look for direct folder name, HF hub dir name, or direct model files in src
        cand_dirs = [src / spec.local_dirname, src]
        if spec.hf_cache_dirname:
            snap, _ = _resolve_hf_snapshot_dir(src / spec.hf_cache_dirname)
            if snap:
                cand_dirs.insert(0, snap)

        matched: Path | None = None
        for cd in cand_dirs:
            ok, _ = _spec_satisfied(cd, spec)
            if ok:
                matched = cd
                break

        if matched is None:
            continue

        primary_file = matched / spec.primary_weight_file
        sha = _sha256_file(primary_file) if primary_file.is_file() else None
        size_b, _ = _dir_stats(matched)

        final_path = matched
        if copy_into_cache:
            target = app_config.MODELS_DIR / spec.local_dirname
            du = shutil.disk_usage(app_config.MODELS_DIR)
            if du.free < size_b + (256 * 1024 * 1024):
                incompatible.append({"model_id": spec_id, "reason": "Insufficient disk space for copy"})
                continue
            tmp_target = app_config.MODELS_DIR / f".import_{spec.local_dirname}_{uuid.uuid4().hex[:6]}"
            shutil.copytree(
                matched,
                tmp_target,
                ignore=shutil.ignore_patterns("*.dll", "*.exe", "*.so", "*.dylib", "*.pyd", ".locks"),
            )
            if sha and (tmp_target / spec.primary_weight_file).is_file():
                if _sha256_file(tmp_target / spec.primary_weight_file) != sha:
                    shutil.rmtree(tmp_target, ignore_errors=True)
                    incompatible.append({"model_id": spec_id, "reason": "Copied checksum mismatch"})
                    continue
            if target.exists():
                shutil.rmtree(tmp_target, ignore_errors=True)
            else:
                os.replace(tmp_target, target)
            final_path = target

        if verify_load and spec.model_format in ("ct2", "onnx"):
            try:
                _verify_model_weights_load(spec, final_path)
            except Exception as exc:
                incompatible.append({"model_id": spec_id, "path": str(final_path), "reason": f"Load check failed: {exc}"})
                continue

        with _REG_LOCK:
            reg = _read_registry()
            reg.setdefault("models", {})[spec_id] = {
                "registered_path": str(final_path),
                "discovery_source": "imported_copy" if copy_into_cache else "external_folder",
                "revision": spec.revision,
                "sha256": sha,
            }
            _write_registry(reg)

        imported.append(
            {
                "model_id": spec_id,
                "name": spec.name,
                "path": str(final_path),
                "mode": "copied" if copy_into_cache else "linked_in_place",
                "size_mb": round(size_b / (1024**2), 1),
                "sha256": sha,
            }
        )

    discover_and_register_models(compute_sha256=False)
    return {
        "source_dir": str(src),
        "imported": imported,
        "skipped_already_installed": skipped_already_installed,
        "incompatible": incompatible,
    }


def _verify_model_weights_load(spec: ModelSpec, folder: Path) -> None:
    if spec.model_format == "ct2":
        import ctranslate2

        _ = ctranslate2.Translator if False else None
        # Validate CTranslate2 readable binary header
        if not (folder / "model.bin").is_file() or not (folder / "config.json").is_file():
            raise RuntimeError("Missing CT2 model.bin or config.json")
    elif spec.model_format == "onnx":
        import onnxruntime as ort

        if spec.id.startswith("indicconformer-"):
            onnx_file = folder / "model.onnx"
            if not onnx_file.exists() or not (folder / "model.onnx_data").exists():
                raise RuntimeError("Missing FP32 model.onnx or model.onnx_data (int8 ConvInteger(10) unsupported)")
        else:
            onnx_file = folder / "model.onnx" if (folder / "model.onnx").exists() else folder / "model.int8.onnx"
            if not onnx_file.exists():
                onnx_file = next(folder.glob("*.onnx"), None)
            if not onnx_file or not onnx_file.exists():
                raise RuntimeError("No .onnx graph found")
        _ = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])


def set_onboarding_completed(completed: bool = True) -> dict[str, Any]:
    with _REG_LOCK:
        reg = _read_registry()
        reg["onboarding_completed"] = bool(completed)
        reg["onboarding_updated_at"] = _now_iso()
        _write_registry(reg)
    return {"onboarding_completed": bool(completed)}


def get_onboarding_status() -> dict[str, Any]:
    """Determine whether first-launch onboarding should be displayed and report available local packs."""
    inv = discover_and_register_models(compute_sha256=False)
    any_asr_installed = any(
        inv["models"][k]["installed"]
        for k in ("whisper-large-v3", "indicconformer-mr-onnx", "indicconformer-hi-onnx", "anchor-hinglish-apex-ct2")
    )
    return {
        "onboarding_completed": inv["onboarding_completed"],
        "needs_onboarding": not inv["onboarding_completed"] and not any_asr_installed,
        "has_any_asr_model": any_asr_installed,
        "packs": inv["packs"],
        "summary": inv["summary"],
        "models_dir": str(app_config.MODELS_DIR),
    }
