from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

import app.config as app_config
import app.main as main_mod
from app.models.base import WordTiming
from app.services import model_manager, storage_manager
from app.services.hardware import resolve_runtime_profile
from app.services.script_processor import apply_script_and_correction
from eval.metrics import evaluate_phrase_boundary_f1, evaluate_word_timing_accuracy


def test_hardware_profile_matrix_preserves_model_quality() -> None:
    """Every hardware profile must retain full Whisper Large-v3 without silently downgrading to tiny/base."""
    fake_scenarios = [
        {
            "platform_profile": "windows_nvidia",
            "physical_cores": 8,
            "ram_total_gb": 16.0,
            "primary_gpu": {"manufacturer": "NVIDIA", "model": "RTX 4070", "vram_total_mb": 12288},
            "capabilities": {"cuda_inference_verified": True, "ort_verified_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"]},
        },
        {
            "platform_profile": "windows_nvidia",
            "physical_cores": 6,
            "ram_total_gb": 16.0,
            "primary_gpu": {"manufacturer": "NVIDIA", "model": "RTX 2050", "vram_total_mb": 4096},
            "capabilities": {"cuda_inference_verified": True, "ort_verified_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"]},
        },
        {
            "platform_profile": "windows_amd",
            "physical_cores": 8,
            "ram_total_gb": 16.0,
            "primary_gpu": {"manufacturer": "AMD", "model": "Radeon RX 7600", "vram_total_mb": 8192},
            "capabilities": {"cuda_inference_verified": False, "directml_verified": True},
        },
        {
            "platform_profile": "windows_intel",
            "physical_cores": 6,
            "ram_total_gb": 16.0,
            "primary_gpu": {"manufacturer": "Intel", "model": "Iris Xe", "vram_total_mb": 1024},
            "capabilities": {"cuda_inference_verified": False, "openvino_verified": True},
        },
        {
            "platform_profile": "macos_apple_silicon",
            "physical_cores": 10,
            "ram_total_gb": 16.0,
            "primary_gpu": {"manufacturer": "Apple", "model": "Apple M3", "vram_total_mb": None},
            "capabilities": {"cuda_inference_verified": False, "coreml_verified": True},
        },
        {
            "platform_profile": "macos_intel",
            "physical_cores": 6,
            "ram_total_gb": 16.0,
            "primary_gpu": {"manufacturer": "Intel", "model": "UHD 630", "vram_total_mb": None},
            "capabilities": {"cuda_inference_verified": False},
        },
        {
            "platform_profile": "cpu_only",
            "physical_cores": 4,
            "ram_total_gb": 8.0,
            "primary_gpu": {},
            "capabilities": {"cuda_inference_verified": False},
        },
    ]

    for hw in fake_scenarios:
        for tier in ("best_quality", "balanced", "compatibility"):
            rt = resolve_runtime_profile(tier, hw=hw)
            assert rt["whisper_model"] == "large-v3"
            assert rt["cpu_threads"] >= 1
            assert rt["sequential_model_loading"] in (True, False)
            assert rt["whisper_device"] in ("cuda", "cpu")
            assert rt["whisper_compute_type"] in ("int8_float16", "int8", "float16", "float32")


def test_model_manager_zero_duplicate_reuse_and_import(tmp_path: Path, monkeypatch) -> None:
    models_dir = tmp_path / "app_models"
    models_dir.mkdir(parents=True)
    ext_ssd = tmp_path / "external_ssd" / "my_weights" / "indicconformer-mr-onnx"
    ext_ssd.mkdir(parents=True)
    dummy_model = ext_ssd / "model.onnx_data"
    dummy_model.write_bytes(b"ONNX-TEST-WEIGHTS-MR")
    (ext_ssd / "model.onnx").write_bytes(b"ONNX-GRAPH")
    (ext_ssd / "config.json").write_text('{"model_type":"conformer"}', encoding="utf-8")
    (ext_ssd / "vocab.txt").write_text("a\nb\n", encoding="utf-8")
    expected_sha = hashlib.sha256(b"ONNX-TEST-WEIGHTS-MR").hexdigest()

    monkeypatch.setattr(app_config, "ROOT", tmp_path)
    monkeypatch.setattr(app_config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(app_config, "MODEL_REGISTRY_PATH", models_dir / "model_registry.json")
    monkeypatch.setattr(model_manager, "_hf_hub_cache_roots", lambda: [])

    # Before import: missing cleanly
    inv0 = model_manager.discover_and_register_models(compute_sha256=False)
    assert inv0["models"]["indicconformer-mr-onnx"]["installed"] is False

    # Link-in-place import from external drive (zero duplicate copy)
    res_link = model_manager.import_models_from_folder(ext_ssd.parent, copy_into_cache=False, verify_load=False)
    assert len(res_link["imported"]) == 1
    assert res_link["imported"][0]["mode"] == "linked_in_place"
    assert res_link["imported"][0]["sha256"] == expected_sha
    assert not (models_dir / "indicconformer-mr-onnx").exists()

    resolved = model_manager.resolve_model_path("indicconformer-mr-onnx")
    assert resolved == ext_ssd.resolve()

    # Re-downloading when already installed locally must reuse without copying
    dl_res = model_manager.download_model_sync("indicconformer-mr-onnx")
    assert dl_res["action"] == "reused"


def test_model_manager_disk_space_check_rejects_insufficient(tmp_path: Path, monkeypatch) -> None:
    models_dir = tmp_path / "models_low_disk"
    models_dir.mkdir(parents=True)
    monkeypatch.setattr(app_config, "ROOT", tmp_path)
    monkeypatch.setattr(app_config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(app_config, "MODEL_REGISTRY_PATH", models_dir / "model_registry.json")
    monkeypatch.setattr(model_manager, "_hf_hub_cache_roots", lambda: [])

    class _LowDisk:
        total = 100 * 1024 * 1024
        used = 50 * 1024 * 1024
        free = 50 * 1024 * 1024

    monkeypatch.setattr(model_manager.shutil, "disk_usage", lambda _p: _LowDisk())
    try:
        model_manager.download_model_sync("whisper-large-v3")
        raise AssertionError("Expected RuntimeError due to low disk space")
    except RuntimeError as exc:
        assert "Insufficient disk space" in str(exc)


def test_storage_migrations_and_legacy_migration(tmp_path: Path) -> None:
    legacy_root = tmp_path / "legacy_repo"
    (legacy_root / "storage").mkdir(parents=True)
    legacy_proj = legacy_root / "projects" / "demo_proj"
    legacy_proj.mkdir(parents=True)
    (legacy_proj / "project.json").write_text('{"id":"p1","name":"Demo"}', encoding="utf-8")

    # Create legacy v1 SQLite projects table cleanly
    legacy_db = legacy_root / "storage" / "subtitle_studio.db"
    storage_manager.run_db_migrations(legacy_db)
    conn = sqlite3.connect(str(legacy_db))
    conn.execute(
        """
        INSERT INTO projects (
            id, name, folder_name, original_filename, media_relpath, is_video,
            duration, language, requested_language, engine, model_name, script_mode,
            status, cue_count, word_count, created_at, updated_at, last_opened_at, last_job_id
        ) VALUES ('p1','Demo','demo_proj','a.mp4','a.mp4',1,10.0,'mr','marathi','auto_route','m','marathi_native','completed',3,12,'t','t','t','j1')
        """
    )
    conn.commit()
    conn.close()

    target_data = tmp_path / "appdata"
    res = storage_manager.migrate_legacy_projects_if_needed(legacy_root=legacy_root, target_data_dir=target_data)
    assert res["migrated_projects"] == 1
    assert (target_data / "projects" / "demo_proj" / "project.json").exists()
    # Non-destructive: original legacy files preserved
    assert (legacy_proj / "project.json").exists()


def test_desktop_token_auth_and_shutdown_security(monkeypatch) -> None:
    monkeypatch.setattr(main_mod, "IS_DESKTOP_MODE", True)
    monkeypatch.setenv("SUBTITLE_STUDIO_AUTH_TOKEN", "secret-test-token-123")
    monkeypatch.setenv("SUBTITLE_STUDIO_ALLOW_EXIT", "0")

    client = TestClient(main_mod.app)

    # Missing token must fail 401
    r_unauth = client.get("/api/health")
    assert r_unauth.status_code == 401

    # Wrong token must fail 401
    r_bad = client.get("/api/health", headers={"X-Subtitle-Studio-Token": "wrong"})
    assert r_bad.status_code == 401

    # Disallowed third-party Origin must fail 403 even with valid token
    r_bad_origin = client.get(
        "/api/health",
        headers={"X-Subtitle-Studio-Token": "secret-test-token-123", "Origin": "https://evil.example"},
    )
    assert r_bad_origin.status_code == 403

    # Valid Tauri origin + token must pass 200
    r_ok = client.get(
        "/api/health",
        headers={"X-Subtitle-Studio-Token": "secret-test-token-123", "Origin": "http://tauri.localhost"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["auth_required"] is True

    # New hardware & storage APIs accessible with token
    r_hw = client.get("/api/hardware?smoke_test=false", headers={"X-Subtitle-Studio-Token": "secret-test-token-123"})
    assert r_hw.status_code == 200
    assert "runtime_profile" in r_hw.json()


def test_eval_phrase_boundary_f1_and_honest_timing_status() -> None:
    cues = [
        {"text": "आज आपण एक"},
        {"text": "important topic discuss करणार आहोत"},
    ]
    pb = evaluate_phrase_boundary_f1(["आज आपण एक", "important topic discuss करणार आहोत"], cues)
    assert pb["f1"] == 1.0
    assert pb["precision"] == 1.0
    assert pb["recall"] == 1.0

    # Without gold human timestamps, must honestly report NOT_VALIDATED_AGAINST_GOLD_TIMESTAMPS
    t_res = evaluate_word_timing_accuracy([WordTiming(start=0.1, end=0.5, text="नमस्कार")], gold_timestamps=None)
    assert t_res["status"] == "NOT_VALIDATED_AGAINST_GOLD_TIMESTAMPS"

    # Mixed script preservation check
    mixed_words = [
        WordTiming(start=0.0, end=0.2, text="आज"),
        WordTiming(start=0.2, end=0.4, text="आपण"),
        WordTiming(start=0.4, end=0.7, text="important"),
        WordTiming(start=0.7, end=1.0, text="topic"),
        WordTiming(start=1.0, end=1.3, text="discuss"),
        WordTiming(start=1.3, end=1.6, text="करणार"),
        WordTiming(start=1.6, end=1.9, text="आहोत."),
    ]
    out_mixed = apply_script_and_correction(mixed_words, script_mode="marathi_english", language="mr")
    joined = " ".join(w.text for w in out_mixed)
    assert "important topic discuss" in joined
    assert "आपण" in joined


def test_model_import_rejects_corrupt_weights_and_bad_sha256(tmp_path: Path, monkeypatch) -> None:
    models_dir = tmp_path / "models_corrupt"
    models_dir.mkdir(parents=True)
    bad_ext = tmp_path / "bad_drive" / "indicconformer-mr-onnx"
    bad_ext.mkdir(parents=True)
    (bad_ext / "model.onnx").write_bytes(b"NOT-A-VALID-ONNX-PROTOBUF")
    (bad_ext / "model.onnx_data").write_bytes(b"1234")
    (bad_ext / "config.json").write_text("{}", encoding="utf-8")
    (bad_ext / "vocab.txt").write_text("a\n", encoding="utf-8")

    monkeypatch.setattr(app_config, "ROOT", tmp_path)
    monkeypatch.setattr(app_config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(app_config, "MODEL_REGISTRY_PATH", models_dir / "model_registry.json")
    monkeypatch.setattr(model_manager, "_hf_hub_cache_roots", lambda: [])

    res = model_manager.import_models_from_folder(bad_ext.parent, copy_into_cache=False, verify_load=True)
    assert res["imported"] == []
    assert len(res["incompatible"]) == 1
    assert "Load check failed" in res["incompatible"][0]["reason"]


def test_interrupted_job_recovery_and_media_query_token(tmp_path: Path, monkeypatch) -> None:
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True)
    job_file = jobs_dir / "stuck123.json"
    job_file.write_text('{"id":"stuck123","status":"processing","message":"working"}', encoding="utf-8")

    recovered = storage_manager.recover_interrupted_jobs(jobs_dir=jobs_dir)
    assert recovered == 1
    assert json.loads(job_file.read_text(encoding="utf-8"))["status"] == "interrupted"

    monkeypatch.setattr(main_mod, "IS_DESKTOP_MODE", True)
    monkeypatch.setenv("SUBTITLE_STUDIO_AUTH_TOKEN", "media-tok-999")
    client = TestClient(main_mod.app)
    assert client.get("/api/media/nonexistent").status_code == 401
    # Valid ?token= passes auth middleware and reaches route handler (404 because job does not exist)
    assert client.get("/api/media/nonexistent?token=media-tok-999").status_code == 404


def test_tauri_resources_preserve_directory_tree_and_fast_health(monkeypatch) -> None:
    tauri_cfg = json.loads((app_config.ROOT / "desktop" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    resources = tauri_cfg.get("bundle", {}).get("resources", {})
    assert isinstance(resources, dict)
    assert resources.get("resources/backend") == "backend"
    assert not any("*" in str(k) for k in resources.keys()), "Wildcard glob in Tauri resources flattens PyInstaller _internal tree"

    monkeypatch.setattr(main_mod, "IS_DESKTOP_MODE", True)
    monkeypatch.setenv("SUBTITLE_STUDIO_AUTH_TOKEN", "fast-health-tok")
    client = TestClient(main_mod.app)
    res = client.get(
        "/api/health",
        headers={"X-Subtitle-Studio-Token": "fast-health-tok", "Host": "127.0.0.1:19876"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["backend_origin"] == "http://127.0.0.1:19876"
    assert body["model_loaded"] is False


def test_indicconformer_rejects_int8_only_and_invalidates_stale_registry(tmp_path: Path, monkeypatch) -> None:
    """OpenVoiceOS int8 graph uses ConvInteger(10) (unsupported by ORT); must never be accepted or cached."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    reg_path = models_dir / "model_registry.json"

    hf_root = tmp_path / "hf_hub"
    int8_snap = hf_root / "models--OpenVoiceOS--ai4bharat-indicconformer-mr-onnx" / "snapshots" / "rev1"
    int8_snap.mkdir(parents=True)
    (int8_snap / "config.json").write_text('{"model_type":"conformer"}', encoding="utf-8")
    (int8_snap / "vocab.txt").write_text("a\n", encoding="utf-8")
    (int8_snap / "model.int8.onnx").write_bytes(b"INT8-CONVINTEGER10")

    # Simulate stale pre-fix registry pointing to HF int8-only snapshot
    reg_path.write_text(
        json.dumps(
            {
                "version": 1,
                "models": {
                    "indicconformer-mr-onnx": {
                        "id": "indicconformer-mr-onnx",
                        "installed": True,
                        "registered_path": str(int8_snap),
                        "discovery_source": "huggingface_hub_cache",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(app_config, "ROOT", tmp_path)
    monkeypatch.setattr(app_config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(app_config, "MODEL_REGISTRY_PATH", reg_path)
    monkeypatch.setattr(model_manager, "_hf_hub_cache_roots", lambda: [hf_root])

    inv = model_manager.discover_and_register_models(compute_sha256=False)
    mr_entry = inv["models"]["indicconformer-mr-onnx"]
    assert mr_entry["installed"] is False
    assert mr_entry.get("registered_path") is None
    assert model_manager.resolve_model_path("indicconformer-mr-onnx") is None

    # Folder import must not accept int8-only IndicConformer package
    imp = model_manager.import_models_from_folder(int8_snap.parent, copy_into_cache=False, verify_load=False)
    assert all(item.get("model_id") != "indicconformer-mr-onnx" for item in imp["imported"])


def test_indicconformer_engine_prefers_fp32_on_cpu_and_ignores_int8(tmp_path: Path, monkeypatch) -> None:
    """IndicConformerEngine must run FP32 model.onnx (quantization=None) even on CPU or CUDA fallback."""
    import onnx_asr
    import app.models.indic_conformer as indic_mod
    from app.models.indic_conformer import IndicConformerEngine

    models_dir = tmp_path / "models_fp32"
    mr_dir = models_dir / "indicconformer-mr-onnx"
    mr_dir.mkdir(parents=True)
    (mr_dir / "config.json").write_text('{"model_type":"conformer"}', encoding="utf-8")
    (mr_dir / "vocab.txt").write_text("a\n", encoding="utf-8")
    (mr_dir / "model.onnx").write_bytes(b"FP32-GRAPH")
    (mr_dir / "model.onnx_data").write_bytes(b"FP32-WEIGHTS")
    (mr_dir / "model.int8.onnx").write_bytes(b"INT8-CONVINTEGER10")

    monkeypatch.setattr(app_config, "ROOT", tmp_path)
    monkeypatch.setattr(app_config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(app_config, "MODEL_REGISTRY_PATH", models_dir / "model_registry.json")
    monkeypatch.setattr(indic_mod, "MODELS_DIR", models_dir)
    monkeypatch.setattr(model_manager, "_hf_hub_cache_roots", lambda: [])
    monkeypatch.setattr(indic_mod, "snapshot_download", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should reuse local FP32")))

    calls: list[dict[str, object]] = []

    class _FakeInnerModel:
        def __init__(self, providers: list[str]) -> None:
            self._providers = providers

        def get_providers(self) -> list[str]:
            return list(self._providers)

    class _FakeASR:
        def __init__(self, providers: list[str]) -> None:
            self._model = _FakeInnerModel(providers)

    class _FakeAdapter:
        def __init__(self, providers: list[str]) -> None:
            self.asr = _FakeASR(providers)

    def _fake_load_model(*args, **kwargs):
        calls.append({"args": args, "kwargs": dict(kwargs)})
        return _FakeAdapter(list(kwargs.get("providers") or ["CPUExecutionProvider"]))

    monkeypatch.setattr(onnx_asr, "load_model", _fake_load_model)

    cpu_engine = IndicConformerEngine(device="cpu")
    assert cpu_engine.quantization is None
    cpu_engine.load_for_language("mr")
    assert len(calls) == 1
    assert calls[0]["kwargs"].get("quantization") is None
    assert cpu_engine.info()["compute_type"] == "fp32"

    # Simulate CUDA failure falling back to CPUExecutionProvider; must still stay FP32 (None), never "int8"
    calls.clear()
    monkeypatch.setattr(indic_mod.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])

    def _cuda_fail_then_cpu(*args, **kwargs):
        calls.append({"args": args, "kwargs": dict(kwargs)})
        if len(calls) == 1:
            raise RuntimeError("Simulated CUDA load failure")
        return _FakeAdapter(list(kwargs.get("providers") or ["CPUExecutionProvider"]))

    monkeypatch.setattr(onnx_asr, "load_model", _cuda_fail_then_cpu)
    gpu_engine = IndicConformerEngine(device="cuda")
    gpu_engine.load_for_language("mr")
    assert len(calls) == 2
    assert calls[0]["kwargs"].get("quantization") is None
    assert calls[1]["kwargs"].get("quantization") is None


def test_hardware_cuda_probe_requires_ct2_runtime_libraries(monkeypatch) -> None:
    """Missing cublas64_12.dll must prevent routing Whisper to CUDA even if nvcuda driver copies succeed."""
    import ctypes
    import sys
    import app.services.hardware as hw_mod
    import ctranslate2

    class _FakeSV:
        def to_device(self, _dev):
            return self

    monkeypatch.setattr(hw_mod, "_SMOKE_CACHE", None)
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(ctranslate2, "get_supported_compute_types", lambda _d: ["int8", "float16"])
    monkeypatch.setattr(ctranslate2.StorageView, "from_array", staticmethod(lambda _a: _FakeSV()))

    if sys.platform == "win32":
        def _missing_cublas(name: str):
            if "cublas64_12" in name:
                raise OSError("Could not find module 'cublas64_12.dll'")
            return object()

        monkeypatch.setattr(ctypes, "WinDLL", _missing_cublas)

    caps = hw_mod.verify_accelerator_inference(run_smoke_test=True, refresh=True)
    if sys.platform == "win32":
        assert caps["ct2_cuda_verified"] is False
        assert "cublas64_12" in (caps["errors"].get("ctranslate2_cuda") or "")

    rt = resolve_runtime_profile(
        "best_quality",
        hw={
            "platform_profile": "windows_nvidia",
            "physical_cores": 8,
            "ram_total_gb": 16.0,
            "primary_gpu": {"manufacturer": "NVIDIA", "model": "RTX 2050", "vram_total_mb": 4096},
            "capabilities": {
                "gpu_detected": True,
                "cuda_inference_verified": True,
                "ct2_cuda_verified": False,
                "ort_verified_providers": ["CPUExecutionProvider"],
                "smoke_errors": {"ctranslate2_cuda": "cublas64_12.dll missing"},
            },
        },
    )
    assert rt["whisper_device"] == "cpu"
    assert rt["whisper_compute_type"] == "int8"
    assert rt["indic_device"] == "cpu"


def test_whisper_engine_cpu_fallback_when_cuda_dll_missing(tmp_path: Path, monkeypatch) -> None:
    """WhisperEngine must cleanly fall back to CPU int8 when cublas64_12.dll fails at runtime."""
    import wave
    import numpy as np
    import app.models.whisper_engine as we_mod
    from app.models.whisper_engine import WhisperEngine

    wav_path = tmp_path / "sample.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((np.zeros(16000, dtype=np.int16)).tobytes())

    class _FakeWord:
        word = "workout"
        start = 0.1
        end = 0.6
        probability = 0.95

    class _FakeSeg:
        start = 0.1
        end = 0.6
        text = "workout"
        words = [_FakeWord()]
        avg_logprob = -0.1
        no_speech_prob = 0.01

    class _FakeInfo:
        language = "en"
        language_probability = 0.99

    class _FakeWhisperModel:
        def __init__(self, _model_size: str, device: str = "cpu", compute_type: str = "int8", **_kw) -> None:
            self.device = device
            self.compute_type = compute_type

        def transcribe(self, *_args, **_kwargs):
            if self.device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
            return iter([_FakeSeg()]), _FakeInfo()

    monkeypatch.setattr(we_mod, "WhisperModel", _FakeWhisperModel)
    monkeypatch.setattr(we_mod.ctranslate2, "get_cuda_device_count", lambda: 1)
    monkeypatch.setattr(we_mod.ctranslate2, "get_supported_compute_types", lambda _d: {"int8", "float16"})

    eng = WhisperEngine(device="cuda", compute_type="int8")
    res = eng.transcribe(wav_path, language="english", beam_size=2, vad_filter=False)
    assert eng.device == "cpu"
    assert res.device == "cpu"
    assert res.compute_type == "int8"
    assert "workout" in res.raw_text
    assert any("CPU int8" in note for note in res.alignment_limitations)


def test_media_reset_and_new_transcription_controls_present() -> None:
    html = (app_config.PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (app_config.STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for label in ("Change file", "Remove file", "Reset form", "New transcription"):
        assert label in html
    for elem_id in ("replaceMediaBtn", "removeMediaBtn", "resetFormBtn", "newTranscriptionBtn", "editorNewTranscriptionBtn"):
        assert f'id="{elem_id}"' in html
    for fn in ("cancelActiveJobIfRunning", "resetNewProjectForm", "startNewTranscription", "fileSelectionSeq", "projectNameAutoFilled"):
        assert fn in js


def test_desktop_export_save_and_sanitize_present() -> None:
    js = (app_config.STATIC_DIR / "app.js").read_text(encoding="utf-8")
    rust_lib = (Path(__file__).resolve().parent.parent / "desktop" / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "sanitizeFilename" in js
    assert "save_export_file" in js
    assert "Exported " in js
    assert "fn save_export_file(" in rust_lib
    assert "set_parent(&window)" in rust_lib


def test_vercel_paired_desktop_token_auth(monkeypatch) -> None:
    monkeypatch.setattr(main_mod, "IS_DESKTOP_MODE", True)
    monkeypatch.setenv("SUBTITLE_STUDIO_AUTH_TOKEN", "secret-test-token-123")

    client = TestClient(main_mod.app)

    # Hosted Vercel origin MUST supply valid desktop session token
    r_unauth = client.get("/api/health", headers={"Origin": main_mod.VERCEL_PRODUCTION_ORIGIN})
    assert r_unauth.status_code == 401

    r_ok = client.get(
        "/api/health",
        headers={
            "Origin": main_mod.VERCEL_PRODUCTION_ORIGIN,
            "X-Subtitle-Studio-Token": "secret-test-token-123",
            "X-Subtitle-Studio-Client": "subtitle-studio-web",
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["auth_required"] is True
    assert isinstance(r_ok.json()["local_port"], int)
    assert r_ok.headers.get("access-control-allow-private-network") == "true"
    assert r_ok.headers.get("access-control-allow-origin") == main_mod.VERCEL_PRODUCTION_ORIGIN

    # Untrusted third-party web origins remain blocked even if token is supplied
    r_evil = client.get(
        "/api/health",
        headers={"Origin": "https://evil.example", "X-Subtitle-Studio-Token": "secret-test-token-123"},
    )
    assert r_evil.status_code == 403

    # Traditional unauthenticated 127.0.0.1:8000 Web workflow still works with client header guard
    monkeypatch.delenv("SUBTITLE_STUDIO_AUTH_TOKEN", raising=False)
    r_web_get = client.get("/api/health", headers={"Origin": main_mod.VERCEL_PRODUCTION_ORIGIN})
    assert r_web_get.status_code == 200
    r_web_post_nohdr = client.post("/api/storage/cleanup", headers={"Origin": main_mod.VERCEL_PRODUCTION_ORIGIN})
    assert r_web_post_nohdr.status_code == 403
    r_web_post_ok = client.post(
        "/api/storage/cleanup",
        headers={"Origin": main_mod.VERCEL_PRODUCTION_ORIGIN, "X-Subtitle-Studio-Client": "subtitle-studio-web"},
    )
    assert r_web_post_ok.status_code == 200


def test_configurable_paths_and_verified_relocation(tmp_path: Path, monkeypatch) -> None:
    storage_dir = tmp_path / "storage"
    src_models = storage_dir / "models"
    dst_models = tmp_path / "external_ssd_models"
    (src_models / "demo_pack").mkdir(parents=True)
    weight = src_models / "demo_pack" / "weights.bin"
    weight.write_bytes(b"SUBTITLE-STUDIO-VERIFIED-WEIGHT" * 16)

    monkeypatch.delenv("SUBTITLE_STUDIO_MODELS_DIR", raising=False)
    monkeypatch.setattr(app_config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(app_config, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(app_config, "PATHS_CONFIG_PATH", storage_dir / "paths.json")
    monkeypatch.setattr(app_config, "MODELS_DIR", src_models)
    monkeypatch.setattr(app_config, "MODEL_REGISTRY_PATH", src_models / "model_registry.json")
    monkeypatch.setattr(app_config, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(model_manager, "_hf_hub_cache_roots", lambda: [])

    res = storage_manager.relocate_data_directory(
        "models",
        dst_models,
        copy_existing=True,
        verify_sha256=True,
        delete_source=False,
    )
    assert res["changed"] is True
    assert res["sha256_verified"] is True
    assert res["deleted_source"] is False
    assert (dst_models / "demo_pack" / "weights.bin").exists()
    # Original preserved cleanly unless explicitly removed after verification
    assert weight.exists()
    assert app_config.load_custom_paths().get("models_dir") == str(dst_models.resolve())


def test_vercel_pairing_and_storage_controls_present() -> None:
    html = (app_config.PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (app_config.STATIC_DIR / "app.js").read_text(encoding="utf-8")
    for elem_id in ("hostedBackendInput", "settingsHostedBackendInput", "applyHostedBackendBtn", "copyWebPairUrlBtn", "moveModelsDirBtn"):
        assert f'id="{elem_id}"' in html
    for fn in ("parseHostedBackendSpec", "parseInitialHostedPairing", "normalizeLoopbackBackendUrl", "/api/storage/paths"):
        assert fn in js


def test_whisper_engine_recovers_from_cpu_mkl_malloc_by_reducing_threads(monkeypatch) -> None:
    import app.models.whisper_engine as we_mod
    from app.models.whisper_engine import WhisperEngine

    seen_threads: list[int] = []

    class _FakeMemModel:
        def __init__(self, _model_size: str, device: str = "cpu", compute_type: str = "int8", cpu_threads: int = 0, **_kw) -> None:
            seen_threads.append(cpu_threads)
            if cpu_threads > 2:
                raise RuntimeError("mkl_malloc: failed to allocate memory")
            self.device = device
            self.compute_type = compute_type

    monkeypatch.setattr(we_mod, "WhisperModel", _FakeMemModel)
    eng = WhisperEngine(device="cpu", compute_type="int8", cpu_threads=8)
    eng.load()
    assert seen_threads == [8, 4, 2]
    assert eng.cpu_threads == 2
    assert eng.is_loaded() is True


def test_configure_ct2_memory_safety_respects_override_and_bounds_windows_commit(monkeypatch) -> None:
    monkeypatch.setenv("CT2_USE_MKL", "1")
    assert app_config.configure_ct2_memory_safety() == "1"

    monkeypatch.delenv("CT2_USE_MKL", raising=False)
    monkeypatch.setenv("SUBTITLE_STUDIO_DESKTOP", "1")
    res = app_config.configure_ct2_memory_safety()
    if app_config.os.name == "nt":
        assert res == "0"
        assert app_config.os.environ.get("CT2_USE_MKL") == "0"
    else:
        assert res is None
