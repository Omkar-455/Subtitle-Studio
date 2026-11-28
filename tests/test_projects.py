from __future__ import annotations

import json
import os
import sqlite3
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.config as app_config
import app.main as app_main
import app.services.audio as audio_service
import app.services.projects as projects_service
from app.models.base import RawSegment, TranscriptionResult, WordTiming


def _write_test_wav(path: Path, duration_sec: float = 1.2, sample_rate: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_sec * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return path


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    projects_dir = tmp_path / "projects"
    db_path = storage_dir / "subtitle_studio.db"
    jobs_dir = storage_dir / "jobs"
    exports_dir = storage_dir / "exports"
    uploads_dir = storage_dir / "uploads"
    cache_dir = storage_dir / "cache"
    for folder in (storage_dir, projects_dir, jobs_dir, exports_dir, uploads_dir, cache_dir):
        folder.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(app_config, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(app_config, "PROJECTS_DIR", projects_dir)
    monkeypatch.setattr(app_config, "DB_PATH", db_path)
    monkeypatch.setattr(app_config, "EXPORTS_DIR", exports_dir)
    monkeypatch.setattr(app_config, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(app_config, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(app_config, "SETTINGS_PATH", storage_dir / "settings.json")

    monkeypatch.setattr(projects_service, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(projects_service, "PROJECTS_DIR", projects_dir)
    monkeypatch.setattr(projects_service, "DB_PATH", db_path)
    monkeypatch.setattr(projects_service, "EXPORTS_DIR", exports_dir)

    monkeypatch.setattr(app_main, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(app_main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(app_main, "EXPORTS_DIR", exports_dir)
    monkeypatch.setattr(app_main, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(audio_service, "CACHE_DIR", cache_dir)

    app_main.JOBS.clear()
    projects_service.init_db()
    return {
        "tmp_path": tmp_path,
        "storage_dir": storage_dir,
        "projects_dir": projects_dir,
        "db_path": db_path,
        "jobs_dir": jobs_dir,
        "exports_dir": exports_dir,
        "uploads_dir": uploads_dir,
        "cache_dir": cache_dir,
    }


def _seed_sample_project(
    isolated_env: dict[str, Path],
    name: str | None = None,
    filename: str = "demo_reel.wav",
    language: str = "mr",
    script_mode: str = "marathi_native",
) -> dict:
    ext_wav = _write_test_wav(isolated_env["tmp_path"] / f"external_{name or 'src'}_{filename}")
    created = projects_service.create_project(
        original_filename=filename,
        source_copy_from=ext_wav,
        is_video=False,
        project_name=name,
        settings_dict={
            "engine": "compare",
            "script_mode": script_mode,
            "max_words_per_line": 4,
            "audio_enhancement": "auto",
            "enable_punctuation": True,
            "enable_forced_alignment": True,
        },
        requested_language=language,
    )
    result = {
        "language": language,
        "requested_language": language,
        "engine": "compare",
        "model_name": "ai4bharat + whisper",
        "device": "cpu",
        "compute_type": "int8",
        "script_mode": script_mode,
        "max_words_per_line": 4,
        "source_candidate": "merged",
        "raw_text": "तुमचं basic skincare routine आहे.",
        "script_text": "तुमचं basic skincare routine आहे.",
        "whisper_raw_text": "Tumcha basic skincare routine aahe.",
        "indic_raw_text": "तुमचं बेसिक स्किनकेअर रुटीन आहे.",
        "segments": [
            {
                "index": 1,
                "start": 0.0,
                "end": 1.1,
                "text": "तुमचं basic skincare",
                "words": [
                    {"start": 0.0, "end": 0.35, "text": "तुमचं"},
                    {"start": 0.36, "end": 0.70, "text": "basic"},
                    {"start": 0.71, "end": 1.10, "text": "skincare"},
                ],
            },
            {
                "index": 2,
                "start": 1.15,
                "end": 2.2,
                "text": "routine आहे.",
                "words": [
                    {"start": 1.15, "end": 1.65, "text": "routine"},
                    {"start": 1.66, "end": 2.20, "text": "आहे."},
                ],
            },
        ],
        "words": [
            {"start": 0.0, "end": 0.35, "text": "तुमचं"},
            {"start": 0.36, "end": 0.70, "text": "basic"},
            {"start": 0.71, "end": 1.10, "text": "skincare"},
            {"start": 1.15, "end": 1.65, "text": "routine"},
            {"start": 1.66, "end": 2.20, "text": "आहे."},
        ],
        "raw_words": [
            {"start": 0.0, "end": 0.35, "text": "तुमचं"},
            {"start": 0.36, "end": 0.70, "text": "basic"},
            {"start": 0.71, "end": 1.10, "text": "skincare"},
            {"start": 1.15, "end": 1.65, "text": "routine"},
            {"start": 1.66, "end": 2.20, "text": "आहे."},
        ],
        "comparison": {"disagreements": []},
        "terminology_changes": [{"from": "स्किनकेअर", "to": "skincare"}],
        "diagnostics": {"audio_duration_sec": 2.2, "word_count": 5, "cue_count": 2},
    }
    projects_service.save_project_transcription_result(created["id"], result=result, status="completed")
    return created


def test_create_list_search_and_duplicate_names(isolated_env):
    p1 = _seed_sample_project(isolated_env, name=None, filename="ClinicReel.wav", language="mr")
    time.sleep(0.02)
    p2 = _seed_sample_project(isolated_env, name=None, filename="ClinicReel.wav", language="mr")

    assert p1["name"] == "ClinicReel"
    assert p2["name"] == "ClinicReel (2)"

    client = TestClient(app_main.app)
    podcast_wav = _write_test_wav(isolated_env["tmp_path"] / "podcast_raw.wav")
    with podcast_wav.open("rb") as fh:
        r_create = client.post(
            "/api/projects",
            files={"file": ("podcast_raw.wav", fh, "audio/wav")},
            data={"name": "Hindi Podcast", "language": "hindi", "script_mode": "hindi_native"},
        )
    assert r_create.status_code == 200
    p3 = r_create.json()
    assert p3["name"] == "Hindi Podcast"

    r_list = client.get("/api/projects")
    assert r_list.status_code == 200
    projects = r_list.json()["projects"]
    assert [p["id"] for p in projects] == [p3["id"], p2["id"], p1["id"]]

    r_search = client.get("/api/projects?q=Hindi")
    assert r_search.status_code == 200
    assert [p["id"] for p in r_search.json()["projects"]] == [p3["id"]]


def test_transcribe_creates_managed_project_and_files(isolated_env, monkeypatch):
    class _FakeEngine:
        engine_id = "indic_conformer"
        display_name = "Fake Indic"
        model_name = "fake-indic"
        device = "cpu"
        compute_type = "int8"

        def transcribe(self, wav_path: Path, **kwargs):
            words = [
                WordTiming(start=0.05, end=0.45, text="आज"),
                WordTiming(start=0.46, end=0.95, text="sunscreen"),
            ]
            return TranscriptionResult(
                engine="indic_conformer",
                model_name=self.model_name,
                device=self.device,
                compute_type=self.compute_type,
                language="mr",
                language_probability=0.99,
                duration=1.0,
                raw_text="आज sunscreen",
                segments=[RawSegment(start=0.05, end=0.95, text="आज sunscreen", words=words)],
                words=words,
                alignment_method="indic_conformer_ctc",
            )

    monkeypatch.setattr(app_main.REGISTRY, "get_engine", lambda *args, **kwargs: _FakeEngine())

    wav_src = _write_test_wav(isolated_env["tmp_path"] / "source_clip.wav", duration_sec=1.0)
    client = TestClient(app_main.app)
    with wav_src.open("rb") as fh:
        res = client.post(
            "/api/transcribe",
            files={"file": ("source_clip.wav", fh, "audio/wav")},
            data={
                "project_name": "Sunscreen Clip",
                "language": "marathi",
                "engine": "indic_conformer",
                "compare_models": "false",
                "script_mode": "marathi_native",
                "max_words_per_line": "4",
            },
        )
    assert res.status_code == 200
    payload = res.json()
    job_id = payload["job_id"]
    project_id = payload["project_id"]
    assert payload["project_name"] == "Sunscreen Clip"

    job = None
    for _ in range(300):
        jr = client.get(f"/api/jobs/{job_id}")
        assert jr.status_code == 200
        job = jr.json()
        if job["status"] in ("completed", "error"):
            break
        time.sleep(0.1)

    assert job is not None and job["status"] == "completed", job
    pdir = isolated_env["projects_dir"] / f"project_{project_id}"
    assert (pdir / "project.json").exists()
    assert (pdir / "source" / "original_media.wav").exists()
    assert (pdir / "subtitles" / "original_transcript.json").exists()
    assert (pdir / "subtitles" / "final_subtitles.srt").exists()
    assert (pdir / "subtitles" / "final_subtitles.vtt").exists()
    assert list((pdir / "cache").glob("*.wav"))


def test_open_restores_without_retranscription_and_persists_across_restart(isolated_env, monkeypatch):
    def _must_not_run(*args, **kwargs):
        raise AssertionError("Opening an existing project must never invoke ASR models")

    monkeypatch.setattr(app_main.REGISTRY, "get_engine", _must_not_run)

    created = _seed_sample_project(isolated_env, name="HydraFacial Demo")
    pid = created["id"]
    pdir = isolated_env["projects_dir"] / f"project_{pid}"
    orig_before = (pdir / "subtitles" / "original_transcript.json").read_text(encoding="utf-8")

    # Simulate restart: wipe in-memory job cache and run reconcile_projects()
    app_main.JOBS.clear()
    projects_service.reconcile_projects()

    client = TestClient(app_main.app)
    res = client.get(f"/api/projects/{pid}")
    assert res.status_code == 200
    proj = res.json()
    assert proj["name"] == "HydraFacial Demo"
    assert proj["language"] == "mr"
    assert proj["script_mode"] == "marathi_native"
    assert proj["max_words_per_line"] == 4
    assert len(proj["segments"]) == 2
    assert proj["segments"][0]["text"] == "तुमचं basic skincare"
    assert proj["original_transcript"]["indic_raw_text"] == "तुमचं बेसिक स्किनकेअर रुटीन आहे."
    assert proj["last_opened_at"] is not None

    media_full = client.get(f"/api/projects/{pid}/media")
    assert media_full.status_code == 200
    assert len(media_full.content) > 44

    media_range = client.get(f"/api/projects/{pid}/media", headers={"Range": "bytes=0-15"})
    assert media_range.status_code == 206
    assert media_range.headers["content-range"].startswith("bytes 0-15/")

    assert (pdir / "subtitles" / "original_transcript.json").read_text(encoding="utf-8") == orig_before


def test_auto_save_edit_reorder_resegment_and_export(isolated_env):
    created = _seed_sample_project(isolated_env, name="AutoSave Test")
    pid = created["id"]
    pdir = isolated_env["projects_dir"] / f"project_{pid}"
    orig_snapshot = (pdir / "subtitles" / "original_transcript.json").read_text(encoding="utf-8")

    client = TestClient(app_main.app)
    edited_segments = [
        {"index": 1, "start": 1.25, "end": 2.40, "text": "routine आहे updated!"},
        {"index": 2, "start": 0.10, "end": 1.15, "text": "तुमचं sunscreen step"},
    ]
    save_res = client.post(
        f"/api/projects/{pid}/save",
        json={
            "segments": edited_segments,
            "language": "mr",
            "script_mode": "roman_hinglish",
            "source_candidate": "merged",
            "max_words_per_line": 5,
            "settings": {"audio_enhancement": "enhance", "custom_vocab": "legacy_stripped"},
        },
    )
    assert save_res.status_code == 200
    saved_proj = save_res.json()
    assert saved_proj["status"] == "saved"
    assert saved_proj["cue_count"] == 2
    assert "routine आहे updated!" in saved_proj["final_transcript_text"]

    # Simulate reload and verify persisted state + SRT/VTT sync + immutable original_transcript.json
    with TestClient(app_main.app) as fresh_client:
        reopened = fresh_client.get(f"/api/projects/{pid}").json()
        assert [s["text"] for s in reopened["segments"]] == ["routine आहे updated!", "तुमचं sunscreen step"]
        assert reopened["segments"][0]["start"] == pytest.approx(1.25)
        assert reopened["script_mode"] == "roman_hinglish"
        assert reopened["max_words_per_line"] == 5
        assert reopened["settings"]["audio_enhancement"] == "enhance"
        assert "custom_vocab" not in reopened["settings"]

        srt_disk = (pdir / "subtitles" / "final_subtitles.srt").read_text(encoding="utf-8-sig")
        vtt_disk = (pdir / "subtitles" / "final_subtitles.vtt").read_text(encoding="utf-8")
        assert "routine आहे updated!" in srt_disk
        assert "तुमचं sunscreen step" in vtt_disk
        assert (pdir / "subtitles" / "original_transcript.json").read_text(encoding="utf-8") == orig_snapshot

        exp_res = fresh_client.post(f"/api/projects/{pid}/export", json={"segments": reopened["segments"], "format": "ass"})
        assert exp_res.status_code == 200
        dl_url = exp_res.json()["download_url"]
        dl_res = fresh_client.get(dl_url)
        assert dl_res.status_code == 200
        assert "routine आहे updated!" in dl_res.text

        reseg = fresh_client.post(
            f"/api/projects/{pid}/resegment",
            json={"source_candidate": "merged", "max_words_per_line": 3, "script_mode": "roman_hinglish"},
        )
        assert reseg.status_code == 200
        assert len(reseg.json()["segments"]) >= 2


def test_rename_updates_display_name_only(isolated_env):
    created = _seed_sample_project(isolated_env, name="Initial Name")
    pid = created["id"]
    pdir = isolated_env["projects_dir"] / f"project_{pid}"

    client = TestClient(app_main.app)
    bad = client.patch(f"/api/projects/{pid}", json={"name": "   "})
    assert bad.status_code == 400

    res = client.patch(f"/api/projects/{pid}", json={"name": "Final Marathi Reel"})
    assert res.status_code == 200
    body = res.json()
    assert body["id"] == pid
    assert body["name"] == "Final Marathi Reel"
    reopened = client.get(f"/api/projects/{pid}").json()
    assert reopened["name"] == "Final Marathi Reel"
    assert reopened["folder_name"] == f"project_{pid}"
    assert (pdir / "source" / "original_media.wav").exists()

    meta = json.loads((pdir / "project.json").read_text(encoding="utf-8"))
    assert meta["name"] == "Final Marathi Reel"


def test_delete_removes_only_managed_folder_and_preserves_siblings_and_external_files(isolated_env):
    external_keep = _write_test_wav(isolated_env["tmp_path"] / "user_camera_roll.wav")
    p_a = _seed_sample_project(isolated_env, name="Project A", filename="a.wav")
    p_b = _seed_sample_project(isolated_env, name="Project B", filename="b.wav")

    dir_a = isolated_env["projects_dir"] / f"project_{p_a['id']}"
    dir_b = isolated_env["projects_dir"] / f"project_{p_b['id']}"
    assert dir_a.exists() and dir_b.exists()

    client = TestClient(app_main.app)
    del_res = client.delete(f"/api/projects/{p_a['id']}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"
    assert del_res.json()["project_id"] == p_a["id"]

    assert not dir_a.exists()
    assert dir_b.exists()
    assert (dir_b / "source" / "original_media.wav").exists()
    assert external_keep.exists()

    assert client.get(f"/api/projects/{p_a['id']}").status_code == 404
    listed = client.get("/api/projects").json()["projects"]
    assert [p["id"] for p in listed] == [p_b["id"]]


def test_delete_security_and_partial_failure_error(isolated_env, monkeypatch):
    created = _seed_sample_project(isolated_env, name="Locked Project")
    pid = created["id"]
    pdir = isolated_env["projects_dir"] / f"project_{pid}"

    client = TestClient(app_main.app)
    # Path traversal attempt in project_id must fail cleanly
    trav = client.delete("/api/projects/bad..id")
    assert trav.status_code == 400

    # Escape attempt by tampering DB folder_name outside PROJECTS_DIR must be blocked
    outside_target = isolated_env["tmp_path"] / "must_not_delete"
    outside_target.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(isolated_env["db_path"]) as conn:
        conn.execute("UPDATE projects SET folder_name = ? WHERE id = ?", ("../must_not_delete", pid))
        conn.commit()
    escape_res = client.delete(f"/api/projects/{pid}")
    assert escape_res.status_code == 400
    assert outside_target.exists()

    # Restore legitimate folder_name, then simulate locked file during deletion
    with sqlite3.connect(isolated_env["db_path"]) as conn:
        conn.execute("UPDATE projects SET folder_name = ? WHERE id = ?", (f"project_{pid}", pid))
        conn.commit()

    def _failing_rmtree(path, *args, **kwargs):
        handler = kwargs.get("onexc") or kwargs.get("onerror")
        target = pdir / "source" / "original_media.wav"
        err = PermissionError(13, "File in use")
        if handler:
            if "onexc" in kwargs and kwargs["onexc"]:
                handler(os.unlink, str(target), err)
            else:
                handler(os.unlink, str(target), (PermissionError, err, None))
        raise err

    monkeypatch.setattr(projects_service.shutil, "rmtree", _failing_rmtree)
    fail_res = client.delete(f"/api/projects/{pid}")
    assert fail_res.status_code == 409
    detail = fail_res.json()
    assert detail["remaining_files"]
    # DB entry remains intact when disk cleanup failed so user doesn't silently get orphaned files
    assert client.get(f"/api/projects/{pid}").status_code == 200


def test_reconcile_temp_cleanup_orphan_recovery_and_missing_media(isolated_env):
    p = _seed_sample_project(isolated_env, name="Recoverable Project")
    pid = p["id"]
    pdir = isolated_env["projects_dir"] / f"project_{pid}"

    # Create abandoned temp artifacts inside managed project
    tmp_meta = pdir / ".project.json.deadbeef.tmp"
    tmp_wav = pdir / "cache" / "abandoned.tmp.wav"
    tmp_meta.write_text("{partial", encoding="utf-8")
    tmp_wav.write_bytes(b"partial")

    # Remove DB row to simulate orphaned managed directory on disk
    with sqlite3.connect(isolated_env["db_path"]) as conn:
        conn.execute("DELETE FROM projects WHERE id = ?", (pid,))
        conn.commit()

    warnings = projects_service.reconcile_projects()
    assert warnings == []
    assert not tmp_meta.exists()
    assert not tmp_wav.exists()

    client = TestClient(app_main.app)
    listed = client.get("/api/projects").json()["projects"]
    assert len(listed) == 1
    assert listed[0]["id"] == pid

    # Delete only source media file; subtitles and metadata must still open gracefully with warning
    (pdir / "source" / "original_media.wav").unlink()
    opened = client.get(f"/api/projects/{pid}")
    assert opened.status_code == 200
    body = opened.json()
    assert body["media_missing"] is True
    assert body["warnings"]
    assert len(body["segments"]) == 2
