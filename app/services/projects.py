from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import DB_PATH, EXPORTS_DIR, PROJECTS_DIR, STORAGE_DIR
from app.services.exporter import make_ass, make_srt, make_vtt

_PROJECT_ID_RE = re.compile(r"^[a-fA-F0-9_-]{4,64}$")
_DB_LOCK = threading.Lock()


class ProjectDeletionError(RuntimeError):
    """Raised when a managed project directory cannot be completely deleted."""

    def __init__(self, message: str, remaining_files: list[str] | None = None) -> None:
        super().__init__(message)
        self.remaining_files = remaining_files or []


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


_LEGACY_SETTINGS_KEYS = ("custom_vocab", "preserve_terminology", "use_correction")


def _clean_legacy_settings(cfg: dict[str, Any] | None) -> dict[str, Any]:
    cleaned = dict(cfg or {})
    for k in _LEGACY_SETTINGS_KEYS:
        cleaned.pop(k, None)
    return cleaned


def _atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Atomically write text so partial shutdowns cannot corrupt saved metadata/subtitles."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp_path.open("w", encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_json(target_path: Path, data: Any) -> None:
    _atomic_write_text(target_path, json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def _get_conn() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK:
        conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db() -> None:
    """Initialize SQLite project metadata schema if missing."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                folder_name TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                media_relpath TEXT,
                is_video INTEGER NOT NULL DEFAULT 0,
                duration REAL,
                language TEXT,
                requested_language TEXT,
                engine TEXT,
                model_name TEXT,
                script_mode TEXT,
                status TEXT NOT NULL,
                cue_count INTEGER NOT NULL DEFAULT 0,
                word_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_opened_at TEXT NOT NULL,
                last_job_id TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_projects_recent ON projects(last_opened_at DESC, updated_at DESC)"
        )


def _validate_project_id(project_id: str) -> str:
    pid = (project_id or "").strip()
    if not _PROJECT_ID_RE.match(pid):
        raise ValueError("Invalid project identifier.")
    return pid


def _resolve_managed_project_dir(folder_name: str) -> Path:
    """Resolve and verify a project directory strictly inside PROJECTS_DIR (no path traversal/symlinks)."""
    if not folder_name or not folder_name.startswith("project_") or "/" in folder_name or "\\" in folder_name or ".." in folder_name:
        raise ValueError(f"Unsafe managed project folder name: {folder_name!r}")
    root = PROJECTS_DIR.resolve()
    target = (root / folder_name).resolve()
    if target == root or target.parent != root:
        raise ValueError(f"Refusing access outside managed projects root: {target}")
    if target.is_symlink():
        raise ValueError(f"Refusing symlinked project directory: {target}")
    return target


def _resolve_within_project(project_dir: Path, rel_path: str) -> Path:
    """Ensure any file operation stays strictly inside the project's managed folder."""
    base = _resolve_managed_project_dir(project_dir.name)
    candidate = (base / rel_path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Path escapes managed project directory: {rel_path}") from exc
    if candidate.is_symlink():
        raise ValueError(f"Refusing symlink inside project directory: {candidate}")
    return candidate


def _ensure_project_subdirs(project_dir: Path) -> dict[str, Path]:
    dirs = {
        "source": project_dir / "source",
        "subtitles": project_dir / "subtitles",
        "exports": project_dir / "exports",
        "cache": project_dir / "cache",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _row_to_summary(row: sqlite3.Row) -> dict[str, Any]:
    folder_name = str(row["folder_name"])
    folder_missing = False
    media_missing = False
    metadata_corrupted = False
    try:
        pdir = _resolve_managed_project_dir(folder_name)
        if not pdir.exists():
            folder_missing = True
            media_missing = True
        else:
            rel = row["media_relpath"]
            if rel:
                try:
                    mpath = _resolve_within_project(pdir, str(rel))
                    media_missing = not mpath.exists()
                except ValueError:
                    media_missing = True
            else:
                media_missing = True
            pj = pdir / "project.json"
            if not pj.exists():
                metadata_corrupted = True
    except ValueError:
        folder_missing = True
        media_missing = True
        metadata_corrupted = True

    return {
        "id": row["id"],
        "name": row["name"],
        "folder_name": folder_name,
        "original_filename": row["original_filename"],
        "media_relpath": row["media_relpath"],
        "is_video": bool(row["is_video"]),
        "duration": row["duration"],
        "language": row["language"] or row["requested_language"] or "auto",
        "requested_language": row["requested_language"] or "auto",
        "engine": row["engine"] or "whisper",
        "model_name": row["model_name"] or "",
        "script_mode": row["script_mode"] or "marathi_native",
        "status": row["status"],
        "cue_count": int(row["cue_count"] or 0),
        "word_count": int(row["word_count"] or 0),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "last_opened_at": row["last_opened_at"],
        "last_job_id": row["last_job_id"],
        "folder_missing": folder_missing,
        "media_missing": media_missing,
        "metadata_corrupted": metadata_corrupted,
    }


def _unique_default_name(base_name: str, conn: sqlite3.Connection) -> str:
    """Disambiguate auto-generated default names on duplicate uploads while keeping explicit renames free."""
    stem = Path(base_name).stem.strip() or "Untitled project"
    rows = conn.execute("SELECT name FROM projects").fetchall()
    existing = {str(r["name"]).strip().lower() for r in rows}
    if stem.lower() not in existing:
        return stem
    idx = 2
    while f"{stem} ({idx})".lower() in existing:
        idx += 1
    return f"{stem} ({idx})"


def reconcile_projects() -> list[dict[str, Any]]:
    """Safely reconcile SQLite and PROJECTS_DIR on startup without discarding user data.

    - Cleans abandoned temporary *.tmp files inside managed project folders.
    - Re-indexes orphan project_<id> directories if they contain valid project.json.
    - Reports corrupted/unindexed folders cleanly as warnings.
    """
    init_db()
    warnings: list[dict[str, Any]] = []
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Clean abandoned .tmp artifacts from interrupted saves/extractions
    for tmp in PROJECTS_DIR.glob("project_*/**/*.tmp"):
        if tmp.is_file() and not tmp.is_symlink():
            tmp.unlink(missing_ok=True)
    for tmp_wav in PROJECTS_DIR.glob("project_*/cache/*.tmp.wav"):
        if tmp_wav.is_file() and not tmp_wav.is_symlink():
            tmp_wav.unlink(missing_ok=True)

    with _get_conn() as conn:
        db_ids = {str(r["id"]) for r in conn.execute("SELECT id FROM projects").fetchall()}

        for candidate in PROJECTS_DIR.iterdir():
            if not candidate.is_dir() or not candidate.name.startswith("project_") or candidate.is_symlink():
                continue
            pid_part = candidate.name[len("project_") :]
            if not _PROJECT_ID_RE.match(pid_part) or pid_part in db_ids:
                continue

            pj = candidate / "project.json"
            if not pj.exists():
                warnings.append({"folder": candidate.name, "issue": "orphan_folder_without_metadata"})
                continue

            try:
                meta = json.loads(pj.read_text(encoding="utf-8"))
                pid = _validate_project_id(str(meta.get("id") or pid_part))
                now = _utc_now()
                segs = meta.get("final_segments") or []
                conn.execute(
                    """
                    INSERT OR IGNORE INTO projects (
                        id, name, folder_name, original_filename, media_relpath, is_video,
                        duration, language, requested_language, engine, model_name, script_mode,
                        status, cue_count, word_count, created_at, updated_at, last_opened_at, last_job_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        str(meta.get("name") or pid),
                        candidate.name,
                        str(meta.get("original_filename") or "unknown"),
                        meta.get("media_relpath"),
                        1 if meta.get("is_video") else 0,
                        meta.get("duration"),
                        meta.get("language"),
                        meta.get("requested_language") or "auto",
                        meta.get("engine") or "whisper",
                        meta.get("model_name") or "",
                        meta.get("script_mode") or "marathi_native",
                        str(meta.get("status") or "completed"),
                        len(segs),
                        int(meta.get("word_count") or 0),
                        str(meta.get("created_at") or now),
                        str(meta.get("updated_at") or now),
                        str(meta.get("last_opened_at") or now),
                        meta.get("last_job_id"),
                    ),
                )
            except Exception as exc:
                warnings.append({"folder": candidate.name, "issue": f"corrupted_project_json: {exc}"})

    return warnings


def create_project(
    *,
    original_filename: str,
    source_file_obj: Any | None = None,
    source_copy_from: Path | None = None,
    is_video: bool = False,
    project_name: str | None = None,
    settings_dict: dict[str, Any] | None = None,
    requested_language: str = "auto",
    job_id: str | None = None,
) -> dict[str, Any]:
    """Create a managed project folder, copy imported source media safely, and insert SQLite record."""
    init_db()
    project_id = uuid.uuid4().hex[:12]
    folder_name = f"project_{project_id}"
    project_dir = _resolve_managed_project_dir(folder_name)
    project_dir.mkdir(parents=True, exist_ok=True)
    subdirs = _ensure_project_subdirs(project_dir)

    safe_orig = Path(original_filename or "media").name
    ext = Path(safe_orig).suffix.lower() or ".bin"
    media_relpath = f"source/original_media{ext}"
    media_dest = _resolve_within_project(project_dir, media_relpath)

    if source_file_obj is not None:
        with media_dest.open("wb") as out:
            shutil.copyfileobj(source_file_obj, out)
    elif source_copy_from is not None:
        shutil.copy2(source_copy_from, media_dest)
    else:
        media_relpath = ""

    now = _utc_now()
    cfg = _clean_legacy_settings(settings_dict)

    with _get_conn() as conn:
        resolved_name = (project_name or "").strip() or _unique_default_name(safe_orig, conn)
        conn.execute(
            """
            INSERT INTO projects (
                id, name, folder_name, original_filename, media_relpath, is_video,
                duration, language, requested_language, engine, model_name, script_mode,
                status, cue_count, word_count, created_at, updated_at, last_opened_at, last_job_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                resolved_name,
                folder_name,
                safe_orig,
                media_relpath or None,
                1 if is_video else 0,
                None,
                None,
                requested_language,
                str(cfg.get("engine") or "whisper"),
                str(cfg.get("whisper_model") or ""),
                str(cfg.get("script_mode") or "marathi_native"),
                "processing",
                0,
                0,
                now,
                now,
                now,
                job_id,
            ),
        )

    project_manifest = {
        "id": project_id,
        "name": resolved_name,
        "folder_name": folder_name,
        "original_filename": safe_orig,
        "media_relpath": media_relpath or None,
        "is_video": bool(is_video),
        "duration": None,
        "language": None,
        "requested_language": requested_language,
        "engine": str(cfg.get("engine") or "whisper"),
        "model_name": str(cfg.get("whisper_model") or ""),
        "script_mode": str(cfg.get("script_mode") or "marathi_native"),
        "settings": cfg,
        "status": "processing",
        "word_count": 0,
        "cue_count": 0,
        "created_at": now,
        "updated_at": now,
        "last_opened_at": now,
        "last_job_id": job_id,
        "final_segments": [],
        "final_transcript_text": "",
    }
    _atomic_write_json(project_dir / "project.json", project_manifest)

    return {
        "id": project_id,
        "name": resolved_name,
        "folder_name": folder_name,
        "project_dir": project_dir,
        "media_path": media_dest if media_relpath else None,
        "cache_dir": subdirs["cache"],
        "subtitles_dir": subdirs["subtitles"],
        "exports_dir": subdirs["exports"],
    }


def save_project_transcription_result(
    project_id: str,
    *,
    result: dict[str, Any] | None = None,
    status: str = "completed",
    error_message: str | None = None,
) -> None:
    """Persist immutable original ASR transcript plus initial editable subtitles to project storage & SQLite."""
    pid = _validate_project_id(project_id)
    folder_name = f"project_{pid}"
    project_dir = _resolve_managed_project_dir(folder_name)
    if not project_dir.exists():
        return
    subdirs = _ensure_project_subdirs(project_dir)
    now = _utc_now()

    pj_path = project_dir / "project.json"
    try:
        manifest = json.loads(pj_path.read_text(encoding="utf-8")) if pj_path.exists() else {"id": pid}
    except Exception:
        manifest = {"id": pid}

    if result is not None:
        # 1. Store immutable original ASR outputs separately from manual edits
        original_transcript = {
            "language": result.get("language"),
            "requested_language": result.get("requested_language"),
            "language_probability": result.get("language_probability"),
            "duration": result.get("duration"),
            "script_mode": result.get("script_mode"),
            "source_candidate": result.get("source_candidate"),
            "comparison_mode": result.get("comparison_mode"),
            "punctuated_text": result.get("punctuated_text"),
            "alignment_report": result.get("alignment_report"),
            "punctuation_report": result.get("punctuation_report"),
            "max_words_per_line": result.get("max_words_per_line"),
            "raw_text": result.get("raw_text"),
            "indic_raw_text": result.get("indic_raw_text"),
            "hinglish_raw_text": result.get("hinglish_raw_text"),
            "whisper_raw_text": result.get("whisper_raw_text"),
            "normalized_mixed_text": result.get("normalized_mixed_text"),
            "script_text": result.get("script_text"),
            "words": result.get("words"),
            "raw_words": result.get("raw_words"),
            "indic_raw_words": result.get("indic_raw_words"),
            "hinglish_raw_words": result.get("hinglish_raw_words"),
            "whisper_raw_words": result.get("whisper_raw_words"),
            "comparison": result.get("comparison"),
            "alignment_report": result.get("alignment_report"),
            "diagnostics": result.get("diagnostics"),
        }
        _atomic_write_json(subdirs["subtitles"] / "original_transcript.json", original_transcript)

        segments = list(result.get("segments") or [])
        _atomic_write_text(subdirs["subtitles"] / "final_subtitles.srt", make_srt(segments), encoding="utf-8-sig")
        _atomic_write_text(subdirs["subtitles"] / "final_subtitles.vtt", make_vtt(segments), encoding="utf-8")

        diag = result.get("diagnostics") or {}
        word_count = len(result.get("words") or [])
        manifest.update(
            {
                "duration": result.get("duration"),
                "language": result.get("language") or result.get("requested_language"),
                "requested_language": result.get("requested_language") or manifest.get("requested_language", "auto"),
                "engine": diag.get("engine") or manifest.get("engine", "whisper"),
                "model_name": diag.get("model_name") or manifest.get("model_name", ""),
                "script_mode": result.get("script_mode") or manifest.get("script_mode", "marathi_native"),
                "max_words_per_line": result.get("max_words_per_line", 4),
                "source_candidate": result.get("source_candidate", "merged"),
                "status": status,
                "word_count": word_count,
                "cue_count": len(segments),
                "updated_at": now,
                "final_segments": segments,
                "final_transcript_text": " ".join(str(s.get("text", "")).strip() for s in segments).strip(),
                "error_message": None,
            }
        )
    else:
        manifest.update({"status": status, "updated_at": now, "error_message": error_message})

    _atomic_write_json(pj_path, manifest)

    with _get_conn() as conn:
        conn.execute(
            """
            UPDATE projects
            SET duration = COALESCE(?, duration),
                language = COALESCE(?, language),
                requested_language = COALESCE(?, requested_language),
                engine = COALESCE(?, engine),
                model_name = COALESCE(?, model_name),
                script_mode = COALESCE(?, script_mode),
                status = ?,
                cue_count = ?,
                word_count = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                manifest.get("duration"),
                manifest.get("language"),
                manifest.get("requested_language"),
                manifest.get("engine"),
                manifest.get("model_name"),
                manifest.get("script_mode"),
                status,
                int(manifest.get("cue_count") or 0),
                int(manifest.get("word_count") or 0),
                now,
                pid,
            ),
        )


def list_projects(query: str = "") -> dict[str, Any]:
    """Return lightweight metadata list sorted newest first by last opened or modified time."""
    init_db()
    warnings = reconcile_projects()
    q = (query or "").strip().lower()

    with _get_conn() as conn:
        if q:
            like = f"%{q}%"
            rows = conn.execute(
                """
                SELECT * FROM projects
                WHERE LOWER(name) LIKE ?
                   OR LOWER(original_filename) LIKE ?
                   OR LOWER(COALESCE(language, '')) LIKE ?
                   OR LOWER(COALESCE(requested_language, '')) LIKE ?
                ORDER BY MAX(COALESCE(last_opened_at, ''), COALESCE(updated_at, '')) DESC, updated_at DESC, rowid DESC
                """,
                (like, like, like, like),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM projects
                ORDER BY MAX(COALESCE(last_opened_at, ''), COALESCE(updated_at, '')) DESC, updated_at DESC, rowid DESC
                """
            ).fetchall()

    items = [_row_to_summary(r) for r in rows]
    return {"projects": items, "warnings": warnings}


def open_project(project_id: str, *, touch: bool = True) -> dict[str, Any]:
    """Load an existing project cleanly, preserving manual edits and handling missing/corrupt edge cases."""
    init_db()
    pid = _validate_project_id(project_id)
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            raise KeyError(f"Project '{pid}' not found.")

        summary = _row_to_summary(row)
        now = _utc_now()
        if touch:
            conn.execute("UPDATE projects SET last_opened_at = ? WHERE id = ?", (now, pid))
            summary["last_opened_at"] = now

    project_dir = _resolve_managed_project_dir(summary["folder_name"])
    warnings: list[str] = []
    manifest: dict[str, Any] = {}
    original_transcript: dict[str, Any] = {}

    if not project_dir.exists():
        warnings.append("Project directory is missing on disk.")
        return {**summary, "warnings": warnings, "segments": [], "settings": {}, "original_transcript": {}}

    pj_path = project_dir / "project.json"
    if pj_path.exists():
        try:
            manifest = json.loads(pj_path.read_text(encoding="utf-8"))
            if touch:
                manifest["last_opened_at"] = summary["last_opened_at"]
                _atomic_write_json(pj_path, manifest)
        except Exception as exc:
            summary["metadata_corrupted"] = True
            warnings.append(f"Project metadata corrupted ({exc}); attempting fallback recovery.")
    else:
        summary["metadata_corrupted"] = True
        warnings.append("project.json is missing; attempting fallback recovery from transcript data.")

    orig_path = project_dir / "subtitles" / "original_transcript.json"
    if orig_path.exists():
        try:
            original_transcript = json.loads(orig_path.read_text(encoding="utf-8"))
        except Exception as exc:
            warnings.append(f"Original transcript JSON is unreadable: {exc}")

    # Prefer latest manually saved segments from project.json; fall back to SRT/original only if needed
    segments = manifest.get("final_segments")
    if not isinstance(segments, list):
        segments = original_transcript.get("segments") if isinstance(original_transcript.get("segments"), list) else []

    if summary["media_missing"]:
        warnings.append("Source media file is missing inside project storage; subtitles are still available for editing.")

    final_text = manifest.get("final_transcript_text") or " ".join(
        str(s.get("text", "")).strip() for s in segments
    ).strip()

    return {
        **summary,
        "settings": _clean_legacy_settings(manifest.get("settings")),
        "max_words_per_line": manifest.get("max_words_per_line", original_transcript.get("max_words_per_line", 4)),
        "source_candidate": manifest.get("source_candidate", original_transcript.get("source_candidate", "merged")),
        "error_message": manifest.get("error_message"),
        "segments": segments,
        "final_transcript_text": final_text,
        "original_transcript": original_transcript,
        "warnings": warnings,
    }


def save_project_edits(
    project_id: str,
    *,
    segments: list[dict[str, Any]] | None = None,
    language: str | None = None,
    requested_language: str | None = None,
    script_mode: str | None = None,
    source_candidate: str | None = None,
    max_words_per_line: int | None = None,
    settings_patch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save edited subtitles, timestamps, ordering, and project settings without touching raw ASR."""
    init_db()
    pid = _validate_project_id(project_id)
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            raise KeyError(f"Project '{pid}' not found.")
        folder_name = str(row["folder_name"])

    project_dir = _resolve_managed_project_dir(folder_name)
    if not project_dir.exists():
        raise FileNotFoundError(f"Project folder missing: {project_dir}")
    subdirs = _ensure_project_subdirs(project_dir)

    pj_path = project_dir / "project.json"
    try:
        manifest = json.loads(pj_path.read_text(encoding="utf-8")) if pj_path.exists() else {"id": pid, "name": row["name"]}
    except Exception:
        manifest = {"id": pid, "name": row["name"]}

    now = _utc_now()
    if segments is not None:
        cleaned_segs: list[dict[str, Any]] = []
        for idx, s in enumerate(segments):
            item: dict[str, Any] = {
                "index": idx + 1,
                "start": round(max(0.0, float(s.get("start", 0.0))), 3),
                "end": round(max(0.0, float(s.get("end", 0.0))), 3),
                "text": str(s.get("text", "")),
            }
            if isinstance(s.get("words"), list):
                item["words"] = s["words"]
            cleaned_segs.append(item)
        manifest["final_segments"] = cleaned_segs
        manifest["cue_count"] = len(cleaned_segs)
        manifest["final_transcript_text"] = " ".join(c["text"].strip() for c in cleaned_segs if c["text"].strip()).strip()
        _atomic_write_text(subdirs["subtitles"] / "final_subtitles.srt", make_srt(cleaned_segs), encoding="utf-8-sig")
        _atomic_write_text(subdirs["subtitles"] / "final_subtitles.vtt", make_vtt(cleaned_segs), encoding="utf-8")

    if language is not None:
        manifest["language"] = language
    if requested_language is not None:
        manifest["requested_language"] = requested_language
    if script_mode is not None:
        manifest["script_mode"] = script_mode
    if source_candidate is not None:
        manifest["source_candidate"] = source_candidate
    if max_words_per_line is not None:
        manifest["max_words_per_line"] = int(max_words_per_line)
    if settings_patch:
        cur_settings = _clean_legacy_settings(manifest.get("settings"))
        cur_settings.update(_clean_legacy_settings(settings_patch))
        manifest["settings"] = cur_settings

    manifest["updated_at"] = now
    _atomic_write_json(pj_path, manifest)

    with _get_conn() as conn:
        conn.execute(
            """
            UPDATE projects
            SET language = COALESCE(?, language),
                requested_language = COALESCE(?, requested_language),
                script_mode = COALESCE(?, script_mode),
                cue_count = COALESCE(?, cue_count),
                updated_at = ?
            WHERE id = ?
            """,
            (
                language,
                requested_language,
                script_mode,
                manifest.get("cue_count"),
                now,
                pid,
            ),
        )

    return {
        "status": "saved",
        "project_id": pid,
        "updated_at": now,
        "cue_count": int(manifest.get("cue_count") or 0),
        "final_transcript_text": manifest.get("final_transcript_text", ""),
    }


def rename_project(project_id: str, new_name: str) -> dict[str, Any]:
    """Rename project metadata in SQLite & project.json without changing internal ID or file paths."""
    init_db()
    pid = _validate_project_id(project_id)
    cleaned = new_name.strip()
    if not cleaned:
        raise ValueError("Project name cannot be empty.")

    now = _utc_now()
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            raise KeyError(f"Project '{pid}' not found.")
        folder_name = str(row["folder_name"])
        conn.execute("UPDATE projects SET name = ?, updated_at = ? WHERE id = ?", (cleaned, now, pid))

    project_dir = _resolve_managed_project_dir(folder_name)
    if project_dir.exists():
        pj_path = project_dir / "project.json"
        if pj_path.exists():
            try:
                manifest = json.loads(pj_path.read_text(encoding="utf-8"))
                manifest["name"] = cleaned
                manifest["updated_at"] = now
                _atomic_write_json(pj_path, manifest)
            except Exception:
                pass

    return {"id": pid, "name": cleaned, "updated_at": now}


def delete_project(project_id: str) -> dict[str, Any]:
    """Permanently delete a project's DB record and managed folder ONLY (never touching external files)."""
    init_db()
    pid = _validate_project_id(project_id)

    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            raise KeyError(f"Project '{pid}' not found.")
        folder_name = str(row["folder_name"])
        last_job_id = row["last_job_id"]

    project_dir = _resolve_managed_project_dir(folder_name)
    failed_paths: list[str] = []

    if project_dir.exists():
        def _handle_rm_err(_func: Any, path_str: str, exc_info: Any) -> None:
            failed_paths.append(f"{path_str}: {exc_info}")

        try:
            import sys
            if sys.version_info >= (3, 12):
                shutil.rmtree(project_dir, onexc=_handle_rm_err)
            else:
                shutil.rmtree(project_dir, onerror=_handle_rm_err)
        except Exception as exc:
            failed_paths.append(f"{project_dir}: {exc}")

        if project_dir.exists():
            remaining = [str(p) for p in project_dir.rglob("*")] or [str(project_dir)]
            raise ProjectDeletionError(
                f"Failed to completely delete managed project directory '{folder_name}'. Remaining files: {len(remaining)}.",
                remaining_files=failed_paths or remaining,
            )

    # Clean up any legacy job/export files strictly inside STORAGE_DIR if this project created one
    if last_job_id and _PROJECT_ID_RE.match(str(last_job_id)):
        jid = str(last_job_id)
        jobs_root = (STORAGE_DIR / "jobs").resolve()
        exports_root = EXPORTS_DIR.resolve()
        uploads_root = (STORAGE_DIR / "uploads").resolve()
        for root_dir, pattern in (
            (jobs_root, f"{jid}.json"),
            (exports_root, f"{jid}.*"),
            (uploads_root, f"{jid}.*"),
        ):
            if root_dir.exists():
                for candidate in root_dir.glob(pattern):
                    resolved = candidate.resolve()
                    if resolved.parent == root_dir and not resolved.is_symlink():
                        resolved.unlink(missing_ok=True)

    with _get_conn() as conn:
        conn.execute("DELETE FROM projects WHERE id = ?", (pid,))

    return {"status": "deleted", "project_id": pid, "folder_deleted": folder_name}


def get_project_media_path(project_id: str) -> Path:
    init_db()
    pid = _validate_project_id(project_id)
    with _get_conn() as conn:
        row = conn.execute("SELECT folder_name, media_relpath FROM projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            raise KeyError(f"Project '{pid}' not found.")
        rel = row["media_relpath"]
        if not rel:
            raise FileNotFoundError("Project has no registered media path.")
        project_dir = _resolve_managed_project_dir(str(row["folder_name"]))
    media_path = _resolve_within_project(project_dir, str(rel))
    if not media_path.exists():
        raise FileNotFoundError("Managed media file is missing.")
    return media_path


def get_project_cache_dir(project_id: str) -> Path:
    pid = _validate_project_id(project_id)
    project_dir = _resolve_managed_project_dir(f"project_{pid}")
    cdir = _ensure_project_subdirs(project_dir)["cache"]
    return cdir


def export_project_file(project_id: str, segments: list[dict[str, Any]], fmt: str) -> Path:
    init_db()
    pid = _validate_project_id(project_id)
    with _get_conn() as conn:
        row = conn.execute("SELECT folder_name FROM projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            raise KeyError(f"Project '{pid}' not found.")
        folder_name = str(row["folder_name"])

    project_dir = _resolve_managed_project_dir(folder_name)
    subdirs = _ensure_project_subdirs(project_dir)
    fmt_clean = fmt.lower()
    if fmt_clean == "json":
        content = json.dumps({"segments": segments}, ensure_ascii=False, indent=2)
    else:
        content = {"srt": make_srt, "vtt": make_vtt, "ass": make_ass}[fmt_clean](segments)

    out_path = _resolve_within_project(project_dir, f"exports/subtitles.{fmt_clean}")
    _atomic_write_text(out_path, content, encoding="utf-8-sig" if fmt_clean == "srt" else "utf-8")
    return out_path


def get_project_download_path(project_id: str, filename: str) -> Path:
    pid = _validate_project_id(project_id)
    safe_name = Path(filename).name
    project_dir = _resolve_managed_project_dir(f"project_{pid}")
    target = _resolve_within_project(project_dir, f"exports/{safe_name}")
    if not target.exists():
        raise FileNotFoundError("Export file not found.")
    return target


def get_or_create_thumbnail(project_id: str) -> Path:
    """Lazily generate a lightweight JPEG preview frame for video projects when requested."""
    pid = _validate_project_id(project_id)
    with _get_conn() as conn:
        row = conn.execute("SELECT folder_name, is_video FROM projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            raise KeyError(f"Project '{pid}' not found.")
        if not row["is_video"]:
            raise FileNotFoundError("Project media is audio-only.")
        project_dir = _resolve_managed_project_dir(str(row["folder_name"]))

    thumb_path = _resolve_within_project(project_dir, "cache/thumb.jpg")
    if thumb_path.exists() and thumb_path.stat().st_size > 0:
        return thumb_path

    media_path = get_project_media_path(pid)
    tmp_thumb = thumb_path.with_name(f".thumb.{uuid.uuid4().hex[:6]}.tmp.jpg")
    for seek_sec in ("1.0", "0.0"):
        tmp_thumb.unlink(missing_ok=True)
        res = subprocess.run(
            ["ffmpeg", "-y", "-ss", seek_sec, "-i", str(media_path), "-vframes", "1", "-vf", "scale=320:-2", str(tmp_thumb)],
            capture_output=True,
        )
        if res.returncode == 0 and tmp_thumb.exists() and tmp_thumb.stat().st_size > 0:
            os.replace(tmp_thumb, thumb_path)
            return thumb_path
    tmp_thumb.unlink(missing_ok=True)
    raise FileNotFoundError("Project media has no decodable video frame.")
