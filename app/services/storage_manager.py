from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import config as app_config


def _sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while blk := fh.read(chunk_bytes):
            h.update(blk)
    return h.hexdigest()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def run_db_migrations(db_path: Path | None = None) -> dict[str, Any]:
    """Ensure SQLite metadata schema and additive migrations are applied idempotently."""
    target_db = db_path or app_config.DB_PATH
    target_db.parent.mkdir(parents=True, exist_ok=True)
    applied: list[int] = []
    conn = sqlite3.connect(str(target_db), timeout=15.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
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
        existing = {row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()}
        now_iso = datetime.now(timezone.utc).isoformat(timespec="milliseconds")

        if 1 not in existing:
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_projects_recent ON projects(last_opened_at DESC, updated_at DESC)"
            )
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (1, "initial_projects_schema", now_iso),
            )
            applied.append(1)

        if 2 not in existing:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(projects)").fetchall()}
            if "storage_root" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN storage_root TEXT")
            if "data_version" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN data_version INTEGER NOT NULL DEFAULT 2")
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (2, "desktop_storage_metadata", now_iso),
            )
            applied.append(2)

        conn.commit()
    finally:
        conn.close()
    return {"db_path": str(target_db), "migrations_applied": applied}


def migrate_legacy_projects_if_needed(
    *,
    legacy_root: Path | None = None,
    target_data_dir: Path | None = None,
) -> dict[str, Any]:
    """Safely migrate projects from a legacy repo install folder into OS AppData without deleting originals."""
    src_root = legacy_root or app_config.ROOT
    dst_root = target_data_dir or app_config.DATA_DIR
    if src_root.resolve() == dst_root.resolve():
        return {"migrated_projects": 0, "skipped": True, "reason": "same_root"}

    src_db = src_root / "storage" / "subtitle_studio.db"
    src_proj_dir = src_root / "projects"
    dst_proj_dir = dst_root / "projects"
    dst_db = dst_root / "storage" / "subtitle_studio.db"
    marker = dst_root / "storage" / ".legacy_migrated.json"
    if marker.exists() or not src_db.exists() or not src_proj_dir.exists():
        return {"migrated_projects": 0, "skipped": True, "reason": "nothing_to_migrate"}

    dst_proj_dir.mkdir(parents=True, exist_ok=True)
    run_db_migrations(dst_db)

    migrated = 0
    s_conn = sqlite3.connect(str(src_db), timeout=10.0)
    s_conn.row_factory = sqlite3.Row
    d_conn = sqlite3.connect(str(dst_db), timeout=10.0)
    try:
        rows = s_conn.execute("SELECT * FROM projects").fetchall()
        existing_ids = {r[0] for r in d_conn.execute("SELECT id FROM projects").fetchall()}
        for row in rows:
            pid = row["id"]
            if pid in existing_ids:
                continue
            folder_name = row["folder_name"]
            src_folder = src_proj_dir / folder_name
            dst_folder = dst_proj_dir / folder_name
            if src_folder.exists() and not dst_folder.exists():
                shutil.copytree(src_folder, dst_folder)
            cols = [k for k in row.keys()]
            placeholders = ", ".join(["?"] * len(cols))
            col_names = ", ".join(cols)
            d_conn.execute(f"INSERT INTO projects ({col_names}) VALUES ({placeholders})", [row[c] for c in cols])
            migrated += 1
        d_conn.commit()
    finally:
        s_conn.close()
        d_conn.close()

    marker.write_text(
        json.dumps({"migrated_from": str(src_root), "migrated_projects": migrated}, indent=2),
        encoding="utf-8",
    )
    return {"migrated_projects": migrated, "skipped": False, "source": str(src_root), "target": str(dst_root)}


def recover_interrupted_jobs(jobs_dir: Path | None = None) -> int:
    """Mark any stale in-progress jobs from prior crash/unclean shutdown as interrupted safely."""
    target = jobs_dir or (app_config.STORAGE_DIR / "jobs")
    if not target.exists():
        return 0
    recovered = 0
    for jf in target.glob("*.json"):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            if data.get("status") in ("queued", "processing"):
                data["status"] = "interrupted"
                data["message"] = "Previous session ended before transcription completed."
                tmp = jf.with_name(f".{jf.name}.tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, jf)
                recovered += 1
        except Exception:
            continue
    return recovered


def cleanup_temp_artifacts(storage_dir: Path | None = None, max_age_hours: float = 12.0) -> dict[str, Any]:
    """Remove orphaned *.tmp / *.tmp.* artifacts safely without ever touching project/model data."""
    root = storage_dir or app_config.STORAGE_DIR
    removed = 0
    freed_bytes = 0
    import time

    cutoff = time.time() - (max_age_hours * 3600.0)
    for folder_name in ("cache", "uploads", "exports", "jobs"):
        folder = root / folder_name
        if not folder.exists():
            continue
        for f in folder.rglob("*"):
            if not f.is_file():
                continue
            if ".tmp" in f.name or f.name.endswith(".part"):
                try:
                    st = f.stat()
                    if max_age_hours <= 0 or st.st_mtime < cutoff:
                        freed_bytes += st.st_size
                        f.unlink(missing_ok=True)
                        removed += 1
                except OSError:
                    pass
    return {"removed_files": removed, "freed_mb": round(freed_bytes / (1024**2), 2)}


def _find_legacy_repo_model_dependencies() -> list[dict[str, str]]:
    """Report any active registered models still resolved under the repo directory in desktop mode."""
    if not app_config.IS_DESKTOP_MODE:
        return []
    reg_path = app_config.MODEL_REGISTRY_PATH
    if not reg_path.exists():
        return []
    try:
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        repo_root = app_config.ROOT.resolve()
    except Exception:
        return []

    deps: list[dict[str, str]] = []
    for mid, rec in (reg.get("models") or {}).items():
        if not isinstance(rec, dict) or not rec.get("installed") or not rec.get("registered_path"):
            continue
        try:
            rp = Path(str(rec["registered_path"])).resolve()
            if rp == repo_root or repo_root in rp.parents:
                deps.append({"model_id": str(mid), "registered_path": str(rp)})
        except OSError:
            continue
    return deps


def relocate_data_directory(
    kind: str,
    dest_dir: str | Path,
    *,
    copy_existing: bool = True,
    verify_sha256: bool = True,
    delete_source: bool = False,
) -> dict[str, Any]:
    """Safely configure or migrate 'models' or 'projects' directory using copy -> verify -> register."""
    clean_kind = (kind or "").strip().lower()
    if clean_kind not in ("models", "projects"):
        raise ValueError("kind must be 'models' or 'projects'.")

    env_key = "SUBTITLE_STUDIO_MODELS_DIR" if clean_kind == "models" else "SUBTITLE_STUDIO_PROJECTS_DIR"
    if os.getenv(env_key):
        raise RuntimeError(f"{env_key} environment variable overrides paths.json; unset it to manage path dynamically.")

    src_dir = (app_config.MODELS_DIR if clean_kind == "models" else app_config.PROJECTS_DIR).resolve()
    target_dir = Path(dest_dir).expanduser().resolve()
    if target_dir == src_dir:
        return {
            "kind": clean_kind,
            "changed": False,
            "source_dir": str(src_dir),
            "target_dir": str(target_dir),
            "verified_files": 0,
            "deleted_source": False,
        }
    if src_dir in target_dir.parents or target_dir in src_dir.parents:
        raise ValueError("Destination folder cannot be inside or a parent of the current active folder.")

    target_dir.mkdir(parents=True, exist_ok=True)
    verified_files = 0
    copied_bytes = 0

    if copy_existing and src_dir.exists():
        files_to_copy = [
            f for f in src_dir.rglob("*")
            if f.is_file() and ".tmp" not in f.name and not f.name.endswith(".part")
        ]
        needed_bytes = sum(f.stat().st_size for f in files_to_copy)
        free_bytes = shutil.disk_usage(target_dir).free
        if free_bytes < needed_bytes + (256 * 1024 * 1024):
            raise RuntimeError(
                f"Insufficient disk space at {target_dir}: needs {(needed_bytes / (1024**2)) + 256:.0f} MB, "
                f"only {free_bytes / (1024**2):.0f} MB free."
            )

        for src_file in files_to_copy:
            rel = src_file.relative_to(src_dir)
            dst_file = target_dir / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if dst_file.exists() and dst_file.stat().st_size == src_file.stat().st_size:
                if not verify_sha256 or _sha256_file(dst_file) == _sha256_file(src_file):
                    verified_files += 1
                    continue
            tmp_dst = dst_file.with_name(f".{dst_file.name}.{uuid.uuid4().hex[:6]}.tmp")
            shutil.copy2(src_file, tmp_dst)
            if tmp_dst.stat().st_size != src_file.stat().st_size:
                tmp_dst.unlink(missing_ok=True)
                raise IOError(f"Size mismatch copying {rel}")
            if verify_sha256 and _sha256_file(tmp_dst) != _sha256_file(src_file):
                tmp_dst.unlink(missing_ok=True)
                raise IOError(f"SHA-256 verification failed copying {rel}")
            os.replace(tmp_dst, dst_file)
            copied_bytes += src_file.stat().st_size
            verified_files += 1

    # Register verified path atomically after copy+verification passes
    if clean_kind == "models":
        app_config.save_custom_paths(models_dir=str(target_dir))
        app_config.MODELS_DIR = target_dir
        app_config.MODEL_REGISTRY_PATH = target_dir / "model_registry.json"
        if not os.getenv("STANZA_RESOURCES_DIR"):
            os.environ["STANZA_RESOURCES_DIR"] = str(target_dir / "stanza")
        if not os.getenv("TORCH_HOME"):
            os.environ["TORCH_HOME"] = str(target_dir / "torch")
        from app.services import model_manager

        model_manager.discover_and_register_models(compute_sha256=False)
    else:
        app_config.save_custom_paths(projects_dir=str(target_dir))
        app_config.PROJECTS_DIR = target_dir
        from app.services import projects as projects_service

        projects_service.PROJECTS_DIR = target_dir

    deleted_source = False
    if delete_source and copy_existing and verified_files > 0 and src_dir.exists() and src_dir != target_dir:
        shutil.rmtree(src_dir, ignore_errors=True)
        deleted_source = not src_dir.exists()

    return {
        "kind": clean_kind,
        "changed": True,
        "source_dir": str(src_dir),
        "target_dir": str(target_dir),
        "verified_files": verified_files,
        "copied_mb": round(copied_bytes / (1024**2), 2),
        "sha256_verified": verify_sha256,
        "deleted_source": deleted_source,
    }


def get_storage_report() -> dict[str, Any]:
    """Return human-readable breakdown of desktop/local storage directories and free disk space."""
    models_b = _dir_size_bytes(app_config.MODELS_DIR)
    projects_b = _dir_size_bytes(app_config.PROJECTS_DIR)
    cache_b = _dir_size_bytes(app_config.CACHE_DIR)
    uploads_b = _dir_size_bytes(app_config.UPLOADS_DIR)
    exports_b = _dir_size_bytes(app_config.EXPORTS_DIR)
    logs_b = _dir_size_bytes(app_config.LOGS_DIR)
    du = shutil.disk_usage(app_config.DATA_DIR if app_config.DATA_DIR.exists() else Path.cwd())
    custom_paths = app_config.load_custom_paths()
    return {
        "data_dir": str(app_config.DATA_DIR),
        "is_desktop_mode": app_config.IS_DESKTOP_MODE,
        "projects_dir": str(app_config.PROJECTS_DIR),
        "models_dir": str(app_config.MODELS_DIR),
        "cache_dir": str(app_config.CACHE_DIR),
        "exports_dir": str(app_config.EXPORTS_DIR),
        "logs_dir": str(app_config.LOGS_DIR),
        "db_path": str(app_config.DB_PATH),
        "paths_config_path": str(app_config.PATHS_CONFIG_PATH),
        "custom_paths": custom_paths,
        "legacy_repo_dependencies": _find_legacy_repo_model_dependencies(),
        "sizes_mb": {
            "models": round(models_b / (1024**2), 1),
            "projects": round(projects_b / (1024**2), 1),
            "cache": round(cache_b / (1024**2), 1),
            "uploads": round(uploads_b / (1024**2), 1),
            "exports": round(exports_b / (1024**2), 1),
            "logs": round(logs_b / (1024**2), 1),
            "total": round((models_b + projects_b + cache_b + uploads_b + exports_b + logs_b) / (1024**2), 1),
        },
        "disk_free_gb": round(du.free / (1024**3), 2),
        "disk_total_gb": round(du.total / (1024**3), 2),
    }
