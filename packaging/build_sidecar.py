"""Build and verify the cross-platform Python backend sidecar directory for Tauri 2."""

from __future__ import annotations

import argparse
import os
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT_DIR / "packaging" / "subtitle_studio_backend.spec"
DEFAULT_RESOURCES_BACKEND = ROOT_DIR / "desktop" / "src-tauri" / "resources" / "backend"


def _find_ffmpeg_binaries() -> tuple[Path | None, Path | None]:
    env_ff = os.getenv("SUBTITLE_STUDIO_FFMPEG_BIN")
    ffmpeg_path = Path(env_ff) if env_ff and Path(env_ff).exists() else None
    if ffmpeg_path is None:
        essentials = Path(r"D:\dev-tools\ffmpeg-essentials\ffmpeg.exe")
        if essentials.is_file():
            ffmpeg_path = essentials
    if ffmpeg_path is None and shutil.which("ffmpeg"):
        ffmpeg_path = Path(shutil.which("ffmpeg"))
    ffprobe_path = Path(shutil.which("ffprobe")) if shutil.which("ffprobe") else None
    if ffmpeg_path and not ffprobe_path:
        cand = ffmpeg_path.with_name("ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        if cand.exists():
            ffprobe_path = cand
    return ffmpeg_path, ffprobe_path


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def verify_sidecar_smoke(exe_path: Path, timeout_sec: float = 45.0) -> dict[str, object]:
    """Boot the compiled sidecar via --port 0 + --ready-file, verify loopback auth + fast health + shutdown."""
    token = secrets.token_urlsafe(24)
    ready_file = ROOT_DIR / "build" / f"sidecar_smoke_ready_{os.getpid()}.json"
    ready_file.parent.mkdir(parents=True, exist_ok=True)
    ready_file.unlink(missing_ok=True)

    env = os.environ.copy()
    env["SUBTITLE_STUDIO_DESKTOP"] = "1"
    env["SUBTITLE_STUDIO_AUTH_TOKEN"] = token
    env["SUBTITLE_STUDIO_ALLOW_EXIT"] = "1"
    env["SUBTITLE_STUDIO_DATA_DIR"] = str(ROOT_DIR / "build" / "sidecar_smoke_data")

    proc = subprocess.Popen(
        [str(exe_path), "--host", "127.0.0.1", "--port", "0", "--ready-file", str(ready_file)],
        env=env,
        cwd=str(exe_path.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    t_start = time.perf_counter()
    try:
        base_url = None
        while time.perf_counter() - t_start < timeout_sec:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"Sidecar exited prematurely (code={proc.returncode}): {out[-1500:]}")
            if ready_file.exists():
                try:
                    rf_data = json.loads(ready_file.read_text(encoding="utf-8"))
                    if rf_data.get("base_url") and int(rf_data.get("port") or 0) > 0:
                        base_url = str(rf_data["base_url"])
                        break
                except Exception:
                    pass
            time.sleep(0.2)
        if not base_url:
            raise TimeoutError(f"Sidecar did not write ready-file within {timeout_sec}s")

        # Confirm health responds cleanly with token
        ready = False
        health_payload: dict[str, object] = {}
        while time.perf_counter() - t_start < timeout_sec:
            try:
                req = urllib.request.Request(f"{base_url}/api/health", headers={"X-Subtitle-Studio-Token": token})
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    if resp.status == 200:
                        health_payload = json.loads(resp.read().decode("utf-8"))
                        ready = True
                        break
            except Exception:
                time.sleep(0.2)
        if not ready:
            raise TimeoutError(f"Sidecar did not pass /api/health at {base_url} within {timeout_sec}s")

        startup_sec = round(time.perf_counter() - t_start, 3)

        # Verify unauthenticated call IS rejected with 401
        unauth_status = None
        try:
            with urllib.request.urlopen(f"{base_url}/api/health", timeout=2.0) as resp:
                unauth_status = resp.status
        except urllib.error.HTTPError as err:
            unauth_status = err.code

        if unauth_status != 401:
            raise AssertionError(f"Expected unauthenticated sidecar /api/health -> 401, got {unauth_status}")

        # Verify a real API call (/api/config) succeeds with token + CORS Tauri origin header
        req_cfg = urllib.request.Request(
            f"{base_url}/api/config",
            headers={"X-Subtitle-Studio-Token": token, "Origin": "http://tauri.localhost"},
        )
        with urllib.request.urlopen(req_cfg, timeout=5.0) as resp_cfg:
            cfg_status = resp_cfg.status
            cors_origin = resp_cfg.headers.get("access-control-allow-origin")
        if cfg_status != 200 or cors_origin != "http://tauri.localhost":
            raise AssertionError(f"Unexpected /api/config status={cfg_status} cors={cors_origin}")

        # Verify graceful shutdown
        req_shut = urllib.request.Request(
            f"{base_url}/api/shutdown",
            method="POST",
            headers={"X-Subtitle-Studio-Token": token},
            data=b"{}",
        )
        with urllib.request.urlopen(req_shut, timeout=5.0) as resp:
            shut_status = resp.status
        exit_code = proc.wait(timeout=10.0)
        return {
            "exe_path": str(exe_path),
            "base_url": base_url,
            "startup_sec": startup_sec,
            "unauthenticated_health_status": unauth_status,
            "authenticated_health_ok": True,
            "api_config_status": cfg_status,
            "cors_allow_origin": cors_origin,
            "desktop_mode": health_payload.get("desktop_mode"),
            "version": health_payload.get("version"),
            "shutdown_status": shut_status,
            "exit_code": exit_code,
        }
    finally:
        ready_file.unlink(missing_ok=True)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def _dir_size_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**2), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Subtitle Studio Python backend sidecar")
    parser.add_argument("--work-dir", type=Path, default=ROOT_DIR / "build" / "pyinstaller")
    parser.add_argument("--dist-dir", type=Path, default=ROOT_DIR / "build" / "dist")
    parser.add_argument("--dest-dir", type=Path, default=DEFAULT_RESOURCES_BACKEND)
    parser.add_argument("--skip-ffmpeg", action="store_true")
    parser.add_argument("--include-cuda", action="store_true", help="Bundle multi-GB CUDA DLLs (exceeds NSIS 2GB limit; use for portable/MSI)")
    parser.add_argument("--incremental", action="store_true", help="Reuse PyInstaller work cache instead of --clean")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="Run smoke test against existing dest_dir sidecar without rebuilding")
    args = parser.parse_args()

    exe_name = "subtitle-studio-backend.exe" if sys.platform == "win32" else "subtitle-studio-backend"
    if args.smoke_only:
        target_exe = args.dest_dir / exe_name
        smoke = verify_sidecar_smoke(target_exe)
        out = {
            "platform": f"{sys.platform}/{platform.machine()}",
            "dest_dir": str(args.dest_dir),
            "exe": str(target_exe),
            "bundle_size_mb": _dir_size_mb(args.dest_dir),
            "bundled_ffmpeg": (args.dest_dir / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")).exists(),
            "smoke": smoke,
        }
        print(json.dumps(out, indent=2), flush=True)
        return

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.dist_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT_DIR / "build" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["PYINSTALLER_CONFIG_DIR"] = str(ROOT_DIR / "build" / "pyinstaller_cfg")
    env["SUBTITLE_STUDIO_INCLUDE_CUDA"] = "1" if args.include_cuda else "0"

    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
    ]
    if not args.incremental:
        cmd.append("--clean")
    cmd.extend([
        "--workpath",
        str(args.work_dir),
        "--distpath",
        str(args.dist_dir),
        str(SPEC_PATH),
    ])
    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT_DIR), env=env)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    built_dir = args.dist_dir / "subtitle-studio-backend"
    if not built_dir.exists():
        raise FileNotFoundError(f"Expected PyInstaller dist dir missing: {built_dir}")

    if args.dest_dir.exists():
        shutil.rmtree(args.dest_dir)
    args.dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(built_dir, args.dest_dir, symlinks=True)

    exe_name = "subtitle-studio-backend.exe" if sys.platform == "win32" else "subtitle-studio-backend"
    target_exe = args.dest_dir / exe_name
    if not target_exe.exists():
        raise FileNotFoundError(f"Expected sidecar executable missing: {target_exe}")

    bundled_ffmpeg = False
    if not args.skip_ffmpeg:
        ff, _ = _find_ffmpeg_binaries()
        if ff and ff.exists():
            shutil.copy2(ff, args.dest_dir / ff.name)
            bundled_ffmpeg = True

    if sys.platform != "win32":
        os.chmod(target_exe, 0o755)

    # Verify zero Subtitle Studio model weights or project DBs leaked into resources
    leaked = [
        str(p)
        for p in args.dest_dir.rglob("*")
        if p.is_file() and p.name in ("subtitle_studio.db", "model_registry.json", "model.onnx", "model.int8.onnx")
    ]
    if leaked:
        raise AssertionError(f"Forbidden weight or state files leaked into sidecar bundle: {leaked}")

    build_sec = round(time.perf_counter() - t0, 2)
    size_mb = _dir_size_mb(args.dest_dir)
    result: dict[str, object] = {
        "platform": f"{sys.platform}/{platform.machine()}",
        "dest_dir": str(args.dest_dir),
        "exe": str(target_exe),
        "build_sec": build_sec,
        "bundle_size_mb": size_mb,
        "bundled_ffmpeg": bundled_ffmpeg,
    }

    if args.smoke_test:
        result["smoke"] = verify_sidecar_smoke(target_exe)

    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
